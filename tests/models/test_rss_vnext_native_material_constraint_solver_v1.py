import pytest
import torch
from models.rss_vnext.native_material_constraint_solver_v1 import solve_native_material_goals_v1
from models.rss_vnext.native_parent_control_v1 import native_parent_rotation_control_v1
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from models.rss_vnext.native_material_pair_constraint_v1 import (
    native_material_pair_points_v1,native_material_pair_gap_v1)


def fixture():
    d=torch.float64
    parents=(-1,0,0)
    t=torch.tensor([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]],dtype=d)
    r=torch.tensor([[1.,0.,0.,0.,1.,0.]]*3,dtype=d)
    s=torch.tensor([[2.,1.,.7],[1.,1.,1.],[1.,1.,1.]],dtype=d).log()
    W=native_local_trs_worlds_v1(parents,t,r,s)
    ib=torch.linalg.inv(W)
    # Four distinct triangles: moving carrier vs fixed host on each branch.
    verts=torch.tensor([[1.,1.,0.],[1.,1.1,0.],[1.,1.,.1],
        [1.,1.2,0.],[1.,1.3,0.],[1.,1.2,.1],
        [1.,1.,0.],[1.1,1.,0.],[1.,1.,.1],
        [1.2,1.,0.],[1.3,1.,0.],[1.2,1.,.1]],dtype=d)
    skin=torch.nn.functional.one_hot(torch.tensor([1]*3+[0]*3+[2]*3+[0]*3),3).to(d)
    faces=torch.arange(12).reshape(4,3);pairs=torch.tensor([[0,1],[2,3]])
    beta=torch.tensor([[[.2,.3,.5],[.5,.25,.25]]]*2,dtype=d)
    offset=torch.tensor([.3,.2,-.1],dtype=d)
    basis=torch.tensor([[0.,0.,0.,0.,0.,0.],[0.,0.,1.,1.,0.,0.],
        [0.,0.,1.,1.,0.,0.]],dtype=d)
    anchor=torch.tensor([0,0])
    def command(q):
        rr=r
        for action,a in zip((1,2),q):
            rr=native_parent_rotation_control_v1(parents,t,rr,s,action=action,
                axis_parent=basis[action,:3],radians=torch.tensor(a,dtype=d))["rotation6d"]
        W=native_local_trs_worlds_v1(parents,t,rr,s)
        P=native_material_pair_points_v1(verts,skin,W[None],ib,faces,pairs,beta,offset)
        return native_material_pair_gap_v1(P,W[None],anchor)["anchor_local_gap"][0],rr
    target,rr=command((-.12,.16))
    kw=dict(parents=parents,translation=t,rotation6d=r,logscale=s,
        parent_control_frame_6d=basis,reviewed_candidate_mask=torch.tensor([False,True,True]),
        free_actions=(1,2),fixed_actions=(),fixed_radians=torch.empty(0,dtype=d),
        lower_radians=torch.full((2,),-.3,dtype=d),upper_radians=torch.full((2,),.3,dtype=d),
        bind_xyz=verts,skin=skin,inverse_bind=ib,faces=faces,face_pairs=pairs,barycentric=beta,
        output_origin_offset=offset,anchor_actions=anchor,target_local_gap=target,
        reviewed_goal_mask=torch.tensor([True,True]),tolerance=1e-9)
    return kw,rr


def test_reachable_two_action_native_goal_and_input_immutability():
    kw,expected=fixture();original=kw["rotation6d"].clone()
    out=solve_native_material_goals_v1(**kw)
    assert out["status"]=="PASS_DIAGNOSTIC_GOAL"
    assert out["initial_jacobian_rank"]==2
    torch.testing.assert_close(out["free_radians"],torch.tensor([-.12,.16],dtype=torch.float64),atol=1e-8,rtol=0)
    torch.testing.assert_close(out["rotation6d"],expected,atol=1e-8,rtol=0)
    assert torch.equal(kw["rotation6d"],original)
    assert torch.equal(out["rotation6d"][0],original[0])
    assert not out["physical_constraint_qualified"] and not out["legal_dof_qualified"]


def test_fixed_command_hold_does_not_publish_pose_and_unknown_action_rejected():
    kw,_=fixture()
    d=torch.float64
    k=dict(kw,free_actions=(1,),fixed_actions=(2,),fixed_radians=torch.tensor([-.16],dtype=d),
        lower_radians=torch.tensor([-.3],dtype=d),upper_radians=torch.tensor([.3],dtype=d))
    out=solve_native_material_goals_v1(**k)
    assert out["status"]=="HOLD_RESIDUAL"
    assert out["rotation6d"] is None and out["worlds"] is None and out["points"] is None
    assert out["fixed_radians"].tolist()==[-.16]
    assert out["final_pair_residual_l2"][1]>k["tolerance"]
    k["reviewed_candidate_mask"]=torch.tensor([False,False,True])
    with pytest.raises(ValueError,match="POLICY_HOLD"):
        solve_native_material_goals_v1(**k)


def test_native_indexed_compiler_goal_activation_and_release():
    from compiler.realsas_compiler_core.mechanics_relative_attachment_bridge_v1 import execute_declared_native_indexed_attachment_goals_v1
    kw,expected=fixture()
    fields=("face_pairs","barycentric","anchor_actions","target_local_gap",
        "reviewed_goal_mask","fixed_actions","fixed_radians","faces","bind_xyz","skin")
    goals=tuple(dict(id=f"grip-{i}",face_pair=tuple(kw["face_pairs"][i].tolist()),
        barycentric=kw["barycentric"][i],anchor_action=int(kw["anchor_actions"][i]),
        target_local_gap=kw["target_local_gap"][i],active_start=0,active_end=i+1) for i in range(2))
    args=dict(goals=goals,solver_inputs={k:v for k,v in kw.items() if k not in fields},
        native_faces=kw["faces"],native_bind_xyz=kw["bind_xyz"],
        skin_indptr=torch.arange(13),skin_columns=kw["skin"].argmax(-1),
        skin_weights=torch.ones(12,dtype=torch.float64))
    a=execute_declared_native_indexed_attachment_goals_v1(state_index=0,**args)
    assert a["status"]=="PASS_DIAGNOSTIC_GOAL"
    assert a["active_goal_ids"]==("grip-0","grip-1")
    torch.testing.assert_close(a["rotation6d"],expected,atol=1e-8,rtol=0)
    b=execute_declared_native_indexed_attachment_goals_v1(state_index=1,**args)
    assert b["status"]=="PASS_DIAGNOSTIC_GOAL" and b["active_goal_ids"]==("grip-1",)
    c=execute_declared_native_indexed_attachment_goals_v1(state_index=2,**args)
    assert c["status"]=="PASS_PRIMARY_POSE_NO_ACTIVE_GOAL"
    assert c["goal_ids"]==a["goal_ids"] and not c["active_goal_ids"]
    assert torch.equal(c["rotation6d"],kw["rotation6d"])
    assert c["native_goal_face_pairs"]==((0,1),(2,3))
    assert not c["deform_graph_modified"] and not c["product_release_admission"]


def test_zero_free_native_goal_evaluation_and_fixed_only():
    kw,expected=fixture()
    d=kw["translation"].dtype
    empty=torch.empty(0,dtype=d)
    k=dict(kw,free_actions=(),lower_radians=empty,upper_radians=empty)
    held=solve_native_material_goals_v1(**k)
    assert held["status"]=="HOLD_RESIDUAL" and held["initial_jacobian_rank"]==0
    assert held["iterations"]==0 and held["worlds"] is None and held["points"] is None
    fixed=solve_native_material_goals_v1(**dict(k,fixed_actions=(1,2),
        fixed_radians=torch.tensor([-.12,.16],dtype=d)))
    assert fixed["status"]=="PASS_DIAGNOSTIC_GOAL" and fixed["iterations"]==0
    torch.testing.assert_close(fixed["rotation6d"],expected,atol=1e-8,rtol=0)
    primary=solve_native_material_goals_v1(**dict(k,rotation6d=expected))
    assert primary["status"]=="PASS_DIAGNOSTIC_GOAL" and primary["initial_jacobian_rank"]==0
    assert torch.equal(primary["rotation6d"],expected)


def test_native_goal_release_revalidates_bind_and_persistent_program():
    from compiler.realsas_compiler_core.mechanics_relative_attachment_bridge_v1 import execute_declared_native_indexed_attachment_goals_v1 as execute
    from compiler.realsas_compiler_core.types import QualificationError
    kw,expected=fixture()
    fields=("face_pairs","barycentric","anchor_actions","target_local_gap",
        "reviewed_goal_mask","fixed_actions","fixed_radians","faces","bind_xyz","skin")
    goals=tuple(dict(id=f"grip-{i}",face_pair=tuple(kw["face_pairs"][i].tolist()),
        barycentric=kw["barycentric"][i],anchor_action=int(kw["anchor_actions"][i]),
        target_local_gap=kw["target_local_gap"][i],active_start=0,active_end=1) for i in range(2))
    args=dict(goals=goals,solver_inputs={k:v for k,v in kw.items() if k not in fields},
        native_faces=kw["faces"],native_bind_xyz=kw["bind_xyz"],skin_indptr=torch.arange(13),
        skin_columns=kw["skin"].argmax(-1),skin_weights=torch.ones(12,dtype=torch.float64))
    first=execute(state_index=0,**args);pin=first["program_sha256"]
    assert first["status"]=="PASS_DIAGNOSTIC_GOAL" and len(pin)==64
    released=execute(state_index=1,expected_program_sha256=pin,**dict(args,
        solver_inputs=dict(args["solver_inputs"],rotation6d=expected)))
    assert released["program_sha256"]==pin and torch.equal(released["rotation6d"],expected)
    changed=kw["bind_xyz"].clone();changed[0,0]+=.01
    with pytest.raises(QualificationError,match="PROGRAM_LINEAGE_DRIFT"):
        execute(state_index=1,expected_program_sha256=pin,**dict(args,native_bind_xyz=changed))
    wrong=kw["inverse_bind"].clone();wrong[0,3,3]=0
    with pytest.raises(ValueError,match="AFFINE_DOMAIN"):
        execute(state_index=1,**dict(args,solver_inputs=dict(args["solver_inputs"],inverse_bind=wrong)))
    with pytest.raises(ValueError,match="POLICY_HOLD"):
        execute(state_index=1,**dict(args,solver_inputs=dict(args["solver_inputs"],tolerance=-1.)))


def test_native_empty_goal_policy_tensor_digest_stride_independent():
    from hashlib import sha256
    import numpy as np
    import json
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    a=torch.from_numpy(np.empty((0,),dtype=np.float64))
    b=torch.empty(0,dtype=torch.float64)
    header=json.dumps({"shape":[0],"dtype":"torch.float64"},
        sort_keys=True,separators=(",",":")).encode()
    assert tensor_sha256_v1(a)==tensor_sha256_v1(b)==sha256(header+b"\x00").hexdigest()
    assert tensor_sha256_v1(a)!=tensor_sha256_v1(a.reshape(0,1))
    assert tensor_sha256_v1(a)!=tensor_sha256_v1(a.float())
    c=torch.tensor([1.,2.],dtype=torch.float64)
    h=json.dumps({"shape":[2],"dtype":"torch.float64"},
        sort_keys=True,separators=(",",":")).encode()
    assert tensor_sha256_v1(c)==sha256(h+b"\x00"+c.numpy().tobytes()).hexdigest()
