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
