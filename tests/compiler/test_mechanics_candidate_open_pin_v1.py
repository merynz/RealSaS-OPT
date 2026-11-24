from dataclasses import replace
import base64
import numpy as np
import pytest
from compiler.realsas_compiler_core import mechanics_candidate_open_pin_v1 as pin
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1,solve_control_pose_v1,deform_mesh_lbs_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_mechanics_rigid_socket_authority_v1 import _contact_case


def _case(monkeypatch):
    mesh,rig,skin,mechanics,d=_contact_case()
    # Explicit synthetic canonical fixture; never alter production authority checks.
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import canonical_rig_lineage_hash_v2
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import mint_canonical_mechanics_v1
    mesh=replace(mesh,metadata={**mesh.metadata,"authority":"COMPILER_CANONICAL_MESH"})
    mesh=replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    rig=replace(rig,mesh_lineage_hash=mesh.mesh_lineage_hash,metadata={**rig.metadata,"authority":"COMPILER_CANONICAL_RIG"})
    rig=replace(rig,rig_lineage_hash=canonical_rig_lineage_hash_v2(rig))
    skin=replace(skin,mesh_lineage_hash=mesh.mesh_lineage_hash,metadata={**skin.metadata,"authority":"COMPILER_CANONICAL_SKIN"})
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    mechanics=mint_canonical_mechanics_v1(mesh,rig,skin)
    d=replace(d,mesh_lineage_hash=mesh.mesh_lineage_hash,rig_lineage_hash=rig.rig_lineage_hash,skin_lineage_hash=skin.skin_lineage_hash,mechanics_lineage_hash=mechanics.mechanics_lineage_hash)
    c=pin.CandidateOpenPinDeclarationV1(
        attachment_id=d.attachment_id,mesh_lineage_hash=d.mesh_lineage_hash,
        rig_lineage_hash=d.rig_lineage_hash,skin_lineage_hash=d.skin_lineage_hash,
        mechanics_lineage_hash=d.mechanics_lineage_hash,
        held_component_id=d.held_component_id,holder_component_id=d.holder_component_id,
        anchor_event_index=1,anchor_id=d.anchor_id,host_joint_id=d.host_joint_id,
        candidate_sha256="b"*64,pin_vertex_ids=("W:0",))
    ids=[v.canonical_mesh_vertex_id for v in mesh.vertices]
    row=dict(anchor_event_index=1,canonical_anchor_id=d.anchor_id,
        joint_host_candidate=d.host_joint_id,articulated_part_candidates=[],
        attachment_qualified=False,
        held=dict(component_id=d.held_component_id,canonical_face_index=d.held_face_index,
                  barycentric=list(d.held_barycentric)),
        holder=dict(component_id=d.holder_component_id,canonical_face_index=d.holder_face_index,
                    barycentric=list(d.holder_barycentric)))
    scores=np.arange(len(ids),dtype="<f4")
    replay=dict(candidate_hash="b"*64,rows=[row],open_pin_candidates=dict(
        canonical_boundary_vertex_ids=ids,raw_candidate=dict(anchor_event_indices=[1],
        scores_f32le_base64=base64.b64encode(scores.tobytes()).decode("ascii"))))
    # Only receipt transport is mocked. Canonical mesh, rig, skin, probes and
    # XPBD domain construction are the actual production implementations.
    monkeypatch.setattr(pin,"replay_neural_attachment_candidates_v1",lambda **kw:replay)
    args=dict(declaration=c,rig_receipt={},skin_receipt={},
        host_probe=(ControlTransformIRV1("C_ROOT",translation=(.2,0.,0.)),))
    return mesh,rig,skin,mechanics,args,replay


def test_candidate_pin_compiles_free_surface_and_checks_actual_transport(monkeypatch):
    mesh,rig,skin,mechanics,args,_=_case(monkeypatch)
    p=pin.prepare_candidate_open_pin_v1(mesh,rig,skin,mechanics,**args)
    assert p.domain.pinned_vertex_ids==("W:0",)
    assert set(p.domain.dynamic_vertex_ids)=={"W:1","W:2"}
    assert p.measured_host_motion>0
    assert p.authority==pin.AUTHORITY and p.source_pin_truth_qualified is False
    pose=solve_control_pose_v1(rig,args["host_probe"])
    deform=deform_mesh_lbs_v1(mesh,rig,skin,pose)
    assert pin.verify_candidate_open_pin_frame_v1(mesh,rig,skin,pose,deform,p,
        control_state=args["host_probe"])<1.e-8
    i=deform.canonical_mesh_vertex_ids.index("W:0")
    changed=list(deform.positions);changed[i]=(8.,8.,8.)
    with pytest.raises(QualificationError,match="FINAL_CONTACT_DRIFT"):
        pin.verify_candidate_open_pin_frame_v1(mesh,rig,skin,pose,
            replace(deform,positions=tuple(changed)),p,control_state=args["host_probe"])


def test_candidate_pin_refuses_wrong_support_and_stationary_host(monkeypatch):
    mesh,rig,skin,mechanics,args,replay=_case(monkeypatch)
    c=args["declaration"]
    def prepare(**kwargs):
        return pin.prepare_candidate_open_pin_v1(mesh,rig,skin,mechanics,**{**args,**kwargs})
    with pytest.raises(QualificationError,match="REPLAY_ADDRESS"):
        prepare(declaration=replace(c,candidate_sha256="c"*64))
    with pytest.raises(QualificationError,match="SOCKET_NOT_KINEMATIC"):
        prepare(declaration=replace(c,pin_vertex_ids=("W:1",)))
    with pytest.raises(QualificationError,match="NO_DYNAMIC_VERTICES"):
        prepare(declaration=replace(c,pin_vertex_ids=("W:0","W:1","W:2")))
    with pytest.raises(QualificationError,match="HOST_MOTION_NOT_OBSERVED"):
        prepare(host_probe=(ControlTransformIRV1("C_ROOT"),))
    replay["rows"][0]["articulated_part_candidates"]=[0]
    with pytest.raises(QualificationError,match="HOST_OR_MODE"):
        prepare()
