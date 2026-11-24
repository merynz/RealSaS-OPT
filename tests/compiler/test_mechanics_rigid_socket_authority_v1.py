from dataclasses import replace
import pytest
from compiler.realsas_compiler_core.mechanics_rigid_socket_authority_v1 import (
    RigidSocketDeclarationV1,PreparedRigidSocketV1,verify_rigid_socket_frame_v1,
    prepare_rigid_socket_v1,
)
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    solve_control_pose_v1,deform_mesh_lbs_v1,ControlTransformIRV1,
)
from compiler.realsas_compiler_core.types import QualificationError


def _contact_case():
    from tests.compiler.test_mechanics_articulated_root_authority_v1 import _case
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import mint_canonical_mechanics_v1
    mesh,rig,skin,_,_=_case()
    skin=replace(skin,rows=tuple(replace(r,influences=(("J0",1.),)) for r in skin.rows))
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    mechanics=mint_canonical_mechanics_v1(mesh,rig,skin)
    d=RigidSocketDeclarationV1("fixture",mesh.mesh_lineage_hash,rig.rig_lineage_hash,
        skin.skin_lineage_hash,mechanics.mechanics_lineage_hash,"wing","body",1,0,
        (1.,0.,0.),(.5,0.,.5),"A_WING","J0","a"*64)
    return mesh,rig,skin,mechanics,d


def _registry(d):
    from compiler.realsas_compiler_core.mechanics_rigid_socket_authority_v1 import ADMISSION
    return {d.independent_evidence_sha256:{
        "admission_status":ADMISSION,"declaration_sha256":d.declaration_hash(),
        "directed_contact_independently_verified":True,
        "heldout_relative_transport_confirmed":True,
        "active_attachment_independently_declared":True,
        "generated_views_as_contact_truth":False}}


def _frame_case():
    from types import SimpleNamespace
    mesh,rig,skin,mechanics,d=_contact_case()
    p=prepare_rigid_socket_v1(mesh,rig,skin,mechanics,declaration=d,
                             trusted_contact_registry=_registry(d))
    pose=solve_control_pose_v1(rig,(ControlTransformIRV1("C_ROOT",translation=(.3,0.,0.)),))
    deform=deform_mesh_lbs_v1(mesh,rig,skin,pose)
    return SimpleNamespace(mesh=mesh,rig=rig),skin,p,pose,deform


def test_rigid_socket_checks_actual_final_vertices_without_repair():
    b,skin,p,pose,deform=_frame_case()
    assert verify_rigid_socket_frame_v1(b.mesh,b.rig,skin,pose,deform,p)<1.e-9
    bad=replace(deform,positions=((9.,0.,0.),)+deform.positions[1:])
    with pytest.raises(QualificationError,match="RELATIVE_TRANSPORT_DRIFT"):
        verify_rigid_socket_frame_v1(b.mesh,b.rig,skin,pose,bad,p)


def test_rigid_socket_refuses_host_scale():
    b,skin,p,pose,deform=_frame_case()
    scaled=replace(pose,joints=tuple(replace(j,scale=(2.,1.,1.))
        if j.canonical_joint_id=="J0" else j for j in pose.joints))
    with pytest.raises(QualificationError,match="NONRIGID_HOST_TRANSFORM"):
        verify_rigid_socket_frame_v1(b.mesh,b.rig,skin,scaled,deform,p)


def test_rigid_contact_rejects_separated_barycentric_points_despite_common_skin():
    mesh,rig,skin,mechanics,d=_contact_case()
    bad=replace(d,held_barycentric=(0.,1.,0.))
    with pytest.raises(QualificationError,match="REST_CONTACT_DRIFT"):
        prepare_rigid_socket_v1(mesh,rig,skin,mechanics,declaration=bad,
                               trusted_contact_registry=_registry(bad))
    registry=_registry(d)
    registry[d.independent_evidence_sha256]["directed_contact_independently_verified"]=1
    with pytest.raises(QualificationError,match="CONTACT_RECEIPT_REQUIRED"):
        prepare_rigid_socket_v1(mesh,rig,skin,mechanics,declaration=d,
                               trusted_contact_registry=registry)


def test_rigid_frame_rejects_truncated_prepared_vertex_domain():
    b,skin,p,pose,deform=_frame_case()
    with pytest.raises(QualificationError,match="PREPARED_DOMAIN_DRIFT"):
        verify_rigid_socket_frame_v1(b.mesh,b.rig,skin,pose,deform,
                                    replace(p,checked_vertex_ids=p.checked_vertex_ids[:1]))
