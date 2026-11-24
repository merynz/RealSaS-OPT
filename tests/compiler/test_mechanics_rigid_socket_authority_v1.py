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
from tests.compiler.test_controllable_puppet_runtime_v1 import qualified_synthetic_bundle


def _frame_case():
    b=qualified_synthetic_bundle()
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import CanonicalAttachmentAnchorIRV2
    b=replace(b,rig=replace(b.rig,attachment_anchors=(
        CanonicalAttachmentAnchorIRV2("fixture-anchor","J0",None,(0.,0.,0.),"PA"),)))
    # Isolated final-frame consequence test, not contact authorization.
    skin=replace(b.skin,rows=tuple(replace(r,influences=(("J0",1.),)) for r in b.skin.rows))
    d=RigidSocketDeclarationV1("fixture",b.mesh.mesh_lineage_hash,b.rig.rig_lineage_hash,
        skin.skin_lineage_hash,"m","held","holder",0,0,(1.,0.,0.),(1.,0.,0.),
        "fixture-anchor","J0","a"*64)
    p=PreparedRigidSocketV1(d,tuple(v.canonical_mesh_vertex_id for v in b.mesh.vertices))
    pose=solve_control_pose_v1(b.rig,(ControlTransformIRV1("C_ROOT",translation=(.3,0.,0.)),))
    deform=deform_mesh_lbs_v1(b.mesh,b.rig,skin,pose)
    return b,skin,p,pose,deform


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
