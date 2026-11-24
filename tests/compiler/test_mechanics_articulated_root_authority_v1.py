from dataclasses import replace
import math
import pytest
from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalRigControlIRV2,CanonicalAttachmentAnchorIRV2,
    _hash_deform_structure,_hash_control_program,canonical_rig_lineage_hash_v2,
)
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import mint_canonical_mechanics_v1
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1,solve_control_pose_v1,deform_mesh_lbs_v1,
)
from compiler.realsas_compiler_core.mechanics_articulated_root_authority_v1 import (
    ArticulatedRootDeclarationV1,prepare_articulated_root_v1,
    verify_articulated_root_frame_v1,ADMISSION,PART_AUTHORITY,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_controllable_puppet_runtime_v1 import qualified_synthetic_bundle


def _case():
    b=qualified_synthetic_bundle()
    extra=tuple(replace(v,canonical_mesh_vertex_id=f"W:{i}",
        source_candidate_vertex_id=f"WC:{i}",component_id="wing",P=p)
        for i,(v,p) in enumerate(zip(b.mesh.vertices,((0.,1.,0.),(1.,1.,0.),(1.,2.,0.)))))
    mesh=replace(b.mesh,vertices=b.mesh.vertices+extra,
        faces=b.mesh.faces+(("W:0","W:1","W:2"),),
        edges=b.mesh.edges+(("W:0","W:1"),("W:1","W:2"),("W:0","W:2")))
    mesh=replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    chain=replace(b.rig.chains[0],canonical_joint_ids=("J1","J2"),
        metadata={"mechanical_part_ordinal":0,"mechanical_part_authority":PART_AUTHORITY})
    rig=replace(b.rig,mesh_lineage_hash=mesh.mesh_lineage_hash,
        controls=(b.rig.controls[0],CanonicalRigControlIRV2(
            "C_WING","FK",("J1",),"C_ROOT",(0.,1.,0.),"PW")),
        chains=(chain,),constraints=(),attachment_anchors=(
            CanonicalAttachmentAnchorIRV2("A_WING","J0",None,(0.,1.,0.),"PA"),))
    rig=replace(rig,deform_structure_hash=_hash_deform_structure(rig))
    rig=replace(rig,control_program_hash=_hash_control_program(rig))
    rig=replace(rig,rig_lineage_hash=canonical_rig_lineage_hash_v2(rig))
    rows=tuple(replace(r,influences=(("J0",1.),)) for r in b.skin.rows)
    rows+=tuple(replace(r,canonical_mesh_vertex_id=f"W:{i}",
        source_carrier_vertex_id=f"WC:{i}",influences=((("J1" if i==0 else "J2"),1.),))
        for i,r in enumerate(b.skin.rows))
    skin=replace(b.skin,rows=rows,mesh_lineage_hash=mesh.mesh_lineage_hash,
                 deform_structure_hash=rig.deform_structure_hash)
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    mechanics=mint_canonical_mechanics_v1(mesh,rig,skin)
    d=ArticulatedRootDeclarationV1("wing",mesh.mesh_lineage_hash,rig.rig_lineage_hash,
        skin.skin_lineage_hash,mechanics.mechanics_lineage_hash,"wing","body",
        1,0,(1.,0.,0.),(.5,0.,.5),"A_WING","J0","J1",0,"a"*64)
    registry={d.independent_evidence_sha256:{
        "admission_status":ADMISSION,"declaration_sha256":d.declaration_hash(),
        "directed_contact_independently_verified":True,
        "heldout_host_and_auxiliary_motion_confirmed":True,
        "active_attachment_independently_declared":True,
        "generated_views_as_contact_truth":False}}
    h=(ControlTransformIRV1("C_ROOT",translation=(.2,0.,0.)),)
    a=(ControlTransformIRV1("C_WING",rotation_quat_wxyz=(math.sqrt(.5),0.,0.,math.sqrt(.5))),)
    return mesh,rig,skin,mechanics,dict(declaration=d,trusted_contact_registry=registry,
        host_probe=h,auxiliary_probe=a)


def test_articulated_root_requires_real_host_and_auxiliary_consequence():
    mesh,rig,skin,mechanics,args=_case()
    p=prepare_articulated_root_v1(mesh,rig,skin,mechanics,**args)
    assert p.host_probe_motion>0 and p.auxiliary_probe_motion>0
    pose=solve_control_pose_v1(rig,args["auxiliary_probe"])
    deform=deform_mesh_lbs_v1(mesh,rig,skin,pose)
    assert verify_articulated_root_frame_v1(mesh,rig,skin,pose,deform,p)<1.e-8
    bad=replace(deform,positions=deform.positions[:3]+((2.,1.,0.),)+deform.positions[4:])
    with pytest.raises(QualificationError,match="FINAL_CONTACT_DRIFT"):
        verify_articulated_root_frame_v1(mesh,rig,skin,pose,bad,p)


def test_articulated_root_rejects_missing_receipt_and_no_aux_motion():
    mesh,rig,skin,mechanics,args=_case()
    with pytest.raises(QualificationError,match="CONTACT_RECEIPT_REQUIRED"):
        prepare_articulated_root_v1(mesh,rig,skin,mechanics,
            **{**args,"trusted_contact_registry":{}})
    with pytest.raises(QualificationError,match="INDEPENDENT_MOTION_NOT_OBSERVED"):
        prepare_articulated_root_v1(mesh,rig,skin,mechanics,
            **{**args,"auxiliary_probe":(ControlTransformIRV1("C_WING"),)})


def test_candidate_articulated_authority_preserves_real_probe_court(monkeypatch):
    from dataclasses import asdict
    from compiler.realsas_compiler_core.mechanics_articulated_root_authority_v1 import (
        CandidateArticulatedRootDeclarationV1,prepare_candidate_articulated_root_v1,
    )
    import compiler.realsas_compiler_core.mechanics_neural_attachment_candidates_v1 as candidates
    mesh,rig,skin,mechanics,args=_case()
    d=args["declaration"]
    fields=asdict(d)
    fields.pop("independent_evidence_sha256")
    candidate=CandidateArticulatedRootDeclarationV1(
        **fields,candidate_sha256="b"*64,anchor_event_index=1)
    row=dict(anchor_event_index=1,canonical_anchor_id=d.anchor_id,
        joint_host_candidate=d.host_joint_id,structural_support=["EXCLUSIVE_AUXILIARY_PART_LBS"],
        articulated_part_candidates=[d.part_ordinal],attachment_qualified=False,
        held=dict(component_id=d.held_component_id,canonical_face_index=d.held_face_index,
                  barycentric=list(d.held_barycentric)),
        holder=dict(component_id=d.holder_component_id,canonical_face_index=d.holder_face_index,
                    barycentric=list(d.holder_barycentric)))
    monkeypatch.setattr(candidates,"replay_neural_attachment_candidates_v1",
        lambda **kwargs:dict(candidate_hash="b"*64,rows=[row]))
    def prepare(c=candidate,aux=args["auxiliary_probe"]):
        return prepare_candidate_articulated_root_v1(mesh,rig,skin,mechanics,
            declaration=c,rig_receipt={},skin_receipt={},
            host_probe=args["host_probe"],auxiliary_probe=aux)
    p=prepare()
    assert p.authority=="COMPILER_RUNTIME_HYPOTHESIS_NOT_SOURCE_CONTACT"
    assert p.host_probe_motion>0 and p.auxiliary_probe_motion>0
    with pytest.raises(QualificationError,match="REPLAY_ADDRESS"):
        prepare(replace(candidate,candidate_sha256="c"*64))
    with pytest.raises(QualificationError,match="PART_OWNERSHIP"):
        prepare(replace(candidate,root_joint_id="J2"))
    with pytest.raises(QualificationError,match="INDEPENDENT_MOTION_NOT_OBSERVED"):
        prepare(aux=(ControlTransformIRV1("C_WING"),))
    row["articulated_part_candidates"]=[0,1]
    with pytest.raises(QualificationError,match="AMBIGUOUS_MODE"):
        prepare()
