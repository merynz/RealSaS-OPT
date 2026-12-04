from dataclasses import asdict,replace
import numpy as np
import pytest
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    _hash_deform_structure,_hash_control_program,canonical_rig_lineage_hash_v2,
)
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import mint_canonical_mechanics_v1
from compiler.realsas_compiler_core.mechanics_neural_attachment_candidates_v1 import (
    replay_neural_attachment_candidates_v1,
)
from compiler.rss_vnext.workers.rss_vnext_v8_observation_admission_v1 import _v8_socket_candidate_receipts


def _case(articulated):
    from tests.compiler.test_mechanics_articulated_root_authority_v1 import _case as articulated_case
    from tests.compiler.test_mechanics_rigid_socket_authority_v1 import _contact_case
    if articulated:
        mesh,rig,skin,_,args=articulated_case()
        d=args["declaration"]
    else:
        mesh,rig,skin,_,d=_contact_case()
        args={}
    rig=replace(rig,joints=tuple(replace(j,source_proposal_joint_id="P:J:%04d"%i)
        for i,j in enumerate(rig.joints)),
        attachment_anchors=tuple(replace(a,source_proposal_anchor_id="P:A:%04d"%i)
        for i,a in enumerate(rig.attachment_anchors)))
    rig=replace(rig,deform_structure_hash=_hash_deform_structure(rig))
    rig=replace(rig,control_program_hash=_hash_control_program(rig))
    rig=replace(rig,rig_lineage_hash=canonical_rig_lineage_hash_v2(rig))
    skin=replace(skin,deform_structure_hash=rig.deform_structure_hash)
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    mechanics=mint_canonical_mechanics_v1(mesh,rig,skin)
    d=replace(d,rig_lineage_hash=rig.rig_lineage_hash,skin_lineage_hash=skin.skin_lineage_hash,
        mechanics_lineage_hash=mechanics.mechanics_lineage_hash)
    by={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    def side(fi,bary,comp):
        return dict(face_index=fi,barycentric=list(bary),component_id=comp,
            canonical_vertex_ids=list(mesh.faces[fi]),
            bind_point=(np.asarray(bary)@np.asarray([by[v].P for v in mesh.faces[fi]])).tolist())
    measurement=dict(schema="RealSaS.RSSvNext.V8BindReferenceSocketMeasurement.v1",
        mesh_lineage_hash=mesh.mesh_lineage_hash,socket_execution_sha256="a"*64,
        axis_sequence_sha256="b"*64,source_contact_qualified=False,
        attachment_qualified=False,compiler_admission=False,
        anchor_frame_replay=dict(axis_sequence_sha256="b"*64,rows=[dict(
            anchor_event_index=7,anchor_ordinal=0,parent_joint=0,parent_control=None,
            bind_world_point=[0.,1.,0.],attachment_qualified=False)]),
        rows=[dict(anchor_event_index=7,attachment_qualified=False,source_contact_qualified=False,
            status="UNQUALIFIED_BARYCENTRIC_SOCKET_HYPOTHESIS",
            held_face_index=d.held_face_index,holder_face_index=d.holder_face_index,
            held=side(d.held_face_index,d.held_barycentric,d.held_component_id),
            holder=side(d.holder_face_index,d.holder_barycentric,d.holder_component_id))])
    measurement["measurement_sha256"]=content_sha256(measurement)
    accepted=dict(socket_execution_sha256="a"*64,checkpoint_sha256="c"*64,scene_content_sha256="d"*64)
    receipts=_v8_socket_candidate_receipts(mesh,rig,skin,measurement,accepted)
    return mesh,rig,skin,mechanics,d,args,receipts,measurement,accepted


@pytest.mark.parametrize("articulated",[False,True])
def test_v8_candidate_receipt_reuses_real_existing_attachment_courts(articulated):
    from compiler.realsas_compiler_core.mechanics_rigid_socket_authority_v1 import (
        CandidateRigidSocketDeclarationV1,prepare_candidate_rigid_socket_v1,
    )
    from compiler.realsas_compiler_core.mechanics_articulated_root_authority_v1 import (
        CandidateArticulatedRootDeclarationV1,prepare_candidate_articulated_root_v1,
    )
    mesh,rig,skin,mechanics,d,args,receipts,_,_=_case(articulated)
    r,s=receipts["neural_rig_receipt"],receipts["neural_skin_receipt"]
    replay=replay_neural_attachment_candidates_v1(mesh=mesh,rig=rig,skin=skin,
        rig_receipt=r,skin_receipt=s)
    assert replay["rows"][0]["attachment_qualified"] is False
    values=asdict(d); values.pop("independent_evidence_sha256")
    cls=CandidateArticulatedRootDeclarationV1 if articulated else CandidateRigidSocketDeclarationV1
    c=cls(**values,candidate_sha256=replay["candidate_hash"],anchor_event_index=7)
    prepare=prepare_candidate_articulated_root_v1 if articulated else prepare_candidate_rigid_socket_v1
    probes={k:args[k] for k in ("host_probe","auxiliary_probe")} if articulated else {}
    p=prepare(mesh,rig,skin,mechanics,declaration=c,rig_receipt=r,skin_receipt=s,**probes)
    assert p.authority=="COMPILER_RUNTIME_HYPOTHESIS_NOT_SOURCE_CONTACT"


def test_v8_socket_receipt_rejects_execution_and_rehashed_address_drift():
    mesh,rig,skin,_,_,_,receipts,measurement,accepted=_case(False)
    with pytest.raises(QualificationError,match="INDEPENDENT_EXECUTION_DRIFT"):
        _v8_socket_candidate_receipts(mesh,rig,skin,measurement,
            dict(accepted,socket_execution_sha256="e"*64))
    measurement["rows"][0]["held"]["bind_point"]=[8.,8.,8.]
    measurement["measurement_sha256"]=content_sha256(
        {k:v for k,v in measurement.items() if k!="measurement_sha256"})
    with pytest.raises(QualificationError,match="REST_POINT_DRIFT"):
        _v8_socket_candidate_receipts(mesh,rig,skin,measurement,accepted)
