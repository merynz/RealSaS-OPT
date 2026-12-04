from hashlib import sha256
from types import SimpleNamespace
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6,RigTokenKindV6
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationV1
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.material_control_relation_v1 import MaterialControlRelationV1
from models.rss_vnext.material_observation_pose_v1 import MaterialObservationPoseV1,replay_v8_observation_pose_v1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.workers import rss_vnext_v8_candidate_archive_v1 as a


def _case():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    j=torch.zeros(1,3)
    r=torch.eye(3)[None]
    w=torch.ones(1,3,1)
    ref=x+torch.tensor([1.,0.,0.])
    memory=torch.zeros(1,2,4,dtype=torch.bfloat16)
    events=(RigProgramEventV6(RigTokenKindV6.BOS),
            RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(127,127,127)),
            RigProgramEventV6(RigTokenKindV6.EOS))
    seq=AXISSequenceV6.from_events(events,device="cpu")
    c=MaterialControlRelationV1((),(),torch.zeros(0,3),torch.zeros(0,3),torch.zeros(0,3,3))
    m=dict(events=events,seq=seq,parents=(-1,),control_relation=c,
        hard=w,joint_xyz=j+torch.tensor([1.,0.,0.]),code_ids=torch.zeros(1,1,1,dtype=torch.long),
        context=torch.zeros(1,3,4,dtype=torch.bfloat16),joints=torch.zeros(1,1,4),
        normals=torch.zeros(1,3,3),socket_prediction=None,open_pin_prediction=None)
    o=dict(authority="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
        compiler_admission=False,bind_relation=MaterialBindRelationV1(x,j,r),
        bind_view=SimpleNamespace(xyz=x[None]),reference_view=SimpleNamespace(xyz=ref[None]),
        faces=f,reference_basis=r,canonical_xyz=ref,condition_memory=memory,
        axis_grid_adapter=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),1.,1.),
        mechanics=m)
    matrices=torch.eye(4)[None]; matrices[0,:3,3]=torch.tensor([3.,2.,1.])
    p=MaterialObservationPoseV1(matrices,x+matrices[0,:3,3],
        tensor_sha256_v1(f),tensor_sha256_v1(x),tensor_sha256_v1(j),
        axis_sequence_digest_v1(seq),tensor_sha256_v1(memory))
    return o,p


PINS=dict(source_binding_sha256="a"*64,checkpoint_sha256="b"*64,config_sha256="c"*64)


def test_v8_archive_preserves_three_coordinate_domains_and_exact_dtype():
    o,p=_case()
    raw=a.encode_v8_candidate_archive_v1(o,p,**PINS)
    reopened,pose=a.decode_v8_candidate_archive_v1(raw,max_weights=3,**PINS)
    assert reopened["condition_memory"].dtype==torch.bfloat16
    assert reopened["mechanics"]["context"].dtype==torch.bfloat16
    assert torch.equal(reopened["faces"],o["faces"])
    assert torch.equal(reopened["reference_view"].xyz,o["reference_view"].xyz)
    assert torch.equal(reopened["bind_relation"].xyz,o["bind_relation"].xyz)
    assert torch.equal(replay_v8_observation_pose_v1(reopened,pose,reopened["mechanics"]["hard"][0]),p.xyz)
    assert not reopened["compiler_admission"]
    with pytest.raises(QualificationError,match="PARENT_DRIFT"):
        a.decode_v8_candidate_archive_v1(raw,max_weights=3,**dict(PINS,checkpoint_sha256="e"*64))
    with pytest.raises(QualificationError,match="ADDRESS_BUDGET"):
        a.decode_v8_candidate_archive_v1(raw,max_weights=2,**PINS)


def test_v8_cas_admission_passes_actual_bytes_to_existing_authority(monkeypatch):
    from compiler.rss_vnext.workers import rss_vnext_v8_observation_admission_v1 as admission
    o,p=_case()
    raw=a.encode_v8_candidate_archive_v1(o,p,**PINS)
    ref=dict(artifact_type=a.ARTIFACT_TYPE,schema_version="v1",size_bytes=len(raw),
             content_sha256=sha256(raw).hexdigest())
    source=SimpleNamespace(source_binding_sha256=PINS["source_binding_sha256"])
    calls={}
    def admit(outcome,pose,**kwargs):
        calls.update(kwargs)
        assert torch.equal(outcome["bind_relation"].xyz,o["bind_relation"].xyz)
        return "EXISTING_COURT"
    monkeypatch.setattr(admission,"admit_v8_bind_mesh_and_skin_v1",admit)
    registry={}
    kw=dict(source=source,execution_key="independent",trusted_execution_registry=registry,
        skin_policy={},solver_limits={},model_provenance={},
        trusted_checkpoint_sha256=PINS["checkpoint_sha256"],trusted_config_sha256=PINS["config_sha256"],
        max_weights=3)
    assert a.admit_v8_candidate_cas_v1(ref,lambda r:raw,**kw)=="EXISTING_COURT"
    assert calls["scene_digest"]==ref["content_sha256"]
    assert calls["trusted_execution_registry"] is registry
    with pytest.raises(RuntimeError,match="BYTES_OR_HASH_DRIFT"):
        a.admit_v8_candidate_cas_v1(ref,lambda r:raw[:-1]+b"x",**kw)
