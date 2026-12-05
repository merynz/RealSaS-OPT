from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
import torch

from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1, native_material_record_targets_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1, MaterialOrientedPointerV1
from models.rss_vnext.material_record_replay_v1 import replay_material_records_v1
from compiler.rss_vnext.workers.rss_vnext_material_record_release_v1 import POLICY, PREFIX, resolve_record_pointer_checkpoint_v1
from compiler.rss_vnext.workers.rss_vnext_material_record_archive_v1 import (
    RecordArchiveBudgetV1, encode_record_archive_v1, replay_record_archive_v1,
)


@pytest.fixture(scope='module')
def trial(tmp_path_factory):
    torch.manual_seed(41)
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[-.2,0.,0.],[0.,-.2,0.]])
    f=torch.tensor([[0,1,2],[0,3,4]])
    policy=MaterialRecordPolicyV1((-1.,-1.,-1.),2.,4)
    t=native_material_record_targets_v1(x,f,policy=policy)
    codec=MaterialRecordCodecV1(width=16,code_width=24,heads=4,policy=policy)
    ptr=MaterialOrientedPointerV1(16)
    h=torch.randn(len(x),16)
    opt=torch.optim.Adam(list(codec.parameters())+list(ptr.parameters()),lr=.02)
    for _ in range(350):
        opened=codec.open(codec.encode(x,h,t))
        loss=sum(codec.native_loss(opened,x,t).values())+sum(ptr.native_loss(opened.realize(t.counts),t,chunk=16).values())
        opt.zero_grad();loss.backward();opt.step()
    opened=codec.open(codec.encode(x,h,t))
    budget=RecordArchiveBudgetV1(20,8,30,32,16)
    r=replay_material_records_v1(opened,ptr,max_faces=20,max_steps_per_owner=8,max_vertices=30,chunk=16)
    proof=dict(count_logits=opened.count_logits,slot_xyz=opened.xyz,slot_features=opened.features,
        record_features=opened.record_features,raw_xyz=r.realized.xyz[None],record_offsets=r.realized.offsets,faces=r.faces)
    path=tmp_path_factory.mktemp('record')/'checkpoint.pt'
    torch.save(dict(schema='RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v2',
        config=dict(material_domain_policy=POLICY,iris=dict(local_feature_dim=16)),
        model_state_dict={PREFIX+k:v for k,v in ptr.state_dict().items()}),path)
    pin=sha256(path.read_bytes()).hexdigest()
    binding=resolve_record_pointer_checkpoint_v1(path,trusted_checkpoint_sha256=pin,max_bytes=1_000_000)
    return proof,binding,budget


def archive(trial):
    p,b,limits=trial
    arrays,receipt=encode_record_archive_v1(p,faces=p['faces'],xyz=p['raw_xyz'],binding=b,budget=limits)
    arrays.update(tessa_candidate_faces=p['faces'],tessa_candidate_base_vertices=p['raw_xyz'],tessa_candidate_rest_vertices=p['raw_xyz'])
    stream=BytesIO(); np.savez_compressed(stream,**{k:v.detach().cpu().numpy() for k,v in arrays.items()})
    with np.load(BytesIO(stream.getvalue()),allow_pickle=False) as reopened:
        return {k:reopened[k] for k in reopened.files},receipt


def test_archive_roundtrip_and_independent_pin(trial):
    p,b,limits=trial
    arrays,receipt=archive(trial)
    assert replay_record_archive_v1(arrays,receipt,binding=b,budget=limits)==receipt
    assert receipt['raw_corner_fans']['multi_fan_vertex_count']==1
    assert receipt['canonical_mesh_qualified'] is False
    with pytest.raises(ValueError,match='RECEIPT_DRIFT'):
        replay_record_archive_v1(arrays,receipt,binding=replace(b,checkpoint_sha256='a'*64),budget=limits)
    with pytest.raises(ValueError,match='RECEIPT_DRIFT'):
        replay_record_archive_v1(arrays,receipt,binding=b,budget=replace(limits,max_faces=21))


def test_archive_rejects_geometry_fan_and_missing_proof(trial):
    p,b,limits=trial
    arrays,receipt=archive(trial)
    kw=dict(binding=b,budget=limits)
    with pytest.raises(ValueError,match='MESH_DRIFT'):
        replay_record_archive_v1({**arrays,'tessa_candidate_rest_vertices':arrays['tessa_candidate_rest_vertices']+.01},receipt,**kw)
    with pytest.raises(ValueError,match='FAN_DRIFT'):
        replay_record_archive_v1({**arrays,'tessa_record_corner_fan_ids':arrays['tessa_record_corner_fan_ids']+1},receipt,**kw)
    with pytest.raises(ValueError,match='FIELDS'):
        replay_record_archive_v1({k:v for k,v in arrays.items() if k!='tessa_record_count_logits'},receipt,**kw)
    with pytest.raises(ValueError,match='MESH_DRIFT'):
        encode_record_archive_v1(p,faces=p['faces'][:,[0,2,1]],xyz=p['raw_xyz'],**kw)


def test_anatomical_record_archive_preserves_extended_geometry(trial, tmp_path):
    from compiler.rss_vnext.workers.rss_vnext_material_record_release_v1 import CANONICAL_POLICY
    proof,old,budget=trial
    # The scorer sees the same translated relative geometry. Replay the
    # pointer rather than assuming the prior faces remain its decisions.
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    p={k:v.clone() for k,v in proof.items()}
    p["slot_xyz"]+=torch.tensor([3.,0.,0.])
    opened=OpenMaterialRecordsV1(p["count_logits"],p["slot_xyz"],p["slot_features"],p["record_features"])
    r=replay_material_records_v1(opened,old.pointer,max_faces=budget.max_faces,
        max_steps_per_owner=budget.max_steps_per_owner,max_vertices=budget.max_vertices,chunk=budget.chunk)
    p.update(raw_xyz=r.realized.xyz[None],record_offsets=r.realized.offsets,faces=r.faces)
    assert len(r.faces)>0 and bool((p["raw_xyz"].abs()>1.).any())
    path=tmp_path/"canonical.pt"
    torch.save(dict(schema="RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v2",
        config=dict(material_domain_policy=CANONICAL_POLICY,iris=dict(local_feature_dim=16)),
        model_state_dict={PREFIX+k:v for k,v in old.pointer.state_dict().items()}),path)
    binding=resolve_record_pointer_checkpoint_v1(path,
        trusted_checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),max_bytes=1_000_000)
    arrays,receipt=archive((p,binding,budget))
    assert receipt["coordinate_space"]=="ANATOMICAL_REFERENCE_V1"
    assert receipt["bind_reference_observation_relation_qualified"] is False
    assert receipt["canonical_mesh_qualified"] is False
    assert replay_record_archive_v1(arrays,receipt,binding=binding,budget=budget)==receipt
    with pytest.raises(ValueError,match="FRAME_OR_EMPTY_HOLD"):
        replay_record_archive_v1(arrays,receipt,binding=old,budget=budget)
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        replay_record_archive_v1(arrays,{**receipt,"coordinate_space":"SOURCE_BIND_V1"},
                                 binding=binding,budget=budget)
