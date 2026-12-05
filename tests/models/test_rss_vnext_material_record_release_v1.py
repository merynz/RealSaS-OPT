from hashlib import sha256
from io import BytesIO
import pytest
import torch

from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1
from compiler.rss_vnext.workers.rss_vnext_material_record_replay_v1 import record_pointer_state_sha256_v1
from compiler.rss_vnext.workers.rss_vnext_material_record_release_v1 import (
    POLICY, PREFIX, resolve_record_pointer_checkpoint_v1,
)


def pack(payload):
    buf=BytesIO(); torch.save(payload,buf); return buf.getvalue()


def fixture():
    p=MaterialOrientedPointerV1(8).double()
    return p,dict(schema='RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v2',
        config=dict(material_domain_policy=POLICY,iris=dict(local_feature_dim=8)),
        model_state_dict={PREFIX+k:v for k,v in p.state_dict().items()})


def resolve(tmp_path, data, **kw):
    path=tmp_path/'checkpoint.pt'; path.write_bytes(data)
    return resolve_record_pointer_checkpoint_v1(path,**{
        'trusted_checkpoint_sha256':sha256(data).hexdigest(),'max_bytes':1_000_000,**kw})


def test_exact_direct_pointer_preserves_dtype_and_pin(tmp_path):
    p,payload=fixture(); data=pack(payload)
    r=resolve(tmp_path,data)
    assert r.pointer_sha256==record_pointer_state_sha256_v1(p)
    assert r.checkpoint_sha256==r.reconstruction_sha256==sha256(data).hexdigest()
    assert all(v.dtype==torch.float64 and not v.requires_grad for v in r.pointer.parameters())
    with pytest.raises(ValueError,match='BYTES_DRIFT'):
        resolve(tmp_path,data,trusted_checkpoint_sha256='a'*64)
    with pytest.raises(ValueError,match='ARCHIVE_BUDGET'):
        resolve(tmp_path,data,max_bytes=16)


@pytest.mark.parametrize('schema,extras',[
    ('RealSaS.RSSvNext.UnifiedThreeStageNeuralRelease.v1',('canonical','multiview')),
    ('RealSaS.RSSvNext.UnifiedNativeSDXLMVAdapterRelease.v2',('stage_a','stage_b')),
])
def test_nested_component_binding(tmp_path,schema,extras):
    p,payload=fixture(); inner=pack(payload)
    blobs={'reconstruction':inner,**{k:k.encode() for k in extras}}
    pins={k:sha256(v).hexdigest() for k,v in blobs.items()}
    outer=dict(schema=schema,component_bytes=blobs,component_sha256=pins)
    r=resolve(tmp_path,pack(outer))
    assert r.pointer_sha256==record_pointer_state_sha256_v1(p)
    assert r.reconstruction_sha256==sha256(inner).hexdigest()
    blobs[extras[0]]=b'changed'
    with pytest.raises(ValueError,match='COMPONENT_DRIFT'):
        resolve(tmp_path,pack(outer))


def test_wrong_policy_and_missing_or_wrong_shape_weights(tmp_path):
    p,payload=fixture()
    with pytest.raises(ValueError,match='POLICY'):
        resolve(tmp_path,pack({**payload,'config':{**payload['config'],'material_domain_policy':'OLD'}}))
    state=payload['model_state_dict']; key=next(iter(state)); original=state.pop(key)
    with pytest.raises(ValueError,match='POINTER_KEYS'):
        resolve(tmp_path,pack(payload))
    state[key]=torch.zeros(999)
    with pytest.raises(ValueError,match='POINTER_STATE'):
        resolve(tmp_path,pack(payload))
    state[key]=original.clone(); state[key].flatten()[0]=float('nan')
    with pytest.raises(ValueError,match='POINTER_STATE'):
        resolve(tmp_path,pack(payload))


def test_canonical_record_coordinate_policy_is_checkpoint_owned(tmp_path):
    from compiler.rss_vnext.workers.rss_vnext_material_record_release_v1 import CANONICAL_POLICY
    p,payload=fixture()
    old=resolve(tmp_path,pack(payload))
    assert old.coordinate_space=="SOURCE_BIND_V1"
    payload["config"]["material_domain_policy"]=CANONICAL_POLICY
    new=resolve(tmp_path,pack(payload))
    assert new.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    assert new.material_policy==CANONICAL_POLICY
    assert new.checkpoint_sha256!=old.checkpoint_sha256
    assert new.pointer_sha256==old.pointer_sha256
