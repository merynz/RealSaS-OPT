"""D2 snapshot scope contract. Dummy bytes exercise integrity, not model inference."""
import hashlib
import json

import pytest
import torch

from models.rss_vnext.trellis2_shape_producer_v1 import (
    PINNED_REVISION, TrellisShapeRequestV1,
)
from models.rss_vnext.trellis2_shape_runtime_v1 import (
    CLASSES, SCHEMA, TrellisShapeRuntimeV1, verify_shape_snapshot_v1,
)


def _fixture(tmp_path, *, full):
    root=tmp_path/'snapshot'
    root.mkdir()
    files={}
    def put(name,data):
        p=root/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
        files[name]=hashlib.sha256(data).hexdigest()
    components={}
    models={k:'ckpts/'+k for k in CLASSES}
    for key,cls in CLASSES.items():
        if not full and key=='shape_slat_flow_model_1024':
            continue
        base=models[key]
        put(base+'.json',json.dumps({'name':cls,'args':{}}).encode())
        put(base+'.safetensors',key.encode())
        components[key]={'source':base,'config':base+'.json','weights':base+'.safetensors'}
    vision={'source':'facebook/dinov3-vitl16-pretrain-lvd1689m','directory':'vision'}
    put('vision/config.json',b'{}')
    put('vision/model.safetensors',b'dummy')
    put('pipeline.json',json.dumps({'name':'Trellis2ImageTo3DPipeline','args':{
        'models':models,'image_cond_model':{'name':'DinoV3FeatureExtractor','args':{'model_name':vision['source']}}
    }}).encode())
    manifest={'schema':SCHEMA,'upstream_revision':PINNED_REVISION,'pipeline':'pipeline.json',
              'files':files,'components':components,'vision':vision}
    path=tmp_path/'manifest.json'
    raw=json.dumps(manifest).encode()
    path.write_bytes(raw)
    return root,path,hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize('full',[False,True])
def test_explicit_512_scope(tmp_path,full):
    root,path,pin=_fixture(tmp_path,full=full)
    _,m,_=verify_shape_snapshot_v1(root,path,expected_sha256=pin,profile='512')
    assert len(m['components'])==(5 if full else 4)
    if full:
        verify_shape_snapshot_v1(root,path,expected_sha256=pin)
    else:
        with pytest.raises(ValueError,match='SNAPSHOT_SCHEMA'):
            verify_shape_snapshot_v1(root,path,expected_sha256=pin)


@pytest.mark.parametrize('full',[False,True])
def test_512_scope_still_checks_all_staged_bytes(tmp_path,full):
    root,path,pin=_fixture(tmp_path,full=full)
    target='shape_slat_flow_model_1024' if full else 'shape_slat_flow_model_512'
    (root/'ckpts'/f'{target}.safetensors').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='FILE_DIGEST_DRIFT'):
        verify_shape_snapshot_v1(root,path,expected_sha256=pin,profile='512')


def test_profile_not_inferred_and_no_extra_files(tmp_path):
    root,path,pin=_fixture(tmp_path,full=False)
    with pytest.raises(ValueError,match='PROFILE_DOMAIN'):
        verify_shape_snapshot_v1(root,path,expected_sha256=pin,profile='1024')
    (root/'extra').write_bytes(b'unknown')
    with pytest.raises(ValueError,match='FILE_SET_DRIFT'):
        verify_shape_snapshot_v1(root,path,expected_sha256=pin,profile='512')


@pytest.mark.parametrize('mode',['1024','1024_cascade','1536_cascade'])
def test_512_runtime_rejects_other_modes_before_execution(tmp_path,mode):
    pin='a'*64
    runtime=TrellisShapeRuntimeV1(None,tmp_path,pin,'512')
    request=TrellisShapeRequestV1(pin,'b'*64,torch.eye(4),mode,0,1,1,1)
    with pytest.raises(ValueError,match='RUNTIME_PROFILE_MISMATCH'):
        runtime.produce(original_rgba=None,predicted_canonical_rgba=None,request=request)
