import json
from hashlib import sha256
from dataclasses import replace
import pytest
import torch
from torch import nn
from models.rss_vnext.trellis2_shape_runtime_v1 import (
    SCHEMA,CLASSES,PINNED_REVISION,verify_shape_snapshot_v1,_load_component,TrellisShapeRuntimeV1,TrellisShapeRequestV1,
)


def fixture(tmp_path):
    from safetensors.torch import save_file
    root=tmp_path/'snapshot';root.mkdir();(root/'vision').mkdir()
    (root/'vision/config.json').write_text('{}')
    entries={}
    for k,name in CLASSES.items():
        c=k+'.json';w=k+'.safetensors'
        (root/c).write_text(json.dumps(dict(name=name,args={})))
        save_file(nn.Linear(2,3).state_dict(),str(root/w))
        entries[k]=dict(source='official/'+k,config=c,weights=w)
    (root/'pipeline.json').write_text(json.dumps(dict(name='Trellis2ImageTo3DPipeline',args=dict(
        models={k:v['source'] for k,v in entries.items()},image_cond_model=dict(name='DinoV3FeatureExtractor',args=dict(model_name='official/vision'))))))
    m=dict(schema=SCHEMA,upstream_revision=PINNED_REVISION,pipeline='pipeline.json',components=entries,
        vision=dict(source='official/vision',directory='vision'),files={p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()})
    path=tmp_path/'manifest.json';path.write_text(json.dumps(m));return root,path,sha256(path.read_bytes()).hexdigest(),m


def test_complete_snapshot_and_drift(tmp_path):
    root,path,pin,m=fixture(tmp_path)
    assert verify_shape_snapshot_v1(root,path,expected_sha256=pin)[1]==m
    with pytest.raises(ValueError,match='MANIFEST_DRIFT'): verify_shape_snapshot_v1(root,path,expected_sha256='0'*64)
    (root/'extra').write_text('x')
    with pytest.raises(ValueError,match='FILE_SET_DRIFT'): verify_shape_snapshot_v1(root,path,expected_sha256=pin)
    (root/'extra').unlink();(root/'vision/config.json').write_text('{"x":1}')
    with pytest.raises(ValueError,match='FILE_DIGEST_DRIFT'): verify_shape_snapshot_v1(root,path,expected_sha256=pin)


def test_strict_component_no_missing_parameters(tmp_path):
    from safetensors.torch import save_file
    root,path,pin,m=fixture(tmp_path)
    key=next(iter(CLASSES));entry=m['components'][key]
    def construct(name,**kw): return nn.Linear(2,3)
    model=_load_component(root,entry,CLASSES[key],construct)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    save_file({'weight':model.weight.detach()},str(root/entry['weights']))
    with pytest.raises(RuntimeError,match='Missing key'): _load_component(root,entry,CLASSES[key],construct)


def test_runtime_request_and_alpha_guard(tmp_path):
    runtime=TrellisShapeRuntimeV1(None,tmp_path,'a'*64)
    r=TrellisShapeRequestV1('b'*64,'c'*64,torch.eye(4),'512',1,8,8,8)
    x=torch.ones(1,4,3,3)
    with pytest.raises(ValueError,match='REQUEST_PIN_DRIFT'): runtime.produce(original_rgba=x,predicted_canonical_rgba=x,request=r)
    with pytest.raises(ValueError,match='ALPHA_HOLD'): runtime.produce(original_rgba=x,predicted_canonical_rgba=x,request=replace(r,checkpoint_manifest_sha256='a'*64))
