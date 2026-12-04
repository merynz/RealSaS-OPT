from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from models.rss_vnext.trellis2_shape_producer_v1 import (
    TrellisShapeRequestV1,_execute_shape,tensor_pin_v1,
)


class FixturePipeline:
    # CPU contract double. Not an upstream model or actual inference.
    def __init__(self):
        self.models={k:nn.Identity().eval() for k in (
            'sparse_structure_flow_model','sparse_structure_decoder','shape_slat_decoder',
            'shape_slat_flow_model_512','shape_slat_flow_model_1024')}
        self.calls=[]
        self.coords=torch.tensor([[0,0,0,0],[0,31,0,0]],dtype=torch.int32)
        self.feats=torch.randn(2,32)
        self.vertices=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[0.,-.5,0.]])
        self.faces=torch.tensor([[0,1,2],[0,3,1]],dtype=torch.int32)
    def preprocess_image(self,image):
        self.calls.append(('preprocess',image.getpixel((0,0))))
        return image.convert('RGB')
    def get_cond(self,images,res):
        self.calls.append(('cond',res));return {'cond':res}
    def sample_sparse_structure(self,cond,res,num_samples):
        self.calls.append(('sparse',res,num_samples));return self.coords
    def sample_shape_slat(self,cond,model,coords):
        self.calls.append(('shape',cond['cond']));return SimpleNamespace(coords=coords,feats=self.feats)
    def sample_shape_slat_cascade(self,c1,c2,m1,m2,lr,hr,coords,max_num_tokens):
        self.calls.append(('cascade',lr,hr,max_num_tokens));return SimpleNamespace(coords=coords,feats=self.feats),1024
    def decode_shape_slat(self,slat,res):
        self.calls.append(('decode',res));return [SimpleNamespace(vertices=self.vertices,faces=self.faces)],[]


def case(mode='512'):
    p=FixturePipeline(); x=torch.zeros(1,4,3,3);x[:,3]=1
    a=x.clone();a[:,0]=1
    m=torch.eye(4);m[:3,:3]*=2
    r=TrellisShapeRequestV1('a'*64,'b'*64,m,mode,42,8,8,8)
    return p,x,a,r


def test_raw_shape_path_and_exact_data_not_qualified():
    p,x,a,r=case();rng=torch.random.get_rng_state().clone()
    e=_execute_shape(p,x,a,r);q=e.proposal
    assert torch.equal(rng,torch.random.get_rng_state())
    assert p.calls==[('preprocess',(255,0,0,255)),('cond',512),('sparse',32,1),('shape',512),('decode',512)]
    assert q.source_rgba_sha256==tensor_pin_v1(x) and q.grid_resolution==32
    assert torch.equal(q.coords,p.coords[:,1:].long()) and torch.equal(q.features,p.feats)
    assert torch.equal(q.vertices,p.vertices) and torch.equal(q.faces,p.faces.long())
    g,v=q.validate();torch.testing.assert_close(g[:,0],torch.tensor([-.96875,.96875],dtype=torch.double))
    assert e.execution_fields['upstream_execution_qualified'] is False
    p.feats.zero_();assert q.features.abs().sum()>0


def test_actual_resolution_and_provenance():
    p,x,a,r=case('1536_cascade');e=_execute_shape(p,x,a,r)
    assert e.proposal.grid_resolution==64 and ('cascade',512,1536,8) in p.calls
    assert ('decode',1024) in p.calls
    other=_execute_shape(p,x,a,replace(r,canonical_generator_sha256='c'*64))
    assert e.proposal.preprocessing_sha256!=other.proposal.preprocessing_sha256


def test_fail_closed_no_decode_after_invalid_sparse():
    p,x,a,r=case();p.coords[0,0]=1
    with pytest.raises(ValueError,match='LATENT_DOMAIN'): _execute_shape(p,x,a,r)
    assert not any(c[0]=='decode' for c in p.calls)
    p,x,a,r=case();p.models['shape_slat_decoder'].train()
    with pytest.raises(ValueError,match='EVAL_MODE'): _execute_shape(p,x,a,r)
    p,x,a,r=case()
    with pytest.raises(ValueError,match='INITIAL_SPARSE_BUDGET'): _execute_shape(p,x,a,replace(r,max_sparse_rows=1))
    p,x,a,r=case()
    with pytest.raises(ValueError,match='MESH_BUDGET'): _execute_shape(p,x,a,replace(r,max_faces=1))
