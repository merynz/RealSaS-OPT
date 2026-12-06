import pytest
import torch
from dataclasses import replace
from models.rss_vnext.material_slr_v1 import MaterialSLRPartitionPolicyV1
from compiler.realsas_compiler_core.graphics_v1 import (
    CompiledGraphicsV1,GraphicsFragmentV1,GraphicsViewStateV1,compiled_graphics_hash_v1)
from compiler.realsas_compiler_core.graphics_runtime_v1 import build_runtime_graphics_v1
from compiler.realsas_compiler_core.runtime_graphics_binary_v1 import encode_runtime_graphics_v1
from compiler.realsas_compiler_core.runtime_instance_visibility_v8 import instance_fragment_groups_v8,mask_runtime_instances_v8
from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.workers.rss_vnext_instance_graphics_v8 import refine_instance_graphics_v8

def fixture():
    g=CompiledGraphicsV1("a"*64,"b"*64,"c"*64,"d"*64,
        (GraphicsFragmentV1("a",(0,1),0),GraphicsFragmentV1("b",(2,),1)),(),(),"")
    g=replace(g,graph_hash=compiled_graphics_hash_v1(g))
    t=dict(faces=torch.tensor([[0,1,2],[0,2,3],[4,5,6]]),
        slr_face_role_logits=torch.tensor([[8.,0.,0.,0.],[0.,8.,0.,0.],[8.,0.,0.,0.]]),
        slr_face_instance_embedding=torch.tensor([[1.,0.],[-1.,0.],[1.,0.]]))
    return g,t

def test_refined_instances_keep_faces_and_reversible_native_fragment_visibility():
    g,t=fixture()
    out,report=refine_instance_graphics_v8(g,t,policy=MaterialSLRPartitionPolicyV1(1.,-1.,100))
    assert report["instance_count"]==2 and not report["source_instance_identity_qualified"]
    assert len(out.fragments)==3
    ids=tuple(x.fragment_id for x in out.fragments)
    out=replace(out,views=tuple(GraphicsViewStateV1(i,ids,()) for i in range(8)),graph_hash="")
    out=replace(out,graph_hash=compiled_graphics_hash_v1(out))
    base=build_runtime_graphics_v1(out,face_count=3)
    groups=instance_fragment_groups_v8(base)
    key=next(k for k,v in groups.items() if len(v)==2)
    masked=mask_runtime_instances_v8(base,hidden_instances=(key,))
    assert masked.face_fragment_index==base.face_fragment_index
    assert masked.fragment_ids==base.fragment_ids
    assert masked.canonical_mesh_binding_hash==base.canonical_mesh_binding_hash
    assert all(len(v.visible_fragment_indices)==1 for v in masked.views)
    assert all(len(v.visible_fragment_indices)==3 for v in base.views)
    assert encode_runtime_graphics_v1(masked)!=encode_runtime_graphics_v1(base)
    assert mask_runtime_instances_v8(base,hidden_instances=()) is base
    with pytest.raises(QualificationError,match="BASE_REQUIRED"):
        mask_runtime_instances_v8(masked,hidden_instances=())
    with pytest.raises(QualificationError,match="SELECTION_DOMAIN"):
        mask_runtime_instances_v8(base,hidden_instances=("unknown",))

def test_ambiguous_partition_never_invents_singletons():
    g,t=fixture()
    t["slr_face_instance_embedding"][1]=torch.tensor([.5,3**.5/2])
    out,report=refine_instance_graphics_v8(g,t,policy=MaterialSLRPartitionPolicyV1(1.,-1.,100))
    assert out is g and report["status"]=="MATERIAL_SLR_PARTITION_AMBIGUOUS_HOLD"
    assert not report["presentation_fragment_addresses_emitted"]
