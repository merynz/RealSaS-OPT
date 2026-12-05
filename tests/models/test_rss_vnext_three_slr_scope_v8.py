from types import SimpleNamespace
import pytest
import torch
from models.rss_vnext.material_slr_v1 import (
    MaterialSLRHeadV1,NativeMaterialSLRTargetsV1,native_material_slr_loss_v1,ROLES,ROLES_V8,SCHEMA_V8)
from models.rss_vnext.busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2,SLR_ROLES_V8
from models.rss_vnext.contracts import RSSvNextConfig
from dataclasses import replace


def test_four_role_product_preset_and_distinct_native_readout():
    cfg=make_broad_humanoid_config_v2(replace(RSSvNextConfig(),
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        tessa_surface_requirement="OPTIONAL_RESEARCH",material_record_cell_spacing=.5,
        material_record_max_vertices=4,material_record_code_width=24))
    assert cfg.semantic_role_names==SLR_ROLES_V8 and cfg.semantic_evidence_channels==4
    head=MaterialSLRHeadV1(8,role_names=ROLES_V8)
    old=MaterialSLRHeadV1(8)
    assert old.role.out_features==4 and head.role.out_features==4
    assert old.role_names!=head.role_names and old.role_schema!=head.role_schema
    assert head.mechanical_projection.in_features==36
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    out=SimpleNamespace(xyz=x[None],surface_h=torch.randn(1,3,8,requires_grad=True))
    w=SimpleNamespace(vertices=x,faces=f,receipt_sha256=lambda:"a"*64)
    pred=head(out,f)
    t=NativeMaterialSLRTargetsV1(torch.tensor([2]),torch.tensor([0]),torch.empty(0,2,dtype=torch.long),ROLES_V8)
    auth=dict(manifest="b"*64,source_key="actor")
    fields=t.receipt_fields(w,**auth);assert fields["schema"]==SCHEMA_V8
    terms=native_material_slr_loss_v1(head,pred,w,t,registry={"actor:native_material_slr":fields},**auth)
    terms["slr_role"].backward();assert head.role.weight.grad.norm()>0
    assert head.mechanical_context(pred,out.xyz,f)[1].shape==(1,3,8)
    with pytest.raises(ValueError,match="ROLE_SCHEMA_DRIFT"):
        native_material_slr_loss_v1(old,old(out,f),w,t,registry={},**auth)
