import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.material_slr_v1 import MaterialSLRHeadV1,NativeMaterialSLRTargetsV1,native_material_slr_loss_v1


def test_slr_unknown_not_negative_and_instance_ids_are_actor_local():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces=torch.tensor([[0,1,2],[0,3,1],[0,2,3]])
    witness=SimpleNamespace(vertices=x,faces=faces,receipt_sha256=lambda:"a"*64)
    h=torch.randn(1,4,8,requires_grad=True)
    head=MaterialSLRHeadV1(8)
    pred=head(SimpleNamespace(xyz=x[None],surface_h=h),faces)
    t=NativeMaterialSLRTargetsV1(torch.tensor([0,1,-1]),torch.tensor([7,7,-1]),torch.tensor([[0,1]]))
    kw=dict(manifest="b"*64,source_key="actor")
    registry={"actor:native_material_slr":t.receipt_fields(witness,**kw)}
    loss=native_material_slr_loss_v1(head,pred,witness,t,registry=registry,**kw)
    assert set(loss)=={"slr_role","slr_instance"}
    sum(loss.values()).backward()
    assert bool(torch.isfinite(h.grad).all())
    u=NativeMaterialSLRTargetsV1(t.role_ids,torch.tensor([91,91,-1]),t.reviewed_pairs)
    rr={"actor:native_material_slr":u.receipt_fields(witness,**kw)}
    other=native_material_slr_loss_v1(head,pred,witness,u,registry=rr,**kw)
    torch.testing.assert_close(loss["slr_instance"],other["slr_instance"])
    bad=NativeMaterialSLRTargetsV1(t.role_ids,t.instance_ids,torch.tensor([[0,2]]))
    with pytest.raises(ValueError,match="TARGET_DOMAIN"):
        bad.admit(witness,registry=registry,**kw)
