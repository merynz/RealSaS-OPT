import numpy as np
import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8
from models.rss_vnext.material_slr_v1 import (
    MaterialSLRHeadV1,native_material_slr_role_candidate_loss_v1)
from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import (
    REVIEW_SCHEMA,transport_reviewed_slr_roles_v1)


def fixture():
    ns=dict(groups=["skin","unknown_group","sword"],review_sha256="a"*64,
        binder_sha256="b"*64,source_candidate_sha256="c"*64)
    carrier=dict(namespace=ns,face_layer_ids=np.array([0,1,-1,2,0],np.int64))
    review=dict(schema=REVIEW_SCHEMA,carrier_review_sha256=ns["review_sha256"],
        binder_sha256=ns["binder_sha256"],source_candidate_sha256=ns["source_candidate_sha256"],
        role_names=list(SLR_ROLES_V8),decisions={
            "skin":dict(role="anatomy",reason="synthetic reviewed skin"),
            "sword":dict(role="accessory",reason="synthetic reviewed weapon")},teacher_admission=False)
    return carrier,review


def test_role_address_transport_does_not_infer_unreviewed_group():
    c,r=fixture()
    selected=np.array([0,1,2,3],np.int64)
    roles=transport_reviewed_slr_roles_v1(c,r,selected,expected_review_sha256=digest_json(r))
    assert roles.tolist()==[0,-1,-1,3]
    with pytest.raises(ValueError,match="FACE_ADDRESS"):
        transport_reviewed_slr_roles_v1(c,r,np.array([3,0]),expected_review_sha256=digest_json(r))
    pin=digest_json(r);r["decisions"]["skin"]["role"]="garment"
    with pytest.raises(ValueError,match="ROLE_REVIEW_PIN"):
        transport_reviewed_slr_roles_v1(c,r,selected,expected_review_sha256=pin)
    r["decisions"]["foreign"]=dict(role="hair",reason="foreign")
    with pytest.raises(ValueError,match="ROLE_REVIEW_GROUP"):
        transport_reviewed_slr_roles_v1(c,r,selected,expected_review_sha256=digest_json(r))


def test_role_only_existing_head_grad_and_unknown_mask():
    torch.manual_seed(42)
    head=MaterialSLRHeadV1(8,role_names=SLR_ROLES_V8)
    # Unknown face is degenerate in student geometry: not a role target,
    # while geometry loss remains responsible for its reconstruction.
    xyz=torch.tensor([[[0.,0,0],[1.,0,0],[0,1.,0],[2.,0,0],[2.,0,0],[2.,0,0]]],requires_grad=True)
    h=torch.randn(1,6,8,requires_grad=True)
    witness=SimpleNamespace(vertices=torch.tensor([[0.,0,0],[1.,0,0],[0,1.,0],[2.,0,0],[3.,0,0],[2.,1,0]]),
                            faces=torch.tensor([[0,1,2],[3,4,5]]))
    out=SimpleNamespace(xyz=xyz,surface_h=h)
    assert native_material_slr_role_candidate_loss_v1(head,out,witness,torch.tensor([-1,-1]))=={}
    terms=native_material_slr_role_candidate_loss_v1(head,out,witness,torch.tensor([0,-1]))
    assert set(terms)=={"slr_role"}
    terms["slr_role"].backward()
    assert torch.isfinite(head.role.weight.grad).all() and head.role.weight.grad.abs().sum()>0
    assert head.instance.weight.grad is None
    assert h.grad[0,:3].abs().sum()>0 and h.grad[0,3:].abs().sum()==0
    assert xyz.grad[0,3:].abs().sum()==0
    with pytest.raises(ValueError,match="DEGENERATE_FACE_HOLD"):
        native_material_slr_role_candidate_loss_v1(head,out,witness,torch.tensor([0,1]))
