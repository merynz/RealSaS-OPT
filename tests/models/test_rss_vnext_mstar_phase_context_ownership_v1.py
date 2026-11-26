"""Isolated context/optimizer contract, not full RSS trainer admission."""
import pytest
import torch
from torch import nn
from models.rss_vnext.hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1
from models.rss_vnext.product_seeded_phase_ownership_v1 import ProductSeededPhaseOwnerPolicyV1


STAGES=("MSTAR_GEOMETRY_BOOTSTRAP","IRIS_GEOMETRY_SLR_GRAPHICS",
        "AXIS_MIRA_MSTAR_BINDING","SOURCE_POSED_CONSEQUENCE","FULL_SHARED_H_FINETUNE")


def fixture():
    m=nn.Module()
    # Real new context modules, small stand-ins for the surrounding experts.
    for name in ("vision","iris","tessa_seeded_head","axis","graphics"):
        setattr(m,name,nn.Linear(8,8))
    m.mira=nn.Module()
    m.mira.codec=nn.Linear(8,8)
    m.mira.spatial_decoder=nn.Linear(8,8)
    m.mira.skeleton_context=HierarchicalSkeletonEncoderV1(8)
    m.humanoid_body_aligner=nn.Module()
    m.humanoid_body_aligner.skeleton_context=HierarchicalSkeletonEncoderV1(8,include_groups=False)
    m.humanoid_label_aware_grounding=nn.Module()
    m.humanoid_label_aware_grounding.skeleton_context=HierarchicalSkeletonEncoderV1(8,include_groups=False)
    return m


@pytest.mark.parametrize("stage",STAGES)
def test_phase_context_activation_and_optimizer_step(stage):
    torch.manual_seed(73)
    m=fixture()
    active=stage in STAGES[2:]
    policy=ProductSeededPhaseOwnerPolicyV1.standard(stage,adapt_spatial_decoder=active)
    policy.activate_before_optimizer_v1(m)
    contexts=(m.humanoid_body_aligner.skeleton_context,
              m.humanoid_label_aware_grounding.skeleton_context,m.mira.skeleton_context)
    for module in (*contexts,m.mira.spatial_decoder):
        assert all(p.requires_grad==active for p in module.parameters())
    assert not any(p.requires_grad for p in m.mira.codec.parameters())
    assert not any(p.requires_grad for p in m.vision.parameters())
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01)
    policy.assert_qualified_optimizer(m,opt)
    before={n:p.detach().clone() for n,p in m.named_parameters()}
    x=m.iris(torch.randn(1,4,8))
    loss=m.tessa_seeded_head(x).square().mean()
    if stage!=STAGES[0]:
        loss=loss+m.graphics(x).square().mean()
    if active:
        p=(-1,0,1,1)
        y=contexts[0](x,p)
        y=contexts[1](y,p)
        y=m.axis(y)
        y=contexts[2](y,p,torch.tensor([-1,0,0,0]))
        loss=loss+m.mira.spatial_decoder(m.mira.codec(y)).square().mean()
    loss.backward()
    policy.assert_gradient_owners_after_backward(m)
    for module in contexts:
        assert all((p.grad is not None)==active for p in module.parameters())
    opt.step()
    for n,p in m.named_parameters():
        if not p.requires_grad:
            torch.testing.assert_close(p,before[n],rtol=0,atol=0)
    if active:
        for prefix in ("mira.skeleton_context.","humanoid_body_aligner.skeleton_context.",
                       "humanoid_label_aware_grounding.skeleton_context.","mira.spatial_decoder."):
            assert any(not torch.equal(p,before[n]) for n,p in m.named_parameters() if n.startswith(prefix))


def test_optimizer_cannot_omit_active_skeleton_parameter():
    m=fixture()
    policy=ProductSeededPhaseOwnerPolicyV1.standard(STAGES[2],adapt_spatial_decoder=True)
    policy.activate_before_optimizer_v1(m)
    omit=next(m.mira.skeleton_context.parameters())
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad and p is not omit])
    with pytest.raises(ValueError,match="UNOWNED_TRAINABLE_PARAMETER:mira.skeleton_context"):
        policy.assert_qualified_optimizer(m,opt)
