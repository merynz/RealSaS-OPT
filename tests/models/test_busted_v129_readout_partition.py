import torch
from models.rss_vnext.experts.mira.readout_partition_v129 import configure_partition_v129, route_logits_v129, legacy_digest_v129
from models.rss_vnext.experts.mira.dual_skin_latent_v128 import DualSkinLatentV128


def test_latent_only_never_calls_legacy():
    d=DualSkinLatentV128(8,10);v,j=torch.rand(3,16),torch.rand(4,16)
    expected=d.decode_latents(v,j)
    def fail():raise AssertionError('legacy accessed')
    actual=route_logits_v129('LATENT_ONLY',expected,fail)
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))
    s,w=route_logits_v129('CONTINUE_DUAL',expected,lambda:(torch.ones_like(expected[0]),torch.ones_like(expected[1])))
    torch.testing.assert_close(s,expected[0]+1);torch.testing.assert_close(w,expected[1]+1)


def test_frozen_modules_unchanged_even_with_warm_adamw():
    modules=[torch.nn.Linear(2,2) for _ in range(4)]
    opt=torch.optim.AdamW([{'params':m.parameters()} for m in modules],lr=.01,weight_decay=.1)
    x=torch.ones(2,2)
    sum(m(x).sum() for m in modules).backward();opt.step();opt.zero_grad(set_to_none=True)
    old=legacy_digest_v129(*modules[:3]);d0=legacy_digest_v129(modules[3]);configure_partition_v129('FROZEN_LEGACY',*modules)
    sum(m(x).sum() for m in modules).backward();assert all(p.grad is None for m in modules[:3] for p in m.parameters());opt.step()
    assert old==legacy_digest_v129(*modules[:3]);assert d0!=legacy_digest_v129(modules[3])
