import torch
from models.rss_vnext.experts.mira.standalone_curriculum_v130 import (
    legacy_weight_v130, mechanics_ramp_v130, configure_v130,
    reset_readout_v130, compose_v130, calibrate_v130,
)
from models.rss_vnext.experts.mira.dual_skin_latent_v128 import DualSkinLatentV128
import hashlib

def digest(*modules):
    return hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for m in modules for t in m.state_dict().values())).hexdigest()

def test_schedule_and_exact_bypass():
    assert [legacy_weight_v130('GRADUAL_HANDOFF',s) for s in (0,768,1536,2048)]==[1.,.5,0.,0.]
    assert [mechanics_ramp_v130('ADAPTIVE_STANDALONE',s) for s in (0,512,768,1024,1536)]==[0.,0.,.5,1.,1.]
    logits=(torch.ones(2,3),torch.zeros(2,3))
    def fail():raise AssertionError('legacy called')
    out=compose_v130(logits,fail,0.)
    assert out[0] is logits[0] and out[1] is logits[1]
    out=compose_v130(logits,lambda:(torch.ones(2,3),torch.ones(2,3)),.5)
    torch.testing.assert_close(out[0],torch.full((2,3),1.5));torch.testing.assert_close(out[1],torch.full((2,3),.5))

def test_frozen_probe_and_calibration():
    torch.manual_seed(2)
    d=DualSkinLatentV128(8,10);e=DualSkinLatentV128(8,10)
    old=[torch.nn.Linear(2,2) for _ in range(3)]
    configure_v130('FIXED_LATENT_PROBE',*old,d)
    reset_readout_v130(d);reset_readout_v130(e)
    assert digest(d.relation)==digest(e.relation)
    p=[p for p in d.parameters() if p.requires_grad];assert sum(x.numel() for x in p)==4290
    frozen=digest(d.vertex_encoder,d.vertex_out,d.joint_norm,d.joint_encoder,*old)
    opt=torch.optim.AdamW(p,lr=3e-4)
    v,j=torch.randn(5,16),torch.randn(4,16);s,w=d.decode_latents(v,j)
    base=s.square().mean()+w.square().mean();mean=2*base;tail=4*base
    c=calibrate_v130(base,mean,tail,p)
    assert abs(c['mean_coefficient']-.125)<1e-6 and abs(c['tail_coefficient']-.0625)<1e-6
    (base+c['mean_coefficient']*mean+c['tail_coefficient']*tail).backward();opt.step()
    assert frozen==digest(d.vertex_encoder,d.vertex_out,d.joint_norm,d.joint_encoder,*old)
