"""V129 research-only optimization and readout partition."""
import hashlib

MODES=('CONTINUE_DUAL','FROZEN_LEGACY','LATENT_ONLY')


def configure_partition_v129(mode, model, codec, extension, dual):
    if mode not in MODES: raise ValueError(mode)
    for module in (model,codec,extension):
        module.requires_grad_(mode=='CONTINUE_DUAL')
    dual.requires_grad_(True)


def legacy_digest_v129(*modules):
    return hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for m in modules for t in m.state_dict().values())).hexdigest()


def route_logits_v129(mode, dual_logits, legacy_readout):
    if mode=='LATENT_ONLY':
        return dual_logits
    if mode not in MODES: raise ValueError(mode)
    s,w=legacy_readout()
    ds,dw=dual_logits
    return s+ds,w+dw
