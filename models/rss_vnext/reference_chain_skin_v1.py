"""Paper-derived chain/bone baseline; explicit unresolved scorer choices.
No cross-surface lookup, no mechanical PART grouping, no log-chain prior.
Distance is supplied by the same input mesh's qualified geodesic operator.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .reference_mechanical_operators_v1 import HierarchicalJointEncoder, ReciprocalAttention, skeleton_paths


class ReferenceChainSkin(nn.Module):
    def __init__(self, *, width=512, heads, bands, structure_first, chunk=256):
        super().__init__()
        self.encoder = HierarchicalJointEncoder(width, heads, bands)
        self.coarse = nn.ModuleList(ReciprocalAttention(width, heads, structure_first=structure_first) for _ in range(4))
        self.fine = nn.ModuleList(ReciprocalAttention(width, heads, structure_first=structure_first) for _ in range(8))
        self.chain_pair = nn.Sequential(nn.Linear(2*width+1, width), nn.GELU(), nn.Linear(width, 1))
        self.bone_pair = nn.Sequential(nn.Linear(2*width+2, width), nn.GELU(), nn.Linear(width, 1))
        self.semantic = nn.Linear(width, 21)
        self.chunk = chunk

    def forward(self, dense, mesh, xyz, parents, distance):
        # Parent->joint columns, explicit root column convention; not upstream proof.
        paths = skeleton_paths(parents)
        groups = [[0]] + [p[1:] for p in paths if len(p)>1]
        ids = torch.empty(len(parents), dtype=torch.long, device=xyz.device)
        for i, group in enumerate(groups): ids[group] = i
        if distance.shape != (*dense.shape[:2], len(parents)) or not bool(torch.isfinite(distance).all()) or bool((distance<0).any()):
            raise ValueError('REFERENCE_GEODESIC_DOMAIN')
        b = self.encoder(xyz, mesh, parents)
        c = torch.stack([b[:, group].mean(1) for group in groups], 1)
        v = dense
        for layer in self.coarse: v, c = layer(v,c)
        cd = torch.stack([distance[..., group].amin(-1) for group in groups], -1)
        def pair_scores(v, s, d, scorer, prior=None):
            rows=[]
            for lo in range(0,v.shape[1],self.chunk):
                q=v[:,lo:lo+self.chunk]; n=q.shape[1]; k=s.shape[1]
                features=[q[:,:,None,:].expand(-1,-1,k,-1),s[:,None,:,:].expand(-1,n,-1,-1),d[:,lo:lo+n,:,None]]
                if prior is not None: features.append(prior[:,lo:lo+n,:,None])
                rows.append(scorer(torch.cat(features,-1)).squeeze(-1))
            return torch.cat(rows,1)
        chain = pair_scores(v,c,cd,self.chain_pair).softmax(-1)
        for layer in self.fine: v,b = layer(v,b)
        # Literal vertex-dependent parent-chain probability concatenation.
        bone = pair_scores(v,b,distance,self.bone_pair,chain[...,ids]).softmax(-1)
        return dict(weights=bone,chain=chain,chain_ids=ids,semantic=self.semantic(dense))


def skin_losses(out, target, xyz, transforms, semantic_target, *, weights):
    """Three explicit LBS poses; caller supplies measured/qualified transforms.
    The paper does not specify rotation distribution or loss coefficients.
    """
    pred=out['weights']; ids=out['chain_ids']
    if target.shape!=pred.shape or transforms.shape!=(len(xyz),3,pred.shape[-1],4,4):
        raise ValueError('REFERENCE_SKIN_LOSS_DOMAIN')
    if set(weights)!=set(('skin','deformation','chain','semantic')): raise ValueError('REFERENCE_LOSS_WEIGHT_POLICY')
    if not torch.allclose(target.sum(-1),torch.ones_like(target[...,0]),atol=1e-5,rtol=0) or bool((target<0).any()): raise ValueError('REFERENCE_SKIN_SIMPLEX')
    chain_target=target.new_zeros(*target.shape[:2],out['chain'].shape[-1]).index_add(-1,ids,target)
    def kl(p,q): return (q*(q.clamp_min(1e-12).log()-p.clamp_min(1e-12).log())).sum(-1).mean()
    h=torch.cat((xyz,torch.ones_like(xyz[...,:1])),-1)
    def pose(w): return torch.einsum('bvj,bpjxy,bvy->bpvx',w,transforms,h)[...,:3]
    terms=dict(skin=kl(pred,target),deformation=F.l1_loss(pose(pred),pose(target)),chain=kl(out['chain'],chain_target),semantic=F.cross_entropy(out['semantic'].flatten(0,1),semantic_target.flatten()))
    return dict(**terms,total=sum(weights[k]*v for k,v in terms.items()))
