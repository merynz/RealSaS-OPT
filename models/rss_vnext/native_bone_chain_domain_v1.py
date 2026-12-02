"""Maximal unbranched bone paths, independent of semantic/mechanical PART.

A column represents its incoming parent->joint edge. The root's existing
zero-length skin column is placed in its own group (BUSTED convention).
A junction may appear in several joint paths but its incoming bone belongs
only to one chain. No source mesh or semantic IDs are needed.
"""
import torch


def bone_chain_ids(parents, *, device=None):
    p=tuple(parents)
    n=len(p)
    if not n or any(type(x) is not int or x < -1 or x >= n or x == i for i,x in enumerate(p)):
        raise ValueError('NATIVE_CHAIN_PARENT_DOMAIN')
    roots=[i for i,x in enumerate(p) if x == -1]
    if len(roots)!=1:
        raise ValueError('NATIVE_CHAIN_ROOT_COUNT')
    children=[[] for _ in p]
    for i,x in enumerate(p):
        if x>=0:children[x].append(i)
    root=roots[0]
    ids=[-1]*n
    ids[root]=0
    next_id=1
    stack=[root]
    while stack:
        i=stack.pop()
        for j in children[i]:
            if ids[j]>=0:raise ValueError('NATIVE_CHAIN_CYCLE')
            if i==root or len(children[i])!=1:
                ids[j]=next_id;next_id+=1
            else:
                ids[j]=ids[i]
            stack.append(j)
    if -1 in ids:raise ValueError('NATIVE_CHAIN_DISCONNECTED')
    return torch.tensor(ids,dtype=torch.long,device=device)


def chain_distribution(weights, ids):
    if (weights.ndim!=2 or not weights.numel() or ids.shape!=(weights.shape[1],)
        or ids.dtype!=torch.long or ids.device!=weights.device
        or bool((ids<0).any()) or not bool(torch.isfinite(weights).all())
        or bool((weights<0).any())):
        raise ValueError('NATIVE_CHAIN_DISTRIBUTION_DOMAIN')
    if not torch.allclose(weights.sum(-1),torch.ones_like(weights[:,0]),atol=1.e-5,rtol=0):
        raise ValueError('NATIVE_CHAIN_WEIGHT_SIMPLEX')
    _,inverse=torch.unique(ids,sorted=True,return_inverse=True)
    return weights.new_zeros(len(weights),int(inverse.max())+1).index_add(1,inverse,weights)


def chain_kl(pred,target,ids):
    p=chain_distribution(pred.float(),ids)
    q=chain_distribution(target.float(),ids)
    if p.shape!=q.shape:raise ValueError('NATIVE_CHAIN_TARGET_SHAPE')
    return (q*(q.clamp_min(1.e-12).log()-p.clamp_min(1.e-12).log())).sum(-1).mean()
