"""V127 research-only support interventions. No decoder or inference changes."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def joint_balance_v127(target):
    y=target>0
    counts=y.sum(0)
    active=counts>0
    if not bool(active.any()) or not bool(y.any(-1).all()):
        raise ValueError('V127_INVALID_TARGET_SUPPORT')
    inverse=active.float()/counts.clamp_min(1).float()
    # Exactly the marginal of uniform active joint -> uniform influenced vertex.
    probs=(y.float()@inverse)/active.sum()
    torch.testing.assert_close(probs.sum(),probs.new_tensor(1.0),atol=1e-5,rtol=0)
    return counts,probs.cpu(),inverse*len(y)/active.sum()


def macro_positive_v127(s,target,macro_scale):
    # On a uniform iid vertex sample this estimates the full bone-macro mean.
    # Never apply this importance weight to the nonuniform hard/multi sample.
    return (F.relu(1-s).square()*(target>0)*macro_scale).sum(-1).mean()


@torch.no_grad()
def support_metrics_v127(pred,target):
    y=target>0;m=pred>0
    count=y.sum(0);pc=m.sum(0);tp=(m&y).sum(0)
    active=count>0; predicted=pc>0
    recall=tp.float()/count.clamp_min(1);precision=tp.float()/pc.clamp_min(1)
    order=torch.where(active)[0];order=order[count[order].argsort(stable=True)]
    # Break ties by index for reporting only, no ordinal embedding.
    quartiles=[]
    for q in torch.tensor_split(order,4):
        if q.numel():
            quartiles.append(dict(joints=len(q),min_vertices=int(count[q].min()),max_vertices=int(count[q].max()),macro_recall=float(recall[q].mean()),micro_recall=float(tp[q].sum()/count[q].sum()),zero_recall=int((tp[q]==0).sum())))
    return dict(macro_recall=float(recall[active].mean()),micro_recall=float(tp.sum()/count.sum()),macro_precision=float(precision[predicted].mean()) if predicted.any() else 0.,micro_precision=float(tp.sum()/pc.sum().clamp_min(1)),active_joints=int(active.sum()),zero_recall=int((active&(tp==0)).sum()),inactive_predicted_pairs=int(pc[~active].sum()),quartiles=quartiles,per_joint_count=count.cpu().tolist(),per_joint_tp=tp.cpu().tolist(),per_joint_predicted=pc.cpu().tolist())


@torch.no_grad()
def nearest_motion_cost_v127(matrices,bind,opposite,diag):
    """Distance to closest opposite support, fit states only.

    Return [V,J] normalized RMS Euclidean difference. Padding is masked;
    all transforms use same native bind coordinates. No source inputs at decode.
    """
    if not bool((opposite>0).any(-1).all()):raise ValueError('V127_EMPTY_OPPOSITE_SUPPORT')
    P,J=matrices.shape[:2]
    V=len(bind)
    x=torch.einsum('pjcd,vd->vjpc',matrices.float(),bind.float()).reshape(V,J,3*P)/(math.sqrt(P)*diag)
    # Center each row to avoid catastrophic cancellation in squared distance.
    x=x-x[:,:1]
    k=int((opposite>0).sum(-1).max())
    val,idx=opposite.topk(k,dim=-1)
    anchors=x.gather(1,idx[...,None].expand(-1,-1,x.shape[-1]))
    # Explicit differences avoid cancellation for mechanically coincident joints.
    dist=(x[:,:,None,:]-anchors[:,None,:,:]).square().sum(-1)
    return dist.masked_fill(val[:,None,:]<=0,torch.inf).amin(-1).clamp_min(0).sqrt()


def mechanical_support_v127(s,w,target,matrices,bind,diag,decode):
    # Loss only: penalize false negatives/positives in proportion to transferred
    # mass and distance to the nearest opposite support in sampled fit states.
    # Existing unweighted margins still supervise all positive/negative pairs.
    with torch.no_grad():
        pred,_,_=decode(s.detach(),w.detach())
        y=target>0;m=pred>0
        fn=y&~m;fp=m&~y
        d_fp=nearest_motion_cost_v127(matrices,bind,target,diag)
        d_fn=nearest_motion_cost_v127(matrices,bind,pred,diag)
        # Dimensionless distance capped at 5% of reference diagonal. Zero-cost
        # mechanical ambiguities remain supervised by ordinary exact margins.
        pos=(d_fn/.05).clamp(0,1)*target*fn
        neg=(d_fp/.05).clamp(0,1)*pred*fp
    return (F.relu(1-s).square()*pos+F.relu(1+s).square()*neg).sum(-1).mean()


@torch.no_grad()
def fit_mining_v127(pred,target,matrices,bind,pose_error):
    # Same number of hard-pool rows as the V126 policy; no held data.
    return torch.cat([pose_error(pred[i:i+512],target[i:i+512],matrices,bind[i:i+512]).amax(0) for i in range(0,len(pred),512)])


def calibrate_extra_v127(base,extra,s,w,uniform_rows=None):
    def grad(loss):
        g=torch.autograd.grad(loss,(s,w),retain_graph=True,allow_unused=True)
        return torch.cat([torch.zeros_like(x).reshape(-1) if a is None else a.reshape(-1) for a,x in zip(g,(s,w))])
    a,b=grad(base),grad(extra)
    na,nb=float(a.norm()),float(b.norm())
    if not all(math.isfinite(x) and x>0 for x in (na,nb)):
        raise ValueError('V127_DEGENERATE_CALIBRATION')
    return dict(coefficient=min(100.,.25*na/nb),base_logit_grad=na,extra_logit_grad=nb,cosine=float(F.cosine_similarity(a,b,dim=0)))
