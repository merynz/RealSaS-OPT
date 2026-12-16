"""Native LBS supervision diagnostic: fit-only states, hard-forward/soft-gradient."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def fit_pose_domain_v126(z,device):
    states=list(map(str,z['state_ids'])); fit=list(map(str,z['fit_ids'])); held=list(map(str,z['holdout_ids']))
    if len(set(states))!=len(states) or len(set(fit))!=len(fit) or len(set(held))!=len(held):
        raise ValueError('V126_DUPLICATE_STATE_ID')
    if not set(fit+held)<=set(states):raise ValueError('V126_UNKNOWN_STATE_ID')
    reference=states[int(z['reference_index'])]
    excluded=[k for k in fit if k in set(held)|{reference}]
    fit=[k for k in fit if k not in set(held)|{reference}]
    if not fit or set(fit)&set(held):raise ValueError('V126_INVALID_SPLIT')
    # Transform before cast, retain the native source coordinate convention.
    matrices=z['world_source'][[states.index(k) for k in fit]]@z['inverse_bind_source'][None]
    bind=np.concatenate((z['bind_xyz_source'],np.ones((len(z['bind_xyz_source']),1))),axis=-1)
    matrices=torch.as_tensor(matrices[:,:,:3,:],device=device,dtype=torch.float32)
    bind=torch.as_tensor(bind,device=device,dtype=torch.float32)
    if not torch.isfinite(matrices).all() or not torch.isfinite(bind).all():raise ValueError('V126_NONFINITE_POSE')
    return matrices,bind,dict(fit_ids=fit,holdout_ids=held,excluded_fit_ids=excluded,reference_id=reference,target='SOURCE_WEIGHT_LBS_RECONSTRUCTION_NOT_INDEPENDENT_FIT_RENDER')


def pose_error_v126(pred,target,matrices,bind):
    # Delta LBS cancels global origin. No held matrices may enter this call in training.
    moved=torch.einsum('pjcd,vd->pvjc',matrices,bind)
    residual=torch.einsum('vj,pvjc->pvc',pred.float()-target.float(),moved)
    return residual.square().sum(-1) # [pose,vertex] squared Euclidean displacement


def hard_forward_skin_v126(s,w,decode):
    q=F.softmax(w.float()+F.logsigmoid(s.float()),dim=-1)
    with torch.no_grad():hard,_,_=decode(s.detach(),w.detach())
    return hard+(q-q.detach())


def pose_terms_v126(s,w,target,matrices,bind,decode):
    e=pose_error_v126(hard_forward_skin_v126(s,w,decode),target,matrices,bind)
    worst=e.amax(0)
    return e.mean(),worst.topk(max(1,math.ceil(len(worst)*.1))).values.mean()


@torch.no_grad()
def fit_metrics_v126(pred,target,matrices,bind):
    rows=[]
    for st in range(0,len(pred),512):
        rows.append(pose_error_v126(pred[st:st+512],target[st:st+512],matrices,bind[st:st+512]))
    e=torch.cat(rows,1);worst=e.amax(0)
    return dict(fit_coordinate_rmse=float((e.mean()/3).sqrt()),fit_max_vertex=float(e.max().sqrt()),fit_mean_sq=float(e.mean()),fit_tail10_sq=float(worst.topk(max(1,math.ceil(len(worst)*.1))).values.mean()),fit_tail1_vertex_rmse=float(worst.topk(max(1,math.ceil(len(worst)*.01))).values.mean().sqrt()))


def calibration_v126(base,mean,tail,s,w):
    def grad(v):return torch.cat([x.reshape(-1) for x in torch.autograd.grad(v,(s,w),retain_graph=True)])
    a,b,c=map(grad,(base,mean,tail)); norm=lambda v:float(v.norm())
    na,nb,nc=map(norm,(a,b,c))
    if not all(math.isfinite(v) and v>0 for v in (na,nb,nc)):raise ValueError('V126_DEGENERATE_CALIBRATION')
    # Fixed for rest of run; target 25% of existing logit gradient for mean,
    # additional 25% for local-tail arm. Cap to avoid extreme unit amplification.
    lm=min(1e4,.25*na/nb);lt=min(1e4,.25*na/nc)
    return dict(mean_coefficient=lm,tail_coefficient=lt,base_logit_grad=na,mean_logit_grad=nb,tail_logit_grad=nc,mean_cosine=float(F.cosine_similarity(a,b,dim=0)),tail_cosine=float(F.cosine_similarity(a,c,dim=0)))
