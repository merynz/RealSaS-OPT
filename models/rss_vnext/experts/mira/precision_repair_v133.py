"""Research-only precision repair, actual parameter-gradient projection and excitation audit."""
import math
import numpy as np
import torch

MODES=('CONTINUE_LOW_LR','RESTART_ANNEAL','WEIGHT_TAIL_REPAIR','SKIN_PRIORITY')
BASE_LRS=(1e-4,2e-5,1e-4,3e-4)

def lr_scale_v133(mode,step,steps,warm_scale):
    if mode not in MODES or not 0<=step<=steps or steps<1 or not 0<warm_scale<=1:raise ValueError('V133_LR')
    return warm_scale+(.25-warm_scale)*(1+math.cos(math.pi*step/steps))/2 if mode=='RESTART_ANNEAL' else warm_scale

@torch.no_grad()
def weight_tail_pool_v133(pred,target,k=512):
    if pred.shape!=target.shape or k<1:raise ValueError('V133_TAIL')
    return (pred-target).abs().amax(-1).topk(min(k,len(pred))).indices.cpu()

def skin_priority_backward_v133(skin,mechanics,parameters):
    """Keep skin gradient; remove only opposing component of mechanics gradient.
    Raw Euclidean gradient projection, not a guarantee after AdamW preconditioning.
    """
    ps=tuple(p for p in parameters if p.requires_grad)
    a=torch.autograd.grad(skin,ps,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(mechanics,ps,allow_unused=True)
    zero=skin.detach().new_zeros(())
    dot=sum((x.detach().float()*y.detach().float()).sum() for x,y in zip(a,b) if x is not None and y is not None)+zero
    norm2=sum(x.detach().float().square().sum() for x in a if x is not None)+zero
    bnorm2=sum(y.detach().float().square().sum() for y in b if y is not None)+zero
    if not torch.isfinite(torch.stack((dot,norm2,bnorm2))).all():raise ValueError('V133_NONFINITE_GRADIENT')
    coeff=torch.where(norm2>0,torch.minimum(dot,zero)/norm2.clamp_min(1e-30),zero)
    with torch.no_grad():
        for p,x,y in zip(ps,a,b):
            if x is None and y is None:continue
            p.grad=(y if x is None else (1-coeff.to(x.dtype))*x if y is None else (1-coeff.to(x.dtype))*x+y).detach()
    return {'dot':float(dot),'skin_norm':float(norm2.sqrt()),'mechanics_norm':float(bnorm2.sqrt()),'projection_coefficient':float(coeff),'projected_dot':float(dot-coeff*norm2)}

def excitation_v133(z,pred,translation_fraction=.01,angle_degrees=10.):
    """Diagnostics only: independent palette translation and subtree rotation.
    The latter preserves relative transforms within the rotated subtree, but
    does not establish that the joint permits these motions in the source rig.
    Uses reference state only, no held pose or generated sample.
    """
    target=np.asarray(z['skin_source'],dtype=np.float64);pred=np.asarray(pred,dtype=np.float64)
    if pred.shape!=target.shape:raise ValueError('V133_EXCITATION_SHAPE')
    delta=pred-target;v,j=delta.shape
    parent=np.asarray(z['parents'],dtype=np.int64);assert np.all((parent>=-1)&(parent<np.arange(j)))
    ref=np.asarray(z['reference_holdout_truth'][0],dtype=np.float64);diag=float(np.linalg.norm(np.ptp(ref,axis=0)));assert diag>0
    world=np.asarray(z['world_source'][int(z['reference_index'])],dtype=np.float64);mat=world@z['inverse_bind_source'];piv=world[:,:3,3]
    x=np.c_[z['bind_xyz_source'],np.ones(v)]
    # 3 independent axis translations, each of magnitude fraction*diag.
    # Normalized displacement per vertex and joint is fraction*|delta W|.
    trans=np.abs(delta)*translation_fraction
    row=np.argmax(trans,axis=1);max_i=int(np.argmax(trans.max(1)))
    total=0.;max_sq=0.;worst_vertex=0;worst_joint=0;rows=[]
    c=2*(1-math.cos(math.radians(angle_degrees)))
    for st in range(0,v,512):
        ed=min(st+512,v);dw=delta[st:ed];moved=np.einsum('jcd,vd->vjc',mat[:,:3,:],x[st:ed]);mass=dw.copy();moment=dw[...,None]*moved
        for k in range(j-1,-1,-1):
            p=parent[k]
            if p>=0:mass[:,p]+=mass[:,k];moment[:,p]+=moment[:,k]
        r=(moment-mass[...,None]*piv[None])/diag;sq=r*r;norm2=sq.sum(-1);peak=c*(norm2-sq.min(-1));total+=float((2*c*norm2).sum());rowpeak=peak.max(-1);rows.extend(rowpeak.tolist());k=int(np.argmax(peak));ii,jj=np.unravel_index(k,peak.shape)
        if peak[ii,jj]>max_sq:max_sq=float(peak[ii,jj]);worst_vertex=st+int(ii);worst_joint=int(jj)
    # average squared displacement across 3 axes (same norms for +/- angles).
    return {'scope':'REFERENCE_SYNTHETIC_DIAGNOSTIC_ONLY','reference_diagonal':diag,'translation_fraction':translation_fraction,'rotation_degrees':angle_degrees,'palette_translation_normalized_rms':float(np.sqrt(np.mean(trans**2))),'palette_translation_normalized_max':float(trans.max()),'palette_worst_vertex':max_i,'palette_worst_joint':int(row[max_i]),'subtree_rotation_normalized_rms':float(np.sqrt(total/(3*v*j))),'subtree_rotation_normalized_max':math.sqrt(max_sq),'subtree_worst_vertex':worst_vertex,'subtree_worst_joint':worst_joint,'subtree_vertex_tail1_rms':float(np.sqrt(np.mean(np.sort(rows)[-max(1,math.ceil(v*.01)):])))}
