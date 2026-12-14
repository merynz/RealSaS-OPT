"""Directed material support and held-out sampled gap diagnostics, not contact."""
import re
import numpy as np


def directed_pair_support_v1(parents, corner_skin, barycentric):
    """Exact positive corner support under each action's descendant subtree.

    Endpoint order held, counterpart is caller-supplied; no host discovery.
    NONE/FIRST_ONLY/SECOND_ONLY/BOTH classify influence support, not force.
    """
    w=np.asarray(corner_skin); b=np.asarray(barycentric); j=len(parents)
    if (not 1<=j<=4096 or any(not isinstance(p,(int,np.integer)) or not -1<=p<k for k,p in enumerate(parents))
            or w.ndim!=4 or w.shape[1:]!=(2,3,j) or not 1<=len(w)<=64
            or b.shape!=w.shape[:-1] or not np.isfinite(w).all() or not np.isfinite(b).all()
            or np.any(w<0) or np.any(b<0) or np.any(abs(w.sum(-1)-1)>1e-4)
            or np.any(abs(b.sum(-1)-1)>1e-6)):
        raise ValueError('DIRECTED_PAIR_DOMAIN')
    descendants=np.eye(j,dtype=bool)
    for k,p in enumerate(parents):
        if p>=0: descendants[:,k]|=descendants[:,p]
    positive=np.any((w>0)&(b[...,None]>0),axis=2)
    # Boolean propagation avoids floating-point thresholds on tiny influences.
    affected=(positive.astype(np.int32)@descendants.T.astype(np.int32))>0
    mass=np.einsum('apcj,apc,kj->apk',w,b,descendants,dtype=np.float64)
    category=affected[:,0].astype(np.uint8)+2*affected[:,1].astype(np.uint8)
    return dict(category=category,descendant_mass=mass,affected=affected,
        category_order=('NONE','FIRST_ONLY','SECOND_ONLY','BOTH'),
        physical_constraint_qualified=False,legal_dof_qualified=False)


def sampled_phase_gap_v1(state_ids, local_gap, anchor_linear, reference_index):
    """Compare fixed-reference and held-out interior linear sample prediction.

    Inputs include only pairs with a valid explicit carrier chart. Convert
    local errors to chart units at held-out pose. No phase/contact label,
    extrapolation, cross-clip bridge, interpolation authority or training.
    """
    g=np.asarray(local_gap); A=np.asarray(anchor_linear); n=len(state_ids)
    if (g.ndim!=3 or g.shape[0]!=n or g.shape[-1]!=3 or not 1<=g.shape[1]<=64
            or A.shape!=(*g.shape[:2],3,3) or not np.isfinite(g).all() or not np.isfinite(A).all()
            or np.any(np.linalg.det(A)<=0) or np.any(np.linalg.cond(A)>1e8)
            or len(set(state_ids))!=n or type(reference_index) is not int or not 0<=reference_index<n):
        raise ValueError('PHASE_GAP_DOMAIN')
    clips={}
    for i,sid in enumerate(state_ids):
        if sid=='default':continue
        m=re.fullmatch(r'clip:(\d+):t:(.+)',sid)
        if not m:raise ValueError('PHASE_GAP_STATE')
        t=float(m[2])
        if not np.isfinite(t) or t<0:raise ValueError('PHASE_GAP_TIME')
        clips.setdefault(int(m[1]),[]).append((t,i))
    rows=[]
    for c,items in sorted(clips.items()):
        items.sort()
        if any(b[0]<=a[0] for a,b in zip(items,items[1:])):raise ValueError('PHASE_GAP_TIME_DUPLICATE')
        for (t0,i0),(t,i),(t1,i1) in zip(items,items[1:],items[2:]):
            u=(t-t0)/(t1-t0); pred=(1-u)*g[i0]+u*g[i1]
            def error(x):return np.linalg.norm((A[i]@(x-g[i])[...,None]).squeeze(-1),axis=-1)
            rows.append(dict(clip=c,state=i,neighbors=(i0,i1),fraction=u,
                fixed_reference_error=error(g[reference_index]),heldout_linear_error=error(pred),
                reference_is_heldout=i==reference_index))
    return dict(rows=rows,contact_qualified=False,phase_qualified=False,teacher_admission=False,training_admission=False)
