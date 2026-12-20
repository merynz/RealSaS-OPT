"""V182-C: geometry-only directional support audit on decoded native surfaces.

No topology/rig/skin labels in the feature constructor. Local/global connected
components, records and dominant skin are separate evaluation proxies, not
ground truth physical instance identity. No learned or production admission.
"""
import itertools
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

DEPTHS = (1, 2)
MOMENTS = 10
WIDTH = 12
PAIR_CAP = 1024
DIST_BINS = np.array([0., .0625, .125, .25, .5, 1., 1.75, np.inf])

def _group_cells(c):
    cells, inv = np.unique(c, axis=0, return_inverse=True)
    return cells, inv

def _moments(q, inv, n):
    x,y,z=q.T
    obs=np.column_stack((np.ones(len(q)),x,y,z,x*x,y*y,z*z,x*y,x*z,y*z))
    m=np.zeros((n,MOMENTS)); np.add.at(m,inv,obs)
    return m

def _descriptor(s, center, occupied, volume):
    # All coordinates expressed in coarse cell pitches.
    n=s[0]
    if n==0: return np.zeros(WIDTH)
    mu=s[1:4]/n
    cov=s[4:]/n-np.array([mu[0]**2,mu[1]**2,mu[2]**2,mu[0]*mu[1],mu[0]*mu[2],mu[1]*mu[2]])
    cov[:3]=np.maximum(cov[:3],0)
    return np.r_[1.,np.log1p(n),occupied/volume,mu-center,cov]

def _window(depth, axis=None, sign=1):
    if axis is None: return list(itertools.product(range(-depth,depth+1),repeat=3))
    v=[]
    for o in itertools.product(range(-1,2),repeat=2):
        for t in range(depth+1):
            a=list(o);a.insert(axis,sign*t);v.append(tuple(a))
    return v

def geometry_features(xyz, origin, pitch):
    """No labels, topology or vertex IDs accepted. Each fine child retains its
    spatial address, moments and separately ordered context windows. Features
    are identical for vertices sharing a child. Never invent subchild identity.
    """
    t=time.perf_counter()
    q=(np.asarray(xyz,dtype=np.float64)-np.asarray(origin,dtype=np.float64))/float(pitch)
    assert q.ndim==2 and q.shape[1]==3 and len(q) and pitch>0 and np.isfinite(q).all()
    coarse=np.floor(q).astype(np.int64); fine=np.floor(q*2).astype(np.int64)
    c,ci=_group_cells(coarse); f,fi=_group_cells(fine)
    cm=_moments(q,ci,len(c)); fm=_moments(q,fi,len(f))
    lookup={tuple(k):i for i,k in enumerate(f)}
    # Sparse local cell aggregation, no dense 3D grid or per-vertex neighbor search.
    iso=[_window(d) for d in DEPTHS]
    directional=[_window(d,axis,sign) for d in DEPTHS for axis in range(3) for sign in (-1,1)]
    def collect(cell,window):
        key=tuple(cell)
        hits=[lookup[k] for o in window if (k:=tuple(key[i]+o[i] for i in range(3))) in lookup]
        s=fm[hits].sum(axis=0) if hits else np.zeros(MOMENTS)
        return _descriptor(s,(cell+.5)/2,len(hits),len(window))
    A=np.array([_descriptor(m,k+.5,1,1) for k,m in zip(c,cm)])
    B=np.array([_descriptor(m,(k+.5)/2,1,1) for k,m in zip(f,fm)])
    I=np.array([np.concatenate([b]+[collect(k,w) for w in iso]) for k,b in zip(f,B)])
    C=np.array([np.concatenate([b]+[collect(k,w) for w in directional]) for k,b in zip(f,B)])
    assert all(np.isfinite(a).all() for a in (A,B,I,C))
    return dict(q=q,coarse=c,coarse_id=ci,fine=f,fine_id=fi,A=A,B=B,I=I,C=C,
                stats=dict(coarse_cells=len(c),fine_cells=len(f),widths=dict(A=A.shape[1],B=B.shape[1],I=I.shape[1],C=C.shape[1]),
                           iso_window_cells=sum(map(len,iso))*len(f),directional_window_cells=sum(map(len,directional))*len(f),
                           seconds=time.perf_counter()-t))

def components(n,faces,coarse_id):
    f=np.asarray(faces,dtype=np.int64)
    assert f.ndim==2 and f.shape[1]==3 and (len(f)==0 or (f.min()>=0 and f.max()<n))
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=0)
    def get(e):
        g=coo_matrix((np.ones(len(e),dtype=np.int32),(e[:,0],e[:,1])),shape=(n,n)).tocsr()
        _,label=connected_components(g,directed=False);return label
    return get(edges),get(edges[coarse_id[edges[:,0]]==coarse_id[edges[:,1]]])

def sample_pairs(ci, seed):
    rng=np.random.default_rng(seed);out=[]
    order=np.argsort(ci,kind="stable"); splits=np.where(np.diff(ci[order]))[0]+1
    for idx in np.split(order,splits):
        n=len(idx)
        if n<2:continue
        if n*(n-1)//2<=PAIR_CAP:
            i,j=np.triu_indices(n,1);out.append(np.column_stack((idx[i],idx[j])))
        else:
            a=rng.integers(0,n,(PAIR_CAP*3,2));a.sort(axis=1)
            a=np.unique(a[a[:,0]!=a[:,1]],axis=0)
            if len(a)>PAIR_CAP: a=a[rng.choice(len(a),PAIR_CAP,replace=False)]
            out.append(idx[a])
    return np.concatenate(out) if out else np.empty((0,2),dtype=np.int64)

def standardize(f):
    # Actor-local unlabeled normalization, transductive diagnostic only.
    s=f.std(0);m=f.mean(0)
    return (f-m)/np.where(s>1e-8,s,1.0)

def score_differences(features,pairs):
    i,j=pairs.T;ci,fi=features["coarse_id"], features["fine_id"]
    result={"raw_xyz":np.linalg.norm(features["q"][i]-features["q"][j],axis=1),
            "child_address":np.linalg.norm(features["fine"][fi[i]]-features["fine"][fi[j]],axis=1)}
    for name,key,index in (("A_coarse","A",ci),("B_fine","B",fi),("I_isotropic","I",fi),("C_matryoshka","C",fi)):
        f=standardize(features[key]);result[name]=np.linalg.norm(f[index[i]]-f[index[j]],axis=1)/np.sqrt(f.shape[1])
        # Fixed seeded projection to the same width as A/B, label-free control.
        if key in ("I","C"):
            for seed in (182,183,184):
                rng=np.random.default_rng(seed)
                Q,_=np.linalg.qr(rng.normal(size=(f.shape[1],WIDTH)))
                g=f@Q
                result[f"{name}_width12_seed{seed}"]=np.linalg.norm(g[index[i]]-g[index[j]],axis=1)/np.sqrt(WIDTH)
    return result

def _auc(pos,neg):
    n,m=len(pos),len(neg)
    if not n or not m:return None
    r=rankdata(np.r_[pos,neg],method="average")[:n]
    return float((r.sum()-n*(n+1)/2)/(n*m))

def evaluate_proxy(ci, dist, labels, valid, pairs, scores, fine_id):
    # Compare within the same coarse cell AND distance bin. No positive/negative
    # pooling across easy/hard spatial distance or actor regions.
    i,j=pairs.T; pos=labels[i]!=labels[j]
    ok=valid[i]&valid[j]
    bins=np.searchsorted(DIST_BINS,dist,side="right")-1
    group=ci[i]*len(DIST_BINS)+bins
    order=np.argsort(group,kind="stable")
    groups=np.split(order,np.where(np.diff(group[order]))[0]+1)
    matched=[];rng=np.random.default_rng(18201)
    for k in groups:
        pi=k[ok[k]&pos[k]];ni=k[ok[k]&~pos[k]]
        cap=min(len(pi),len(ni),64)
        if cap:matched.append((rng.choice(pi,cap,replace=False),rng.choice(ni,cap,replace=False)))
    p=ok&pos;n=ok&~pos
    distinct_child=(fine_id[i]!=fine_id[j])
    res=dict(positive=int(p.sum()),negative=int(n.sum()),matched_strata=len(matched),
             matched_pairs_each=int(sum(len(a) for a,b in matched)),positive_same_child=int((p&~distinct_child).sum()),
             positive_same_child_rate=float((p&~distinct_child).sum()/p.sum()) if p.any() else None,
             positive_distance_le_1e5=int((p&(dist<=1e-5)).sum()),
             scores={})
    for name,score in scores.items():
        vals=[_auc(score[a],score[b]) for a,b in matched]
        if vals:
            w=np.array([len(a) for a,b in matched])
            ia=float(np.average(vals,weights=w))
        else:ia=None
        res["scores"][name]=dict(matched_auc=ia,group_macro_auc=float(np.mean(vals)) if vals else None,
            positive_zero_distance_rate=float((score[p]<=1e-12).mean()) if p.any() else None)
    return res

def exact_coincident_proxy(q, labels):
    if len(q)==0:return dict(groups=0,vertices=0)
    x,inv,n=np.unique(q,axis=0,return_inverse=True,return_counts=True)
    affected=0;groups=0
    order=np.argsort(inv,kind="stable")
    for idx in np.split(order,np.where(np.diff(inv[order]))[0]+1):
        if len(idx)>1 and len(np.unique(labels[idx]))>1: groups+=1;affected+=len(idx)
    return dict(groups=groups,vertices=affected)

def audit_geometry(xyz, faces, record_id, dominant, confidence, origin, pitch, seed):
    t=time.perf_counter();g=geometry_features(xyz,origin,pitch)
    pairs=sample_pairs(g["coarse_id"],seed)
    glob,local=components(len(xyz),faces,g["coarse_id"])
    scores=score_differences(g,pairs)
    i,j=pairs.T;dist=scores["raw_xyz"]
    labels={"local_sheet_proxy":(local,np.ones(len(xyz),bool)),
            "global_component_proxy":(glob,np.ones(len(xyz),bool)),
            "packet_record_proxy":(record_id,np.ones(len(xyz),bool)),
            "dominant_skin_proxy_ge_0_5":(dominant,confidence>=.5)}
    out=dict(geometry=g["stats"],vertices=len(xyz),sample_pairs=len(pairs),pitch=float(pitch),
             exact_coincident_distinct_labels={k:exact_coincident_proxy(g["q"][valid],lab[valid]) for k,(lab,valid) in labels.items()},
             proxy={k:evaluate_proxy(g["coarse_id"],dist,lab,valid,pairs,scores,g["fine_id"]) for k,(lab,valid) in labels.items()})
    out["seconds"]=time.perf_counter()-t
    return out
