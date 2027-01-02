"""Source-free component-preserving chart compaction, soft per-chart targets.

The V181 actor-level hard capacity remains exact. Per-chart target is an
optimization request, not a semantic deletion rule. Indexed raw connected
components are processed independently; every small component stays intact.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def allocate_faces_v1(rows,actor_budget=60000):
    rows=np.asarray(rows,np.int64);n=len(rows)
    if n<1 or (rows<=0).any() or actor_budget<4*n:raise ValueError('CHART_FACE_BUDGET_HOLD')
    floor=min(120,actor_budget//n//2)
    left=actor_budget-n*floor
    p=rows/rows.sum()*left
    b=np.floor(p).astype(np.int64)+floor
    rem=actor_budget-int(b.sum())
    b[np.argsort(-(p-np.floor(p)),kind='stable')[:rem]]+=1
    assert b.sum()==actor_budget and (b>=4).all()
    return b

def prune_unreferenced_v1(v,f):
    ids=np.unique(f)
    remap=np.full(len(v),-1,np.int64);remap[ids]=np.arange(len(ids))
    return v[ids],remap[f],int(len(v)-len(ids))

def topology(v,f):
    v=np.asarray(v,np.float64);f=np.asarray(f,np.int64)
    if len(v)<3 or len(f)<1 or f.min()<0 or f.max()>=len(v) or not np.isfinite(v).all():raise ValueError('MESH_DOMAIN')
    if len(np.unique(f))!=len(v):raise ValueError('UNUSED_VERTEX')
    p=v[f];a=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)*.5
    if (a<=1e-12).any():raise ValueError('DEGENERATE_FACE')
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);m=coo_matrix((np.ones(len(e),np.uint8),(e[:,0],e[:,1])),shape=(len(v),len(v))).tocsr()
    n,labels=connected_components(m,directed=False,return_labels=True)
    return dict(vertices=len(v),faces=len(f),area=float(a.sum()),components=int(n)),labels

def measure(v,f):return topology(v,f)[0]

def compact_chart_v1(v,f,budget):
    import fast_simplification as fs  # explicit optional QEM owner for opt-in chart pipeline
    if type(budget) not in (int,np.int64,np.int32) or budget<4:raise ValueError("CHART_FACE_BUDGET_HOLD")
    v=np.asarray(v,np.float32);f=np.asarray(f,np.int64)
    v,f,unused_before=prune_unreferenced_v1(v,f)
    before,lab=topology(v,f)
    # Work one raw connected component at a time. No disappearance compensated
    # by another component splitting. Tiny fragments are not deleted.
    nc=before['components'];fl=lab[f[:,0]]
    if (lab[f]!=fl[:,None]).any():raise ValueError('RAW_COMPONENT_DRIFT')
    size=np.bincount(fl,minlength=nc)
    b=allocate_faces_v1(size,max(int(budget),4*nc)) if nc>1 else np.array([budget])
    vi_all=[];fi_all=[];details=[];offset=0
    vi=np.argsort(lab,kind='stable');fi=np.argsort(fl,kind='stable')
    vc=np.r_[0,np.cumsum(np.bincount(lab,minlength=nc))];fc=np.r_[0,np.cumsum(size)]
    inverse=np.empty(len(v),np.int64)
    for k in range(nc):
        ids=vi[vc[k]:vc[k+1]];fa=fi[fc[k]:fc[k+1]]
        inverse[ids]=np.arange(len(ids))
        v0=v[ids];f0=inverse[f[fa]]
        target=max(4,int(b[k]));chosen=None
        if len(f0)<=4096 or len(f0)<=target:
            chosen=(v0,f0,'RAW_SMALL_OR_WITHIN_TARGET')
        else:
            # Accept an honest soft-budget overshoot if topology survives.
            # On split/collapse, reduce aggressiveness or raise target.
            for ratio,agg in [(1,7),(1,4),(2,7),(4,7)]:
                t=min(len(f0),target*ratio)
                if t>=len(f0):
                    chosen=(v0,f0,'RAW_FALLBACK');break
                try:
                    xx,yy=fs.simplify(v0.astype(np.float64),f0.astype(np.int32),target_count=t,agg=agg)
                    xx,yy,_=prune_unreferenced_v1(xx.astype(np.float32),yy.astype(np.int64))
                    st=measure(xx,yy)
                    if st['components']!=1:continue
                    chosen=(xx,yy,f'QEM_TARGET_{t}_AGG_{agg}');break
                except (ValueError,RuntimeError):continue
            if chosen is None:
                # Small enough exact raw fallback might fit the actor capacity.
                chosen=(v0,f0,'RAW_FALLBACK')
        xx,yy,method=chosen
        aft=measure(xx,yy)
        if aft['components']!=1:raise ValueError('CHART_COMPONENT_CHANGE_HOLD')
        if offset+len(xx)>100000 or sum(len(a) for a in fi_all)+len(yy)>500000:
            raise ValueError('CHART_HARD_V181_CAPACITY_HOLD')
        vi_all.append(xx);fi_all.append(yy+offset);offset+=len(xx)
        details.append(dict(raw_component=k,raw_vertices=len(v0),raw_faces=len(f0),target_faces=target,actual_vertices=len(xx),actual_faces=len(yy),method=method))
    x=np.concatenate(vi_all);y=np.concatenate(fi_all)
    after=measure(x,y)
    if after['components']!=before['components']:raise ValueError('CHART_COMPONENT_CHANGE_HOLD')
    return x,y,dict(before=before,after=after,area_ratio=after['area']/before['area'],unused_before=unused_before,
                    unused_after=0,soft_target_faces=int(budget),actual_target_ratio=float(len(y)/max(budget,1)),
                    raw_component_decisions=details)
