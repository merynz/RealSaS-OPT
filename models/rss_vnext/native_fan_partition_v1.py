"""Lossless face-corner partition into render/topology fans, not physical welds."""
from collections import defaultdict
import numpy as np


def partition_native_fans(faces, vertex_count):
    f=np.asarray(faces)
    if f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=vertex_count or np.any(f==np.roll(f,1,axis=1)):
        raise ValueError('FAN_SOURCE_DOMAIN')
    parent=np.arange(f.size,dtype=np.int64)
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    edges=defaultdict(list)
    for i,row in enumerate(f.tolist()):
        for j in range(3):
            k=(j+1)%3;a,b=row[j],row[k]
            edges[min(a,b),max(a,b)].append((a,b,3*i+j,3*i+k))
    ambiguous=0
    for e in edges.values():
        if len(e)==2 and e[0][:2]==e[1][:2][::-1]:
            union(e[0][2],e[1][3]);union(e[0][3],e[1][2])
        elif len(e)>1:ambiguous+=1
    roots=np.array([root(i) for i in range(f.size)])
    unique,inverse=np.unique(roots,return_inverse=True)
    source=f.ravel()[unique]
    result=inverse.reshape(f.shape)
    if not np.array_equal(source[result],f):raise AssertionError('FAN_CORNER_LINEAGE_DRIFT')
    # Verify each fan is exactly one directed open chain or one closed cycle.
    incoming=defaultdict(dict);neighbors=defaultdict(set)
    for a,b,c in result.tolist():
        for p,i,q in ((a,b,c),(b,c,a),(c,a,b)):
            if p in incoming[i]:raise ValueError('FAN_RESIDUAL_NONMANIFOLD')
            incoming[i][p]=q;neighbors[i].update((p,q))
    for i,mp in incoming.items():
        ns=neighbors[i];ins=ns-set(mp);outs=ns-set(mp.values())
        if len(set(mp.values()))!=len(mp) or len(ins)!=len(outs) or len(ins)>1:raise ValueError('FAN_RESIDUAL_BRANCH')
        start=next(iter(outs)) if outs else next(iter(ns))
        seen=set();p=start
        while p not in seen:
            seen.add(p)
            if p not in mp:break
            p=mp[p]
        if seen!=ns:raise ValueError('FAN_RESIDUAL_DISCONNECTED')
    used=np.unique(f)
    return dict(faces=result,source_vertex=source,source_face=np.arange(len(f)),
                unused_source_vertices=np.setdiff1d(np.arange(vertex_count),used),
                split_count=len(source)-len(used),ambiguous_edge_groups=ambiguous)
