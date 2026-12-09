"""Independent raw glTF TRS/forest diagnostic, no source or teacher admission.

Does not use candidate local/world arrays to construct the measured scene.
The caller must pin original document/dependencies and any derived pose snapshot.
An imported Blender bone is NOT a glTF node. The optional Blender object-graph
probe measures source-node transforms on a separately instantiated graph.
"""
from __future__ import annotations
import numpy as np


def need(ok, code):
    if not ok:
        raise ValueError('FACTORY_SOURCE_WORLD_'+code)


def local_matrix(node):
    if 'matrix' in node:
        need(not set(node)&{'translation','rotation','scale'}, 'AMBIGUOUS_TRS')
        a=np.asarray(node['matrix'], dtype=np.float64)
        need(a.shape==(16,), 'MATRIX_SHAPE')
        a=a.reshape(4,4).T.copy()
    else:
        t=np.asarray(node.get('translation',[0,0,0]),dtype=np.float64)
        q=np.asarray(node.get('rotation',[0,0,0,1]),dtype=np.float64)
        s=np.asarray(node.get('scale',[1,1,1]),dtype=np.float64)
        need(t.shape==(3,) and q.shape==(4,) and s.shape==(3,) and all(np.isfinite(x).all() for x in (t,q,s)), 'TRS_DOMAIN')
        norm=np.linalg.norm(q);need(abs(norm-1)<1e-5,'QUATERNION_DOMAIN')
        x,y,z,w=q/norm
        # Explicit quaternion polynomial, independent of scipy Rotation.
        r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        a=np.eye(4);a[:3,:3]=r*s[None,:];a[:3,3]=t
    need(np.isfinite(a).all() and np.array_equal(a[3],[0,0,0,1]) and abs(np.linalg.det(a[:3,:3]))>1e-12,'AFFINE_DOMAIN')
    return a


def evaluate_source_document(doc):
    """Full source-indexed forest, including nodes outside the active mesh graph."""
    nodes=doc.get('nodes');need(isinstance(nodes,list) and bool(nodes),'NODE_DOMAIN')
    n=len(nodes);parents=np.full(n,-1,dtype=np.int64)
    for i,node in enumerate(nodes):
        for j in node.get('children',[]):
            need(type(j) is int and 0<=j<n and parents[j]==-1,'PARENT_DOMAIN')
            parents[j]=i
    local=np.stack([local_matrix(x) for x in nodes]); world=np.empty_like(local)
    # Independently walk each parent path, no dependence on node topological order.
    done=np.zeros(n,dtype=bool)
    for j in range(n):
        chain=[];seen=set();k=j
        while k!=-1 and not done[k]:
            need(k not in seen,'CYCLE_HOLD');seen.add(k);chain.append(k);k=int(parents[k])
        acc=np.eye(4) if k==-1 else world[k]
        for k in reversed(chain):
            acc=acc@local[k];world[k]=acc;done[k]=True
    need(done.all() and np.isfinite(world).all(),'WORLD_DOMAIN')
    return dict(node_ids=np.arange(n,dtype=np.int64),parent_ids=parents,local=local,world=world)


def transport_world(world, scales):
    w=np.asarray(world,dtype=np.float64); d=np.asarray(scales,dtype=np.float64)
    need(w.ndim==3 and w.shape[1:]==(4,4) and d.shape==(len(w),) and np.isfinite(w).all() and np.isfinite(d).all() and np.all(d>1e-12),'GAUGE_DOMAIN')
    out=w.copy();out[:,:,:3]/=d[:,None,None]
    return out


def compare_worlds(*, measured_ids, measured_parents, measured_world, expected_parents, expected_world, tolerance):
    """Explicit source IDs, complete parent graph and finite matrix comparison."""
    w=np.asarray(measured_world,dtype=np.float64); e=np.asarray(expected_world,dtype=np.float64)
    ids=np.asarray(measured_ids);p=np.asarray(measured_parents);ep=np.asarray(expected_parents)
    n=len(e)
    need(n>0 and ids.shape==p.shape==ep.shape==(n,) and ids.dtype.kind in 'iu' and p.dtype.kind in 'iu' and ep.dtype.kind in 'iu' and np.array_equal(np.sort(ids),np.arange(n)), 'NODE_BIJECTION_HOLD')
    need(w.shape==e.shape==(n,4,4) and np.isfinite(w).all() and np.isfinite(e).all() and np.allclose(w[:,3],[0,0,0,1],atol=1e-10,rtol=0) and np.allclose(e[:,3],[0,0,0,1],atol=1e-10,rtol=0),'WORLD_MATRIX_DOMAIN')
    need(np.isfinite(tolerance) and 0<tolerance<=2e-5,'TOLERANCE_DOMAIN')
    idx=np.argsort(ids);need(np.array_equal(p[idx],ep),'PARENT_DRIFT_HOLD')
    diff=np.abs(w[idx]-e);per=diff.max(axis=(1,2));worst=int(np.argmax(per));
    return dict(nodes=n,explicit_node_bijection=True,parent_graph_equal=True,max_abs=float(per[worst]),worst_node=worst,
                max_linear_abs=float(diff[:,:3,:3].max()),max_translation_abs=float(diff[:,:3,3].max()),
                nodes_outside_tolerance=int(np.count_nonzero(per>tolerance)),tolerance=float(tolerance),
                within_tolerance=bool(per[worst]<=tolerance),teacher_admission=False),w[idx]
