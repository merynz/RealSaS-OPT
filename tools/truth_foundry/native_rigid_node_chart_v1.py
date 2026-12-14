"""Exact native object-action lowering candidate; not mechanical admission."""
import numpy as np


def plan_native_rigid_node_charts_v1(palette, inverse_bind, parents, local, mesh_nodes):
    """Keep original palette/graph; append actual rigid mesh nodes, never fake bones.

    For a source host h and mesh node n, Q=I_h^-1 L_h->n(default).
    Derived row I_n=Q^-1, so W_n(q) I_n Q x = W_n(q)x for any q.
    This chart is not independent evidence of an anatomical bind frame.
    """
    pal=list(palette); ib=np.asarray(inverse_bind,dtype=np.float64)
    par=np.asarray(parents); loc=np.asarray(local,dtype=np.float64); n=len(par)
    if (par.shape!=(n,) or par.dtype.kind not in 'iu' or loc.shape!=(n,4,4)
            or not 0<len(pal)<=4096 or len(set(pal))!=len(pal)
            or any(not 0<=k<n for k in pal) or np.any((par < -1)|(par >= n))
            or ib.shape!=(len(pal),4,4)):
        raise ValueError('RIGID_NODE_ADDRESS_HOLD')
    for m in (loc,ib):
        if not np.isfinite(m).all() or not np.allclose(m[:,3],[0,0,0,1],atol=1e-10,rtol=0) or np.any(np.linalg.det(m[:,:3,:3])==0):
            raise ValueError('RIGID_NODE_AFFINE_HOLD')
    orig={int(k):i for i,k in enumerate(pal)}; rows=[x.copy() for x in ib]; records={}
    for node in sorted(set(mesh_nodes)):
        if not 0<=node<n:raise ValueError('RIGID_NODE_ADDRESS_HOLD')
        path=[]; k=node; seen=set()
        while k not in orig and k!=-1:
            if k in seen:raise ValueError('RIGID_NODE_CYCLE_HOLD')
            seen.add(k);path.append(int(k));k=int(par[k])
        if k==-1:raise ValueError('RIGID_NODE_HOST_HOLD')
        L=np.eye(4)
        for v in reversed(path):L=L@loc[v]
        Q=np.linalg.solve(ib[orig[k]],L)
        if not np.isfinite(Q).all() or np.linalg.cond(Q[:3,:3])>1e8:raise ValueError('RIGID_NODE_CHART_CONDITION_HOLD')
        if node in orig:col=orig[node]
        else:
            col=len(pal);pal.append(node);rows.append(np.linalg.inv(Q))
        if len(pal)>4096:raise ValueError('RIGID_NODE_PALETTE_BUDGET')
        if not np.allclose(rows[col]@Q,np.eye(4),atol=1e-9,rtol=0):raise ValueError('RIGID_NODE_CHART_IDENTITY_HOLD')
        records[node]=dict(node=node,source_host=int(k),path=path,palette_column=col,chart=Q,
            derived_inverse_bind=node not in orig,anatomical_bind_qualified=False)
    return dict(palette=np.asarray(pal,dtype=np.int64),inverse_bind=np.stack(rows),records=records,
                teacher_admission=False,source_graph_preserved=True)
