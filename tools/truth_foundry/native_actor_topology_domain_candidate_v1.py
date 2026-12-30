"""Compact actor-only view with exact reversible native addresses; no admission."""
import numpy as np


def actor_topology_domain_v1(faces, vertex_count, actor_face_ids):
    f=np.asarray(faces); ids=np.asarray(actor_face_ids)
    def need(ok):
        if not ok: raise ValueError('NATIVE_ACTOR_TOPOLOGY_DOMAIN')
    need(type(vertex_count) is int and 3<=vertex_count<=262144
         and f.dtype==np.int64 and f.ndim==2 and f.shape[1]==3 and 0<len(f)<=524288
         and np.all((f>=0)&(f<vertex_count))
         and np.all(f[:,0]!=f[:,1]) and np.all(f[:,1]!=f[:,2]) and np.all(f[:,0]!=f[:,2])
         and ids.dtype==np.int64 and ids.ndim==1 and 0<len(ids)<=len(f)
         and np.all((ids>=0)&(ids<len(f))) and np.all(np.diff(ids)>0))
    v=np.unique(f[ids]); vmap=np.full(vertex_count,-1,np.int64);vmap[v]=np.arange(len(v))
    fmap=np.full(len(f),-1,np.int64);fmap[ids]=np.arange(len(ids))
    compact=vmap[f[ids]]
    edges=np.unique(np.sort(np.concatenate((compact[:,[0,1]],compact[:,[1,2]],compact[:,[2,0]])),axis=1),axis=0)
    # Only selected faces define incidence. Never create a source seam weld.
    parent=np.arange(len(v))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for u,w in edges:
        a,b=root(u),root(w)
        if a!=b:parent[max(a,b)]=min(a,b)
    _,vc=np.unique([root(i) for i in range(len(v))],return_inverse=True)
    fc=vc[compact[:,0]]
    need(np.array_equal(v[compact],f[ids]) and np.array_equal(vc[compact],np.broadcast_to(fc[:,None],compact.shape)))
    return dict(native_face_ids=ids.copy(),native_vertex_rows=v,source_to_actor_vertex=vmap,
                source_to_actor_face=fmap,faces=compact,edges=edges,vertex_component_ids=vc,
                face_component_ids=fc,teacher_admission=False)


def prepare_native_actor_topology_domain_candidate_v1(raw_candidate,record,*,review,expected_review_sha256,terminal_projection=None):
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_reference_render_plan_v1 import array_digest_v1
    from .native_trs_record_v1 import verify_native_trs_source_join_v1
    from .native_actor_scope_candidate_v1 import compile_native_actor_scope_candidate_v1
    a,i,z,g=verify_native_trs_source_join_v1(raw_candidate,record,terminal_projection=terminal_projection)
    scope=compile_native_actor_scope_candidate_v1(raw_candidate,review=review,expected_review_sha256=expected_review_sha256)
    return replay_native_actor_topology_domain_candidate_v1(record,scope)


def replay_native_actor_topology_domain_candidate_v1(record,scope):
    """Internal address replay after verified record/scope join; no source admission."""
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_reference_render_plan_v1 import array_digest_v1
    z=record.arrays
    if not scope['complete_candidate']: raise ValueError('NATIVE_ACTOR_TOPOLOGY_UNKNOWN_SCOPE_HOLD')
    d=actor_topology_domain_v1(z['faces'],len(z['bind_vertices']),scope['actor_face_ids'])
    v=d['native_vertex_rows'];counts=np.diff(z['indptr'])[v]
    source_entries=np.concatenate([np.arange(z['indptr'][k],z['indptr'][k+1],dtype=np.int64) for k in v])
    # All action rows remain in original order. No normalization or reparenting.
    d.update(bind_vertices=z['bind_vertices'][v].copy(),reference_xyz=z['reference_xyz'][v].copy(),
             indptr=np.r_[0,np.cumsum(counts)],columns=z['columns'][source_entries].copy(),
             weights=z['weights'][source_entries].copy(),source_skin_entry_ids=source_entries,
             node_ids=z['node_ids'].copy(),parents=z['parents'].copy())
    identity=dict(schema='BUSTED.NativeActorTopologyDomainCandidate.v1',binder_sha256=record.candidate_sha256,
        source_candidate_sha256=record.source_candidate_sha256,scope_sha256=scope['candidate_sha256'],
        arrays_sha256={k:array_digest_v1(x) for k,x in d.items() if isinstance(x,np.ndarray)},
        full_source_replacement=False,teacher_admission=False)
    return dict(identity=identity,domain_sha256=digest_json(identity),**d)
