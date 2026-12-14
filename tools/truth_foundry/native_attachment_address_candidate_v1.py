"""Fixed native material-address trajectories; no contact or socket authority."""
import numpy as np


def replay_native_address_pairs_v1(faces, posed_xyz, face_pairs, barycentric, *, reference_state_index):
    f=np.asarray(faces); x=np.asarray(posed_xyz); p=np.asarray(face_pairs); b=np.asarray(barycentric)
    def need(ok):
        if not ok: raise ValueError('NATIVE_ATTACHMENT_ADDRESS_DOMAIN')
    need(f.dtype==np.int64 and f.ndim==2 and f.shape[1]==3 and 0<len(f)<=524288
         and x.dtype==np.float64 and x.ndim==3 and x.shape[-1]==3 and 1<=len(x)<=4096
         and 3<=x.shape[1]<=262144 and np.isfinite(x).all()
         and np.all(f>=0) and np.all(f<x.shape[1])
         and p.dtype==np.int64 and p.ndim==2 and p.shape[1]==2 and 0<len(p)<=4096
         and np.all(p>=0) and np.all(p<len(f)) and np.all(p[:,0]!=p[:,1])
         and b.dtype==np.float64 and b.shape==(*p.shape,3) and np.isfinite(b).all()
         and np.all(b>=0) and np.allclose(b.sum(-1),1.,rtol=0,atol=1e-12)
         and type(reference_state_index) is int and 0<=reference_state_index<len(x)
         and len(x)*len(p)<=2_000_000)
    # Evaluate native indexed LBS output first, then interpolate. Never skin
    # a barycentrically averaged rest point using averaged weights.
    tri=f[p]; points=np.einsum('apc,sapcd->sapd',b,x[:,tri,:])
    gap=points[:,:,0]-points[:,:,1]; distance=np.linalg.norm(gap,axis=-1)
    return dict(points=points,gap=gap,distance=distance,
        point_displacement=np.linalg.norm(points-points[reference_state_index],axis=-1),
        gap_change=np.linalg.norm(gap-gap[reference_state_index],axis=-1),
        contact_qualified=False,attachment_qualified=False,teacher_admission=False)


def measure_native_attachment_addresses_candidate_v1(record, *, review, expected_review_sha256):
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_reference_render_plan_v1 import array_digest_v1
    from .native_trs_record_v1 import NativeTRSRecordV1
    def need(ok):
        if not ok: raise ValueError('NATIVE_ATTACHMENT_ADDRESS_REVIEW_PIN')
    need(type(record) is NativeTRSRecordV1 and type(review) is dict
         and set(review)=={'schema','binder_sha256','source_candidate_sha256','pairs','teacher_admission'}
         and review['schema']=='BUSTED.NativeAttachmentAddressReviewCandidate.v1'
         and review['teacher_admission'] is False and digest_json(review)==expected_review_sha256
         and review['binder_sha256']==record.candidate_sha256
         and review['source_candidate_sha256']==record.source_candidate_sha256
         and set(record.arrays)==set(record.array_hashes)
         and all(array_digest_v1(v)==record.array_hashes[k] for k,v in record.arrays.items()))
    pairs=review['pairs']; need(type(pairs) is list and 0<len(pairs)<=4096)
    names=[]; ids=[]; beta=[]
    for p in pairs:
        need(type(p) is dict and set(p)=={'name','face_ids','barycentric'}
             and type(p['name']) is str and bool(p['name'].strip()) and p['name'] not in names
             and type(p['face_ids']) is list and len(p['face_ids'])==2
             and all(type(i) is int for i in p['face_ids']))
        names.append(p['name']);ids.append(p['face_ids']);beta.append(p['barycentric'])
    a=record.arrays
    result=replay_native_address_pairs_v1(a['faces'],a['posed_xyz'],np.array(ids,np.int64),
        np.array(beta,np.float64),reference_state_index=record.reference_state_index)
    identity=dict(schema='BUSTED.NativeAttachmentAddressMeasurementCandidate.v1',
        binder_sha256=record.candidate_sha256,review_sha256=expected_review_sha256,
        source_candidate_sha256=record.source_candidate_sha256,reference_state_id=record.reference_state_id,
        state_ids=list(record.state_ids),pair_names=names,
        authored_indices=sorted({record.reference_state_index,*[record.state_ids.index(s) for s in record.motion_state_ids]}),
        arrays_sha256={k:array_digest_v1(v) for k,v in result.items() if isinstance(v,np.ndarray)},
        contact_qualified=False,attachment_qualified=False,teacher_admission=False)
    return dict(identity=identity,measurement_sha256=digest_json(identity),**result)
