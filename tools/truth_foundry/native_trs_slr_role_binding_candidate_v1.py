"""Explicit visual-review SLR role transport on compact native actor addresses.

Carrier identity is not a physical role or removable instance. Separate
reviewed role decisions are mandatory; unreviewed groups remain unknown.
Candidate-only; no source, production teacher or training admission.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8
from .native_reference_render_plan_v1 import array_digest_v1
from .native_carrier_review_v1 import compile_native_carrier_review_candidate_v1
from .native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1

SCHEMA="BUSTED.NativeTRSSLRRoleBindingCandidate.v1"
REVIEW_SCHEMA="BUSTED.NativeSLRRoleVisualReviewCandidate.v1"


def _need(ok,why):
    if not ok: raise ValueError("NATIVE_TRS_SLR_"+why)


def transport_reviewed_slr_roles_v1(carrier,role_review,actor_face_ids,*,expected_review_sha256):
    """Only explicit reviewed visual-role decisions; never infer from names."""
    n=carrier["namespace"]
    groups=n["groups"]
    l=carrier["face_layer_ids"]
    _need(type(role_review) is dict and set(role_review)=={"schema","carrier_review_sha256",
        "source_candidate_sha256","binder_sha256","role_names","decisions","teacher_admission"}
        and role_review["schema"]==REVIEW_SCHEMA
        and role_review["teacher_admission"] is False
        and digest_json(role_review)==expected_review_sha256
        and role_review["carrier_review_sha256"]==n["review_sha256"]
        and role_review["source_candidate_sha256"]==n["source_candidate_sha256"]
        and role_review["binder_sha256"]==n["binder_sha256"]
        and tuple(role_review["role_names"])==SLR_ROLES_V8,"ROLE_REVIEW_PIN")
    decisions=role_review["decisions"]
    _need(type(decisions) is dict and set(decisions)<=set(groups),"ROLE_REVIEW_GROUP")
    mapping=np.full(len(groups),-1,np.int64)
    for group,row in decisions.items():
        _need(type(row) is dict and set(row)=={"role","reason"}
            and row["role"] in SLR_ROLES_V8 and type(row["reason"]) is str
            and bool(row["reason"].strip()),"ROLE_REVIEW_DECISION")
        mapping[groups.index(group)]=SLR_ROLES_V8.index(row["role"])
    f=np.asarray(actor_face_ids)
    _need(l.dtype==np.int64 and l.ndim==1 and np.all((l>=-1)&(l<len(groups)))
        and f.dtype==np.int64 and f.ndim==1 and len(f)>0
        and np.all((f>=0)&(f<len(l))) and np.all(np.diff(f)>0),"FACE_ADDRESS")
    roles=np.full(len(f),-1,np.int64)
    selected=l[f];known=selected>=0
    roles[known]=mapping[selected[known]]
    return roles


@torch.no_grad()
def prepare_native_trs_slr_role_binding_candidate_v1(raw_candidate,record,payload,*,policy,
        structural_identity,expected_structural_binding_sha256,carrier_review,
        expected_carrier_review_sha256,role_review,expected_role_review_sha256):
    structural=verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=policy,identity=structural_identity,expected_binding_sha256=expected_structural_binding_sha256)
    _need(carrier_review.get("binder_sha256")==record.candidate_sha256,"BINDER_PIN")
    carrier=compile_native_carrier_review_candidate_v1(raw_candidate,review=carrier_review,
        expected_review_sha256=expected_carrier_review_sha256)
    w=payload["witness"];d=structural["actor_domain"]
    role=transport_reviewed_slr_roles_v1(carrier,role_review,d["native_face_ids"],
        expected_review_sha256=expected_role_review_sha256)
    _need(len(role)==len(w.faces),"FACE_ADDRESS")
    # Role evidence is attached to exact source faces. Neither connectivity
    # nor same carrier/role implies a positive/negative removable instance.
    instance=np.full(len(role),-1,np.int64)
    pairs=np.empty((0,2),np.int64)
    known=role>=0
    identity=dict(schema=SCHEMA,structural_binding_sha256=expected_structural_binding_sha256,
        source_candidate_sha256=record.source_candidate_sha256,binder_sha256=record.candidate_sha256,
        actor_domain_sha256=d["domain_sha256"],witness_sha256=w.receipt_sha256(),
        carrier_review_sha256=expected_carrier_review_sha256,role_review_sha256=expected_role_review_sha256,
        carrier_namespace_sha256=carrier["namespace_sha256"],role_names=list(SLR_ROLES_V8),
        native_face_ids_sha256=array_digest_v1(d["native_face_ids"]),
        role_ids_sha256=array_digest_v1(role),role_known_sha256=array_digest_v1(known),
        instance_ids_sha256=array_digest_v1(instance),reviewed_pairs_sha256=array_digest_v1(pairs),
        role_counts={name:int((role==i).sum()) for i,name in enumerate(SLR_ROLES_V8)},
        role_known_count=int(known.sum()),role_unknown_count=int((~known).sum()),
        role_state="BOUND_CANDIDATE" if known.any() else "WITHHELD_UNKNOWN",
        instance_state="WITHHELD_NO_INDEPENDENT_REMOVAL_EVIDENCE",
        source_purpose=structural_identity["source_purpose"],teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),role_ids=role,
        role_known=known,instance_ids=instance,reviewed_pairs=pairs,teacher_admission=False)


def verify_native_trs_slr_role_binding_candidate_v1(*args,identity,expected_binding_sha256,**kwargs):
    _need(type(identity) is dict and identity.get("schema")==SCHEMA
        and identity.get("teacher_admission") is False and identity.get("training_admission") is False
        and digest_json(identity)==expected_binding_sha256,"BINDING_PIN")
    actual=prepare_native_trs_slr_role_binding_candidate_v1(*args,**kwargs)
    _need(actual["identity"]==identity and actual["binding_sha256"]==expected_binding_sha256,"BINDING_REPLAY")
    return actual


def native_slr_anatomy_boundary_evidence_v1(faces, native_face_ids, role_ids, *, anatomy_role_id):
    """Native indexed incidence of positively reviewed anatomy; no completion.

    Roles and render membership are distinct. Unscoped faces are not
    negative evidence. Source seams stay unwelded; an open edge is not
    proof of missing anatomical tissue or a removable instance.
    """
    f=np.asarray(faces); ids=np.asarray(native_face_ids); r=np.asarray(role_ids)
    if (f.dtype!=np.int64 or f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=524288
            or np.any(f<0) or np.any(f[:,0]==f[:,1]) or np.any(f[:,1]==f[:,2]) or np.any(f[:,0]==f[:,2])
            or ids.dtype!=np.int64 or ids.ndim!=1 or not 1<=len(ids)<=len(f)
            or np.any(ids<0) or np.any(ids>=len(f)) or np.any(np.diff(ids)<=0)
            or r.dtype!=np.int64 or r.shape!=ids.shape or np.any((r< -1)|(r>3))
            or type(anatomy_role_id) is not int or not 0<=anatomy_role_id<4):
        raise ValueError('NATIVE_SLR_ANATOMY_BOUNDARY_DOMAIN')
    label=np.full(len(f),-2,np.int64); label[ids]=r
    edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    owner=np.tile(np.arange(len(f)),3)
    keys, inv, counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    anatomy=np.bincount(inv,weights=(label[owner]==anatomy_role_id),minlength=len(keys)).astype(np.int64)
    unknown=np.bincount(inv,weights=(label[owner]==-1),minlength=len(keys)).astype(np.int64)
    outside=np.bincount(inv,weights=(label[owner]==-2),minlength=len(keys)).astype(np.int64)
    known_other=counts-anatomy-unknown-outside
    sel=anatomy>0; cut=sel&(anatomy<counts)
    # Disjoint manifold classes; nonmanifold incidence has its own class.
    masks=dict(source_open=sel&(counts==1),anatomy_interior=sel&(counts==2)&(anatomy==2),
        cut_known_other=cut&(counts==2)&(known_other>0),cut_unknown=cut&(counts==2)&(unknown>0),
        cut_outside_scope=cut&(counts==2)&(outside>0),nonmanifold=sel&(counts>2))
    if not np.array_equal(sum(m.astype(np.int8) for m in masks.values()),sel.astype(np.int8)):
        raise ValueError('NATIVE_SLR_ANATOMY_BOUNDARY_PARTITION')
    return dict(edges={k:keys[m] for k,m in masks.items()},counts={k:int(m.sum()) for k,m in masks.items()},
        anatomy_face_count=int((r==anatomy_role_id).sum()),unknown_face_count=int((r==-1).sum()),
        outside_scope_face_count=len(f)-len(ids),complete_anatomy_qualified=False,
        render_membership_qualified=False,removable_instance_qualified=False,teacher_admission=False,training_admission=False)


def refine_native_slr_component_review_v1(faces, vertex_count, carrier_review, role_review, refinement, *, expected_carrier_sha256, expected_role_sha256, expected_refinement_sha256, expected_source_asset_sha256):
    """Explicit positive-only refinement on whole raw components; no admission.

    Output review candidates must still pass the existing carrier/SLR owners.
    Historical review receipts are immutable; no automatic attachment rebind.
    """
    import copy
    from .native_carrier_review_v1 import raw_face_components_v1
    f=np.asarray(faces)
    _need(digest_json(carrier_review)==expected_carrier_sha256 and digest_json(role_review)==expected_role_sha256
        and digest_json(refinement)==expected_refinement_sha256 and carrier_review['teacher_admission'] is False
        and role_review['teacher_admission'] is False and refinement.get('teacher_admission') is False
        and refinement.get('schema')=='BUSTED.NativeSLRComponentRefinementCandidate.v1'
        and refinement.get('carrier_review_sha256')==expected_carrier_sha256
        and refinement.get('role_review_sha256')==expected_role_sha256
        and role_review['carrier_review_sha256']==expected_carrier_sha256
        and carrier_review['binder_sha256']==role_review['binder_sha256']==refinement['binder_sha256']
        and carrier_review['source_candidate_sha256']==role_review['source_candidate_sha256']==refinement['source_candidate_sha256']
        and carrier_review['ordered_faces_sha256']==digest_json(f.tolist())
        and tuple(role_review['role_names'])==SLR_ROLES_V8,'REFINEMENT_PIN')
    comp=raw_face_components_v1(f,vertex_count)
    _need(array_digest_v1(comp)==refinement['component_sha256'],'REFINEMENT_COMPONENT_PIN')
    def sha(v):return type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
    _need(sha(refinement['atlas_sha256']) and sha(expected_source_asset_sha256) and refinement['source_asset_sha256']==expected_source_asset_sha256,'REFINEMENT_EVIDENCE_PIN')
    old=role_review['decisions']; labels=np.empty(len(f),object); source_rows=np.empty(len(f),np.int64);cursor=0
    for i,row in enumerate(carrier_review['ranges']):
        _need(row['start']==cursor and cursor<row['end']<=len(f),'REFINEMENT_RANGE')
        labels[cursor:row['end']]=row['group'];source_rows[cursor:row['end']]=i;cursor=row['end']
    _need(cursor==len(f),'REFINEMENT_RANGE')
    known=np.array([g in old for g in labels],bool);selected=np.zeros(len(f),bool);decisions=copy.deepcopy(old);new_rows={}
    for row in refinement['decisions']:
        group=row['group'];ids=row['component_ids'];role=row['role'];reason=row['reason'];evidence=row['evidence_sha256']
        _need(type(group) is str and bool(group.strip()) and group not in labels and group not in decisions
            and role in SLR_ROLES_V8 and type(reason) is str and bool(reason.strip()) and sha(evidence)
            and type(ids) is list and bool(ids) and all(type(k) is int and 0<=k<=int(comp.max()) for k in ids)
            and ids==sorted(set(ids)),'REFINEMENT_DECISION')
        m=np.isin(comp,ids)
        _need(m.any() and not (m&(known|selected)).any(),'REFINEMENT_OVERLAP_OR_KNOWN')
        selected|=m;labels[m]=group;decisions[group]=dict(role=role,reason=reason);new_rows[group]=dict(group=group,evidence_sha256=evidence,reason=reason)
    _need(selected.any(),'REFINEMENT_EMPTY')
    ranges=[];start=0
    for end in range(1,len(f)+1):
        if end<len(f) and labels[end]==labels[start] and (selected[start] or source_rows[end]==source_rows[start]):continue
        row=new_rows[labels[start]] if selected[start] else carrier_review['ranges'][source_rows[start]]
        ranges.append(dict(start=start,end=end,group=row['group'],reason=row['reason'],evidence_sha256=row['evidence_sha256']));start=end
    carrier={**copy.deepcopy(carrier_review),'atlas_sha256':refinement['atlas_sha256'],'ranges':ranges}
    role={**copy.deepcopy(role_review),'carrier_review_sha256':digest_json(carrier),'decisions':decisions}
    return dict(carrier_review=carrier,role_review=role,carrier_review_sha256=digest_json(carrier),role_review_sha256=digest_json(role),
        refined_face_count=int(selected.sum()),teacher_admission=False,training_admission=False)


def native_slr_section_evidence_v1(vertices, faces, selected_face_mask, origins, normals, *, tolerance=1e-9):
    """Probe exact source triangle plane incidence, before any alpha test.

    Empty means only that this plane has no selected source triangle hit.
    A nonempty plane need not belong to the intended limb or form a closed
    cross-section. Do not infer anatomy, absence labels, or L2 admission.
    """
    x=np.asarray(vertices); f=np.asarray(faces); m=np.asarray(selected_face_mask)
    o=np.asarray(origins); n=np.asarray(normals)
    if (x.ndim!=2 or x.shape[1]!=3 or not 3<=len(x)<=262144 or x.dtype.kind!='f'
            or f.ndim!=2 or f.shape[1]!=3 or f.dtype!=np.int64 or not 1<=len(f)<=524288
            or np.any((f<0)|(f>=len(x))) or np.any(f[:,0]==f[:,1]) or np.any(f[:,1]==f[:,2]) or np.any(f[:,0]==f[:,2])
            or m.dtype!=np.bool_ or m.shape!=(len(f),) or o.ndim!=2 or o.shape[1]!=3
            or n.shape!=o.shape or not 1<=len(o)<=1024 or o.dtype.kind!='f' or n.dtype.kind!='f'
            or any(not np.isfinite(v).all() for v in (x,o,n))
            or np.any(abs(np.linalg.norm(n,axis=1)-1)>1e-7)
            or not isinstance(tolerance,(int,float)) or not np.isfinite(tolerance) or not 0<=tolerance<=1e-4):
        raise ValueError('NATIVE_SLR_SECTION_DOMAIN')
    # One scalar per original vertex, one triangle range. No topology weld,
    # distance-to-bone association, alpha sampling or synthesized faces.
    rows=[]; x=x.astype(np.float64,copy=False)
    for p,u in zip(o,n):
        d=(x-p)@u; v=d[f]; lo=v.min(1); hi=v.max(1)
        hit=(lo<=tolerance)&(hi>=-tolerance)
        crossing=(lo<-tolerance)&(hi>tolerance)
        touch=hit&~crossing
        rows.append(dict(full_crossing=int(crossing.sum()),full_touch=int(touch.sum()),
            selected_crossing=int((crossing&m).sum()),selected_touch=int((touch&m).sum()),
            selected_empty=not bool((hit&m).any()),full_empty=not bool(hit.any())))
    return dict(rows=rows,tolerance=float(tolerance),complete_anatomy_qualified=False,
        render_membership_qualified=False,pixel_footprint_qualified=False,teacher_admission=False,training_admission=False)


def prepare_native_slr_instance_binding_candidate_v1(record, structural, review, *, expected_review_sha256):
    """Transport explicit visual instance decisions and sparse reviewed pairs.

    Caller must replay the existing structural binding first. No role,
    connected component, skin action or render membership implies identity.
    No physical release, contact, control or teacher authority is issued.
    """
    def sha(v):
        return type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
    s=structural['identity']; d=structural['actor_domain']; ids=np.asarray(d['native_face_ids'])
    pin=structural['binding_sha256']
    fields={'schema','source_candidate_sha256','binder_sha256','structural_binding_sha256',
        'actor_domain_sha256','native_face_ids_sha256','source_faces_sha256','visual_evidence_sha256',
        'instances','reviewed_native_pairs','teacher_admission','training_admission'}
    _need(sha(pin) and digest_json(s)==pin and s['teacher_admission'] is False
        and s['training_admission'] is False and s['binder_sha256']==record.candidate_sha256
        and s['source_candidate_sha256']==record.source_candidate_sha256
        and s['actor_domain_sha256']==d['domain_sha256'],'INSTANCE_STRUCTURAL_PIN')
    _need(ids.dtype==np.int64 and ids.ndim==1 and 0<len(ids)<=524288
        and np.all(ids>=0) and np.all(np.diff(ids)>0),'INSTANCE_FACE_DOMAIN')
    pins=dict(source_candidate_sha256=record.source_candidate_sha256,binder_sha256=record.candidate_sha256,
        structural_binding_sha256=pin,actor_domain_sha256=d['domain_sha256'],
        native_face_ids_sha256=array_digest_v1(ids),source_faces_sha256=record.array_hashes['faces'])
    _need(type(review) is dict and set(review)==fields
        and review['schema']=='BUSTED.NativeSLRInstanceReviewCandidate.v1'
        and sha(expected_review_sha256) and digest_json(review)==expected_review_sha256
        and all(sha(v) and review[k]==v for k,v in pins.items())
        and sha(review['visual_evidence_sha256']) and review['teacher_admission'] is False
        and review['training_admission'] is False,'INSTANCE_REVIEW_PIN')
    groups=review['instances']; rows=review['reviewed_native_pairs']
    _need(type(groups) is list and 0<len(groups)<=1024 and type(rows) is list
        and 0<len(rows)<=65536,'INSTANCE_REVIEW_DOMAIN')
    labels=np.full(len(ids),-1,np.int64)
    for k,g in enumerate(groups):
        _need(type(g) is dict and set(g)=={'instance_id','ranges','reason'}
            and type(g['instance_id']) is int and g['instance_id']==k
            and type(g['reason']) is str and bool(g['reason'].strip())
            and type(g['ranges']) is list and 0<len(g['ranges'])<=len(ids),'INSTANCE_GROUP')
        last=-1
        for r in g['ranges']:
            _need(type(r) is list and len(r)==2 and all(type(v) is int for v in r)
                and 0<=r[0]<r[1]<=int(ids[-1])+1 and r[0]>=last,'INSTANCE_RANGE')
            a,b=np.searchsorted(ids,r)
            _need(b-a==r[1]-r[0] and not (labels[a:b]>=0).any(),'INSTANCE_RANGE_SCOPE_OR_OVERLAP')
            labels[a:b]=k;last=r[1]
    _need(all(type(r) is list and len(r)==2 and all(type(v) is int for v in r)
        and 0<=r[0]<r[1]<=int(ids[-1]) for r in rows)
        and rows==sorted(rows) and len(set(map(tuple,rows)))==len(rows),'INSTANCE_PAIR_DOMAIN')
    native=np.asarray(rows,np.int64); pairs=np.searchsorted(ids,native).astype(np.int64)
    _need(np.all(pairs<len(ids)) and np.array_equal(ids[pairs],native)
        and np.all(labels[pairs]>=0),'INSTANCE_PAIR_UNKNOWN_OR_SCOPE')
    _need(np.array_equal(np.unique(labels[pairs]),np.arange(len(groups))),'INSTANCE_GROUP_UNSAMPLED')
    same=labels[pairs[:,0]]==labels[pairs[:,1]]
    identity=dict(schema='BUSTED.NativeTRSSLRInstanceBindingCandidate.v1',**pins,
        witness_sha256=s['witness_sha256'],review_sha256=expected_review_sha256,
        instance_ids_sha256=array_digest_v1(labels),reviewed_pairs_sha256=array_digest_v1(pairs),
        instance_known_count=int((labels>=0).sum()),positive_pair_count=int(same.sum()),
        negative_pair_count=int((~same).sum()),source_purpose=s['source_purpose'],
        instance_state='BOUND_CANDIDATE',physical_release_qualified=False,
        attachment_constraint_qualified=False,teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),instance_ids=labels,
        reviewed_pairs=pairs,teacher_admission=False,training_admission=False)


def verify_native_slr_instance_binding_candidate_v1(record,structural,review,*,expected_review_sha256,
        identity,expected_binding_sha256):
    _need(type(identity) is dict and digest_json(identity)==expected_binding_sha256,'INSTANCE_BINDING_PIN')
    actual=prepare_native_slr_instance_binding_candidate_v1(record,structural,review,
        expected_review_sha256=expected_review_sha256)
    _need(actual['identity']==identity and actual['binding_sha256']==expected_binding_sha256,'INSTANCE_BINDING_REPLAY')
    return actual
