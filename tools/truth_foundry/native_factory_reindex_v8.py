"""N01 native relabeling court. Known same-actor permutations ONLY.

Reindex every associated vertex/face/corner/joint channel together, after
admission. No spatial matcher, no merging coincident rows, no new source
receipts. Changed record membership is itself a measured failure to preserve
that serialization; do not invent record correspondence in that case.
"""
from dataclasses import replace
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.material_record_replay_v1 import replay_material_records_v1
from .native_factory_record_diagnostic_v8 import measure_oriented_faces_v8


def _inverse(p):
    q=torch.empty_like(p);q[p]=torch.arange(len(p),device=p.device)
    return q


def _permutation(p,n,device):
    if (p.shape!=(n,) or p.dtype!=torch.long or p.device!=device
            or not torch.equal(p.sort().values,torch.arange(n,device=device))):
        raise ValueError("FACTORY_NATIVE_REINDEX_PERMUTATION_DOMAIN")
    return _inverse(p)


def reindex_native_payload_v8(payload,vertex_order,face_order,joint_order,corner_rotation):
    """Return ephemeral transformed tensors. Orders are new row -> old row."""
    w=payload["witness"];v=w.vertices;f=w.faces;j=payload["joint_xyz"]
    vi=_permutation(vertex_order,len(v),v.device);fi=_permutation(face_order,len(f),v.device)
    ji=_permutation(joint_order,len(j),v.device)
    if (corner_rotation.shape!=(len(f),) or corner_rotation.dtype!=torch.long
            or corner_rotation.device!=v.device or bool(((corner_rotation<0)|(corner_rotation>2)).any())):
        raise ValueError("FACTORY_NATIVE_REINDEX_CORNER_DOMAIN")
    corners=(torch.arange(3,device=v.device)[None]+corner_rotation[:,None])%3
    def sample(ids,bary):
        ids=fi[ids]
        return ids,bary.gather(1,corners[ids])
    ids,bary=sample(w.sample_face_ids,w.sample_barycentric)
    rep=w.incidence_vertex_representatives
    neww=replace(w,vertices=v[vertex_order],faces=vi[f[face_order]].gather(1,corners),
        face_layer_ids=w.face_layer_ids[face_order],face_component_ids=w.face_component_ids[face_order],
        sample_face_ids=ids,sample_barycentric=bary,
        incidence_vertex_representatives=None if rep is None else vi[rep[vertex_order]])
    appearance=payload.get("appearance")
    if appearance is not None:
        ids,bary=sample(appearance.face_ids,appearance.barycentric)
        appearance=replace(appearance,face_ids=ids,barycentric=bary)
    parents=payload["parents"][joint_order]
    parents=torch.where(parents<0,parents,ji[parents.clamp_min(0)])
    ctx=payload["bind_context"]
    return dict(payload,witness=neww,xyz=payload["xyz"][vertex_order],
        skin=payload["skin"][vertex_order][:,joint_order],joint_xyz=j[joint_order],
        parents=parents,role_ids=payload["role_ids"][joint_order],frames=payload["frames"][joint_order],
        dof=payload["dof"][joint_order],appearance=appearance,
        bind_context=None if ctx is None else (ctx[0][vertex_order],ctx[1][joint_order]))


def _records(targets,old_ids):
    rows=old_ids[targets.raw_vertex_ids].cpu().tolist();offsets=targets.record_offsets.cpu().tolist()
    return [tuple(rows[a:b]) for a,b in zip(offsets,offsets[1:])]


def _error(a,b):
    if a.shape!=b.shape:raise ValueError("FACTORY_NATIVE_REINDEX_COMPARISON_DOMAIN")
    x=(a.double()-b.double()).abs()
    return dict(rmse=float(x.square().mean().sqrt()),max_abs=float(x.max()))


def _face_metrics(domain,opened,targets,*,max_faces,max_steps_per_owner,chunk):
    if not torch.equal(opened.count_logits.argmax(-1)+1,targets.counts):
        return dict(status="FREE_COUNT_HOLD",faces=None)
    try:
        replay=replay_material_records_v1(opened,domain.record_pointer,max_faces=max_faces,
            max_steps_per_owner=max_steps_per_owner,max_vertices=domain.vertex_cap,chunk=chunk)
    except ValueError as exc:
        if str(exc) not in ("MATERIAL_POINTER_OWNER_BUDGET_HOLD","MATERIAL_POINTER_FACE_BUDGET_HOLD",
            "MATERIAL_RECORD_REPLAY_VERTEX_BUDGET_HOLD"):raise
        return dict(status=str(exc),faces=None)
    return dict(status="MEASURED",faces=measure_oriented_faces_v8(replay.faces,targets))


@torch.no_grad()
def measure_native_reindex_payload_v8(domain,payload,*,seed,draws=4,max_faces,max_steps_per_owner,chunk=512):
    if (domain.training or any(m.training for m in domain.modules())
            or type(seed) is not int or not 0<=seed<2**63 or type(draws) is not int or not 1<=draws<=16):
        raise ValueError("FACTORY_NATIVE_REINDEX_DOMAIN")
    w=payload["witness"];v=w.vertices;f=w.faces;j=payload["joint_xyz"]
    gen=torch.Generator(device=v.device).manual_seed(seed)
    base,targets=domain._encode_record_payload_v1(**payload)
    opened,ah=domain.decode_native_records_v1(base)
    ident=torch.arange(len(v),device=v.device)
    rows=_records(targets,ident)
    base_map={tuple(sorted(r)):i for i,r in enumerate(rows)}
    # Oracle counts permit native address comparison even if free counts fail.
    # They do not qualify generated geometry or invent source correspondence.
    base_xyz=opened.realize(targets.counts).xyz[targets.raw_to_flat]
    base_count_error=int((opened.count_logits.argmax(-1)+1-targets.counts).abs().sum())
    base_face=_face_metrics(domain,opened,targets,max_faces=max_faces,max_steps_per_owner=max_steps_per_owner,chunk=chunk)
    results=[]
    for i in range(draws):
        vp=torch.randperm(len(v),generator=gen,device=v.device)
        fp=torch.randperm(len(f),generator=gen,device=v.device)
        jp=torch.randperm(len(j),generator=gen,device=v.device)
        rot=torch.randint(0,3,(len(f),),generator=gen,device=v.device)
        p=reindex_native_payload_v8(payload,vp,fp,jp,rot)
        z,t=domain._encode_record_payload_v1(**p)
        o,a=domain.decode_native_records_v1(z)
        rec=_records(t,vp);keys=[tuple(sorted(r)) for r in rec]
        matches=[(base_map[k],idx) for idx,k in enumerate(keys) if k in base_map]
        matched=sum(len(rec[b]) for _,b in matches)
        exact=len(matches)==len(rows)==len(rec)
        slot_changes=sum(sum(x!=y for x,y in zip(rows[a],rec[b])) for a,b in matches)
        r=dict(draw=i,vertex_order_sha256=tensor_pin_v1(vp),face_order_sha256=tensor_pin_v1(fp),
            joint_order_sha256=tensor_pin_v1(jp),corner_rotation_sha256=tensor_pin_v1(rot),
            record_count=len(rec),same_record_membership=exact,
            matched_record_count=len(matches),matched_vertex_count=matched,
            slot_order_changed_vertices=slot_changes,
            record_latent_error=None,record_count_logit_error=None,
            articulation_latent_error=_error(base.articulation,z.articulation[:,_inverse(jp)]),
            decoded_articulation_error=_error(ah,a[:,_inverse(jp)]),
            oracle_count_xyz_error_anatomical=_error(base_xyz,o.realize(t.counts).xyz[t.raw_to_flat][_inverse(vp)]),
            free_count_absolute_slot_error=int((o.count_logits.argmax(-1)+1-t.counts).abs().sum()),
            free_pointer=_face_metrics(domain,o,t,max_faces=max_faces,max_steps_per_owner=max_steps_per_owner,chunk=chunk))
        if exact:
            idx=torch.empty(len(rows),device=v.device,dtype=torch.long)
            for a,b in matches:idx[a]=b
            r["record_latent_error"]=_error(base.surface.codes,z.surface.codes[idx])
            r["record_count_logit_error"]=_error(opened.count_logits,o.count_logits[idx])
        results.append(r)
    return dict(schema="BUSTED.NativeReindexMeasurement.v8.1",seed=seed,source_vertices=len(v),
        source_faces=len(f),source_joints=len(j),base_records=len(rows),
        base_free_count_absolute_slot_error=base_count_error,base_free_pointer=base_face,
        same_actor_permutation_only=True,oracle_count_xyz_teacher_forced=True,
        raw_index_tie_break_retained=True,source_receipts_minted=False,training_admission=False,
        draws=results)


@torch.no_grad()
def evaluate_native_reindex_v8(*,model,teacher,sequence,manifest,registry,canonical,
        seed,draws=4,max_faces,max_steps_per_owner,chunk=512):
    """Use original admitted payload, never admit the relabeled witness."""
    from models.rss_vnext.native_material_training_v1 import _admit
    from models.rss_vnext.native_material_appearance_v1 import admit_native_material_appearance_v1
    from models.rss_vnext.training_phase_handoff_v1 import _model_state_digest
    if (any(m.training for m in model.modules()) or
            model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or canonical.native_joint_order_sha256!=teacher.native_skin_joint_order_sha256):
        raise ValueError("FACTORY_NATIVE_REINDEX_MODEL_DOMAIN")
    _,_,parents,roles,_,dof=_admit(model,teacher,sequence,manifest,registry)
    w=teacher.source_face_witness;skin=teacher.native_skin
    authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    xyz,joints,frames=canonical.admit(w,skin,**authority)
    b,bj,br=canonical.bind_evaluation(w,skin,**authority)
    domain=model.tessa.material_domain
    before=_model_state_digest(dict(model.state_dict()))
    ctx=domain.record_bind_relation.encode_context(xyz,joints,b,bj,br)
    payload=dict(witness=w,xyz=xyz,skin=skin,joint_xyz=joints,
        parents=torch.tensor(parents,device=xyz.device,dtype=torch.long),role_ids=roles,
        frames=frames,dof=dof,appearance=admit_native_material_appearance_v1(teacher,manifest,registry),
        bind_context=ctx)
    r=measure_native_reindex_payload_v8(domain,payload,seed=seed,draws=draws,
        max_faces=max_faces,max_steps_per_owner=max_steps_per_owner,chunk=chunk)
    if _model_state_digest(dict(model.state_dict()))!=before:raise RuntimeError("FACTORY_NATIVE_REINDEX_MODEL_MUTATION")
    r.update(source_qualification_key=teacher.source_qualification_key,
        source_witness_sha256=w.receipt_sha256(),dataset_manifest_sha256=manifest,model_state_sha256=before)
    return dict(r,report_sha256=digest_json(r))
