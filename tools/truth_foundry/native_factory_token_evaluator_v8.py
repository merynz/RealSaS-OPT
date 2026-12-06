"""E05 TOKEN measurement on the existing frozen native address domain.

The native stationary replay is a prerequisite, not a token prediction.
Only the structural prefix is fixed. All SKIN_CODE payloads are generated
autoregressively by the deployed AXIS KV-cache. No source FSQ ID is fed to
generation. This measures the token transfer stage, not free AXIS structure
or image-conditioned mesh generation. No registry entries are written.
"""
from dataclasses import replace
import torch
from models.axis.rig_program_model_v6 import RigTokenKindV6
from models.rss_vnext.axis_branch_teacher_order_v1 import _events_from_sequence
from models.rss_vnext.axis_causal_kv_cache_v1 import AXISV6CausalKVCacheV1
from models.rss_vnext import native_material_training_v1 as n
from models.rss_vnext.hierarchical_skin_field_v1 import axis_joint_group_ids_v1
from models.rss_vnext.material_skin_metrics_v1 import surface_skin_metrics_v1
from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from models.rss_vnext.native_indexed_chain_deformation_v1 import native_rotation_probes_v1
from models.rss_vnext.axis_rollout_pose_fk_v1 import replay_rotation_actions_on_student_v1
from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_factory_capacity_v8 import measure_native_actor_capacity_v8


@torch.no_grad()
def emit_fixed_structure_skin_payload_v8(axis,memory,sequence):
    """Fixed reviewed structural events, free causal payload slots only."""
    sequence.validate(axis.config)
    if (axis.training or axis.config.skin_payload_only is not True
            or sequence.kind_ids.shape[0]!=1 or not bool(sequence.attention_mask.all())):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_PREFIX_DOMAIN")
    kinds=sequence.kind_ids[0]
    slots=torch.where(kinds==int(RigTokenKindV6.SKIN_CODE))[0]
    joint=torch.where(kinds==int(RigTokenKindV6.JOINT))[0]
    start=torch.where(kinds==int(RigTokenKindV6.SKIN_START))[0]
    if (not len(joint) or not len(slots) or len(start)!=1
            or int(start[0])+1!=int(slots[0]) or int(joint[-1])>=int(start[0])
            or not torch.equal(slots,torch.arange(int(slots[0]),int(slots[-1])+1,device=slots.device))
            or int(slots[-1])+2!=len(kinds) or int(kinds[-1])!=int(RigTokenKindV6.EOS)):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_SLOT_DOMAIN")
    payload=sequence.skin_code_ids.clone()
    payload[0,slots]=0
    # Even the event objects used by the emitter have no source payload.
    blank=replace(sequence,skin_code_ids=payload)
    events=_events_from_sequence(blank)
    cache=AXISV6CausalKVCacheV1(axis,memory)
    previous=None
    for i,event in enumerate(events[:-1]):
        if event.kind==RigTokenKindV6.SKIN_CODE:
            logits=previous["skin_code_logits"][0,-1].float()
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("FACTORY_TOKEN_EVALUATOR_NONFINITE_LOGITS")
            code=int(logits.argmax())
            payload[0,i]=code
            event=replace(event,skin_code_id=code)
        previous=cache.consume(event)
    return replace(blank,skin_code_ids=payload),slots


@torch.no_grad()
def _measure_emitted_payload_v8(model,teacher,replay,*,reference_xyz,source_pivots,
                                adapter,probe_seed):
    # Use the exact stationary native carrier, not source vertex coordinates
    # as decoder input. Source addresses enter only evaluation and fixed
    # structure. No predicted correspondence is inferred.
    w=teacher.source_face_witness
    out=replay["out"];memory=replay["memory"];order=replay["material_order"]
    sequence=replay["sequence"];parents=replay["parents"]
    emitted,slots=emit_fixed_structure_skin_payload_v8(model.axis,memory,sequence)
    ids=emitted.skin_code_ids[0,slots]
    j=len(parents);t=model.cfg.skin_tokens_per_joint
    if len(ids)!=j*t or not torch.equal(slots,replay["slots"]):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_PAYLOAD_COUNT")
    control=model.axis(memory,emitted,material_joint_order=order)
    logits=control["skin_code_logits"][0,slots-1]
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_NONFINITE_LOGITS")
    rescored=logits.argmax(-1)
    # A disagreement is measured, never replaced with rescored IDs.
    greedy_exact=bool(torch.equal(ids,rescored))
    pivots,pp=n.material_predicted_pivots_v1(emitted,model.axis.config,
        control["coord_logits"],canonical_adapter=adapter)
    if pp!=parents:
        raise ValueError("FACTORY_TOKEN_EVALUATOR_PARENT_DRIFT")
    jp=torch.where(emitted.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    context,normals,_=n._surface_context(model,out,w.faces)
    joints=control["hidden"][:,jp-1]
    groups=axis_joint_group_ids_v1(emitted)
    hard=model.mira.decode_discrete_skin_v1(context,out.xyz,joints,ids.reshape(1,j,t),
        vertex_normals=normals,joint_group_ids=groups[None],faces=w.faces,
        joint_xyz=pivots[None],joint_parents=torch.tensor(parents,device=pivots.device,dtype=torch.long)[None])
    # Deployed MIRA.forward consumes emitted IDs, not a new argmax. Give
    # only its geometry reader the same predicted hard JOINT coordinates.
    # AXIS hidden remains the native fixed-structure prefix, as in the
    # stationary stage. This is not a free structural rollout.
    coords=emitted.coord_indices.clone()
    coords[0,jp]=control["coord_logits"][0,jp-1].argmax(-1)
    geometry_sequence=replace(emitted,coord_indices=coords)
    live,valid,_=model.mira(context,out.xyz,control["hidden"],control["skin_code_logits"],
        geometry_sequence,vertex_normals=normals,faces=w.faces,
        use_emitted_skin_codes=True,canonical_adapter=adapter)
    if not bool(valid.all()) or live.shape!=hard.shape or not bool(torch.isfinite(live).all() and torch.isfinite(hard).all()):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_HARD_REPLAY_DOMAIN")
    replay_error=float((hard-live).abs().max())
    parity=bool(torch.allclose(hard,live,atol=1e-5,rtol=0.))
    mass=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)
    tv=float(surface_skin_metrics_v1(hard,teacher.native_skin[None],mass)["tv"])
    source_actions=native_rotation_probes_v1(source_pivots,parents,probe_seed)
    actions=replay_rotation_actions_on_student_v1(source_actions[0],source_pivots,pivots,parents)[None]
    truth=posed_lbs_from_joint_matrices(reference_xyz[None].float(),teacher.native_skin[None].float(),source_actions)
    posed=posed_lbs_from_joint_matrices(out.xyz.float(),hard.float(),actions)
    err=(posed.double()-truth.double()).square().sum(-1)
    rmse=float((err*mass[:,None].double()).sum(-1).mean().sqrt())
    return dict(measurements=dict(free_hard_skin_tv=tv,
        free_posed_surface_rmse_anatomical=rmse,
        emitted_fsq_payload_replay_exact=int(greedy_exact and parity)),
        emitted_code_ids_sha256=tensor_sha256_v1(ids),
        source_codec_token_match_fraction=float((ids==replay["codes"]).float().mean()),
        kv_full_greedy_match=greedy_exact,hard_decoder_max_abs_error=replay_error,
        hard_decoder_parity=parity,source_codec_skin_tv=float(replay["tv"]),
        status="MEASURED_NOT_ADMITTED" if greedy_exact and parity else "EMITTED_PAYLOAD_REPLAY_HOLD")


@torch.no_grad()
def evaluate_native_token_transfer_v8(*,model,teacher,sequence,manifest,registry,
        canonical,canonical_axis,max_replay_faces,max_steps_per_owner,probe_seed=0):
    if (any(m.training for m in model.modules())
        or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
        or type(probe_seed) is not int or probe_seed<0):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_V8_EVAL_REQUIRED")
    w=teacher.source_face_witness;skin=teacher.native_skin
    auth=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    xyz,pivots,_=canonical.admit(w,skin,**auth)
    derived=canonical_axis.admit(sequence,model.axis.config,canonical,w,skin,**auth)
    capacity=measure_native_actor_capacity_v8(vertices=xyz,faces=w.faces,skin=skin,
        surface_mass_vertices=w.vertices,sequence_events=int(derived.attention_mask[0].sum()),
        domain=model.tessa.material_domain,cfg=model.cfg,max_replay_faces=max_replay_faces,
        max_steps_per_owner=max_steps_per_owner)
    report=dict(schema="BUSTED.NativeTokenTransferMeasurement.v8.1",
        source_qualification_key=teacher.source_qualification_key,capacity=capacity,
        measurements=dict(free_hard_skin_tv=None,free_posed_surface_rmse_anatomical=None,
                          emitted_fsq_payload_replay_exact=None),
        axis_structure_teacher_forced=True,skin_payload_teacher_forced=False,
        pose_probes_authored=False,probe_seed=probe_seed,training_admission=False,
        stationary_receipt_minted=False)
    if not capacity["all_listed_bounds_satisfied"]:
        report["status"]="SOURCE_CAPACITY_HOLD";return report
    row=registry.get(teacher.source_qualification_key+":material_stationary_fsq")
    if row is None:
        report["status"]="STATIONARY_PARENT_MISSING";return report
    if (row.get("max_record_replay_faces")!=max_replay_faces
            or row.get("max_record_replay_steps_per_owner")!=max_steps_per_owner):
        raise ValueError("FACTORY_TOKEN_EVALUATOR_STATIONARY_BUDGET_DRIFT")
    # Preserve the existing exact native topology, bind and source-code
    # gate; no substitute receipt or relaxed evaluator-only acceptance.
    replay=n._stationary_material_replay_v1(model,teacher=teacher,sequence=sequence,
        manifest=manifest,registry=registry,canonical=canonical,canonical_axis=canonical_axis)
    report["stationary_parent_sha256"]=digest_json(replay["expected"])
    report.update(_measure_emitted_payload_v8(model,teacher,replay,reference_xyz=xyz,
        source_pivots=pivots,adapter=canonical_axis.adapter,probe_seed=probe_seed))
    return report
