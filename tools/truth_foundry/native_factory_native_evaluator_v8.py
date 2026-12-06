"""Actual canonical native free-reconstruction measurement, before FSQ admission.

Uses reviewed native inputs, NOT a synthetic stationary receipt. Native
encoder receives its own actor, but the count and oriented pointer decoder
receives no target slots/faces. Addressed skin/pose metrics require exact
free topology first. AXIS structure is teacher-forced here; hard pivots and
source-code FSQ reconstruction are predicted. This is NOT free AXIS emission,
image-conditioned flow or an independent evaluation attestation.
"""
import torch
from models.rss_vnext import native_material_training_v1 as n
from models.rss_vnext.material_record_replay_v1 import (
    replay_material_records_v1,canonical_oriented_record_faces_v1)
from models.rss_vnext.material_skin_metrics_v1 import surface_skin_metrics_v1
from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from models.rss_vnext.native_indexed_chain_deformation_v1 import native_rotation_probes_v1
from models.rss_vnext.axis_rollout_pose_fk_v1 import replay_rotation_actions_on_student_v1
from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices
from .native_factory_capacity_v8 import measure_native_actor_capacity_v8


@torch.no_grad()
def evaluate_native_reconstruction_v8(*,model,teacher,sequence,manifest,registry,
        canonical,canonical_axis,max_replay_faces,max_steps_per_owner,probe_seed=0,record_diagnostics=False):
    if any(m.training for m in model.modules()):
        raise ValueError("FACTORY_NATIVE_EVALUATOR_EVAL_MODEL_REQUIRED")
    if model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
        raise ValueError("FACTORY_NATIVE_EVALUATOR_V8_REQUIRED")
    if type(record_diagnostics) is not bool or type(probe_seed) is not int or probe_seed<0:
        raise ValueError("FACTORY_NATIVE_EVALUATOR_PROBE_SEED")
    w=teacher.source_face_witness;skin=teacher.native_skin
    authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    xyz,pivots,_=canonical.admit(w,skin,**authority)
    derived=canonical_axis.admit(sequence,model.axis.config,canonical,w,skin,**authority)
    domain=model.tessa.material_domain
    capacity=measure_native_actor_capacity_v8(vertices=xyz,faces=w.faces,skin=skin,
        surface_mass_vertices=w.vertices,sequence_events=int(derived.attention_mask[0].sum()),
        domain=domain,cfg=model.cfg,max_replay_faces=max_replay_faces,
        max_steps_per_owner=max_steps_per_owner)
    result=dict(schema="BUSTED.NativeFreeReconstructionMeasurement.v8.1",
        source_qualification_key=teacher.source_qualification_key,
        capacity=capacity,measurements=dict(free_oriented_topology_exact=None,
            free_position_rmse_anatomical=None,hard_source_skin_tv=None,posed_surface_rmse_anatomical=None),
        probe_seed=probe_seed,axis_structure_teacher_forced=True,pose_probes_authored=False,
        training_admission=False,stationary_receipt_minted=False)
    if not capacity["all_listed_bounds_satisfied"]:
        result["status"]="SOURCE_CAPACITY_HOLD";return result
    (z,targets),_,_,parents=n._encode(model,teacher,sequence,manifest,registry,canonical=canonical)
    opened,ah=domain.decode_native_records_v1(z)
    counts=opened.count_logits.argmax(-1)+1
    result.update(generated_vertex_count=int(counts.sum()),
        native_vertex_count=len(xyz),record_count=len(counts),
        exact_record_count_fraction=float((counts==targets.counts.to(counts.device)).float().mean()))
    if record_diagnostics:
        from .native_factory_record_diagnostic_v8 import measure_native_record_opening_v8
        result["record_diagnostics"]=measure_native_record_opening_v8(opened,domain.record_pointer,targets,
            max_faces=max_replay_faces,max_steps_per_owner=max_steps_per_owner,max_vertices=domain.vertex_cap)
    # Count failure remains measured rather than fabricating correspondence.
    if not torch.equal(counts.cpu(),targets.counts.cpu()):
        result["measurements"]["free_oriented_topology_exact"]=0
        result["status"]="FREE_COUNT_HOLD";return result
    try:
        replay=replay_material_records_v1(opened,domain.record_pointer,max_faces=max_replay_faces,
            max_steps_per_owner=max_steps_per_owner,max_vertices=domain.vertex_cap)
    except ValueError as exc:
        if str(exc) not in ("MATERIAL_RECORD_REPLAY_VERTEX_BUDGET_HOLD",
                            "MATERIAL_POINTER_OWNER_BUDGET_HOLD","MATERIAL_POINTER_FACE_BUDGET_HOLD"):raise
        result["status"]=str(exc);return result
    expected=canonical_oriented_record_faces_v1(targets.face_addresses.cpu(),len(xyz))
    exact=torch.equal(replay.faces.cpu(),expected)
    result["generated_face_count"]=len(replay.faces)
    result["measurements"]["free_oriented_topology_exact"]=int(exact)
    if not exact:result["status"]="FREE_FACE_HOLD";return result
    # Use the exact same actor address only AFTER equality. Do not create M*.
    out=domain.native_record_mechanics_view_v1(opened.realize(),ah,targets)
    mass=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)
    pos=(out.xyz[0].double()-xyz.double()).square().sum(-1)
    result["measurements"]["free_position_rmse_anatomical"]=float((mass[0].double()*pos).sum().sqrt())
    result["max_position_error_anatomical"]=float(pos.max().sqrt())
    order=tuple(range(out.articulation_h.shape[1]))
    control=model.axis(n._memory(model,out,w.faces),derived,material_joint_order=order)
    predicted,pp=n.material_predicted_pivots_v1(derived,model.axis.config,control["coord_logits"],
        canonical_adapter=canonical_axis.adapter)
    if pp!=parents:raise ValueError("FACTORY_NATIVE_EVALUATOR_PARENT_DRIFT")
    fit=n._native_material_fsq_fit_v1(model,out,derived,control,teacher,predicted,parents)
    hard=model.mira.decode_discrete_skin_v1(fit["context"],out.xyz,fit["joints"],fit["token_ids"],
        vertex_normals=fit["normals"],joint_group_ids=fit["groups"][None],
        faces=w.faces,joint_xyz=predicted[None],
        joint_parents=torch.tensor(parents,device=xyz.device,dtype=torch.long)[None])
    if not torch.allclose(hard,fit["skin"],atol=1e-5,rtol=0.):
        result["status"]="HARD_FSQ_REPLAY_DRIFT";return result
    result["measurements"]["hard_source_skin_tv"]=float(surface_skin_metrics_v1(hard,skin[None],mass)["tv"])
    source_actions=native_rotation_probes_v1(pivots,parents,probe_seed)
    actions=replay_rotation_actions_on_student_v1(source_actions[0],pivots,predicted,parents)[None]
    # Exact indexed LBS; three deterministic synthetic rotations, not legal DOF proof.
    truth=posed_lbs_from_joint_matrices(xyz[None].float(),skin[None].float(),source_actions)
    posed=posed_lbs_from_joint_matrices(out.xyz.float(),hard.float(),actions)
    err=(posed.double()-truth.double()).square().sum(-1)
    result["measurements"]["posed_surface_rmse_anatomical"]=float((err*mass[:,None].double()).sum(-1).mean().sqrt())
    result["status"]="MEASURED_NOT_ADMITTED"
    return result
