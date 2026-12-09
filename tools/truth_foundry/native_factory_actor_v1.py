"""One actor-local Factory execution path for the current V8 consumers.

Prepare produces candidates only, using externally evaluated posed vertices.
Binding consumes independently admitted receipts; neither function writes a
registry, starts an optimizer, or invokes a generated image as source truth.
Stage A/B can be bound independently of optional mechanics channels.
"""
from __future__ import annotations
from dataclasses import fields
from collections.abc import Mapping
import torch

from .native_reference_role_program_v1 import compile_reviewed_reference_pose_v1,derive_reviewed_axis_role_subset_v8
from .native_reference_geometry_candidate_v1 import build_native_reference_geometry_candidate_v1
from .native_reference_render_geometry_v1 import build_reference_render_geometry_candidate_v1
from .native_mechanical_teacher_binding_v1 import bind_reviewed_native_mechanics_v1
from models.rss_vnext.native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import BODY_V2
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA = "BUSTED.NativeFactoryActorCandidate.v1"


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def _matches(row, expected, reason):
    if not isinstance(row, Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError(reason)


@torch.no_grad()
def derive_factory_canonical_axis_v1(*, canonical, canonical_axis, teacher, sequence, axis_config):
    """F11 uses the existing coordinate owner, not an independently rounded rig."""
    if (not isinstance(canonical_axis,NativeCanonicalAXISPayloadV1)
            or canonical.native_joint_order_sha256!=teacher.native_skin_joint_order_sha256):
        raise ValueError("FACTORY_ACTOR_CANONICAL_AXIS_ADDRESS")
    xyz,joints,frames=canonical.evaluate(teacher.source_face_witness,teacher.native_skin)
    canonical_axis.adapter.require_support(xyz)
    return canonical_axis._derive(sequence,axis_config,joints,frames)



@torch.no_grad()
def prepare_factory_structural_axis_candidate_v8(*, canonical, witness, native_skin,
        parent_ids, palette_node_ids, axis_nodes, axis_role_nodes, adapter,
        axis_config, tokens_per_joint):
    """F11 bootstrap on existing F07 geometry; no control/DOF invention.

    Caller must supply the explicit reviewed causal role subset (not merely
    calibration landmarks). This is a candidate, not a source review. A
    complete grammar sequence does NOT mean complete source mechanics.
    The existing raw teacher/actor binding rechecks graph, CSR, geometry,
    role mapping, and independently reviewed source authority.
    """
    import numpy as np
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6, RigProgramEventV6 as E, RigTokenKindV6 as K,
        AXISRigProgramGrammarV6Product, RigGrammarStateV6, RigSectionV6)
    from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
    from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import ROLE_PARENTS_V2
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    from .native_palette_graph_v8 import project_native_palette_graph_v8
    from .native_reference_render_plan_v1 import array_digest_v1
    if (not isinstance(canonical,NativeCanonicalRecordGeometryV1)
            or not _sha(canonical.reference_program_sha256)
            or type(tokens_per_joint) is not int or tokens_per_joint<1
            or native_skin.device.type!="cpu"):
        raise ValueError("FACTORY_AXIS_STRUCTURAL_INPUT_DOMAIN")
    graph=project_native_palette_graph_v8(parent_ids,palette_node_ids,axis_nodes)
    nodes=graph["axis_nodes"];parents=graph["axis_parents"];j=len(nodes)
    if (canonical.native_joint_order_sha256!=digest_json(nodes)
            or native_skin.shape!=(len(witness.vertices),j)
            or canonical.posed_global.shape!=(j,4,4)):
        raise ValueError("FACTORY_AXIS_STRUCTURAL_ADDRESS_DRIFT")
    if (j>axis_config.max_pointer_entities or
            j*(2+tokens_per_joint)+8>axis_config.max_sequence_length):
        raise ValueError("FACTORY_AXIS_STRUCTURAL_CAPACITY_HOLD")
    if (not isinstance(axis_role_nodes,(list,tuple))
            or len(axis_role_nodes)!=len(ROLE_PARENTS_V2)
            or any(n is not None and (type(n) is not int or n not in nodes) for n in axis_role_nodes)
            or len(set(n for n in axis_role_nodes if n is not None))
                !=sum(n is not None for n in axis_role_nodes)):
        raise ValueError("FACTORY_AXIS_STRUCTURAL_ROLE_DOMAIN")
    role_by_node={n:i for i,n in enumerate(axis_role_nodes) if n is not None}
    roles=[role_by_node.get(n,-1) for n in nodes]
    if role_by_node and axis_role_nodes[0] is None:
        raise ValueError("FACTORY_AXIS_STRUCTURAL_PELVIS_HOLD")
    if any(r>=axis_config.max_pointer_entities for r in roles):
        raise ValueError("FACTORY_AXIS_STRUCTURAL_CAPACITY_HOLD")
    source_body_path_mask_v2(joint_parents=torch.tensor(parents,dtype=torch.long),
        joint_roles=torch.tensor(roles,dtype=torch.long),role_parents=ROLE_PARENTS_V2,
        allow_forest=axis_config.allow_deform_forest)
    xyz,joints,frames=canonical.evaluate(witness,native_skin)
    adapter.require_support(xyz)
    events=[E(K.BOS)]
    events.extend(E(K.JOINT,pointer_a=p,pointer_b=r) for p,r in zip(parents,roles))
    events.append(E(K.FRAMES_START))
    events.extend(E(K.FRAME,pointer_a=i) for i in range(j))
    events.extend(E(k) for k in (K.CONTROLS_START,K.CHAINS_START,K.CONSTRAINTS_START,
                                K.ANCHORS_START,K.SKIN_START))
    events.extend(E(K.SKIN_CODE,skin_code_id=0) for _ in range(j*tokens_per_joint))
    events.append(E(K.EOS))
    state=RigGrammarStateV6()
    for event in events:
        state=AXISRigProgramGrammarV6Product.advance(state,event.kind,tokens_per_joint=tokens_per_joint)
    if state.section!=RigSectionV6.DONE:
        raise ValueError("FACTORY_AXIS_STRUCTURAL_GRAMMAR_HOLD")
    skeleton=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    from models.rss_vnext.native_canonical_axis_v1 import STRUCTURAL_MECHANICS_SCOPE
    payload=NativeCanonicalAXISPayloadV1(adapter,torch.empty(0,3),torch.empty(0,3),torch.empty(0,4),
        source_mechanics_scope=STRUCTURAL_MECHANICS_SCOPE)
    sequence=payload._derive(skeleton,axis_config,joints,frames)
    sequence.validate(axis_config)
    identity=dict(schema="BUSTED.NativeStructuralAXISCandidate.v8",
        source_asset_sha256=witness.source_asset_sha256,
        source_witness_sha256=witness.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(native_skin),
        native_joint_order_sha256=canonical.native_joint_order_sha256,
        reference_program_sha256=canonical.reference_program_sha256,
        reference_world_sha256=tensor_sha256_v1(canonical.posed_global),
        inverse_bind_sha256=tensor_sha256_v1(canonical.inverse_bind),
        source_parent_ids_sha256=array_digest_v1(np.asarray(parent_ids)),
        source_palette_sha256=array_digest_v1(np.asarray(palette_node_ids)),
        axis_nodes=nodes,axis_parents=parents,axis_role_nodes=list(axis_role_nodes),
        adapter_sha256=adapter.sha256(),axis_config_sha256=digest_json(axis_config.to_dict()),
        source_mechanics_scope=STRUCTURAL_MECHANICS_SCOPE,
        tokens_per_joint=tokens_per_joint,
        axis_sequence_sha256=axis_teacher_sequence_sha256_v6(sequence),
        unknown_sections=["CONTROL","CHAIN","CONSTRAINT","ANCHOR","DOF","SKIN_CODE"],
        role_label_policy="POSITIVE_MAPPINGS_ONLY")
    return dict(identity=identity,candidate_sha256=digest_json(identity),
        sequence=sequence,canonical_axis=payload,graph=graph,
        supervision=dict(control_intervention_qualified=False,control_absence_qualified=False,
            structural_chains_qualified=False,chain_absence_qualified=False,
            frame_dof_qualified=False,mechanical_part_graph_qualified=False,
            skin_codes_qualified=False),teacher_admission=False)



@torch.no_grad()
def prepare_factory_structural_source_teacher_v8(*,raw_candidate,axis_nodes,axis_config,
        tokens_per_joint,source_key,carrier_layer_ids,carrier_component_ids,
        carrier_layer_namespace_sha256,sample_face_ids,sample_barycentric,sample_mask,
        independent_default_world,independent_default_xyz,independent_evaluator_sha256,
        role_review,adapter,independent_reference_full_world=None,
        independent_reference_xyz=None,independent_reference_evaluator_sha256=None):
    """Raw source -> F07 -> F11 -> existing raw teacher, candidate only.

    This zero-edit route selects the independently evaluated source default
    (or authored bind/rest if it passes the bind action court). No alternate
    pose, frame gauge, role labels, carrier partition or F00 review is invented.
    For subsequent full actor preparation use the existing raw-source owner.
    """
    import numpy as np
    from .native_source_scene_v8 import (_prepare_native_source_payload_v8,
        _finish_native_source_teacher_v8,bind_native_source_scene_v8,replay_raw_actor_parents_v8)
    from .native_reference_selection_v8 import native_reference_selection_fields_v8
    if role_review.get("native_reference_selection") is None:
        raise ValueError("FACTORY_AXIS_STRUCTURAL_NATIVE_SELECTION_REQUIRED")
    payload=_prepare_native_source_payload_v8(raw_candidate,axis_nodes=axis_nodes,
        carrier_layer_ids=carrier_layer_ids,carrier_component_ids=carrier_component_ids,
        carrier_layer_namespace_sha256=carrier_layer_namespace_sha256,
        sample_face_ids=sample_face_ids,sample_barycentric=sample_barycentric,sample_mask=sample_mask)
    scene_binding=bind_native_source_scene_v8(raw_candidate,
        independent_default_world=independent_default_world,
        independent_default_xyz=independent_default_xyz,
        independent_evaluator_sha256=independent_evaluator_sha256)
    graph=payload["graph"];nodes=graph["axis_nodes"]
    scene=dict(scene_binding["scene"],palette_node_ids=nodes)
    pose=compile_reviewed_reference_pose_v1(scene=scene,**role_review)
    subset=derive_reviewed_axis_role_subset_v8(scene,role_review["role_nodes"],
        role_review.get("calibration_only_review"))
    w=payload["witness"];skin=payload["skin"]
    derived=pose["review"]["native_reference_selection"]["state_kind"]=="SOURCE_DERIVED_REVIEWED_REFERENCE"
    if derived:
        if independent_reference_full_world is None or independent_reference_xyz is None or not _sha(independent_reference_evaluator_sha256):
            raise ValueError("FACTORY_REFERENCE_DERIVED_INDEPENDENT_EVALUATOR_REQUIRED")
        full=np.asarray(independent_reference_full_world,dtype=np.float64)
        if full.shape!=scene["independent_default_world"].shape:
            raise ValueError("FACTORY_REFERENCE_DERIVED_FULL_WORLD_HOLD")
        independent_world=torch.from_numpy(np.ascontiguousarray(full[nodes]))
        independent_xyz=torch.from_numpy(np.ascontiguousarray(independent_reference_xyz,dtype=np.float64))
    else:
        if any(x is not None for x in (independent_reference_full_world,independent_reference_xyz,independent_reference_evaluator_sha256)):
            raise ValueError("FACTORY_REFERENCE_FOREIGN_DERIVED_EVIDENCE")
        independent_world=torch.from_numpy(np.ascontiguousarray(scene["independent_default_world"][nodes]))
        independent_xyz=torch.from_numpy(np.ascontiguousarray(scene_binding["independent_default_xyz"]))
    ib=torch.from_numpy(payload["inverse_bind_axis"])
    canonical,report=build_native_reference_geometry_candidate_v1(
        scene_program_inputs=pose["scene_program_inputs"],frame=pose["frame"],
        witness=w,native_skin=skin,inverse_bind=ib,native_skin_node_ids=nodes,
        native_joint_order_sha256=digest_json(nodes),independent_reference_world=independent_world,
        independent_reference_xyz=independent_xyz,
        independent_reference_full_world=independent_reference_full_world,
        independent_reference_evaluator_sha256=independent_reference_evaluator_sha256)
    selection,diagnostic=native_reference_selection_fields_v8(
        pose["review"]["native_reference_selection"],pose["replay"]["program"],
        independent_world.numpy(),ib.numpy())
    a=raw_candidate["arrays"]
    structural=prepare_factory_structural_axis_candidate_v8(canonical=canonical,witness=w,
        native_skin=skin,parent_ids=a["parent_ids"],palette_node_ids=a["palette_node_ids"],
        axis_nodes=nodes,axis_role_nodes=subset["axis_role_nodes"],adapter=adapter,
        axis_config=axis_config,tokens_per_joint=tokens_per_joint)
    teacher=_finish_native_source_teacher_v8(payload,sequence=structural["sequence"],
        axis_config=axis_config,source_key=source_key)
    # Reopen the actual raw arrays, source graph, CSR and independent state
    # through the pre-existing raw actor boundary, not a new review registry.
    replay=replay_raw_actor_parents_v8(raw_candidate,teacher,scene_binding)
    identity=dict(schema="BUSTED.NativeStructuralSourceTeacherCandidate.v8",
        raw_source_candidate_sha256=raw_candidate["candidate_sha256"],
        raw_teacher_candidate_sha256=teacher["candidate_sha256"],
        structural_axis_candidate_sha256=structural["candidate_sha256"],
        native_reference_selection=selection,
        independent_evaluator_sha256=independent_evaluator_sha256,
        independent_source_replay=replay)
    if derived:
        from .native_reference_render_plan_v1 import array_digest_v1
        identity["independent_derived_reference"]=dict(report["independent_derived_reference"],
            xyz_sha256=array_digest_v1(independent_xyz.numpy()))
    return dict(identity=identity,candidate_sha256=digest_json(identity),
        teacher_candidate=teacher,structural_axis=structural,scene_binding=scene_binding,
        canonical=canonical,pose=pose,geometry_report=report,selection_diagnostic=diagnostic,
        independent_reference_world=independent_world,
        independent_reference_xyz=independent_xyz,reference_world_node_ids=nodes,
        independent_reference_full_world=None if not derived else full.copy(),
        independent_reference_evaluator_sha256=independent_reference_evaluator_sha256,
        teacher_admission=False)


@torch.no_grad()
def prepare_native_factory_actor_v1(*, teacher, sequence, axis_config, manifest,
        scene, role_review, mechanical_review, independent_reference_world,
        independent_reference_xyz, reference_world_node_ids, inverse_bind, inverse_bind_node_ids,
        canonical_axis, render_inputs=None, independent_reference_full_world=None,
        independent_reference_evaluator_sha256=None):
    """F01/F07 -> F08/F09 -> F11 -> optional F05 job, on the same actor.

    The independent evaluator supplies reference vertices and palette worlds.
    This entry does not run Blender or infer unknown review decisions.
    The optional render_inputs are the native corner/material arrays and
    reviewed membership/camera policy accepted by the existing F05 producer.
    """
    if not _sha(manifest):
        raise ValueError("FACTORY_ACTOR_MANIFEST")
    witness=teacher.source_face_witness
    asset=witness.source_asset_sha256
    selection=role_review.get("native_reference_selection")
    subset=derive_reviewed_axis_role_subset_v8(scene,role_review["role_nodes"],role_review.get("calibration_only_review"))
    if subset["calibration_only_review"]:
        if render_inputs is not None and selection is None:
            raise ValueError("FACTORY_ACTOR_PARTIAL_REFERENCE_RENDER_HOLD")
        if any(row[0] in subset["anatomical_body_path"] for row in mechanical_review["auxiliary_review"]):
            raise ValueError("FACTORY_ACTOR_CALIBRATION_ONLY_AUX_OWNERSHIP_HOLD")
        # Do not convert excluded body landmark nodes into AUX morphology.
        withheld_nodes={r["node"] for r in subset["calibration_only_review"]}
        if any(row[0] in withheld_nodes and row[1] not in BODY_V2
                for row in (mechanical_review.get("joint_morphology_review") or ())):
            raise ValueError("FACTORY_ACTOR_CALIBRATION_ONLY_MORPHOLOGY_HOLD")
    if (scene.get("source_asset_sha256")!=asset
            or tuple(scene.get("palette_node_ids",()))!=tuple(mechanical_review["source_palette"])
            or tuple(subset["axis_role_nodes"])!=tuple(mechanical_review["role_nodes"])
            or tuple(reference_world_node_ids)!=tuple(mechanical_review["axis_nodes"])
            or tuple(inverse_bind_node_ids)!=tuple(reference_world_node_ids)):
        raise ValueError("FACTORY_ACTOR_SOURCE_ADDRESS_DRIFT")
    # F08 verifies the exact palette permutation and independent native CSR.
    mechanics=bind_reviewed_native_mechanics_v1(teacher=teacher,sequence=sequence,
        axis_config=axis_config,manifest=manifest,**mechanical_review)
    teacher=mechanics["teacher"]
    # The scene graph is unchanged; select the *explicitly checked* AXIS
    # palette order for the following LBS program. Source order remains
    # recorded by the F08 review and is never silently assumed.
    axis_scene=dict(scene,palette_node_ids=list(reference_world_node_ids))
    pose=compile_reviewed_reference_pose_v1(scene=axis_scene,**role_review)
    canonical,pose_report=build_native_reference_geometry_candidate_v1(
        scene_program_inputs=pose["scene_program_inputs"],frame=pose["frame"],
        witness=witness,native_skin=teacher.native_skin,inverse_bind=inverse_bind,
        native_skin_node_ids=list(reference_world_node_ids),
        native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        independent_reference_world=independent_reference_world,
        independent_reference_xyz=independent_reference_xyz,
        independent_reference_full_world=independent_reference_full_world,
        independent_reference_evaluator_sha256=independent_reference_evaluator_sha256)
    derived=derive_factory_canonical_axis_v1(canonical=canonical,canonical_axis=canonical_axis,
        teacher=teacher,sequence=sequence,axis_config=axis_config)
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    selection_fields=None
    if selection is not None:
        from .native_reference_selection_v8 import native_reference_selection_fields_v8
        selection_fields,selection_diagnostic=native_reference_selection_fields_v8(
            pose["review"]["native_reference_selection"],pose["replay"]["program"],
            canonical.posed_global.detach().double().cpu().numpy(),
            canonical.inverse_bind.detach().double().cpu().numpy())
        pose_report["native_reference_selection_diagnostic"]=selection_diagnostic
    render=None
    if render_inputs is not None:
        if "native_reference_selection" in render_inputs:
            raise ValueError("FACTORY_ACTOR_EXTERNAL_RENDER_SELECTION_HOLD")
        render=build_reference_render_geometry_candidate_v1(
            geometry=canonical,witness=witness,skin=teacher.native_skin,
            native_reference_selection=selection_fields,**render_inputs)
    from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
    topology=measure_material_static_carrier_v1(witness.faces,len(witness.vertices))
    identity=dict(schema=SCHEMA,dataset_manifest_sha256=manifest,
        source_static_topology=topology,
        reference_surface_distortion_identity_sha256=pose_report["surface_distortion"]["identity_sha256"],
        source_asset_sha256=asset,source_qualification_key=teacher.source_qualification_key,
        source_witness_sha256=witness.receipt_sha256(),
        mechanical_review_sha256=mechanics["review_sha256"],
        axis_node_order_sha256=digest_json(list(reference_world_node_ids)),
        reference_program_sha256=canonical.reference_program_sha256,
        canonical_axis_sequence_sha256=axis_teacher_sequence_sha256_v6(derived),
        canonical_geometry_fields=canonical.receipt_fields(witness,teacher.native_skin,
            manifest=manifest,source_key=teacher.source_qualification_key),
        canonical_axis_fields=canonical_axis.receipt_fields(sequence,axis_config,canonical,
            witness,teacher.native_skin,manifest=manifest,source_key=teacher.source_qualification_key),
        semantic_receipt_candidate_fields=mechanics["semantic_receipt_candidate_fields"],
        auxiliary_receipt_candidate_fields=mechanics["auxiliary_receipt_candidate_fields"],
        render_plan_sha256=None if render is None else render[0]["base_sha256"])
    if selection_fields is not None:
        identity["native_reference_selection"]=selection_fields
    if "independent_derived_reference" in pose_report:
        from .native_reference_render_plan_v1 import array_digest_v1
        identity["independent_derived_reference"]=dict(pose_report["independent_derived_reference"],
            xyz_sha256=array_digest_v1(canonical.observed_reference_xyz.detach().cpu().numpy()))
    if "scale_edge_review" in pose["review"]:
        identity["canonical_scale_review_sha256"]=digest_json(pose["review"]["scale_edge_review"])
    if subset["calibration_only_review"]:
        identity["partial_reference_role_review_sha256"]=digest_json(pose["review"])
        identity["reference_scope"]=pose["review"]["reference_scope"]
    functions=mechanics.get("joint_function_targets")
    if functions is not None:
        identity["joint_function_receipt_candidate_fields"]=functions.receipt_fields(
            teacher,sequence,manifest=manifest)
    morphology=mechanics.get("joint_morphology_targets")
    if morphology is not None:
        identity["joint_morphology_receipt_candidate_fields"]=morphology.receipt_fields(
            teacher,sequence,manifest=manifest)
    face_review=mechanical_review.get("face_region_candidate")
    if face_review is not None:
        identity["face_semantic_candidate_sha256"]=face_review["candidate_sha256"]
    # receipt_fields may include qualification-required fields; they describe
    # what an external authority must verify, not assertions by this writer.
    return dict(identity=identity,candidate_sha256=digest_json(identity),
        teacher=teacher,sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        auxiliary_joint_owner_fields=mechanics["auxiliary_joint_owner_fields"],
        joint_function_targets=functions,joint_morphology_targets=morphology,
        face_semantic_candidate=face_review,
        semantic_receipt_candidate_fields=mechanics["semantic_receipt_candidate_fields"],
        auxiliary_receipt_candidate_fields=mechanics["auxiliary_receipt_candidate_fields"],
        pose=pose,mechanics=mechanics,render=render,reference_geometry_report=pose_report,
        independent_reference_full_world=None if independent_reference_full_world is None else
            __import__("numpy").asarray(independent_reference_full_world,dtype="float64").copy(),
        independent_reference_evaluator_sha256=independent_reference_evaluator_sha256,
        teacher_admission=False)


def bind_factory_native_reconstruction_v1(*, model,candidate,manifest,registry,evaluation=False):
    """Produce kwargs for native_material_objective_v1, without training.

    The external material row must bind the joined candidate, in addition
    to the existing independently admitted per-channel model receipts.
    """
    from models.rss_vnext.native_material_training_v1 import _admit
    from models.rss_vnext.native_material_appearance_v1 import admit_native_material_appearance_v1
    from models.rss_vnext.native_indexed_semantic_part_v1 import SEMANTIC_ADMISSION
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6,source_surface_tensor_sha256
    ident=candidate["identity"]
    if (ident.get("schema")!=SCHEMA or ident.get("dataset_manifest_sha256")!=manifest
            or candidate.get("candidate_sha256")!=digest_json(ident)
            or candidate.get("teacher_admission") is not False):
        raise ValueError("FACTORY_ACTOR_CANDIDATE_IDENTITY")
    from models.rss_vnext.native_factory_source_use_v8 import (
        require_raw_factory_actor_use_v8,require_native_objective_source_v8)
    require_raw_factory_actor_use_v8(ident,candidate_sha256=candidate["candidate_sha256"],
        registry=registry,evaluation=evaluation)
    if evaluation:
        if (any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters())
                or torch.is_grad_enabled()):
            raise ValueError("FACTORY_ACTOR_EVALUATION_FROZEN_REQUIRED")
    else:
        require_native_objective_source_v8(candidate["teacher"],registry)
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import uses_factorized_joint_functions_v8
    if uses_factorized_joint_functions_v8(model.cfg):
        # New expanded V8 standardization requires an explicit selected
        # chord review. Historical candidates retain their original ABI.
        pose=candidate.get("pose",{});review=pose.get("review",{})
        replay=pose.get("replay",{});program=replay.get("program",{})
        rows=review.get("scale_edge_review")
        if (not isinstance(rows,list) or not rows
            or ident.get("canonical_scale_review_sha256")!=digest_json(rows)
            or program.get("review_sha256")!=digest_json(review)
            or replay.get("program_sha256")!=ident.get("reference_program_sha256")
            or digest_json(program)!=ident.get("reference_program_sha256")):
            raise ValueError("FACTORY_ACTOR_CANONICAL_SCALE_REVIEW_HOLD")
    teacher=candidate["teacher"];sequence=candidate["sequence"]
    canonical=candidate["canonical"];axis=candidate["canonical_axis"]
    witness=teacher.source_face_witness;skin=teacher.native_skin;key=teacher.source_qualification_key
    authority=dict(manifest=manifest,source_key=key,registry=registry)
    _matches(ident,dict(source_asset_sha256=witness.source_asset_sha256,
        source_qualification_key=key,source_witness_sha256=witness.receipt_sha256(),
        reference_program_sha256=canonical.reference_program_sha256,
        semantic_receipt_candidate_fields=candidate["semantic_receipt_candidate_fields"],
        auxiliary_receipt_candidate_fields=candidate["auxiliary_receipt_candidate_fields"],
        canonical_geometry_fields=canonical.receipt_fields(witness,skin,manifest=manifest,source_key=key),
        canonical_axis_fields=axis.receipt_fields(sequence,model.axis.config,canonical,witness,skin,
            manifest=manifest,source_key=key)), "FACTORY_ACTOR_NATIVE_IDENTITY_DRIFT")
    _matches(registry.get(key+":material_codec"),dict(
        factory_actor_candidate_sha256=candidate["candidate_sha256"],
        factory_mechanical_review_sha256=ident["mechanical_review_sha256"],
        factory_axis_node_order_sha256=ident["axis_node_order_sha256"]),
        "FACTORY_ACTOR_EXTERNAL_JOIN_NOT_ADMITTED")
    # The native-reference policy is an explicit, independently reviewed
    # actor-level selection; old partial-A evidence cannot authorize it.
    pose=candidate.get("pose",{});review=pose.get("review",{})
    selection=review.get("native_reference_selection")
    selection_fields=ident.get("native_reference_selection")
    from models.rss_vnext.reference_pose_policy_v8 import (
        LEGACY_REFERENCE_POLICY,NATIVE_REFERENCE_POLICY,require_manifest_reference_policy_v8)
    expected_policy=NATIVE_REFERENCE_POLICY if selection is not None else LEGACY_REFERENCE_POLICY
    require_manifest_reference_policy_v8(registry,manifest,expected=expected_policy)
    if (selection is None)!=(selection_fields is None):
        raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_SELECTION_DRIFT")
    if selection is not None:
        from .native_reference_selection_v8 import (
            native_reference_selection_fields_v8,require_native_reference_selection_v8)
        program=pose.get("replay",{}).get("program",{})
        if (program.get("review_sha256")!=digest_json(review)
                or digest_json(program)!=ident["reference_program_sha256"]):
            raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_PROGRAM_DRIFT")
        actual,_=native_reference_selection_fields_v8(selection,program,
            canonical.posed_global.detach().double().cpu().numpy(),
            canonical.inverse_bind.detach().double().cpu().numpy())
        if actual!=selection_fields:
            raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_SELECTION_DRIFT")
        render=candidate.get("render")
        if (render is None)!=(ident.get("render_plan_sha256") is None):
            raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_RENDER_PRESENCE_DRIFT")
        if render is not None:
            from .native_reference_render_plan_v1 import verify_reference_render_plan_v1
            plan,arrays=render
            verify_reference_render_plan_v1(plan,arrays)
            if (plan["base"].get("native_reference_selection")!=actual
                    or plan["base_sha256"]!=ident.get("render_plan_sha256")):
                raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_RENDER_DRIFT")
            import numpy as np
            if not np.array_equal(arrays["reference_vertices_source_world"],
                                  canonical.observed_reference_xyz.detach().cpu().numpy()):
                raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_RENDER_XYZ_DRIFT")
        from .native_reference_selection_v8 import DERIVED_KIND
        from models.rss_vnext.reference_pose_policy_v8 import (
            require_native_visual_review_v8,native_manifest_framing_v8)
        from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
        derived_pin=None
        if selection["state_kind"]==DERIVED_KIND:
            from .native_reference_render_plan_v1 import array_digest_v1
            _,measured=build_native_reference_geometry_candidate_v1(
                scene_program_inputs=pose["scene_program_inputs"],frame=canonical.frame,
                witness=witness,native_skin=skin,inverse_bind=canonical.inverse_bind,
                native_skin_node_ids=program["palette_node_ids"],
                native_joint_order_sha256=canonical.native_joint_order_sha256,
                independent_reference_world=canonical.posed_global,
                independent_reference_xyz=canonical.observed_reference_xyz,
                independent_reference_full_world=candidate.get("independent_reference_full_world"),
                independent_reference_evaluator_sha256=candidate.get("independent_reference_evaluator_sha256"))
            evidence=dict(measured["independent_derived_reference"],
                xyz_sha256=array_digest_v1(canonical.observed_reference_xyz.detach().cpu().numpy()))
            if evidence!=ident.get("independent_derived_reference") or measured["program_sha256"]!=canonical.reference_program_sha256:
                raise ValueError("FACTORY_ACTOR_DERIVED_REFERENCE_EVIDENCE_DRIFT")
            derived_pin=digest_json(evidence)
        elif any(candidate.get(k) is not None for k in ("independent_reference_full_world","independent_reference_evaluator_sha256")):
            raise ValueError("FACTORY_ACTOR_FOREIGN_DERIVED_REFERENCE_EVIDENCE")
        reference_review_sha=require_native_reference_selection_v8(actual,manifest=manifest,registry=registry,
            derived_reference_evidence_sha256=derived_pin)
        expected=dict(native_reference_selection_review_sha256=reference_review_sha)
        framing=native_manifest_framing_v8(registry,manifest)
        if render is not None and plan["base"].get("framing_policy",LEGACY_INPUT_POLICY)!=framing:
            raise ValueError("FACTORY_ACTOR_RENDER_FRAMING_DRIFT")
        visual=require_native_visual_review_v8(registry,manifest=manifest,asset=witness.source_asset_sha256,
            program=actual["reference_program_sha256"],state=actual["reference_state_sha256"],
            selection_review_sha256=reference_review_sha)
        if visual is not None:expected["native_reference_visual_review_sha256"]=visual
        _matches(registry.get(key+":material_codec"),expected,"FACTORY_ACTOR_NATIVE_REFERENCE_JOIN_NOT_ADMITTED")
    if "partial_reference_role_review_sha256" in ident:
        review=candidate.get("pose",{}).get("review",{})
        program=candidate.get("pose",{}).get("replay",{}).get("program",{})
        if (digest_json(program)!=ident["reference_program_sha256"]
                or program.get("review_sha256")!=digest_json(review)
                or digest_json(review)!=ident["partial_reference_role_review_sha256"]
                or review.get("reference_scope")!=("PARTIAL_FK_REFERENCE_NOT_FULL_A_POSE"
                    if selection is None else "NATIVE_REFERENCE_PARTIAL_AXIS_ROLE_SUPPORT")
                or ident.get("reference_scope")!=review["reference_scope"]
                or (selection is None and candidate.get("render") is not None)):
            raise ValueError("FACTORY_ACTOR_PARTIAL_REFERENCE_DRIFT")
        _matches(registry.get(key+":material_codec"),dict(
            partial_reference_role_review_sha256=ident["partial_reference_role_review_sha256"],
            partial_native_reference_independently_qualified=True,
            reference_scope=ident["reference_scope"]),
            "FACTORY_ACTOR_PARTIAL_REFERENCE_NOT_ADMITTED")
    if "structural_source_candidate_sha256" in ident:
        _matches(registry.get(key+":material_codec"),dict(
            structural_source_candidate_sha256=ident["structural_source_candidate_sha256"],
            structural_source_review_sha256=ident["structural_source_review_sha256"]),
            "FACTORY_ACTOR_STRUCTURAL_JOIN_NOT_ADMITTED")
    if "raw_source_candidate_sha256" in ident:
        _matches(registry.get(key+":material_codec"),{k:ident[k] for k in (
            "raw_source_candidate_sha256","raw_teacher_candidate_sha256",
            "raw_default_evaluator_sha256","raw_default_xyz_sha256",
            "raw_default_world_sha256","raw_inverse_bind_axis_sha256",
            "raw_source_review_sha256","raw_family_registry_scope_sha256")},
            "FACTORY_ACTOR_RAW_SOURCE_JOIN_NOT_ADMITTED")
    # Source topology evidence is descriptive: native research can retain
    # invalid carriers, but they cannot be silently labeled product-ready.
    if "source_static_topology" in ident:
        from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
        if ident["source_static_topology"]!=measure_material_static_carrier_v1(witness.faces,len(witness.vertices)):
            raise ValueError("FACTORY_ACTOR_SOURCE_TOPOLOGY_DRIFT")
    row,*_=_admit(model,teacher,sequence,manifest,registry)
    canonical.admit(witness,skin,**authority)
    if uses_factorized_joint_functions_v8(model.cfg):
        from .native_reference_surface_distortion_v1 import (
            measure_reference_surface_distortion_v1,verify_reference_surface_review_v1)
        distortion=measure_reference_surface_distortion_v1(witness,canonical.observed_reference_xyz,
            reference_program_sha256=canonical.reference_program_sha256)
        if distortion["identity_sha256"]!=ident.get("reference_surface_distortion_identity_sha256"):
            raise ValueError("FACTORY_ACTOR_REFERENCE_DISTORTION_IDENTITY_HOLD")
        review=registry.get(key+":reference_surface_quality")
        verify_reference_surface_review_v1(distortion,review)
        _matches(row,dict(reference_surface_quality_review_sha256=digest_json(review)),
            "FACTORY_ACTOR_REFERENCE_DISTORTION_REVIEW_DRIFT")
    derived=axis.admit(sequence,model.axis.config,canonical,witness,skin,**authority)
    if axis_teacher_sequence_sha256_v6(derived)!=ident["canonical_axis_sequence_sha256"]:
        raise ValueError("FACTORY_ACTOR_CANONICAL_AXIS_DRIFT")
    admit_native_material_appearance_v1(teacher,manifest,registry)
    semantic=candidate["semantic_receipt_candidate_fields"]
    if semantic is not None:
        _matches(semantic,dict(native_vertex_labels_sha256=tensor_sha256_v1(teacher.native_humanoid_labels),
            native_vertex_mask_sha256=tensor_sha256_v1(teacher.native_humanoid_mask)),
            "FACTORY_ACTOR_SEMANTIC_BYTES_DRIFT")
        _matches(registry.get(key+":native_semantic"),dict(semantic,admission_status=SEMANTIC_ADMISSION),
            "FACTORY_ACTOR_SEMANTICS_NOT_ADMITTED")
    elif teacher.native_humanoid_labels is not None or teacher.native_humanoid_mask is not None:
        raise ValueError("FACTORY_ACTOR_UNBOUND_SEMANTICS")
    aux=candidate["auxiliary_joint_owner_fields"]
    if (aux is None)!=(candidate["auxiliary_receipt_candidate_fields"] is None):
        raise ValueError("FACTORY_ACTOR_AUX_PRESENCE_DRIFT")
    if aux is not None:
        labels,mask,receipt_key=aux
        receipt=candidate["auxiliary_receipt_candidate_fields"]
        _matches(receipt,dict(native_joint_labels_sha256=source_surface_tensor_sha256(labels),
            native_joint_mask_sha256=source_surface_tensor_sha256(mask)),
            "FACTORY_ACTOR_AUX_BYTES_DRIFT")
        if any(row.get(k) is not True for k in ("body_roles_qualified",
                "mechanical_part_graph_qualified","structural_chains_qualified")):
            raise ValueError("FACTORY_ACTOR_AUX_PREREQUISITES_HOLD")
        _matches(registry.get(receipt_key),dict(receipt,
            admission_status="QUALIFIED_SOURCE_NATIVE_AUX_JOINT_ADDRESS",
            mechanical_part_graph_qualified=True),"FACTORY_ACTOR_AUX_NOT_ADMITTED")
    functions=candidate.get("joint_function_targets")
    if (functions is None)!=("joint_function_receipt_candidate_fields" not in ident):
        raise ValueError("FACTORY_ACTOR_JOINT_FUNCTION_PRESENCE_DRIFT")
    out=dict(teacher=teacher,sequence=sequence,manifest=manifest,registry=registry,
        canonical=canonical,canonical_axis=axis,auxiliary_joint_owner_fields=aux)
    if functions is not None:
        from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import NativeJointFunctionTargetsV1
        if (type(functions) is not NativeJointFunctionTargetsV1 or
            functions.receipt_fields(teacher,sequence,manifest=manifest)!=ident["joint_function_receipt_candidate_fields"]):
            raise ValueError("FACTORY_ACTOR_JOINT_FUNCTION_BYTES_DRIFT")
        functions.admit(teacher,sequence,manifest=manifest,registry=registry)
        out["joint_function_targets"]=functions
    morphology=candidate.get("joint_morphology_targets")
    if (morphology is None)!=("joint_morphology_receipt_candidate_fields" not in ident):
        raise ValueError("FACTORY_ACTOR_JOINT_MORPHOLOGY_PRESENCE_DRIFT")
    if morphology is not None:
        from models.rss_vnext.native_semantic_standardization_v8 import NativeJointMorphologyTargetsV8
        if (type(morphology) is not NativeJointMorphologyTargetsV8 or
            morphology.receipt_fields(teacher,sequence,manifest=manifest)!=ident["joint_morphology_receipt_candidate_fields"]):
            raise ValueError("FACTORY_ACTOR_JOINT_MORPHOLOGY_BYTES_DRIFT")
        morphology.admit(teacher,sequence,manifest=manifest,registry=registry)
        out["joint_morphology_targets"]=morphology
    face_review=candidate.get("face_semantic_candidate")
    if (face_review is None)!=("face_semantic_candidate_sha256" not in ident):
        raise ValueError("FACTORY_ACTOR_FACE_SEMANTIC_PRESENCE_DRIFT")
    if face_review is not None:
        from .native_face_semantic_review_v8 import admit_face_semantic_candidate_v8
        if face_review["candidate_sha256"]!=ident["face_semantic_candidate_sha256"]:
            raise ValueError("FACTORY_ACTOR_FACE_SEMANTIC_IDENTITY_DRIFT")
        checked=admit_face_semantic_candidate_v8(face_review,witness=witness,manifest=manifest,
            source_key=key,registry=registry)
        if bool(checked["vertex_mask"].any()):
            if (teacher.native_humanoid_labels is None or teacher.native_humanoid_mask is None
                    or not torch.equal(teacher.native_humanoid_labels,checked["vertex_labels"])
                    or not torch.equal(teacher.native_humanoid_mask,checked["vertex_mask"])):
                raise ValueError("FACTORY_ACTOR_FACE_REGION_VERTEX_DRIFT")
        target=checked["slr_targets"]
        if bool((target.role_ids>=0).any()) or len(target.reviewed_pairs):
            target.admit(witness,**authority)
            out["slr_targets"]=target
    return out


def bind_factory_reference_batches_v1(*, manifest,registry,source_asset_sha256,
        reference_program_sha256,stage_a=None,stage_b=(),render_plan=None,evaluation_only=False):
    """Bind existing A and B batches independently; no missing slot fabricated.

    When both are supplied, their independently audited source/canonical
    identities must match. Native reference requires the actual F05 plan
    for A alone as well as B; both use the same full-actor front bytes.
    """
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import SingleReferenceSourceBatchV1
    from models.rss_vnext.realsas_stageab_source_court_v2 import (
        SINGLE_A,qualify_stageab_training_source_v2,
    )
    from models.rss_vnext.realsas_native_stage_b_trainer_v1 import NativeStageBBatchV1
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import qualify_native_stage_b_bank_v1
    from models.rss_vnext.factory_reference_layer_bank_v1 import is_membership_only_policy_v2
    if type(evaluation_only) is not bool or not all(_sha(x) for x in (manifest,source_asset_sha256,reference_program_sha256)):
        raise ValueError("FACTORY_ACTOR_RENDER_IDENTITY")
    expected=dict(dataset_manifest_sha256=manifest,source_asset_sha256=source_asset_sha256,
                  canonical_pose_program_sha256=reference_program_sha256,split="VAL" if evaluation_only else "TRAIN")
    shared=None
    def row_join(row):
        nonlocal shared
        _matches(row,expected,"FACTORY_ACTOR_RENDER_SOURCE_DRIFT")
        from models.rss_vnext.reference_pose_policy_v8 import reference_row_policy_v8,NATIVE_REFERENCE_POLICY
        policy=reference_row_policy_v8(row,registry)
        from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_reference_framing_v8
        framing=require_reference_framing_v8(row.get("canonical_input_policy",LEGACY_INPUT_POLICY))
        pin={k:row.get(k) for k in ("native_source_receipt_sha256","native_rig_binding_sha256",
                                   "canonical_state_sha256","canonical_pose_state_sha256")}
        if policy==NATIVE_REFERENCE_POLICY:
            pin.update({k:row.get(k) for k in ("native_reference_selection_review_sha256",
                                               "native_reference_eligibility_review_sha256")})
        if not all(_sha(v) for v in pin.values()):
            raise ValueError("FACTORY_ACTOR_RENDER_CANONICAL_JOIN_DRIFT")
        if policy==NATIVE_REFERENCE_POLICY:
            pin["reference_pose_policy"]=policy
            if row.get("native_reference_visual_review_sha256") is not None:
                pin["native_reference_visual_review_sha256"]=row["native_reference_visual_review_sha256"]
        if framing!=LEGACY_INPUT_POLICY:pin["canonical_input_policy"]=framing
        if shared is not None and pin!=shared:
            raise ValueError("FACTORY_ACTOR_RENDER_CANONICAL_JOIN_DRIFT")
        shared=pin
        return policy

    def plan_job(level, native):
        if native and render_plan is None:
            raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_RENDER_PLAN_REQUIRED")
        if render_plan is None:
            return None,None
        base=render_plan["base"]
        if native:
            review=registry["factory_native_reference_selection:"+source_asset_sha256]
            selected={k:review[k] for k in ("schema","selection","source_asset_sha256",
                "reference_state_sha256","reference_program_sha256","anatomical_frame_sha256")}
            if base.get("native_reference_selection")!=selected:
                raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_RENDER_SELECTION_DRIFT")
        elif "native_reference_selection" in base:
            raise ValueError("FACTORY_ACTOR_LEGACY_REFERENCE_RENDER_SELECTION_DRIFT")
        _matches(base,dict(source_asset_sha256=source_asset_sha256,
            reference_program_sha256=reference_program_sha256),"FACTORY_ACTOR_RENDER_PLAN_SOURCE_DRIFT")
        if digest_json(base)!=render_plan["base_sha256"]:
            raise ValueError("FACTORY_ACTOR_RENDER_PLAN_DIGEST_DRIFT")
        if type(level) is not int or not 0<=level<3:
            raise ValueError("FACTORY_ACTOR_RENDER_JOB_HOLD")
        job=render_plan["jobs"][level]
        _matches(job,dict(status="RENDER_CANDIDATE",level=level,
            base_sha256=render_plan["base_sha256"]),"FACTORY_ACTOR_RENDER_JOB_HOLD")
        if digest_json({k:v for k,v in job.items() if k!="recipe_sha256"})!=job["recipe_sha256"]:
            raise ValueError("FACTORY_ACTOR_RENDER_JOB_DIGEST_DRIFT")
        return base,job

    from models.rss_vnext.reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY
    native_front=None
    if stage_a is not None:
        if type(stage_a) is not SingleReferenceSourceBatchV1:
            raise ValueError("FACTORY_ACTOR_STAGE_A_TYPE")
        qualify_stageab_training_source_v2(stage=SINGLE_A,batch=stage_a,
            dataset_manifest_sha256=manifest,trusted_source_registry=registry,evaluation_only=evaluation_only)
        row=registry[stage_a.source_render_qualification_key]
        if row_join(row)==NATIVE_REFERENCE_POLICY:
            base,job=plan_job(0,True)
            _matches(row,dict(factory_base_render_recipe_sha256=render_plan["base_sha256"],
                canonical_render_recipe_sha256=job["recipe_sha256"]),
                "FACTORY_ACTOR_STAGE_A_RENDER_JOB_DRIFT")
            if not _sha(row.get("factory_render_receipt_sha256")):
                raise ValueError("FACTORY_ACTOR_STAGE_A_RENDER_RECEIPT_HOLD")
            from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
            if row.get("canonical_input_policy",LEGACY_INPUT_POLICY)!=base.get("framing_policy",LEGACY_INPUT_POLICY):
                raise ValueError("FACTORY_ACTOR_RENDER_FRAMING_DRIFT")
            if tuple(stage_a.target_canonical_rgba.shape[-2:])!=(base["height"],base["width"]):
                raise ValueError("FACTORY_ACTOR_RENDER_JOB_RESOLUTION_DRIFT")
            from models.rss_vnext.realsas_single_reference_stage_a_v1 import composite_white
            native_front=composite_white(stage_a.target_canonical_rgba)
    levels={};seen_keys=set()
    for batch in stage_b:
        if type(batch) is not NativeStageBBatchV1 or batch.key in seen_keys:
            raise ValueError("FACTORY_ACTOR_STAGE_B_TYPE_OR_DUPLICATE")
        seen_keys.add(batch.key)
        qualify_native_stage_b_bank_v1(registry=registry,key=batch.key,
            **{f.name:getattr(batch,f.name) for f in fields(batch) if f.name!="key"})
        row=registry[batch.key];native=row_join(row)==NATIVE_REFERENCE_POLICY
        base,job=plan_job(row["semantic_level"],native)
        if native:
            if native_front is not None and (native_front.shape!=batch.canonical_front_rgb.shape
                    or not torch.equal(native_front, batch.canonical_front_rgb)):
                raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_FRONT_DRIFT")
            native_front=batch.canonical_front_rgb
            if row["semantic_level"]==0 and not torch.equal(batch.rgb[:,0],native_front):
                raise ValueError("FACTORY_ACTOR_NATIVE_REFERENCE_FRONT_DRIFT")
        if base is not None:
            if bool(base.get("membership_only",False)) != is_membership_only_policy_v2(row.get("factory_semantic_policy")):
                raise ValueError("FACTORY_ACTOR_RENDER_MEMBERSHIP_POLICY_DRIFT")
            from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
            if row.get("canonical_input_policy",LEGACY_INPUT_POLICY)!=base.get("framing_policy",LEGACY_INPUT_POLICY):
                raise ValueError("FACTORY_ACTOR_RENDER_FRAMING_DRIFT")
            if tuple(row["canonical_crop_hw"])!=(base["height"],base["width"]):
                raise ValueError("FACTORY_ACTOR_RENDER_JOB_RESOLUTION_DRIFT")
            _matches(row,dict(factory_base_render_recipe_sha256=render_plan["base_sha256"],
                source_layer_render_recipe_sha256=job["recipe_sha256"],
                source_selected_faces_sha256=job["selected_faces_sha256"],
                factory_native_face_selection=base["selection"]),"FACTORY_ACTOR_RENDER_JOB_DRIFT")
        level=row["semantic_level"]
        if level in levels:
            raise ValueError("FACTORY_ACTOR_DUPLICATE_RENDER_LEVEL")
        levels[level]=batch
    return dict(stage_a=stage_a,stage_b_by_level=levels,canonical_identity=shared,
                teacher_registry_written=False,optimizer_started=False)


def prepare_factory_actor_from_structural_v8(*,structural_candidate,**kwargs):
    """Connect raw-bound structural candidate to the existing actor owner.

    Candidate identity is carried into the joined external material receipt.
    No old source status or review hash is considered qualification alone.
    """
    identity=structural_candidate["identity"]
    teacher=structural_candidate["teacher"]
    if (identity.get("schema")!="BUSTED.NativeStructuralTeacherCandidate.v8"
            or structural_candidate.get("candidate_sha256")!=digest_json(identity)
            or identity.get("teacher_candidate_sha256")!=teacher.receipt_sha256()
            or structural_candidate.get("teacher_admission") is not False
            or identity.get("source_asset_sha256")!=teacher.source_face_witness.source_asset_sha256
            or identity.get("source_key")!=teacher.source_qualification_key
            or identity.get("native_joint_order_sha256")!=teacher.native_skin_joint_order_sha256):
        raise ValueError("FACTORY_ACTOR_STRUCTURAL_CANDIDATE_DRIFT")
    candidate=prepare_native_factory_actor_v1(teacher=teacher,**kwargs)
    candidate["identity"]["structural_source_candidate_sha256"]=structural_candidate["candidate_sha256"]
    candidate["identity"]["structural_source_review_sha256"]=identity["source_review_sha256"]
    candidate["candidate_sha256"]=digest_json(candidate["identity"])
    return candidate


def prepare_factory_actor_from_raw_source_v8(*,raw_candidate,teacher_candidate,scene_binding,
        sequence,axis_config,role_review,mechanical_review,independent_reference_world,
        independent_reference_xyz,reference_world_node_ids,canonical_axis,source_review_registry,
        render_inputs=None,evaluation_only=False,independent_reference_full_world=None,
        independent_reference_evaluator_sha256=None):
    """Use the real raw source candidate, F07 scene and native teacher owner."""
    from .native_source_scene_v8 import replay_raw_actor_parents_v8,verify_native_source_review_v8
    replay=replay_raw_actor_parents_v8(raw_candidate,teacher_candidate,scene_binding)
    review=verify_native_source_review_v8(raw_candidate,registry=source_review_registry)
    ident=raw_candidate["identity"];r=teacher_candidate["receipt"]
    if type(evaluation_only) is not bool:
        raise ValueError("FACTORY_RAW_ACTOR_USE_DOMAIN")
    if evaluation_only:
        if ident["split"]!="VAL" or render_inputs is not None:
            raise ValueError("FACTORY_RAW_ACTOR_VAL_EVALUATION_REQUIRED")
    elif ident["split"]!="TRAIN":
        raise ValueError("FACTORY_RAW_ACTOR_TRAIN_SPLIT_REQUIRED")
    teacher=teacher_candidate["teacher"]
    if (raw_candidate["candidate_sha256"]!=digest_json(ident)
            or r["source_candidate_sha256"]!=raw_candidate["candidate_sha256"]
            or teacher_candidate["candidate_sha256"]!=digest_json(r)
            or r["teacher_sha256"]!=teacher.receipt_sha256()
            or scene_binding["source_candidate_sha256"]!=raw_candidate["candidate_sha256"]
            or teacher_candidate["teacher_admission"] is not False
            or scene_binding["teacher_admission"] is not False
            or set(mechanical_review)&set(teacher_candidate["mechanics_inputs"])):
        raise ValueError("FACTORY_RAW_ACTOR_PARENT_DRIFT")
    merged={**mechanical_review,**teacher_candidate["mechanics_inputs"]}
    # Pose/geometry builder accepts tensors in explicit AXIS palette order.
    candidate=prepare_native_factory_actor_v1(teacher=teacher,sequence=sequence,axis_config=axis_config,
        manifest=ident["manifest_sha256"],scene=scene_binding["scene"],role_review=role_review,
        mechanical_review=merged,independent_reference_world=independent_reference_world,
        independent_reference_xyz=independent_reference_xyz,reference_world_node_ids=reference_world_node_ids,
        inverse_bind=torch.from_numpy(teacher_candidate["inverse_bind_axis"]),
        inverse_bind_node_ids=teacher_candidate["mechanics_inputs"]["axis_nodes"],
        canonical_axis=canonical_axis,render_inputs=render_inputs,
        independent_reference_full_world=independent_reference_full_world,
        independent_reference_evaluator_sha256=independent_reference_evaluator_sha256)
    candidate["identity"].update(raw_source_split=ident["split"],
        raw_source_use="PHASE_EVALUATION_ONLY" if evaluation_only else "TRAINING",
        raw_source_actor_key=ident["actor_key"],raw_source_family_key=ident["family_key"],
        raw_source_candidate_sha256=raw_candidate["candidate_sha256"],
        raw_teacher_candidate_sha256=teacher_candidate["candidate_sha256"],
        raw_default_evaluator_sha256=scene_binding["evaluator_sha256"],
        raw_default_xyz_sha256=scene_binding["default_xyz_sha256"],
        raw_default_world_sha256=replay["default_world_sha256"],
        raw_inverse_bind_axis_sha256=replay["inverse_bind_axis_sha256"],
        raw_source_review_sha256=review["external_review_sha256"],
        raw_family_registry_scope_sha256=review["reviewed_scope_sha256"])
    candidate["candidate_sha256"]=digest_json(candidate["identity"])
    return candidate


@torch.no_grad()
def prepare_factory_actor_from_structural_source_v8(*,raw_candidate,bootstrap,
        axis_config,role_review,source_review_registry,evaluation_only=False,
        joint_morphology_review=None,face_region_candidate=None,render_inputs=None):
    """Finish a native reconstruction candidate through the existing raw actor owner.

    Accept a completed F07/F11 bootstrap, not a caller-authored replacement
    sequence, skin, graph or control review. Source rights/split authority
    remains mandatory and is verified by prepare_factory_actor_from_raw_source_v8.
    The result is still a candidate; it does not qualify the objective or write
    any registry row. Optional reviewed semantics/controls require their
    existing separate preparation paths.
    """
    from models.rss_vnext.native_canonical_axis_v1 import (
        NativeCanonicalAXISPayloadV1,STRUCTURAL_MECHANICS_SCOPE)
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    from .native_reference_render_plan_v1 import array_digest_v1
    import numpy as np
    b=bootstrap["identity"];s=bootstrap["structural_axis"];i=s["identity"]
    t=bootstrap["teacher_candidate"];scene=bootstrap["scene_binding"]
    seq=s["sequence"];axis=s["canonical_axis"];g=bootstrap["canonical"]
    w=t["teacher"].source_face_witness;skin=t["teacher"].native_skin
    if (b.get("schema")!="BUSTED.NativeStructuralSourceTeacherCandidate.v8"
            or i.get("schema")!="BUSTED.NativeStructuralAXISCandidate.v8"
            or bootstrap.get("teacher_admission") is not False
            or s.get("teacher_admission") is not False
            or bootstrap.get("candidate_sha256")!=digest_json(b)
            or s.get("candidate_sha256")!=digest_json(i)
            or b.get("raw_source_candidate_sha256")!=raw_candidate["candidate_sha256"]
            or b.get("raw_teacher_candidate_sha256")!=t["candidate_sha256"]
            or b.get("structural_axis_candidate_sha256")!=s["candidate_sha256"]
            or b.get("independent_evaluator_sha256")!=scene["evaluator_sha256"]
            or not isinstance(axis,NativeCanonicalAXISPayloadV1)
            or axis.source_mechanics_scope!=STRUCTURAL_MECHANICS_SCOPE
            or i.get("source_mechanics_scope")!=STRUCTURAL_MECHANICS_SCOPE
            or i.get("axis_config_sha256")!=digest_json(axis_config.to_dict())
            or i.get("axis_sequence_sha256")!=axis_teacher_sequence_sha256_v6(seq)
            or i.get("axis_sequence_sha256")!=t["teacher"].axis_teacher_sequence_sha256
            or i.get("source_witness_sha256")!=w.receipt_sha256()
            or i.get("native_skin_sha256")!=tensor_sha256_v1(skin)
            or i.get("reference_program_sha256")!=g.reference_program_sha256
            or i.get("reference_world_sha256")!=tensor_sha256_v1(g.posed_global)
            or i.get("inverse_bind_sha256")!=tensor_sha256_v1(g.inverse_bind)
            or i.get("adapter_sha256")!=axis.adapter.sha256()
            or bootstrap["reference_world_node_ids"]!=i.get("axis_nodes")):
        raise ValueError("FACTORY_STRUCTURAL_SOURCE_BOOTSTRAP_DRIFT")
    axis._validate_scope(seq)
    if (b.get("independent_source_replay")!={
            "default_world_sha256":scene["independent_default_world_sha256"],
            "default_xyz_sha256":scene["default_xyz_sha256"],
            "inverse_bind_axis_sha256":array_digest_v1(t["inverse_bind_axis"])}):
        raise ValueError("FACTORY_STRUCTURAL_SOURCE_EVALUATOR_DRIFT")
    derived=b["native_reference_selection"]["selection"]["state_kind"]=="SOURCE_DERIVED_REVIEWED_REFERENCE"
    full=bootstrap.get("independent_reference_full_world")
    evaluator=bootstrap.get("independent_reference_evaluator_sha256")
    if derived:
        evidence=b.get("independent_derived_reference",{})
        if (not _sha(evaluator) or full is None
                or evidence!={"evaluator_sha256":evaluator,"full_world_sha256":array_digest_v1(full),
                    "xyz_sha256":array_digest_v1(bootstrap["independent_reference_xyz"].cpu().numpy())}
                or not np.array_equal(bootstrap["independent_reference_world"].cpu().numpy(),full[i["axis_nodes"]])):
            raise ValueError("FACTORY_STRUCTURAL_DERIVED_EVALUATOR_DRIFT")
    elif (full is not None or evaluator is not None
            or not np.array_equal(bootstrap["independent_reference_world"].cpu().numpy(),
                scene["scene"]["independent_default_world"][i["axis_nodes"]])
            or not np.array_equal(bootstrap["independent_reference_xyz"].cpu().numpy(),scene["independent_default_xyz"])):
        raise ValueError("FACTORY_STRUCTURAL_SOURCE_EVALUATOR_DRIFT")
    # Empty collections describe the projection, not a review of absence.
    mechanics=dict(role_nodes=i["axis_role_nodes"],reviewed_chains=[],
        auxiliary_review=[],vertex_labels=None,vertex_mask=None,
        auxiliary_receipt_key=None,taxonomy_labels=LABELS_V8,
        joint_morphology_review=joint_morphology_review,face_region_candidate=face_region_candidate)
    out=prepare_factory_actor_from_raw_source_v8(raw_candidate=raw_candidate,
        teacher_candidate=t,scene_binding=scene,sequence=seq,axis_config=axis_config,
        role_review=role_review,mechanical_review=mechanics,
        independent_reference_world=bootstrap["independent_reference_world"],
        independent_reference_xyz=bootstrap["independent_reference_xyz"],
        reference_world_node_ids=bootstrap["reference_world_node_ids"],canonical_axis=axis,
        source_review_registry=source_review_registry,evaluation_only=evaluation_only,render_inputs=render_inputs,
        independent_reference_full_world=full,independent_reference_evaluator_sha256=evaluator)
    ident=out["identity"]
    if (ident.get("native_reference_selection")!=b["native_reference_selection"]
            or ident["reference_program_sha256"]!=g.reference_program_sha256
            or ident["canonical_axis_sequence_sha256"]!=i["axis_sequence_sha256"]
            or ident["canonical_geometry_fields"]!=g.receipt_fields(w,skin,
                manifest=ident["dataset_manifest_sha256"],source_key=t["teacher"].source_qualification_key)
            or ident["canonical_axis_fields"].get("source_mechanics_scope")!=STRUCTURAL_MECHANICS_SCOPE):
        raise ValueError("FACTORY_STRUCTURAL_SOURCE_ACTOR_DRIFT")
    return out
