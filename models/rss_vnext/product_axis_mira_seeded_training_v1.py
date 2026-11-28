from __future__ import annotations

"""Qualified AXIS+MIRA consequences on the EXACT product seeded M*.

The student sees one H(x), six generated conditioning hypotheses, and the
same TESSA indexed mesh as inference; native rig, skin and poses are LOSS ONLY.
The MIRA codec is source-trained/frozen beforehand, not silently trained from
student-induced token identities. Actual G3/G3B and clips are Compiler gates,
not properties conferred by a differentiable deformation loss.
"""

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import torch
from torch import Tensor
import torch.nn.functional as F

from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, AXIS_V6_PRODUCT_ARCHITECTURE_ID,
    qualified_axis_rig_skin_sequence_loss_v6, RigTokenKindV6,
    conditioned_axis_body_prefix_v1,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import (
    RIG_CONSTRAINT_OPERATOR_IDS_V1,
)
from .training_seeded_tessa_v1 import SeededTESSASourceTeacherV1
from .seeded_mstar_teacher_address_v1 import (
    seeded_mstar_teacher_address_sha256_v1,
)
from .native_pose_transport_v1 import (
    validate_source_native_pose_candidate_teacher_v1,
)
from .seeded_pose_consequence_objective_v1 import (
    exact_m_qualified_pose_strain_v1,
)
from .animation_ready_mesh import posed_lbs_from_joint_matrices
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from .skin_surface_measure_loss_v1 import (
    surface_distribution_reduce_v1, surface_skin_smooth_l1_v1,
)
from .teacher_addressed_student_pivot_fk_v1 import (
    StudentPivotFKResultV1, teacher_addressed_student_pivot_fk_v1,
)
from .conditional_native_matrix_skin_profile_v1 import (
    ConditionalSkinProfileV1, conditional_native_matrix_skin_profile_v1,
)
from .qualified_chain_skin_v1 import qualified_source_chain_skin_loss_v1
from .component_part_influence_loss_v1 import component_part_influence_loss_v1
from .axis_component_part_attention_v1 import qualified_axis_component_part_attention_loss_v1
from .native_skin_transport_v1 import SourceNativeCandidateSkinTransportV1
from .native_spatial_skin_transport_v1 import SourceNativeSpatialSkinTransportV1
from .native_source_skin_field_v1 import (
    SourceNativeR3SkinFieldTeacherV1,native_r3_mira_skin_loss_v1,
)
from .native_sparse_mstar_skin_v1 import (
    NativeSparseSkinMStarTeacherV1, replay_native_sparse_skin_on_mstar_v1,
)
from .axis_mechanical_chain_partition_v1 import assert_qualified_chain_partition_matches_axis_v1
from .hierarchical_skin_field_v1 import axis_joint_group_ids_v1
from .axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1
from .humanoid_auxiliary_chain_owner_v1 import (
    qualified_humanoid_part_category_loss_v1,
)
from .humanoid_body_template_alignment_v1 import (
    qualified_body_alignment_losses_v1,
)
from .humanoid_reciprocal_skin_v1 import (
    axis_joint_rest_from_sequence_v1,
)


@dataclass(frozen=True)
class ProductSeededAXISMIRAWeightsV1:
    axis_program: float = 0.
    source_skin: float = 0.
    source_skin_kl: float = 0. # source KL on PRE-topK distribution, not hard zeroes
    source_r3_skin: float = 0. # native query domain; indexed geometry for hierarchy
    posed_surface: float = 0.
    dynamic_surface: float = 0.
    hard_skin: float = 0.
    chain_skin: float = 0.  # source-qualified joint->chain partition; no named ontology
    humanoid_aux_semantic: float = 0.  # final M* vertex labels, taxonomy-pinned
    humanoid_body_alignment: float = 0.  # source-aligned template positions/projection
    humanoid_aux_joint_owner: float = 0.  # native category->aux joint proof
    humanoid_aux_part_category: float = 0.  # native class -> causal CHAIN/PART
    profiled_skin: float = 0.  # opt-in fixed-native-matrix convex profile
    student_pivot_fk: float = 0.  # opt-in teacher-addressed student pivot consequence
    native_authored_pose: float = 0.  # real source pose inside indexed R3 loss
    axis_student_coordinate_prefix_mix: float = 0.  # convex clean/student-prefix objective
    native_rollout_skin: float = 0.  # full student graph, matched native columns
    native_rollout_pose: float = 0.  # authored rotation actions on student FK

    def validate(self) -> None:
        if any(type(v) not in (float,int) or not math.isfinite(v) or v<0
               for v in asdict(self).values()):
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_MIRA_WEIGHT_POLICY")
        if self.native_rollout_pose>1. or (self.native_rollout_pose>0 and (self.native_rollout_skin<=0 or self.native_authored_pose<=0)):
            raise ValueError("RSS_VNEXT_NATIVE_ROLLOUT_POSE_POLICY")
        if self.native_rollout_skin > 1. or (self.native_rollout_skin>0 and self.source_r3_skin<=0):
            raise ValueError("RSS_VNEXT_NATIVE_ROLLOUT_SKIN_POLICY")
        if self.axis_student_coordinate_prefix_mix > 1. or (
            self.axis_student_coordinate_prefix_mix > 0. and self.axis_program <= 0.
        ):
            raise ValueError("RSS_VNEXT_AXIS_STUDENT_COORDINATE_PREFIX_POLICY")
        if (
            (self.source_skin>0 or self.source_skin_kl>0 or self.posed_surface>0
             or self.dynamic_surface>0 or self.hard_skin>0 or self.chain_skin>0
             or self.humanoid_aux_semantic>0 or self.humanoid_body_alignment>0
             or self.humanoid_aux_joint_owner>0 or self.source_r3_skin>0)
            and self.axis_program<=0
        ) or (self.native_authored_pose>0 and self.source_r3_skin<=0) or ((self.profiled_skin>0 or self.student_pivot_fk>0) and (
            self.posed_surface<=0 or self.source_skin<=0
        )) or (
            self.dynamic_surface>0 and self.posed_surface<=0
        ) or (
            self.source_skin_kl>0 and self.source_skin<=0
        ) or (
            self.humanoid_aux_joint_owner>0 and (
                (self.humanoid_aux_semantic<=0 or self.chain_skin<=0)
                and self.source_r3_skin<=0
            )
        ) or (
            self.humanoid_aux_part_category>0 and (
                self.humanoid_aux_joint_owner<=0 or (self.chain_skin<=0 and self.source_r3_skin<=0)
            )
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_MIRA_PHASE_ORDER")

    @property
    def enabled(self) -> bool:
        return any(v>0 for v in asdict(self).values())


@dataclass(frozen=True)
class ProductSeededAXISMIRAResultV1:
    total: Tensor | None
    axis: Tensor | None
    skin: Tensor | None
    posed: Tensor | None
    dynamic: Tensor | None
    hard_skin: Tensor | None
    eligible_pose_faces: int
    chain_skin: Tensor | None = None
    eligible_chain_vertices: int = 0
    authority: str = "SOURCE_NATIVE_RIG_POSE_LOSS_ONLY_NOT_MODEL_RELEASE"
    # Actual predicted SAME-M* posed vertices, never source/teacher XYZ.
    predicted_posed_vertices: Tensor | None = None
    humanoid_aux_semantic: Tensor | None = None
    eligible_humanoid_semantic_vertices: int = 0
    humanoid_body_alignment: Tensor | None = None
    eligible_body_joints: int = 0
    humanoid_aux_joint_owner: Tensor | None = None
    source_skin_kl: Tensor | None = None
    eligible_source_skin_kl_vertices: int = 0
    source_r3_skin: Tensor | None = None
    eligible_r3_skin_points: int = 0
    eligible_auxiliary_owner_joints: int = 0
    humanoid_aux_part_category: Tensor | None = None
    eligible_auxiliary_owner_parts: int = 0
    profiled_skin: Tensor | None = None
    profiled_skin_bounds: ConditionalSkinProfileV1 | None = None
    student_pivot_fk: Tensor | None = None
    student_pivot_fk_report: StudentPivotFKResultV1 | None = None
    native_r3_parts: dict[str, Tensor | int] | None = None
    native_live_query: object | None = None  # ephemeral, never serialized


def native_premesh_research_weights_v1(config, *, native_skin_registry, include_authored_pose=False):
    """Explicit native-only research objective; never a product E profile."""
    from dataclasses import replace
    from .humanoid_production_calibration_v1 import select_humanoid_registered_e_profile_v1
    if type(include_authored_pose) is not bool:
        raise ValueError("RSS_VNEXT_PREMESH_NATIVE_POSE_POLICY")
    stage=("SOURCE_POSED_CONSEQUENCE" if include_authored_pose else "AXIS_MIRA_MSTAR_BINDING")
    profile=select_humanoid_registered_e_profile_v1(
        config,stage,native_skin_registry=native_skin_registry)
    w=profile.axis_mira
    if w.source_r3_skin<=0 or (include_authored_pose and w.native_authored_pose<=0):
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_NATIVE_REGISTRY_REQUIRED")
    w=replace(w,source_skin=0.,source_skin_kl=0.,posed_surface=0.,
        dynamic_surface=0.,hard_skin=0.,chain_skin=0.,humanoid_aux_semantic=0.,
        profiled_skin=0.,student_pivot_fk=0.)
    w.validate()
    return w,profile.learning_rate


def sparse_qualified_humanoid_axis_weights_v1(
    weights: ProductSeededAXISMIRAWeightsV1, *, batch, teacher,
) -> ProductSeededAXISMIRAWeightsV1:
    """Mask only ABSENT native teacher families on a sparse real cohort.

    A partially populated family, invalid receipt, or source that claims
    independent evidence without the matching loss is never downgraded.
    Per-asset omission means UNKNOWN, not zero/negative supervision.
    Global objective/optimizer identity remains fixed across steps.
    """
    from dataclasses import replace

    weights.validate()
    if batch.axis_teacher_sequence is None and batch.axis_teacher_admission_key:
        raise ValueError("RSS_VNEXT_SPARSE_AXIS_PARTIAL_SEQUENCE")

    def present(*fields) -> bool:
        values=[getattr(batch,field,None) for field in fields]
        flags=[v is not None and v!="" if isinstance(v,str) else v is not None
               for v in values]
        if any(flags) and not all(flags):
            raise ValueError(
                "RSS_VNEXT_SPARSE_SOURCE_PARTIAL_FAMILY:"+",".join(fields)
            )
        return all(flags)

    body=present(
        "source_humanoid_body_joint_xyz",
        "source_humanoid_body_joint_mask",
        "source_humanoid_body_admission_key",
    )
    semantic=present(
        "source_humanoid_vertex_label_ids",
        "source_humanoid_vertex_label_mask",
        "source_humanoid_semantic_admission_key",
    )
    aux_owner=present(
        "source_humanoid_aux_joint_label_ids",
        "source_humanoid_aux_joint_mask",
        "source_humanoid_aux_joint_admission_key",
    )
    chain=present(
        "axis_chain_joint_ids","axis_chain_vertex_mask",
        "axis_chain_teacher_admission_key",
    )
    r3_present=getattr(teacher,"native_r3_skin_field_teacher",None) is not None
    if batch.axis_teacher_sequence is None:
        if body or semantic or aux_owner or chain or r3_present:
            raise ValueError("RSS_VNEXT_SPARSE_AXIS_ORPHAN_TEACHER_FAMILY")
        return ProductSeededAXISMIRAWeightsV1()
    # Qualified-source receipt validation still occurs in the real objective.
    # Presence here is only an efficiency/sparsity policy, never an admission.
    pose=(
        teacher.native_pose_transport is not None
        and teacher.native_dynamic_importance is not None
        and teacher.native_dynamic_importance.source_absolute_g3_within_limits
        and all(getattr(teacher,name,None) is not None for name in (
            "source_candidate_skin","source_candidate_posed",
            "source_pose_matrices","source_pose_mask",
        ))
    )
    skin=(teacher.native_skin_transport is not None
          or getattr(teacher, "native_spatial_skin_transport", None) is not None
          or getattr(teacher, "native_sparse_skin_transport", None) is not None or pose)
    # A source AXIS sequence that includes pinned FSQ skin code IDs cannot
    # certify itself as an independent native-skin teacher. E3-E5 requires
    # native skin truth for these IDs; "rig-only" remains a separate older
    # research profile where the global skin coefficients are zero.
    if r3_present and weights.source_r3_skin<=0:
        raise ValueError("RSS_VNEXT_SPARSE_NATIVE_R3_SOURCE_UNCONSUMED")
    if not (skin or (r3_present and weights.source_r3_skin>0)) and any(x>0 for x in (
        weights.source_skin,weights.source_skin_kl,weights.hard_skin,
        weights.chain_skin,weights.posed_surface,weights.source_r3_skin,
    )):
        raise ValueError("RSS_VNEXT_SPARSE_AXIS_SKIN_CODE_NATIVE_TRUTH_MISSING")
    if chain and not skin:
        raise ValueError("RSS_VNEXT_SPARSE_CHAIN_WITHOUT_NATIVE_SKIN")
    native_field=getattr(teacher,"native_r3_skin_field_teacher",None)
    native_aux_path=(r3_present and weights.source_r3_skin>0
        and getattr(native_field,"native_humanoid_labels",None) is not None
        and getattr(native_field,"native_humanoid_mask",None) is not None)
    if aux_owner and not ((chain and semantic) or native_aux_path):
        raise ValueError("RSS_VNEXT_SPARSE_AUX_OWNER_NEEDS_CHAIN_AND_SEMANTIC")
    if weights.humanoid_aux_joint_owner<=0 and aux_owner:
        raise ValueError("RSS_VNEXT_SPARSE_AUX_OWNER_SOURCE_UNCONSUMED")
    local=replace(
        weights,
        source_skin=weights.source_skin if skin else 0.,
        source_skin_kl=weights.source_skin_kl if skin else 0.,
        source_r3_skin=(weights.source_r3_skin
                        if getattr(teacher,"native_r3_skin_field_teacher",None) is not None else 0.),
        native_rollout_skin=weights.native_rollout_skin if r3_present else 0.,
        native_rollout_pose=(weights.native_rollout_pose
            if getattr(native_field,"native_authored_pose",None) is not None else 0.),
        native_authored_pose=(weights.native_authored_pose
            if getattr(native_field,"native_authored_pose",None) is not None else 0.),
        hard_skin=weights.hard_skin if skin else 0.,
        chain_skin=weights.chain_skin if chain and skin else 0.,
        posed_surface=weights.posed_surface if pose else 0.,
        dynamic_surface=weights.dynamic_surface if pose else 0.,
        profiled_skin=weights.profiled_skin if pose else 0.,
        student_pivot_fk=weights.student_pivot_fk if pose else 0.,
        humanoid_body_alignment=(
            weights.humanoid_body_alignment if body else 0.
        ),
        humanoid_aux_semantic=(
            weights.humanoid_aux_semantic if semantic else 0.
        ),
        humanoid_aux_joint_owner=(
            weights.humanoid_aux_joint_owner
            if aux_owner and ((chain and semantic and skin) or native_aux_path) else 0.
        ),
        humanoid_aux_part_category=(
            weights.humanoid_aux_part_category
            if aux_owner and ((chain and semantic and skin) or native_aux_path) else 0.
        ),
    )
    local.validate()
    return local


def product_seeded_axis_mira_objective_v1(
    *,model,state,mesh,teacher: SeededTESSASourceTeacherV1,
    structural_memory: Tensor,
    batch,
    weights: ProductSeededAXISMIRAWeightsV1,
    dataset_manifest_sha256: str,
    trusted_axis_teacher_registry: Mapping[str,Mapping[str,object]],
    trusted_native_pose_registry: Mapping[str,Mapping[str,object]],
    trusted_native_skin_registry: Mapping[str,Mapping[str,object]],
    trusted_chain_teacher_registry: Mapping[str,Mapping[str,object]],
    tensor_digest,
    axis_sequence_digest,
    frozen_codec_digest,
    trusted_humanoid_semantic_registry: Mapping[str,Mapping[str,object]] | None = None,
    trusted_humanoid_body_registry: Mapping[str,Mapping[str,object]] | None = None,
    trusted_humanoid_joint_owner_registry: Mapping[str,Mapping[str,object]] | None = None,
    native_probe_seed:int=0,
    live_component_court=None,
    native_only: bool = False,
    capture_live_query: bool = False,
) -> ProductSeededAXISMIRAResultV1:
    weights.validate()
    if type(capture_live_query) is not bool or (capture_live_query and not native_only):
        raise ValueError("RSS_VNEXT_PREMESH_LIVE_CAPTURE_POLICY")
    native_live_query=None
    if type(native_only) is not bool:
        raise ValueError("RSS_VNEXT_PREMESH_NATIVE_POLICY")
    if native_only:
        # Research arm, not product evidence: candidate-indexed objectives
        # remain deferred, never asserted to have passed without M*.
        if (mesh is not None or live_component_court is not None
            or structural_memory is not None or weights.source_r3_skin <= 0
            or model.cfg.axis_body_role_policy != "ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"):
            raise ValueError("RSS_VNEXT_PREMESH_NATIVE_DOMAIN")
        from dataclasses import replace
        weights=replace(weights,source_skin=0.,source_skin_kl=0.,posed_surface=0.,
            dynamic_surface=0.,hard_skin=0.,chain_skin=0.,humanoid_aux_semantic=0.,
            profiled_skin=0.,student_pivot_fk=0.)
        weights.validate()
    chain_fields=(
        batch.axis_chain_joint_ids,batch.axis_chain_vertex_mask,
        batch.axis_chain_teacher_admission_key,
    )
    if not native_only and weights.chain_skin<=0 and any(x is not None and x!='' if isinstance(x,str) else x is not None for x in chain_fields):
        raise ValueError("RSS_VNEXT_CHAIN_TEACHER_DISABLED_BUT_PRESENT")
    humanoid_fields = (
        getattr(batch, "source_humanoid_vertex_label_ids", None),
        getattr(batch, "source_humanoid_vertex_label_mask", None),
        getattr(batch, "source_humanoid_semantic_admission_key", ""),
    )
    if not native_only and weights.humanoid_aux_semantic <= 0 and any(
        x is not None and x != "" if isinstance(x,str) else x is not None
        for x in humanoid_fields
    ):
        raise ValueError("RSS_VNEXT_HUMANOID_SEMANTIC_TEACHER_DISABLED_BUT_PRESENT")
    body_fields = (
        getattr(batch, "source_humanoid_body_joint_xyz", None),
        getattr(batch, "source_humanoid_body_joint_mask", None),
        getattr(batch, "source_humanoid_body_admission_key", ""),
    )
    if weights.humanoid_body_alignment <= 0 and any(
        x is not None and x != "" if isinstance(x,str) else x is not None
        for x in body_fields
    ):
        raise ValueError("RSS_VNEXT_HUMANOID_BODY_TEACHER_DISABLED_BUT_PRESENT")
    aux_joint_owner_fields = (
        getattr(batch,"source_humanoid_aux_joint_label_ids",None),
        getattr(batch,"source_humanoid_aux_joint_mask",None),
        getattr(batch,"source_humanoid_aux_joint_admission_key",""),
    )
    if weights.humanoid_aux_joint_owner<=0 and any(
        x is not None and x!="" if isinstance(x,str) else x is not None
        for x in aux_joint_owner_fields
    ):
        raise ValueError("RSS_VNEXT_AUX_JOINT_OWNER_TEACHER_DISABLED_BUT_PRESENT")
    if getattr(teacher,"native_r3_skin_field_teacher",None) is not None and weights.source_r3_skin<=0:
        raise ValueError("RSS_VNEXT_NATIVE_R3_SOURCE_UNCONSUMED")
    if not weights.enabled:
        if batch.axis_teacher_sequence is not None or batch.axis_teacher_admission_key:
            raise ValueError("RSS_VNEXT_SEEDED_AXIS_UNCONSUMED_SOURCE_TRUTH")
        return ProductSeededAXISMIRAResultV1(None,None,None,None,None,None,0)
    seq=batch.axis_teacher_sequence
    key=batch.axis_teacher_admission_key
    if (
        not isinstance(seq,AXISSequenceV6) or not key
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or (not native_only and (mesh is None or mesh.seeded_surface is None
            or mesh.seeded_surface.original_vertex_count<3))
    ):
        raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_SOURCE_REQUIRED")
    row=trusted_axis_teacher_registry.get(key)
    expected={
        "admission_status":"QUALIFIED_SOURCE_RIG_SKIN_TOKEN_TEACHER",
        "dataset_manifest_sha256":dataset_manifest_sha256,
        "source_qualification_key":batch.source_qualification_key,
        "architecture_id":AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        "teacher_sequence_sha256":axis_sequence_digest(seq),
        "mira_codec_state_sha256":frozen_codec_digest(model),
        "source_asset_sha256":teacher.source_asset_sha256,
        "observed_rgba_sha256":tensor_digest(batch.rgba),
        "observed_camera_sha256":tensor_digest(batch.camera_features),
        "source_binding_sha256":batch.product_source_binding_sha256,
        "combined_generation_checkpoint_sha256":
            batch.product_generation_checkpoint_sha256,
        "source_model_observation_count":2,
        "source_teacher_is_loss_only":True,
        "mesh_context":"SAME_SEEDED_TESSA_MSTAR_NOT_LEGACY_TOKEN_MESH",
        "teacher_semantics":"SOURCE_RIG_AND_PINNED_FSQ_NOT_INFERRED_CONTROLS",
    }
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_RECEIPT_DRIFT")
    if any(p.requires_grad for p in model.mira.codec.parameters()):
        raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_MIRA_CODEC_NOT_FROZEN")
    intervention=(
        row.get("intervention_qualification_status")
            =="QUALIFIED_SOURCE_CONTROL_CONSEQUENCE"
        and isinstance(row.get("source_intervention_sha256"),str)
        and len(row["source_intervention_sha256"])==64
    )
    # Mechanical part grouping is a stronger, independently sourced label
    # than either source-native CHAIN paths or inferred skeleton hierarchy.
    # A bare "WING_L" bone name or missing part graph is NEVER a teacher.
    part_status=row.get("mechanical_part_graph_status")
    part_qualified=(
        part_status=="QUALIFIED_SOURCE_NATIVE_MULTI_CHAIN_PART_PROGRAM"
        and row.get("mechanical_part_teacher_sequence_sha256")
            ==axis_sequence_digest(seq)
        and row.get("mechanical_part_not_bone_name_heuristic") is True
        and isinstance(row.get("mechanical_part_source_evidence_sha256"),str)
        and len(row["mechanical_part_source_evidence_sha256"])==64
        and (weights.chain_skin>0 or weights.source_r3_skin>0)
        and model.cfg.axis_mechanical_part_policy
            == "EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1"
    )
    if part_status is not None and not part_qualified:
        raise ValueError("RSS_VNEXT_PART_GRAPH_SOURCE_RECEIPT_UNQUALIFIED")
    # Never recompute a weaker H here: TESSA and AXIS must see the same
    # constructed source + native FlexiCubes witness memory as inference.
    if not native_only and (
        not isinstance(structural_memory,Tensor)
        or structural_memory.ndim!=3 or structural_memory.shape[0]!=1
        or structural_memory.shape[-1]!=model.cfg.tessa.d_model
        or structural_memory.device!=mesh.rest_vertices_iris.device
        or not bool(torch.isfinite(structural_memory).all())
    ):
        raise ValueError("RSS_VNEXT_SEEDED_AXIS_STRUCTURAL_MEMORY_INVALID")
    # The loss-only native source JOINT coordinates must not be fed back
    # into the causal teacher-forced model as "known" body positions.
    # Predict body positions on final M*, quantize them exactly as in
    # free-running generate_events(), then use that prefix for EVERY
    # AXIS/MIRA/auxiliary forward in this training batch.
    learned_body_prediction = None
    pre_mesh_context = None
    if native_only:
        from .pre_mesh_control_context_v1 import build_pre_mesh_control_context_v1
        pre_mesh_context=build_pre_mesh_control_context_v1(model,state)
        learned_body_prediction=pre_mesh_context.body_alignment
        model_sequence=seq  # V2 role-addressed graph, no locked teacher prefix.
    elif getattr(model,"humanoid_body_aligner",None) is not None:
        learned_body_prediction=model.humanoid_body_aligner(
            vertex_xyz=mesh.rest_vertices_iris,
            vertex_features=mesh.local_features,vertex_mass=model._surface_conditioning_mass(mesh)[0],
        )
        model_sequence=(
            conditioned_axis_body_prefix_v1(
                seq,
                aligned_body_joint_xyz=learned_body_prediction.aligned_joint_xyz,
                template_parents=learned_body_prediction.parents,
                config=model.axis.config,
            )
            if model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" else seq
        )
    else:
        model_sequence=seq
    memory=(pre_mesh_context.memory if native_only else
            model._control_memory(state,structural_memory,mesh))
    source_body_roles_qualified=False
    if model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
        if weights.humanoid_body_alignment>0:
            body_key=getattr(batch,"source_humanoid_body_admission_key","")
            receipt=(trusted_humanoid_body_registry or {}).get(body_key)
            source_joint_roles=seq.pointer_b[
                seq.kind_ids==int(RigTokenKindV6.JOINT)
            ]
            if (
                not isinstance(receipt,Mapping)
                or receipt.get("source_joint_role_address_sha256")
                    !=tensor_digest(source_joint_roles)
                or receipt.get("joint_role_bindings_source_reviewed") is not True
                or receipt.get("nonrole_joint_addresses_reviewed") is not True
                or receipt.get("template_sha256")
                    !=model.cfg.humanoid_body_template_sha256
            ):
                raise ValueError("RSS_VNEXT_DYNAMIC_BODY_ROLE_SOURCE_NOT_QUALIFIED")
            # Reject inconsistent reviewed role ancestry even on a batch
            # without auxiliary labels; match the generation grammar.
            from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
            joint_positions=seq.kind_ids[0]==int(RigTokenKindV6.JOINT)
            source_body_path_mask_v2(
                joint_parents=seq.pointer_a[0,joint_positions],
                joint_roles=seq.pointer_b[0,joint_positions],
                role_parents=model.cfg.humanoid_body_template_parents,
            )
            source_body_roles_qualified=True
        elif bool((seq.pointer_b[seq.kind_ids==int(RigTokenKindV6.JOINT)]>=0).any()):
            # The source teacher cannot silently train a new role head
            # without a separate body-role provenance receipt.
            raise ValueError("RSS_VNEXT_DYNAMIC_BODY_ROLE_UNCONSUMED_TEACHER")
    axis_loss,axis_parts=qualified_axis_rig_skin_sequence_loss_v6(
        model.axis,memory,seq,
        tokens_per_joint=model.cfg.skin_tokens_per_joint,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        control_intervention_qualified=intervention,
        # Non-control CHAIN events are teachable from independently admitted
        # source joint-parent and skin partitions, not from control motion.
        # Exact registry, M* and causal chain replay are checked below before
        # this objective may return to the optimizer.
        structural_chains_qualified=weights.chain_skin>0 or part_qualified,
        mechanical_part_graph_qualified=part_qualified,
        dense_joint_structure_boost=model.cfg.axis_dense_joint_structure_boost,
        dense_joint_threshold=model.cfg.axis_dense_joint_threshold,
        student_coordinate_prefix_mix=weights.axis_student_coordinate_prefix_mix,
        source_body_roles_qualified=source_body_roles_qualified,
        source_body_role_count=(
            len(model.cfg.humanoid_body_template_joint_names)
            if source_body_roles_qualified else 0
        ),
        # Native rig/skin alone never proves the *absence* of authored
        # controls, constraints, or auxiliary chains.
        control_absence_qualified=(
            row.get("source_authored_control_graph_status")
                == "VERIFIED_NO_AUTHORED_CONTROLS"
        ),
        chain_absence_qualified=(
            row.get("source_auxiliary_chain_status")
                == "VERIFIED_NO_AUXILIARY_CHAINS"
        ) and weights.chain_skin<=0,
        # Bind-local frame matrices do not imply observed physical DOF/limits.
        frame_dof_qualified=(
            row.get("source_joint_dof_qualification_status")
                == "QUALIFIED_SOURCE_JOINT_DOF_LIMITS"
        ),
        locked_body_template_parents=(
            model.humanoid_body_aligner.template.parents
            if model.humanoid_body_aligner is not None
            and model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" else None
        ),
        body_conditioning_sequence=(
            model_sequence
            if model.humanoid_body_aligner is not None
            and model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" else None
        ),
    )
    total=weights.axis_program*axis_loss
    body_alignment_loss = None
    eligible_body_joints = 0
    if weights.humanoid_body_alignment>0:
        xyz,mask,key=body_fields
        aligner=getattr(model,"humanoid_body_aligner",None)
        if (
            aligner is None or not isinstance(xyz,Tensor)
            or not isinstance(mask,Tensor) or not isinstance(key,str)
            or not key or not isinstance(trusted_humanoid_body_registry,Mapping)
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_BODY_SOURCE_OR_ALIGNER_MISSING")
        template=aligner.template
        joint_positions=torch.where(
            seq.kind_ids[0]==int(RigTokenKindV6.JOINT)
        )[0]
        if model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1":
            if (
                joint_positions.numel()<template.joint_count
                or tuple(int(i) for i in seq.pointer_a[
                    0,joint_positions[:template.joint_count]
                ].tolist())!=template.parents
            ):
                raise ValueError("RSS_VNEXT_HUMANOID_BODY_SOURCE_TEMPLATE_TOPOLOGY")
        else:
            joint_roles=seq.pointer_b[0,joint_positions]
            known=joint_roles[joint_roles>=0]
            if (
                not source_body_roles_qualified
                or int(joint_roles.numel())<1
                or torch.unique(known).numel()!=known.numel()
                or bool(((known<0)|(known>=template.joint_count)).any())
                or not bool(torch.isin(
                    torch.nonzero(mask[0],as_tuple=False).flatten(),
                    known,
                ).all())
            ):
                raise ValueError("RSS_VNEXT_HUMANOID_BODY_ROLE_BINDING_DRIFT")
        binding=trusted_humanoid_body_registry.get(key)
        expected={
            "admission_status":"QUALIFIED_SOURCE_NATIVE_HUMANOID_BODY_MSTAR",
            "dataset_manifest_sha256":dataset_manifest_sha256,
            "source_qualification_key":batch.source_qualification_key,
            "source_asset_sha256":teacher.source_asset_sha256,
            "mstar_topology_address_sha256":(None if native_only else
                seeded_mstar_teacher_address_sha256_v1(mesh.seeded_surface)),
            "template_sha256":template.template_sha256,
            "axis_teacher_sequence_sha256":axis_sequence_digest(seq),
            "source_body_joint_xyz_sha256":tensor_digest(xyz),
            "source_body_joint_mask_sha256":tensor_digest(mask),
            "source_teacher_is_loss_only":True,
            "body_teacher_source":"INDEPENDENT_REVIEWED_NATIVE_JOINTS",
        }
        if model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            expected["source_joint_role_address_sha256"]=tensor_digest(
                seq.pointer_b[seq.kind_ids==int(RigTokenKindV6.JOINT)]
            )
            expected["joint_role_bindings_source_reviewed"]=True
            expected["nonrole_joint_addresses_reviewed"]=True
        if isinstance(binding,Mapping) and binding.get("admission_status")=="QUALIFIED_SOURCE_NATIVE_HUMANOID_BODY_JOINT_ADDRESS":
            # Joint coordinates/role identities do not depend on a candidate
            # vertex index. Require independently witnessed native identity.
            if teacher.native_face_layer_samples is None:
                raise ValueError("RSS_VNEXT_NATIVE_BODY_FACE_WITNESS_REQUIRED")
            expected.pop("mstar_topology_address_sha256")
            expected["admission_status"]="QUALIFIED_SOURCE_NATIVE_HUMANOID_BODY_JOINT_ADDRESS"
            expected["source_face_witness_sha256"]=teacher.native_face_layer_samples.receipt_sha256()
        if native_only and expected["admission_status"]!="QUALIFIED_SOURCE_NATIVE_HUMANOID_BODY_JOINT_ADDRESS":
            raise ValueError("RSS_VNEXT_PREMESH_NATIVE_BODY_ADDRESS_REQUIRED")
        if not isinstance(binding,Mapping) or any(
            binding.get(name)!=value for name,value in expected.items()
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_BODY_RECEIPT_DRIFT")
        if learned_body_prediction is None:
            raise RuntimeError("RSS_VNEXT_HUMANOID_BODY_MODEL_PREDICTION_MISSING")
        body_prediction=learned_body_prediction
        body_losses=qualified_body_alignment_losses_v1(
            body_prediction, source_body_joint_xyz=xyz,
            source_joint_mask=mask,template=template,
        )
        body_alignment_loss=body_losses["total"]
        eligible_body_joints=int(mask.sum().item())
        total=total+weights.humanoid_body_alignment*body_alignment_loss
    aux_joint_owner_loss=None
    aux_part_category_loss=None
    eligible_aux_part_categories=0
    eligible_aux_joint_owners=0
    if weights.humanoid_aux_joint_owner>0:
        joint_ids,joint_mask,joint_key=aux_joint_owner_fields
        ownership_head=getattr(model,"humanoid_auxiliary_joint_owner",None)
        if (
            ownership_head is None
            or not isinstance(joint_ids,Tensor)
            or not isinstance(joint_mask,Tensor)
            or not isinstance(joint_key,str) or not joint_key
            or not isinstance(trusted_humanoid_joint_owner_registry,Mapping)
            or not part_qualified
        ):
            raise ValueError("RSS_VNEXT_AUX_OWNER_SOURCE_OR_PART_GRAPH_MISSING")
        owner_receipt=trusted_humanoid_joint_owner_registry.get(joint_key)
        expected_owner={
            "admission_status":"QUALIFIED_SOURCE_NATIVE_AUX_JOINT_SEMANTIC",
            "dataset_manifest_sha256":dataset_manifest_sha256,
            "source_qualification_key":batch.source_qualification_key,
            "source_asset_sha256":teacher.source_asset_sha256,
            "mstar_topology_address_sha256":(None if native_only else
                seeded_mstar_teacher_address_sha256_v1(mesh.seeded_surface)),
            "taxonomy_sha256":model.cfg.humanoid_auxiliary_taxonomy_sha256,
            "axis_teacher_sequence_sha256":axis_sequence_digest(seq),
            "native_joint_labels_sha256":tensor_digest(joint_ids),
            "native_joint_mask_sha256":tensor_digest(joint_mask),
            "source_teacher_is_loss_only":True,
            "semantic_label_authority":"REVIEWED_NATIVE_AUXILIARY_JOINT",
            "mechanical_part_graph_qualified":True,
        }
        if isinstance(owner_receipt,Mapping) and owner_receipt.get("admission_status")=="QUALIFIED_SOURCE_NATIVE_AUX_JOINT_ADDRESS":
            native_field=getattr(teacher,"native_r3_skin_field_teacher",None)
            if (weights.source_r3_skin<=0 or native_field is None
                or native_field.native_humanoid_labels is None
                or native_field.native_humanoid_mask is None
                or teacher.native_face_layer_samples is None):
                raise ValueError("RSS_VNEXT_NATIVE_AUX_JOINT_SEMANTIC_WITNESS_REQUIRED")
            expected_owner.pop("mstar_topology_address_sha256")
            expected_owner["admission_status"]="QUALIFIED_SOURCE_NATIVE_AUX_JOINT_ADDRESS"
            expected_owner["source_face_witness_sha256"]=teacher.native_face_layer_samples.receipt_sha256()
        elif weights.chain_skin<=0 or weights.humanoid_aux_semantic<=0:
            raise ValueError("RSS_VNEXT_CANDIDATE_AUX_OWNER_REQUIRES_CANDIDATE_TRUTH")
        if native_only and expected_owner["admission_status"]!="QUALIFIED_SOURCE_NATIVE_AUX_JOINT_ADDRESS":
            raise ValueError("RSS_VNEXT_PREMESH_NATIVE_AUX_ADDRESS_REQUIRED")
        if not isinstance(owner_receipt,Mapping) or any(
            owner_receipt.get(k)!=v for k,v in expected_owner.items()
        ):
            raise ValueError("RSS_VNEXT_AUX_OWNER_SOURCE_RECEIPT_DRIFT")
        body_path_mask=None
        if model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
            if not source_body_roles_qualified:
                raise ValueError("RSS_VNEXT_AUX_OWNER_REQUIRES_REVIEWED_BODY_ROLE_ADDRESSES")
            joint_pos=seq.kind_ids[0]==int(RigTokenKindV6.JOINT)
            body_path_mask=source_body_path_mask_v2(
                joint_parents=seq.pointer_a[0,joint_pos],
                joint_roles=seq.pointer_b[0,joint_pos],
                role_parents=model.cfg.humanoid_body_template_parents,
            )[None]
            if joint_mask.shape!=body_path_mask.shape or bool((joint_mask & body_path_mask).any()):
                raise ValueError("RSS_VNEXT_AUX_OWNER_BODY_PATH_SOURCE_CONFLICT")
        if native_only:
            joint_pos=torch.where(model_sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
            if (pre_mesh_context.category_context is None or not joint_pos.numel()
                or bool((joint_pos==0).any())):
                raise ValueError("RSS_VNEXT_PREMESH_NATIVE_AUX_CAUSAL_DOMAIN")
            owner_pred=ownership_head(
                joint_hidden=model.axis(memory,model_sequence)["hidden"][:,joint_pos-1],
                predicted_category_context=pre_mesh_context.category_context,
            )
        else:
            owner_pred=model._humanoid_auxiliary_joint_semantics_v1(
                mesh=mesh,axis_hidden=model.axis(
                    memory,model_sequence
                )["hidden"],rig_sequence=model_sequence,
            )
        if owner_pred is None:
            raise ValueError("RSS_VNEXT_AUX_OWNER_PREDICTION_MISSING")
        aux_joint_owner_loss=ownership_head.qualified_joint_label_loss(
            owner_pred,
            source_auxiliary_joint_category_ids=joint_ids,
            source_auxiliary_joint_mask=joint_mask,
        )
        eligible_aux_joint_owners=int(joint_mask.sum().item())
        total=total+weights.humanoid_aux_joint_owner*aux_joint_owner_loss
        if weights.humanoid_aux_part_category>0:
            qualified_part=qualified_humanoid_part_category_loss_v1(
                category_logits=owner_pred.category_logits,
                source_joint_category_ids=joint_ids,
                source_joint_category_mask=joint_mask,
                part_graph=decode_axis_mechanical_part_graph_v1(seq),
                body_joint_count=(
                    None if model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                    else model.humanoid_body_aligner.template.joint_count
                ),
                category_count=ownership_head.category_count,
                body_role_joint_mask=(
                    body_path_mask
                    if model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                    else None
                ),
            )
            aux_part_category_loss=qualified_part.loss
            eligible_aux_part_categories=qualified_part.qualified_part_count
            total=total+(
                weights.humanoid_aux_part_category*aux_part_category_loss
            )
    humanoid_semantic_loss = None
    eligible_humanoid_vertices = 0
    if weights.humanoid_aux_semantic > 0:
        labels,mask,key = humanoid_fields
        head = getattr(model, "humanoid_semantic_auxiliary", None)
        if (
            head is None or not isinstance(labels, Tensor)
            or not isinstance(mask, Tensor) or not isinstance(key,str)
            or not key or not isinstance(trusted_humanoid_semantic_registry,Mapping)
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_SEMANTIC_SOURCE_OR_HEAD_MISSING")
        row = trusted_humanoid_semantic_registry.get(key)
        expected = {
            "admission_status": "QUALIFIED_SOURCE_NATIVE_VERTEX_SEMANTIC_MSTAR",
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "source_qualification_key": batch.source_qualification_key,
            "source_asset_sha256": teacher.source_asset_sha256,
            "mstar_topology_address_sha256":
                seeded_mstar_teacher_address_sha256_v1(mesh.seeded_surface),
            "taxonomy_sha256": head.taxonomy_sha256,
            "vertex_label_sha256": tensor_digest(labels),
            "vertex_mask_sha256": tensor_digest(mask),
            "source_teacher_is_loss_only": True,
            "semantic_label_authority": "INDEPENDENT_REVIEWED_NATIVE_VERTEX",
        }
        if not isinstance(row,Mapping) or any(
            row.get(name) != value for name,value in expected.items()
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_SEMANTIC_RECEIPT_DRIFT")
        prediction = head(mesh.local_features)
        humanoid_semantic_loss = head.source_qualified_loss(
            prediction, labels, mask,
        )
        eligible_humanoid_vertices = int(mask.sum().item())
        total = total + weights.humanoid_aux_semantic * humanoid_semantic_loss
    skin_loss=pose_loss=dynamic_loss=hard_loss=chain_loss=None
    source_skin_kl_loss=None
    profile=None
    pivot_fk=None
    source_skin_kl_vertices=0
    pose_count=0
    predicted_posed_vertices=None
    chain_count=0
    needs_skin=any(v>0 for v in (
        weights.source_skin,weights.source_skin_kl,weights.posed_surface,
        weights.dynamic_surface,weights.hard_skin,weights.chain_skin,
    ))
    if needs_skin:
        # M* can move continuously under H(x); its discrete face, component,
        # layer and original-parent identity MUST be exactly teacher-pinned.
        active_mstar_topology_address_sha256=seeded_mstar_teacher_address_sha256_v1(
            mesh.seeded_surface,
        )
        if not bool((seq.kind_ids==int(RigTokenKindV6.SKIN_CODE)).any()):
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_SKIN_TOKEN_REQUIRED")
        if teacher.native_face_layer_samples is None:
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_SOURCE_FACE_REQUIRED")
        requires_pose=weights.posed_surface>0 or weights.dynamic_surface>0
        pose_support=(
            teacher.native_pose_transport is not None
            and teacher.native_dynamic_importance is not None
            and teacher.native_dynamic_importance.source_absolute_g3_within_limits
            and all(v is not None for v in (
                teacher.source_candidate_skin,teacher.source_candidate_posed,
                teacher.source_pose_matrices,teacher.source_pose_mask,
            ))
        )
        if requires_pose and not pose_support:
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_NATIVE_POSE_REQUIRED")
        spatial_skin_mask = None
        if sum(t is not None for t in (
            teacher.native_skin_transport,
            teacher.native_spatial_skin_transport,
            teacher.native_sparse_skin_transport,
            teacher.native_pose_transport,
        ))>1:
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_COMPETING_NATIVE_SKIN_TEACHERS")
        if teacher.native_skin_transport is not None:
            if not isinstance(teacher.native_skin_transport,SourceNativeCandidateSkinTransportV1):
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_NATIVE_SKIN_TYPE_INVALID")
            if requires_pose:
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_SKIN_CANNOT_SUBSTITUTE_FOR_POSE")
            # This independent exact source-native face->candidate M* transport
            # needs no clip or fabricated rest-motion matrices. The qualifier
            # authenticates rights, native vertex skin and barycentric support.
            source_skin=teacher.native_skin_transport.replay(
                witness=teacher.native_face_layer_samples,
                candidate_faces=mesh.faces,
                candidate_rest=mesh.rest_vertices_iris,
                trusted_source_registry=trusted_native_skin_registry,
                dataset_manifest_sha256=dataset_manifest_sha256,
                expected_axis_teacher_sequence_sha256=axis_sequence_digest(seq),
                active_mstar_topology_address_sha256=active_mstar_topology_address_sha256,
            )
        elif teacher.native_spatial_skin_transport is not None:
            if requires_pose:
                raise ValueError("RSS_VNEXT_SPATIAL_SKIN_CANNOT_SUBSTITUTE_FOR_POSE")
            if not isinstance(
                teacher.native_spatial_skin_transport,SourceNativeSpatialSkinTransportV1
            ):
                raise ValueError("RSS_VNEXT_SPATIAL_SKIN_TEACHER_TYPE")
            source_skin, spatial_skin_mask = teacher.native_spatial_skin_transport.replay(
                witness=teacher.native_face_layer_samples,
                candidate_faces=mesh.faces,
                candidate_rest=mesh.rest_vertices_iris,
                active_mstar_topology_address_sha256=active_mstar_topology_address_sha256,
                trusted_source_registry=trusted_native_skin_registry,
                dataset_manifest_sha256=dataset_manifest_sha256,
                expected_axis_teacher_sequence_sha256=axis_sequence_digest(seq),
            )
        elif teacher.native_sparse_skin_transport is not None:
            # Native M0 identity is independently registered, not inferred
            # from IRIS/TESSA rest position or semantic component labels.
            sparse_source=teacher.native_sparse_skin_transport
            witness=teacher.native_face_layer_samples
            if not isinstance(sparse_source,NativeSparseSkinMStarTeacherV1):
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_NATIVE_SPARSE_SKIN_TYPE")
            if requires_pose:
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_SKIN_CANNOT_SUBSTITUTE_FOR_POSE")
            if (
                sparse_source.source_asset_sha256!=teacher.source_asset_sha256
                or sparse_source.source_qualification_key!=teacher.source_qualification_key
                or not torch.equal(sparse_source.native_faces,witness.faces)
                or not torch.equal(sparse_source.native_rest_vertices,witness.vertices)
            ):
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_NATIVE_SPARSE_FACE_WITNESS")
            support=replay_native_sparse_skin_on_mstar_v1(
                source=sparse_source,
                mstar=mesh.seeded_surface,
                candidate_rest=mesh.rest_vertices_iris,
                active_mstar_topology_address_sha256=active_mstar_topology_address_sha256,
                trusted_source_registry=trusted_native_skin_registry,
                dataset_manifest_sha256=dataset_manifest_sha256,
                expected_axis_teacher_sequence_sha256=axis_sequence_digest(seq),
            )
            # The model's current loss family expects a [1,V,J] target.
            # Materialize that SMALL target only here AFTER an independently
            # qualified source->M* transport. The 4/8-sparse source itself
            # never becomes a dense FSQ encoder input or student H(x).
            source_skin=torch.zeros(
                (1,len(support.indices[0]),sparse_source.native_joint_count),
                device=mesh.rest_vertices_iris.device,
                dtype=mesh.rest_vertices_iris.dtype,
            ).scatter_add_(2,support.indices,support.weights)
        elif pose_support:
            # Pose-qualified legacy path remains unchanged for source-animated
            # assets and is mandatory for posed/dynamic deformation objectives.
            source_receipt=trusted_native_pose_registry.get(
                teacher.source_qualification_key,
            )
            if not isinstance(source_receipt,Mapping):
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_NATIVE_POSE_RECEIPT")
            validate_source_native_pose_candidate_teacher_v1(
                support=teacher.native_pose_transport,
                native_face_witness=teacher.native_face_layer_samples,
                candidate_faces=mesh.faces,
                candidate_rest=mesh.rest_vertices_iris,
                active_mstar_topology_address_sha256=active_mstar_topology_address_sha256,
                source_candidate_skin=teacher.source_candidate_skin,
                source_candidate_posed=teacher.source_candidate_posed,
                source_pose_mask=teacher.source_pose_mask,
                source_pose_matrices=teacher.source_pose_matrices,
                teacher_source_asset_sha256=teacher.source_asset_sha256,
                teacher_receipt=source_receipt,
                trusted_source_registry=trusted_native_pose_registry,
            )
            source_skin=teacher.source_candidate_skin
        else:
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_NATIVE_SKIN_SUPPORT_REQUIRED")
        supervise_component_attention=(
            weights.chain_skin>0 and part_qualified
            and model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
        )
        controls=model.axis(
            memory,model_sequence,
            **({"return_causal_hidden":True} if supervise_component_attention else {}),
        )
        geodesic_workspace=None
        if weights.hard_skin>0 and model.mira.hierarchical_skin is not None:
            from .humanoid_reciprocal_skin_v1 import ExactGeodesicReplayWorkspaceV1
            geodesic_workspace=ExactGeodesicReplayWorkspaceV1()
        skin_output=model.mira(
            mesh.mechanics_local_features,mesh.rest_vertices_iris,
            controls["hidden"],controls["skin_code_logits"],model_sequence,
            vertex_normals=mesh.normals,faces=mesh.faces,
            return_dense_weights=weights.source_skin_kl>0,
            **({"geodesic_workspace":geodesic_workspace} if geodesic_workspace is not None else {}),
        )
        if weights.source_skin_kl>0:
            skin,valid,joint_state,dense_skin=skin_output
        else:
            skin,valid,joint_state=skin_output
            dense_skin=None
        if (
            skin.shape!=source_skin.shape
            or valid.shape[0]!=1
            or int(valid[0].sum())!=skin.shape[-1]
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_MIRA_SKIN_ADDRESS_DRIFT")
        if weights.chain_skin>0:
            cids=batch.axis_chain_joint_ids
            vmask=batch.axis_chain_vertex_mask
            receipt=trusted_chain_teacher_registry.get(
                batch.axis_chain_teacher_admission_key,
            )
            if (
                not isinstance(cids,Tensor) or not isinstance(vmask,Tensor)
                or not isinstance(receipt,Mapping)
                or any(receipt.get(k)!=v for k,v in {
                    "admission_status":"QUALIFIED_SOURCE_NATIVE_JOINT_CHAIN_OWNERSHIP",
                    "dataset_manifest_sha256":dataset_manifest_sha256,
                    "source_qualification_key":batch.source_qualification_key,
                    "source_asset_sha256":teacher.source_asset_sha256,
                    "axis_teacher_sequence_sha256":axis_sequence_digest(seq),
                    "source_candidate_skin_sha256":tensor_digest(source_skin),
                    "joint_chain_ids_sha256":tensor_digest(cids),
                    "qualified_vertex_mask_sha256":tensor_digest(vmask),
                    "chain_supervision":"SOURCE_NATIVE_PARTITION_NOT_NAMED_BONE_HEURISTIC",
                }.items())
            ):
                raise ValueError("RSS_VNEXT_CHAIN_TEACHER_UNQUALIFIED_OR_DRIFT")
            # Native source ownership must agree with the *same* causal
            # AXIS chain path program the student learns. Source bone names,
            # part segments or teacher-only labels cannot substitute for a
            # valid inference-time CHAIN event graph.
            assert_qualified_chain_partition_matches_axis_v1(seq,cids)
            chain=qualified_source_chain_skin_loss_v1(
                predicted_skin=skin,source_skin=source_skin,
                joint_chain_ids=cids,qualified_vertex_mask=(
                    vmask if spatial_skin_mask is None else
                    vmask & spatial_skin_mask[None]
                ),
            )
            chain_loss=chain.total
            # V2 learns the area-weighted native deform influence of each
            # actual M* component over declared PARTs. This is a subterm
            # of the existing chain_skin objective, not semantic ownership.
            if part_qualified and model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
                component_part=component_part_influence_loss_v1(
                    predicted_skin=skin,source_skin=source_skin,
                    vertex_xyz=mesh.rest_vertices_iris[0],
                    faces=mesh.faces,component_ids=mesh.vertex_component_ids,
                    qualified_vertex_mask=(
                        vmask if spatial_skin_mask is None else
                        vmask & spatial_skin_mask[None]
                    ),
                    part_graph=decode_axis_mechanical_part_graph_v1(seq),
                )
                chain_loss=chain_loss+component_part.loss
                aux_count=sum(
                    kind=="AUXILIARY"
                    for kind in model.cfg.humanoid_auxiliary_class_kinds
                )
                component_keys=torch.unique(
                    mesh.vertex_component_ids,sorted=True,
                ).repeat_interleave(aux_count)
                grounding=qualified_axis_component_part_attention_loss_v1(
                    axis=model.axis,memory=memory,
                    causal_hidden=controls["causal_hidden"],
                    sequence=model_sequence,
                    component_key_ids=component_keys,
                    source_component_ids=component_part.component_ids,
                    source_component_part_mass=component_part.source_mass,
                )
                chain_loss=chain_loss+grounding
            chain_count=chain.eligible_vertex_count
            total=total+weights.chain_skin*chain_loss
        surface_mass=tessa_vertex_surface_mass_v1(mesh.rest_vertices_iris,mesh.faces)
        if weights.source_skin>0:
            skin_loss=surface_skin_smooth_l1_v1(
                skin,source_skin,surface_mass,spatial_skin_mask,
            )
            total=total+weights.source_skin*skin_loss
        if weights.source_skin_kl>0:
            if dense_skin is None or dense_skin.shape!=source_skin.shape:
                raise ValueError("RSS_VNEXT_NATIVE_SKIN_KL_DENSE_DOMAIN_REQUIRED")
            if (
                bool((source_skin<0).any())
                or not bool(torch.allclose(
                    source_skin.sum(dim=-1) if spatial_skin_mask is None
                    else source_skin[:,spatial_skin_mask].sum(dim=-1),
                    torch.ones_like(source_skin[...,0]) if spatial_skin_mask is None
                    else torch.ones_like(source_skin[:,spatial_skin_mask,0]),
                    atol=1.e-4,rtol=0.,
                ))
            ):
                raise ValueError("RSS_VNEXT_NATIVE_SKIN_KL_SOURCE_SIMPLEX")
            eps=1.e-8
            # Keep KL floors representable under AMP. In FP16,
            # 1e-8 becomes zero, and zero-source × log(0) produces NaN.
            # Preserve FP64 for numerical reference courts.
            probability_dtype=(
                torch.float64 if dense_skin.dtype==torch.float64 else torch.float32
            )
            source_prob=source_skin.to(probability_dtype).clamp_min(0.)
            pred_prob=dense_skin.to(probability_dtype).clamp_min(eps)
            # KL(W_source || W_student), averaged per true final-M* vertex.
            # UNKNOWN unlabeled semantic classes do not supply zero weights:
            # this objective uses only independent source-native skin truth.
            kl=(source_prob*(
                source_prob.clamp_min(eps).log()-pred_prob.log()
            )).sum(dim=-1)
            kl=surface_distribution_reduce_v1(kl,surface_mass,spatial_skin_mask)
            if not bool(torch.isfinite(kl)):
                raise ValueError("RSS_VNEXT_NATIVE_SKIN_KL_NONFINITE")
            source_skin_kl_loss=kl
            source_skin_kl_vertices=(int(source_skin.shape[1]) if spatial_skin_mask is None
                                     else int(spatial_skin_mask.sum().item()))
            total=total+weights.source_skin_kl*source_skin_kl_loss
        if weights.posed_surface>0:
            posed=posed_lbs_from_joint_matrices(
                mesh.rest_vertices_iris,skin,teacher.source_pose_matrices,
            )
            predicted_posed_vertices=posed
            source_pose=teacher.source_candidate_posed
            mask=teacher.source_pose_mask
            position=F.smooth_l1_loss(
                posed[mask],source_pose[mask],
            )
            strain=exact_m_qualified_pose_strain_v1(
                rest_xyz=mesh.rest_vertices_iris,
                faces=mesh.faces,
                predicted_poses=posed,
                source_native_posed=source_pose,
                source_pose_mask=mask,
                source_candidate_skin=source_skin,
                scale=mesh.rest_vertices_iris.detach().new_tensor(1.),
            )
            pose_loss=position+strain["total"]
            pose_count=int(strain["qualified_face_pose_count"].item())
            total=total+weights.posed_surface*pose_loss
            if weights.profiled_skin>0:
                profile=conditional_native_matrix_skin_profile_v1(
                    rest=mesh.rest_vertices_iris,faces=mesh.faces,
                    predicted_skin=skin,native_skin=source_skin,
                    matrices=teacher.source_pose_matrices,
                    target=source_pose,mask=mask,
                )
                total=total+weights.profiled_skin*profile.prediction_gap_loss
            if weights.student_pivot_fk>0:
                if model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1":
                    raise ValueError("RSS_VNEXT_STUDENT_PIVOT_FK_LOCKED_PREFIX_UNSUPPORTED")
                pivot_fk=teacher_addressed_student_pivot_fk_v1(
                    coord_logits=controls["coord_logits"],sequence=seq,
                    config=model.axis.config,rest=mesh.rest_vertices_iris,faces=mesh.faces,
                    native_skin=source_skin,matrices=teacher.source_pose_matrices,mask=mask,
                )
                if pivot_fk.loss is not None:
                    total=total+weights.student_pivot_fk*pivot_fk.loss
        if weights.dynamic_surface>0:
            dynamic=model.dynamic_refine(mesh,skin,joint_state)
            posed=posed_lbs_from_joint_matrices(
                dynamic.vertices,dynamic.weights,
                teacher.source_pose_matrices,
            )
            strain=exact_m_qualified_pose_strain_v1(
                rest_xyz=dynamic.vertices,
                faces=mesh.faces,predicted_poses=posed,
                source_native_posed=teacher.source_candidate_posed,
                source_pose_mask=teacher.source_pose_mask,
                source_candidate_skin=source_skin,
                scale=mesh.rest_vertices_iris.detach().new_tensor(1.),
            )
            dynamic_loss=strain["total"]
            total=total+weights.dynamic_surface*dynamic_loss
        if weights.hard_skin>0:
            # Discrete argument is explicitly the MODEL's argmax, never
            # the teacher code sequence. Gradients go to spatial decoder;
            # AXIS learns code logits from qualified causal teacher CE.
            codes=seq.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE)
            pos=torch.where(codes)[0]
            joints=int(valid[0].sum())
            if bool((pos==0).any()) or len(pos)!=joints*model.cfg.skin_tokens_per_joint:
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_MIRA_HARD_CODE_ADDRESS")
            ids=controls["skin_code_logits"][0,pos-1].argmax(dim=-1).reshape(
                1,joints,model.cfg.skin_tokens_per_joint,
            )
            geo_xyz=None
            geo_parents=None
            if model.mira.hierarchical_skin is not None:
                position,parents=axis_joint_rest_from_sequence_v1(
                    model_sequence,model.cfg.axis_config(),
                )
                geo_xyz=position[None]
                geo_parents=torch.tensor(
                    parents,dtype=torch.long,device=position.device,
                )[None]
            hard=model.mira.decode_discrete_skin_v1(
                mesh.mechanics_local_features,mesh.rest_vertices_iris,
                joint_state[:,:joints],ids,vertex_normals=mesh.normals,
                joint_group_ids=axis_joint_group_ids_v1(model_sequence)[None],
                faces=mesh.faces,joint_xyz=geo_xyz,joint_parents=geo_parents,
                **({"geodesic_workspace":geodesic_workspace} if geodesic_workspace is not None else {}),
            )
            if geodesic_workspace is not None:
                geodesic_workspace.clear()
            if hard.shape!=source_skin.shape:
                raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_MIRA_HARD_SKIN_SHAPE")
            hard_loss=surface_skin_smooth_l1_v1(
                hard,source_skin,surface_mass,spatial_skin_mask,
            )
            total=total+weights.hard_skin*hard_loss
    source_r3_loss=None
    source_r3_count=0
    r3_terms=None
    if weights.source_r3_skin>0:
        field_teacher=teacher.native_r3_skin_field_teacher
        if (
            not isinstance(field_teacher,SourceNativeR3SkinFieldTeacherV1)
            or teacher.native_face_layer_samples is None
            or field_teacher.source_face_witness.receipt_sha256()
                !=teacher.native_face_layer_samples.receipt_sha256()
            or field_teacher.source_qualification_key!=teacher.source_qualification_key
            or field_teacher.source_face_witness.source_asset_sha256
                !=teacher.source_asset_sha256
            or not bool((seq.kind_ids==int(RigTokenKindV6.SKIN_CODE)).any())
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_R3_NATIVE_SOURCE_IDENTITY_REQUIRED")
        # Product uses its indexed M* memory; the isolated research arm
        # uses predicted pre-mesh context. Neither conditions AXIS on source
        # geometry. The native indexed query domain is MIRA supervision only.
        r3_controls=model.axis(memory,model_sequence)
        rollout=None
        rollout_role_pivot=None
        rollout_report={}
        # Global optimizer step is checkpointed. Sparse, late-stage probes
        # bound the cost of fully autoregressive inference in training.
        if weights.native_rollout_skin>0 and native_probe_seed%32==0:
            from .axis_rollout_skin_correspondence_v1 import (
                generate_training_rollout_v1,match_rollout_sequences_v1,
            )
            rollout_report={"rollout_attempted":1,"rollout_complete_match":0}
            if (model.cfg.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                or source_body_roles_qualified):
                generated=generate_training_rollout_v1(
                    model,memory,learned_body_prediction,RIG_CONSTRAINT_OPERATOR_IDS_V1)
                if generated is not None:
                    court=match_rollout_sequences_v1(seq,generated,model.axis.config)
                    rollout_report.update(
                        rollout_source_joints=court.source_joint_count,
                        rollout_student_joints=court.student_joint_count,
                        rollout_matched_joints=court.matched_joint_count,
                    )
                    rollout_report["rollout_complete_match"]=int(court.source_to_student is not None)
                    predicted=None
                    # Role coordinates can still learn when a distant root
                    # blocks ALL geometry-based skin correspondence. Reuse
                    # the same causal rescore if the skin court also admits.
                    if (model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                        and source_body_roles_qualified):
                        from .axis_rollout_pose_fk_v1 import role_addressed_rollout_pivot_loss_v1
                        predicted=model.axis(memory,generated)
                        rollout_role_pivot,role_report=role_addressed_rollout_pivot_loss_v1(
                            seq,generated,model.axis.config,predicted["coord_logits"],
                            role_parents=model.cfg.humanoid_body_template_parents,
                        )
                        rollout_report.update(role_report)
                    if court.matched_joint_count>0:
                        from .humanoid_skin_capacity_v1 import MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS
                        if len(field_teacher.source_face_witness.vertices)*court.student_joint_count > MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS:
                            rollout_report["rollout_skin_capacity_abstain"]=1
                        else:
                            if predicted is None:
                                predicted=model.axis(memory,generated)
                            rollout=(generated,court,predicted["hidden"],predicted["skin_code_logits"],predicted["coord_logits"])
                            rollout_report["rollout_partial_match"]=int(court.source_to_student is None)
                else:
                    rollout_report["rollout_resource_exhausted"]=1
            else:
                rollout_report["rollout_source_roles_unqualified"]=1
        source_r3_loss,r3_terms=native_r3_mira_skin_loss_v1(
            model=model,state=state,
            axis_hidden=r3_controls["hidden"],
            axis_skin_code_logits=r3_controls["skin_code_logits"],
            axis_teacher_sequence=model_sequence,
            teacher=field_teacher,
            registry=trusted_native_skin_registry,
            dataset_manifest_sha256=dataset_manifest_sha256,
            axis_sequence_sha256=axis_sequence_digest(seq),
            native_probe_seed=native_probe_seed,native_probe_sequence=seq,
            native_part_graph=decode_axis_mechanical_part_graph_v1(seq) if part_qualified else None,
            native_authored_pose_weight=weights.native_authored_pose,
            live_mstar_mesh=mesh if live_component_court is not None else None,
            live_component_court=live_component_court,
            student_rollout=rollout,student_rollout_weight=weights.native_rollout_skin,
            student_rollout_pose_weight=weights.native_rollout_pose,
            capture_live_query=capture_live_query,
        )
        native_live_query=r3_terms.pop("_live_query",None)
        if capture_live_query and native_live_query is None:
            raise RuntimeError("RSS_VNEXT_PREMESH_LIVE_QUERY_MISSING")
        if rollout_role_pivot is not None:
            # Same scheduled rollout policy, explicit separately audited
            # metric term. It is not a relaxed skin correspondence.
            source_r3_loss=source_r3_loss+weights.native_rollout_skin*rollout_role_pivot
            r3_terms["native_rollout_role_pivot"]=rollout_role_pivot
        r3_terms.update(rollout_report)
        source_r3_count=int(r3_terms["qualified_point_count"])
        total=total+weights.source_r3_skin*source_r3_loss
    if not bool(torch.isfinite(total).all()):
        raise ValueError("RSS_VNEXT_PRODUCT_SEEDED_AXIS_MIRA_LOSS_NONFINITE")
    return ProductSeededAXISMIRAResultV1(
        total=total,axis=axis_loss,skin=skin_loss,
        posed=pose_loss,dynamic=dynamic_loss,hard_skin=hard_loss,
        eligible_pose_faces=pose_count,
        authority=("RESEARCH_NATIVE_PREMESH_LOSS_ONLY_NOT_PRODUCT_REALIZATION"
                   if native_only else "SOURCE_NATIVE_RIG_POSE_LOSS_ONLY_NOT_MODEL_RELEASE"),
        chain_skin=chain_loss,eligible_chain_vertices=chain_count,
        predicted_posed_vertices=predicted_posed_vertices,
        humanoid_aux_semantic=humanoid_semantic_loss,
        eligible_humanoid_semantic_vertices=eligible_humanoid_vertices,
        humanoid_body_alignment=body_alignment_loss,
        eligible_body_joints=eligible_body_joints,
        humanoid_aux_joint_owner=aux_joint_owner_loss,
        eligible_auxiliary_owner_joints=eligible_aux_joint_owners,
        humanoid_aux_part_category=aux_part_category_loss,
        eligible_auxiliary_owner_parts=eligible_aux_part_categories,
        source_skin_kl=source_skin_kl_loss,
        eligible_source_skin_kl_vertices=source_skin_kl_vertices,
        source_r3_skin=source_r3_loss,eligible_r3_skin_points=source_r3_count,
        profiled_skin=None if profile is None else profile.prediction_gap_loss,
        profiled_skin_bounds=profile,
        student_pivot_fk=None if pivot_fk is None else pivot_fk.loss,
        student_pivot_fk_report=pivot_fk,
        native_r3_parts=r3_terms,
        native_live_query=native_live_query,
    )


__all__=[
    "ProductSeededAXISMIRAWeightsV1",
    "ProductSeededAXISMIRAResultV1",
    "sparse_qualified_humanoid_axis_weights_v1",
    "native_premesh_research_weights_v1",
    "product_seeded_axis_mira_objective_v1",
]
