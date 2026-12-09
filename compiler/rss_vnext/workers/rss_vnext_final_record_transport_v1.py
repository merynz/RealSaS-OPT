"""Explicit V8 branch inside existing product.shape and product.mesh owners.

Runtime objects are worker-owned dependencies, never request JSON. The Stage A
producer and release resolver must still be wired by the platform. This branch
does not claim that legacy product graph artifact declarations accept V8.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from collections.abc import Mapping
import io
import json
import numpy as np
import torch

from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
    SINGLE_ARTIFACT_TYPE,decode_uncalibrated_single_image_source_v1,
    derive_uncalibrated_single_conditioning_v1,
)
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .rss_vnext_final_record_archive_v1 import (
    ABI,FIELDS,APPEARANCE_FIELDS,CONTROL_FIELDS,POST_ADD_FIELDS,TRANSACTION_FIELDS,RETIREMENT_FIELDS,
    PREFIX,FinalRecordReplayBudgetV1,encode_final_record_archive_v1,
    replay_final_record_archive_v1,
)
from .rss_vnext_material_record_release_v1 import RecordPointerCheckpointBindingV1

SCENE="RealSaS.RSSvNextFinalRecordEditArchive"
RECEIPT="RealSaS.RSSvNextFinalRecordConstructionReceipt"
SCHEMA=RECEIPT+".v1"


@dataclass(frozen=True)
class FinalRecordConsumerV1:
    binding: RecordPointerCheckpointBindingV1
    budget: FinalRecordReplayBudgetV1
    axis_config: object
    behavior_identity_sha256: str
    target_square_size: int=512
    mira_decoder: object=None
    static_observation_policy: object=None
    reconstruction_checkpoint_sha256: str|None=None
    slr_partition_policy: object=None

    def validate(self):
        if (type(self.binding) is not RecordPointerCheckpointBindingV1
                or self.binding.coordinate_space!="ANATOMICAL_REFERENCE_V1"
                or type(self.budget) is not FinalRecordReplayBudgetV1
                or not _sha(self.behavior_identity_sha256)
                or type(self.target_square_size) is not int or not 64<=self.target_square_size<=1024):
            raise ValueError("FINAL_RECORD_CONSUMER_TRUST_REQUIRED")
        self.budget.validate()
        from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
        if (type(self.mira_decoder) is not RSSvNextSkinCoupler
                or self.mira_decoder.cfg.axis_config()!=self.axis_config
                or self.mira_decoder.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
                or self.mira_decoder.training or any(p.requires_grad for p in self.mira_decoder.parameters())):
            raise ValueError("FINAL_RECORD_MIRA_RELEASE_REQUIRED")
        if self.static_observation_policy is not None:
            from .rss_vnext_raw_mesh_admission_v1 import SingleObservationStaticPolicyV1
            if type(self.static_observation_policy) is not SingleObservationStaticPolicyV1:
                raise ValueError("FINAL_RECORD_STATIC_POLICY_REQUIRED")
            self.static_observation_policy.validate()
        if self.slr_partition_policy is not None:
            from models.rss_vnext.material_slr_v1 import MaterialSLRPartitionPolicyV1
            if type(self.slr_partition_policy) is not MaterialSLRPartitionPolicyV1:
                raise ValueError("FINAL_RECORD_SLR_POLICY_REQUIRED")
            self.slr_partition_policy.validate()


@dataclass(frozen=True)
class SingleReferenceRuntimeV1:
    model: object
    consumer: FinalRecordConsumerV1
    canonicalize: object  # worker-owned Stage A -> generated RGBA, never source mask
    bootstrap_options: Mapping
    finalize_options: Mapping


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _source(ref,read_object,size):
    from .rss_vnext_mesh_executor_v3 import _cas
    if ref.get("schema_version")!="v1":
        raise ValueError("FINAL_RECORD_SOURCE_SCHEMA")
    source=decode_uncalibrated_single_image_source_v1(_cas(ref,read_object))
    derived=derive_uncalibrated_single_conditioning_v1(source,target_square_size=size)
    rgba=torch.from_numpy(derived.rgba_uint8.copy()).float()/255.
    if rgba.shape!=(1,4,size,size):
        raise ValueError("FINAL_RECORD_ORIGINAL_COUNT")
    return source,derived,rgba


def _single_source_refs(refs, *, other_types=(), versions=None):
    """Go root and input output may be byte-identical semantic copies."""
    if not isinstance(refs,(list,tuple)) or any(type(r) is not dict for r in refs):
        raise ValueError("FINAL_RECORD_INPUT_ARTIFACT_DOMAIN")
    versions={} if versions is None else versions
    sources=[r for r in refs if r.get("artifact_type")==SINGLE_ARTIFACT_TYPE]
    others=[r for r in refs if r.get("artifact_type")!=SINGLE_ARTIFACT_TYPE]
    if (not 1<=len(sources)<=2 or len(others)!=len(other_types)
            or {r.get("artifact_type") for r in others}!=set(other_types)
            or any(r.get("schema_version")!=versions.get(r.get("artifact_type"),"v1") for r in refs)
            or any(r.get(k)!=sources[0].get(k) for r in sources[1:]
                   for k in ("content_sha256","size_bytes","storage_key"))):
        raise ValueError("FINAL_RECORD_EXACT_SINGLE_SOURCE_REQUIRED")
    return sources[0],{r["artifact_type"]:r for r in others}


def _release(request,consumer):
    rows=request.get("model_releases") or ()
    if len(rows)!=1:
        raise ValueError("FINAL_RECORD_SINGLE_RELEASE_REQUIRED")
    # ModelRelease descriptors are resolved outside this function. Check
    # request identity against worker trust, not the converse.
    row=rows[0]
    from .rss_vnext_shape_executor_v3 import MODEL_FAMILY,MODEL_ARCHITECTURE
    from compiler.realsas_compiler_services.platform_worker.model_inputs import behavior_identity_sha256
    if (row.get("family")!=MODEL_FAMILY or row.get("architecture_id")!=MODEL_ARCHITECTURE
            or behavior_identity_sha256(row)!=consumer.behavior_identity_sha256
            or (row.get("checkpoint") or {}).get("content_sha256")!=consumer.binding.checkpoint_sha256):
        raise ValueError("FINAL_RECORD_RELEASE_IDENTITY_DRIFT")


def execute_single_reference_shape_v1(request,*,read_object,put_bytes,runtime):
    from .rss_vnext_shape_executor_v4 import _cas_ref
    from models.rss_vnext.native_stage_a_rgba_producer_v1 import NativeStageARGBAProducerV1
    if type(runtime) is not SingleReferenceRuntimeV1 or type(runtime.canonicalize) is not NativeStageARGBAProducerV1:
        raise RuntimeError("FINAL_RECORD_SINGLE_REFERENCE_RUNTIME_NOT_BOUND")
    producer=runtime.canonicalize
    producer.validate()
    options=runtime.bootstrap_options
    from models.rss_vnext.reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY
    from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
    if (getattr(producer.model,"_verified_stage_a_canonical_input_policy",LEGACY_INPUT_POLICY)
                !=getattr(options.get("stage_b"),"_verified_stage_b_canonical_input_policy",LEGACY_INPUT_POLICY)
            or options.get("reference_pose_policy",LEGACY_REFERENCE_POLICY)!=producer.reference_pose_policy
            or getattr(options.get("stage_b"),"_verified_reference_pose_policy",LEGACY_REFERENCE_POLICY)!=producer.reference_pose_policy
            or options.get("stage_a_checkpoint_sha256")!=producer.task_sha256
            or options.get("canonicalization_policy_sha256")!=producer.policy_sha256
            or getattr(options.get("stage_b"),"_verified_native_stage_b_task_sha256",None)
                !=options.get("stage_b_checkpoint_sha256")
            or not _sha(options.get("stage_b_checkpoint_sha256"))):
        raise ValueError("FINAL_RECORD_NATIVE_TASK_RUNTIME_DRIFT")
    consumer=runtime.consumer;consumer.validate();_release(request,consumer)
    refs=request.get("input_artifacts") or ()
    ref,_=_single_source_refs(refs)
    source,derived,original=_source(ref,read_object,consumer.target_square_size)
    from .rss_vnext_raw_mesh_admission_v1 import single_observation_input_preflight_v1
    if consumer.static_observation_policy is None:
        raise ValueError("SINGLE_OBSERVATION_STATIC_POLICY_NOT_AUTHORIZED")
    preflight=single_observation_input_preflight_v1(source=source,policy=consumer.static_observation_policy)
    if not preflight["original_alpha_eligible"]:
        return dict(capability_id="product.shape",status="HOLD",
            failure=preflight["blocker"],outputs=[],diagnostics=preflight)
    m=runtime.model
    if (m.training or m.axis.config!=consumer.axis_config
            or getattr(getattr(m,"_pinned_neural_bundle",None),"checkpoint_sha256",None)
                !=consumer.binding.checkpoint_sha256):
        raise ValueError("FINAL_RECORD_MODEL_RUNTIME_DRIFT")
    from .rss_vnext_material_record_replay_v1 import record_pointer_state_sha256_v1
    if record_pointer_state_sha256_v1(m.tessa.material_domain.record_pointer)!=consumer.binding.pointer_sha256:
        raise ValueError("FINAL_RECORD_MODEL_POINTER_DRIFT")
    original=original.to(next(m.parameters()).device)
    original_pin=tensor_pin_v1(original)
    with torch.no_grad():
        canonical=runtime.canonicalize(original.clone())
        bootstrap=m.propose_single_reference_record_v1(original_rgba=original,
            predicted_canonical_rgba=canonical,source_binding_sha256=source.source_binding_sha256,
            **runtime.bootstrap_options)
        final=m.finalize_single_reference_record_v1(bootstrap,**runtime.finalize_options)
        from .rss_vnext_final_record_appearance_v1 import produce_final_record_appearance_v1
        appearance=produce_final_record_appearance_v1(m,bootstrap["state"],final,
            observation_frame=bootstrap["bootstrap"]["observation_frame"])
    if tensor_pin_v1(original)!=original_pin:
        raise ValueError("FINAL_RECORD_ORIGINAL_MUTATION")
    arrays,envelope=encode_final_record_archive_v1(bootstrap,final,binding=consumer.binding,
        budget=consumer.budget,axis_config=consumer.axis_config,source_rgba_sha256=original_pin,
        mira_decoder=consumer.mira_decoder,appearance=appearance)
    buf=io.BytesIO();np.savez_compressed(buf,**arrays)
    scene_ref=_cas_ref(buf.getvalue(),kind=SCENE,role="rss_final_record_edit_candidate",put_bytes=put_bytes)
    receipt=dict(schema=SCHEMA,topology_candidate_abi=ABI,source_content_sha256=ref["content_sha256"],
        source_binding_sha256=source.source_binding_sha256,source_rights_claim_sha256=source.source_rights_claim_sha256,
        derived_conditioning_sha256=derived.conditioning_sha256,original_rgba_sha256=original_pin,
        original_observation_count=1,original_input_preflight=preflight,
        checkpoint_sha256=consumer.binding.checkpoint_sha256,
        model_release_behavior_identity_sha256=consumer.behavior_identity_sha256,
        scene_content_sha256=scene_ref["content_sha256"],archive=envelope,archive_sha256=digest_json(envelope),
        source_rights_verified=False,source_camera_calibrated=False,canonical_mesh_qualified=False,
        product_revision_minted=False)
    receipt_ref=_cas_ref(json.dumps(receipt,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),
        kind=RECEIPT,role="rss_final_record_construction_receipt",put_bytes=put_bytes)
    return dict(capability_id="product.shape",status="PASS",failure=None,outputs=[scene_ref,receipt_ref],
        diagnostics=dict(schema=SCHEMA,mode="EXPLICIT_SINGLE_IMAGE_FINAL_RECORD_CANDIDATE",
            canonical_mesh_qualified=False,product_revision_minted=False))


def load_single_reference_mesh_parents_v1(request,*,read_object,consumer,extra_types=(),versions=None):
    from .rss_vnext_mesh_executor_v3 import _cas,_archive,PARENT_BINDING_SCHEMA
    if type(consumer) is not FinalRecordConsumerV1:
        raise RuntimeError("FINAL_RECORD_MESH_CONSUMER_NOT_BOUND")
    consumer.validate()
    refs=request.get("input_artifacts") or ()
    source_ref,by_type=_single_source_refs(refs,other_types=(SCENE,RECEIPT,*extra_types),versions=versions)
    _release(request,consumer)
    scene_ref=by_type[SCENE]
    source,derived,original=_source(source_ref,read_object,consumer.target_square_size)
    source_pin=tensor_pin_v1(original)
    raw=_cas(by_type[RECEIPT],read_object)
    if len(raw)>8*1024*1024: raise ValueError("FINAL_RECORD_RECEIPT_BUDGET")
    receipt=json.loads(raw)
    parent=dict(schema=PARENT_BINDING_SCHEMA,source_content_sha256=source_ref["content_sha256"],
        checkpoint_sha256=consumer.binding.checkpoint_sha256,
        model_release_behavior_sha256=consumer.behavior_identity_sha256)
    expected=dict(schema=SCHEMA,topology_candidate_abi=ABI,source_content_sha256=source_ref["content_sha256"],
        source_binding_sha256=source.source_binding_sha256,source_rights_claim_sha256=source.source_rights_claim_sha256,
        derived_conditioning_sha256=derived.conditioning_sha256,original_rgba_sha256=source_pin,
        original_observation_count=1,checkpoint_sha256=consumer.binding.checkpoint_sha256,
        model_release_behavior_identity_sha256=consumer.behavior_identity_sha256,
        scene_content_sha256=scene_ref["content_sha256"],source_rights_verified=False,
        source_camera_calibrated=False,canonical_mesh_qualified=False,product_revision_minted=False)
    if (request.get("shape_parent_binding")!=parent or not isinstance(receipt,dict)
            or any(receipt.get(k)!=v for k,v in expected.items())):
        raise ValueError("FINAL_RECORD_SHAPE_PARENT_DRIFT")
    keys={PREFIX+k for k in FIELDS}
    allowed=keys|{PREFIX+k for k in APPEARANCE_FIELDS|CONTROL_FIELDS|POST_ADD_FIELDS|TRANSACTION_FIELDS|RETIREMENT_FIELDS}
    arrays=_archive(_cas(scene_ref,read_object),required=keys,allowed=allowed)
    return source_ref,by_type,source,source_pin,receipt,arrays


def execute_single_reference_mesh_v1(request,*,read_object,put_bytes,consumer):
    source_ref,by_type,source,source_pin,receipt,arrays=load_single_reference_mesh_parents_v1(
        request,read_object=read_object,consumer=consumer)
    scene_ref=by_type[SCENE]
    from .rss_vnext_raw_mesh_admission_v1 import admit_final_record_single_observation_mesh_v1
    from .rss_vnext_mesh_executor_v2 import _store_json
    from compiler.realsas_compiler_core.types import QualificationError
    try:
        mesh,static,witness=admit_final_record_single_observation_mesh_v1(source=source,arrays=arrays,
            receipt=receipt,scene_digest=scene_ref["content_sha256"],binding=consumer.binding,
            budget=consumer.budget,axis_config=consumer.axis_config,source_rgba_sha256=source_pin,
            mira_decoder=consumer.mira_decoder,policy=consumer.static_observation_policy)
    except (ValueError,RuntimeError,QualificationError) as exc:
        mesh,static=None,None
        witness=dict(blocker=str(exc),static_mesh_admission=False)
    diagnostics=dict(scene_content_sha256=scene_ref["content_sha256"],
        source_binding_sha256=source.source_binding_sha256,real_source_static_witness=witness,
        canonical_mesh_minted=False,product_revision_minted=False,
        source_3d_geometry_observed=False,original_camera_observed=False,source_appearance_qualified=False)
    if mesh is not None and static is not None:
        outputs=[
            _store_json(static.to_dict(),role="rss_single_observation_static_qualification",
                artifact_type="RealSaS.StaticCanonicalMeshQualificationIR",put_bytes=put_bytes,
                authority_class="ONE_ORIGINAL_ALPHA_POSED_LBS_FITTED_CAMERA_NOT_SOURCE_3D"),
            _store_json(mesh.to_dict(),role="canonical_mesh",artifact_type="RealSaS.CanonicalMeshIR",
                put_bytes=put_bytes,authority_class="COMPILER_CANONICAL_MESH_SINGLE_OBSERVATION_ALPHA"),
        ]
        diagnostics.update(canonical_mesh_minted=True,canonical_mesh_lineage_hash=mesh.mesh_lineage_hash)
        return dict(capability_id="product.mesh",status="PASS",outputs=outputs,diagnostics=diagnostics,failure=None)
    diagnostics["static_mesh_admission_blocker"]=witness.get("blocker","FINAL_RECORD_STATIC_HOLD")
    return dict(capability_id="product.mesh",status="FAIL",outputs=[],diagnostics=diagnostics,
        failure=dict(code="RSS_VNEXT_RAW_MESH_SOURCE_QUALIFICATION_PENDING",**{"class":"COMPILER_MESH"},
            reported_owner_module_id="product.mesh",diagnostics=diagnostics))
