"""One V8 release envelope, existing loaders, independently authorized worker.

No new model architecture. A/B task bytes and reconstruction bytes share an
outer CAS identity; TRELLIS and immutable foundations are local pinned trees.
An envelope is packaging evidence only. A separately deployed allowlist must
authorize the exact outer hash and behavior identity before loading models.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from io import BytesIO
import json
import os
import tempfile
import torch

from .rss_vnext_material_record_release_v1 import (
    CANONICAL_POLICY,resolve_record_pointer_checkpoint_v1,_checked_load,
)
from .rss_vnext_final_record_transport_v1 import FinalRecordConsumerV1,SingleReferenceRuntimeV1
from .rss_vnext_final_record_archive_v1 import FinalRecordReplayBudgetV1
from .rss_vnext_shape_executor_v3 import MODEL_FAMILY,MODEL_ARCHITECTURE,CHECKPOINT_ARTIFACT_TYPE
from compiler.realsas_compiler_services.platform_worker.model_inputs import (
    behavior_identity_sha256,materialize_model_releases,
)
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_single_reference_inference_v1 import SingleReferenceRecordBudgetV1
from models.rss_vnext.material_record_search_v1 import MaterialEditSearchBudgetV1

SCHEMA="RealSaS.RSSvNext.UnifiedNativeSingleReferenceRelease.v3"
COMPONENTS={"reconstruction","stage_a","stage_b"}
AUTHORITY="PACKAGING_ONLY_NOT_PRODUCT_RELEASE"
DEPLOY_SCHEMA="BUSTED.NativeV8WorkerReleaseAuthorization.v1"
POLICY_KEYS={"stage_a_pin","stage_b_pin","stage_a_sampling","stage_a_curriculum_sha256",
    "corpus_sha256","trellis_manifest_sha256","trellis_request","virtual_cameras",
    "camera_frame_evidence_sha256","bootstrap_budget","finalize_options","replay_budget",
    "target_square_size","vision_tree_sha256","executable_constraint_operators"}
LOCAL_KEYS={"a_base","a_clip","a_scheduler","a_code","b_code","b_snapshot",
    "trellis_source","trellis_snapshot","trellis_manifest","vision"}


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _digest(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()


def _reference_policy(p):
    from models.rss_vnext.reference_pose_policy_v8 import (
        LEGACY_REFERENCE_POLICY,NATIVE_REFERENCE_POLICY,require_reference_policy_v8)
    policy=require_reference_policy_v8(p.get("reference_pose_policy",LEGACY_REFERENCE_POLICY))
    if policy==NATIVE_REFERENCE_POLICY:
        if not _sha(p.get("reconstruction_reference_review_sha256")):
            raise ValueError("NATIVE_V8_RELEASE_REFERENCE_REVIEW_REQUIRED")
    elif "reconstruction_reference_review_sha256" in p:
        raise ValueError("NATIVE_V8_RELEASE_FOREIGN_REFERENCE_REVIEW")
    return policy


def _require_reference_component_policy(p, a, b):
    from models.rss_vnext.reference_pose_policy_v8 import require_checkpoint_reference_policy_v8
    policy=_reference_policy(p)
    require_checkpoint_reference_policy_v8(a,policy)
    require_checkpoint_reference_policy_v8(b.get("identity",{}),policy)
    return policy


def _require_reconstruction_reference_review(package,allowed):
    """External deployment review, not a claim derived from checkpoint config.

    V2 reconstruction bytes do not encode the training ancestry. A native
    reference release therefore requires a separately authorized review
    binding the exact inference bytes to a reviewed training checkpoint.
    This verifies the review identity, not the underlying training execution.
    """
    from models.rss_vnext.reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY
    p=package["policy"];policy=_reference_policy(p)
    row=allowed.get("reconstruction_reference_review")
    if policy!=NATIVE_REFERENCE_POLICY:
        if "reconstruction_reference_review" in allowed:
            raise ValueError("NATIVE_V8_RELEASE_FOREIGN_REFERENCE_REVIEW")
        return policy
    expected=dict(schema="BUSTED.NativeReconstructionReferenceReleaseReview.v8",
        reconstruction_checkpoint_sha256=package["component_sha256"]["reconstruction"],
        dataset_manifest_sha256=p["corpus_sha256"],reference_pose_policy=policy,
        reconstruction_training_ancestry_independently_reviewed=True)
    if (type(row) is not dict or set(row)!=set(expected)|{
            "reviewed_training_checkpoint_sha256","training_lineage_evidence_sha256"}
            or any(row.get(k)!=v for k,v in expected.items())
            or not _sha(row.get("reviewed_training_checkpoint_sha256"))
            or not _sha(row.get("training_lineage_evidence_sha256"))
            or digest_json(row)!=p["reconstruction_reference_review_sha256"]):
        raise ValueError("NATIVE_V8_RELEASE_REFERENCE_REVIEW_HOLD")
    return policy


def _pin_policy(p):
    if type(p) is not dict or not POLICY_KEYS<=set(p) or set(p)-POLICY_KEYS-{
            "static_observation_policy","slr_partition_policy","reference_pose_policy",
            "reconstruction_reference_review_sha256","canonical_input_policy"}:
        raise ValueError("NATIVE_V8_RELEASE_POLICY_FIELDS")
    _reference_policy(p)
    from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY,SQUARE_INPUT_POLICY,require_reference_framing_v8
    framing=require_reference_framing_v8(p.get("canonical_input_policy",LEGACY_INPUT_POLICY))
    if any(not _sha(p[k]) for k in ("stage_a_curriculum_sha256","corpus_sha256",
            "trellis_manifest_sha256","camera_frame_evidence_sha256","vision_tree_sha256")):
        raise ValueError("NATIVE_V8_RELEASE_POLICY_PIN")
    if type(p["target_square_size"]) is not int or not 64<=p["target_square_size"]<=1024 or p["target_square_size"]%8:
        raise ValueError("NATIVE_V8_RELEASE_SOURCE_RESOLUTION")
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import NativeStageABootstrapPinV1
    NativeStageABootstrapPinV1(**p["stage_a_pin"]).validate()
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBPinV1,ANCESTORS
    b=NativeStageBPinV1(**p["stage_b_pin"])
    if b.ancestor_id not in ANCESTORS or not b.ancestor_revision or not _sha(b.rights_review_sha256) or not b.snapshot_files:
        raise ValueError("NATIVE_V8_RELEASE_STAGE_B_PIN")
    from models.rss_vnext.trellis2_shape_producer_v1 import TrellisShapeRequestV1,_check_request
    tr=dict(p["trellis_request"])
    tr["mesh_to_a"]=torch.tensor(tr["mesh_to_a"],dtype=torch.float32)
    # Task hash supplied after envelope validation; this placeholder is
    # only for validating the scalar/coordinate policy structure.
    _check_request(TrellisShapeRequestV1(checkpoint_manifest_sha256=p["trellis_manifest_sha256"],
        canonical_generator_sha256="0"*64,**tr))
    cameras=torch.tensor(p["virtual_cameras"],dtype=torch.float32)
    if cameras.shape!=(1,6,13) or not bool(torch.isfinite(cameras).all()):
        raise ValueError("NATIVE_V8_RELEASE_CAMERA_DOMAIN")
    axes=cameras[:,:,3:12].reshape(1,6,3,3)
    if (bool((cameras[:,:,12]<=0).any())
            or not torch.allclose(axes@axes.transpose(-1,-2),torch.eye(3).expand_as(axes),atol=1e-3,rtol=0)
            or bool((torch.linalg.det(axes)<.99).any())):
        raise ValueError("NATIVE_V8_RELEASE_CAMERA_FRAME")
    budget=FinalRecordReplayBudgetV1(**p["replay_budget"]);budget.validate()
    boot=SingleReferenceRecordBudgetV1(**p["bootstrap_budget"]);boot.limits()
    f=dict(p["finalize_options"])
    if set(f)!={"search_budget","max_choices","max_delta","max_faces","max_candidate_faces",
                "max_steps_per_owner","reference_cycle_limit","rigid_local_offset_limit"}:
        raise ValueError("NATIVE_V8_RELEASE_FINALIZE_FIELDS")
    search=MaterialEditSearchBudgetV1(**f["search_budget"]);search.validate()
    for k in ("max_faces","max_candidate_faces","max_steps_per_owner","max_choices"):
        if type(f[k]) is not int or f[k]<1: raise ValueError("NATIVE_V8_RELEASE_FINALIZE_BUDGET")
    if (boot.max_faces>budget.max_faces or boot.max_candidate_slots>budget.max_candidate_slots
            or boot.max_steps_per_owner>budget.max_steps_per_owner
            or f["max_faces"]>budget.max_faces or f["max_candidate_faces"]>budget.max_candidate_faces
            or f["max_steps_per_owner"]>budget.max_steps_per_owner
            or search.depth>budget.max_actions or search.max_nodes>budget.max_trace_nodes
            or boot.reference_cycle_limit>budget.reference_cycle or boot.rigid_local_offset_limit>budget.rigid_local_offset
            or not 0<f["reference_cycle_limit"]<=budget.reference_cycle
            or not 0<f["rigid_local_offset_limit"]<=budget.rigid_local_offset
            or not 0<f["max_delta"]<=1):
        raise ValueError("NATIVE_V8_RELEASE_BUDGET_MISMATCH")
    a=p["stage_a_sampling"]
    if (type(a) is not dict or set(a)!={"scheduler_sha256","seed","height","width","steps","guidance"}
            or not _sha(a["scheduler_sha256"]) or type(a["seed"]) is not int or not 0<=a["seed"]<2**63
            or any(type(a[k]) is not int or not 64<=a[k]<=2048 or a[k]%8 for k in ("height","width"))
            or type(a["steps"]) is not int or not 1<=a["steps"]<=256 or not 1<a["guidance"]<=30):
        raise ValueError("NATIVE_V8_RELEASE_STAGE_A_SAMPLING")
    if framing==SQUARE_INPUT_POLICY and (a["height"],a["width"])!=(1024,1024):
        raise ValueError("NATIVE_V8_RELEASE_SQUARE_REFERENCE_HOLD")
    from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
    if (type(p["executable_constraint_operators"]) is not list
            or any(type(x) is not str or x not in RIG_CONSTRAINT_OPERATOR_IDS_V1
                   for x in p["executable_constraint_operators"])
            or len(set(p["executable_constraint_operators"]))!=len(p["executable_constraint_operators"])):
        raise ValueError("NATIVE_V8_RELEASE_OPERATOR_DOMAIN")
    _static_observation_policy(p)
    _slr_partition_policy(p)
    # Enforce JSON-safe policy and an exact stable identity.
    digest_json(p)
    return budget


def _slr_partition_policy(p):
    from models.rss_vnext.material_slr_v1 import MaterialSLRPartitionPolicyV1
    raw=p.get("slr_partition_policy")
    if raw is None:return None
    if type(raw) is not dict:raise ValueError("NATIVE_V8_RELEASE_SLR_POLICY")
    policy=MaterialSLRPartitionPolicyV1(**raw);policy.validate()
    return policy


def _static_observation_policy(p):
    from .rss_vnext_raw_mesh_admission_v1 import SingleObservationStaticPolicyV1
    raw=p.get("static_observation_policy")
    if raw is None: return None
    if (type(raw) is not dict or set(raw)!={"schema","yaw_degrees","max_view_side","max_total_face_raster_visits"}
            or type(raw["yaw_degrees"]) is not list):
        raise ValueError("NATIVE_V8_STATIC_OBSERVATION_POLICY_FIELDS")
    policy=SingleObservationStaticPolicyV1(**{**raw,"yaw_degrees":tuple(raw["yaw_degrees"])})
    policy.validate()
    return policy


def inspect_native_v8_release_v1(package,*,max_bytes):
    if (type(package) is not dict or set(package)!={"schema","authority","architecture_id",
            "source_observations","generated_views","policy","component_bytes","component_sha256"}
            or package["schema"]!=SCHEMA or package["authority"]!=AUTHORITY
            or package["architecture_id"]!=MODEL_ARCHITECTURE or package["source_observations"]!=1
            or package["generated_views"]!=6):
        raise ValueError("NATIVE_V8_RELEASE_ENVELOPE")
    blobs,pins=package["component_bytes"],package["component_sha256"]
    if (type(blobs) is not dict or type(pins) is not dict or set(blobs)!=COMPONENTS or set(pins)!=COMPONENTS
            or any(type(v) is not bytes for v in blobs.values())
            or sum(map(len,blobs.values()))>max_bytes
            or any(not _sha(pins[k]) or sha256(blobs[k]).hexdigest()!=pins[k] for k in COMPONENTS)):
        raise ValueError("NATIVE_V8_RELEASE_COMPONENT_DRIFT")
    _pin_policy(package["policy"])
    return package


def save_native_v8_release_v1(path,*,reconstruction_path,stage_a_path,stage_b_path,policy,max_bytes):
    """Package exact task files, not a release approval or checkpoint training."""
    paths=dict(reconstruction=Path(reconstruction_path),stage_a=Path(stage_a_path),stage_b=Path(stage_b_path))
    if type(max_bytes) is not int or max_bytes<1 or sum(p.stat().st_size for p in paths.values())>max_bytes:
        raise ValueError("NATIVE_V8_RELEASE_BYTE_BUDGET")
    blobs={k:p.read_bytes() for k,p in paths.items()}
    package=dict(schema=SCHEMA,authority=AUTHORITY,architecture_id=MODEL_ARCHITECTURE,
        source_observations=1,generated_views=6,policy=policy,component_bytes=blobs,
        component_sha256={k:sha256(v).hexdigest() for k,v in blobs.items()})
    inspect_native_v8_release_v1(package,max_bytes=max_bytes)
    # Reject a paired/old reconstruction or RGB-only task before packaging.
    from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import RGBA_TASK_SCHEMA
    from models.rss_vnext.realsas_native_stage_b_trainer_v1 import TASK_SCHEMA as B_SCHEMA
    a=_checked_load(BytesIO(blobs["stage_a"]),max_bytes)
    b=_checked_load(BytesIO(blobs["stage_b"]),max_bytes)
    r=_checked_load(BytesIO(blobs["reconstruction"]),max_bytes)
    if (a.get("schema")!=RGBA_TASK_SCHEMA or b.get("schema")!=B_SCHEMA
            or a.get("qualified_corpus_sha256")!=policy["corpus_sha256"]
            or b.get("identity",{}).get("manifest_sha256")!=policy["corpus_sha256"]
            or a.get("curriculum_sha256")!=policy["stage_a_curriculum_sha256"]
            or r.get("schema")!="RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v2"
            or r.get("config",{}).get("material_domain_policy")!=CANONICAL_POLICY):
        raise ValueError("NATIVE_V8_RELEASE_COMPONENT_POLICY")
    _require_reference_component_policy(policy,a,b)
    del a,b,r
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f: tmp=Path(f.name)
    try:
        torch.save(package,tmp)
        if tmp.stat().st_size>max_bytes: raise ValueError("NATIVE_V8_RELEASE_BYTE_BUDGET")
        os.replace(tmp,target)
    finally: tmp.unlink(missing_ok=True)
    return _digest(target)


def _authorization(request,*,authorization):
    if (type(authorization) is not dict or authorization.get("schema")!=DEPLOY_SCHEMA
            or set(authorization)!={"schema","releases"}):
        raise ValueError("NATIVE_V8_WORKER_AUTHORIZATION_REQUIRED")
    rows=request.get("model_releases") or ()
    if len(rows)!=1 or rows[0].get("family")!=MODEL_FAMILY or rows[0].get("architecture_id")!=MODEL_ARCHITECTURE:
        raise ValueError("NATIVE_V8_SINGLE_RELEASE_REQUIRED")
    row=rows[0]; cp=row.get("checkpoint") or {}; pin=cp.get("content_sha256")
    if not _sha(pin): raise ValueError("NATIVE_V8_RELEASE_PIN")
    allowed=authorization["releases"].get(pin)
    required={"behavior_identity_sha256","max_bytes","policy_sha256",
                "local_paths","stage_b_trusted_rights","device"}
    if (type(allowed) is not dict or not required<=set(allowed)
            or set(allowed)-required-{"reconstruction_reference_review"}
            or allowed["behavior_identity_sha256"]!=behavior_identity_sha256(row)
            or not _sha(allowed["policy_sha256"])
            or cp.get("artifact_type")!=CHECKPOINT_ARTIFACT_TYPE or cp.get("schema_version")!="v3"
            or type(allowed["max_bytes"]) is not int or allowed["max_bytes"]<1
            or type(cp.get("size_bytes")) is not int or not 1<=cp["size_bytes"]<=allowed["max_bytes"]):
        raise ValueError("NATIVE_V8_RELEASE_NOT_AUTHORIZED")
    return row,pin,allowed


def read_worker_authorization_v1():
    # Deployment configuration, never a request path or a model field.
    path=os.environ.get("REALSAS_RSS_V8_RELEASE_AUTHORIZATION")
    expected=os.environ.get("REALSAS_RSS_V8_RELEASE_AUTHORIZATION_SHA256")
    if not path or not _sha(expected): raise RuntimeError("NATIVE_V8_WORKER_AUTHORIZATION_NOT_CONFIGURED")
    raw=Path(path).read_bytes()
    if len(raw)>4*1024*1024 or sha256(raw).hexdigest()!=expected:
        raise ValueError("NATIVE_V8_WORKER_AUTHORIZATION_BYTES_DRIFT")
    return json.loads(raw)


def _resolve(request,read_object,authorization):
    row,pin,allowed=_authorization(request,authorization=authorization)
    released=materialize_model_releases(manifest={"run_id":"rss-v8-"+str(request["execution_id"])},
        models=[row],read_object=read_object)[0]
    path=Path(released["checkpoint"]["path"])
    with path.open("rb") as stream:
        raw=stream.read(allowed["max_bytes"]+1)
    if len(raw)>allowed["max_bytes"] or sha256(raw).hexdigest()!=pin:
        raise ValueError("NATIVE_V8_RELEASE_BYTES_DRIFT")
    package=inspect_native_v8_release_v1(_checked_load(BytesIO(raw),allowed["max_bytes"]),max_bytes=allowed["max_bytes"])
    del raw
    if digest_json(package["policy"])!=allowed["policy_sha256"]:
        raise ValueError("NATIVE_V8_RELEASE_POLICY_DRIFT")
    _require_reconstruction_reference_review(package,allowed)
    return package,path,pin,allowed


def _consumer(package,path,pin,allowed):
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    r=_checked_load(BytesIO(package["component_bytes"]["reconstruction"]),allowed["max_bytes"])
    if r.get("schema")!="RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v2":
        raise ValueError("NATIVE_V8_RECONSTRUCTION_SCHEMA")
    config=_load_config(r["config"])
    from models.rss_vnext.inference_checkpoint_v1 import _validated_state
    from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
    decoder=RSSvNextSkinCoupler(config)
    state=_validated_state({k[5:]:v for k,v in r["model_state_dict"].items() if k.startswith("mira.")})
    if set(state)!=set(decoder.state_dict()):
        raise ValueError("NATIVE_V8_MIRA_CHECKPOINT_KEYS_DRIFT")
    decoder.load_state_dict(state,strict=True)
    decoder.eval().requires_grad_(False)
    del r,state
    if config.material_domain_policy!=CANONICAL_POLICY or config.constructed_total_views!=0:
        raise ValueError("NATIVE_V8_RECONSTRUCTION_POLICY")
    binding=resolve_record_pointer_checkpoint_v1(path,trusted_checkpoint_sha256=pin,max_bytes=allowed["max_bytes"])
    consumer=FinalRecordConsumerV1(binding,_pin_policy(package["policy"]),config.axis_config(),
        allowed["behavior_identity_sha256"],package["policy"]["target_square_size"],decoder,
        _static_observation_policy(package["policy"]),package["component_sha256"]["reconstruction"],
        _slr_partition_policy(package["policy"]))
    consumer.validate()
    return consumer


def resolve_native_v8_consumer_v1(request,*,read_object,authorization):
    package,path,pin,allowed=_resolve(request,read_object,authorization)
    return _consumer(package,path,pin,allowed)


def _local_paths(allowed):
    paths=allowed["local_paths"]
    if type(paths) is not dict or set(paths)!=LOCAL_KEYS:
        raise ValueError("NATIVE_V8_LOCAL_PATHS")
    return {k:Path(v).resolve(strict=True) for k,v in paths.items()}


def resolve_native_v8_runtime_v1(request,*,read_object,authorization):
    package,path,pin,allowed=_resolve(request,read_object,authorization)
    consumer=_consumer(package,path,pin,allowed)
    p=package["policy"];pins=package["component_sha256"];local=_local_paths(allowed)
    reference_policy=_reference_policy(p)
    from models.rss_vnext.reference_pose_policy_v8 import reference_pose_policy_fields_v8
    device=allowed["device"]
    if type(device) is not str or not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("NATIVE_V8_RUNTIME_CUDA_REQUIRED")
    from models.rss_vnext.realsas_sdxl_mvadapter_pretrain_v1 import pinned_source_tree_sha256_v1
    if (any(x.is_symlink() or x.suffix.lower() in (".bin",".pt",".pth",".ckpt",".pkl",".py")
            for x in local["vision"].rglob("*"))
            or pinned_source_tree_sha256_v1(local["vision"],suffixes=(".json",".safetensors",".txt",".md",".model"))!=p["vision_tree_sha256"]):
        raise ValueError("NATIVE_V8_VISION_TREE_DRIFT")
    from models.rss_vnext.unified_character_model import RSSvNextFrozenDINOv2
    from models.rss_vnext.inference_checkpoint_v1 import load_inference_checkpoint_v1
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import NativeStageABootstrapPinV1,load_native_stage_a_bootstrap_v1
    from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import load_native_stage_a_task_v1
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBPinV1,load_native_stage_b_reference_v1
    from models.rss_vnext.realsas_native_stage_b_trainer_v1 import load_native_stage_b_task_v1
    from models.rss_vnext.native_stage_a_rgba_producer_v1 import NativeStageARGBAProducerV1
    from models.rss_vnext.trellis2_shape_runtime_v1 import load_trellis2_shape_runtime_v1
    from models.rss_vnext.trellis2_shape_producer_v1 import TrellisShapeRequestV1
    from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
    framing=p.get("canonical_input_policy",LEGACY_INPUT_POLICY)
    with tempfile.TemporaryDirectory(prefix="rss-native-v8-") as tmp:
        files={}
        for k,blob in package["component_bytes"].items():
            files[k]=Path(tmp)/f"{k}.pt";files[k].write_bytes(blob)
        # Inner reconstruction remains packaging-only. The outer independently
        # authorized release is the actual worker boundary.
        model=load_inference_checkpoint_v1(files["reconstruction"],expected_sha256=pins["reconstruction"],
            vision_encoder=RSSvNextFrozenDINOv2(str(local["vision"])),device=device,product_mode=False)
        a,_,scheduler=load_native_stage_a_bootstrap_v1(pin=NativeStageABootstrapPinV1(**p["stage_a_pin"]),
            base_root=local["a_base"],clip_root=local["a_clip"],scheduler_root=local["a_scheduler"],
            code_root=local["a_code"],device=device,native_alpha=True)
        load_native_stage_a_task_v1(model=a,path=files["stage_a"],expected_sha256=pins["stage_a"],
            expected_curriculum_sha256=p["stage_a_curriculum_sha256"],expected_corpus_sha256=p["corpus_sha256"],
            expected_reference_pose_policy=reference_policy,expected_canonical_input_policy=framing)
        b=load_native_stage_b_reference_v1(code_root=local["b_code"],snapshot_root=local["b_snapshot"],
            pin=NativeStageBPinV1(**p["stage_b_pin"]),trusted_rights=allowed["stage_b_trusted_rights"],device=device)
        load_native_stage_b_task_v1(b,files["stage_b"],expected_sha256=pins["stage_b"],manifest_sha256=p["corpus_sha256"],
            expected_reference_pose_policy=reference_policy,expected_canonical_input_policy=framing)
        from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
        if framing==SQUARE_INPUT_POLICY and getattr(b,"_verified_stage_b_trained_levels",())!=(0,1,2):
            raise ValueError("NATIVE_V8_RELEASE_STAGE_B_PARTIAL_LEVEL_COVERAGE")
    a.requires_grad_(False).eval()
    producer=NativeStageARGBAProducerV1(a,scheduler,pins["stage_a"],**p["stage_a_sampling"]);producer.validate()
    trellis=load_trellis2_shape_runtime_v1(source_root=local["trellis_source"],snapshot_root=local["trellis_snapshot"],
        manifest_path=local["trellis_manifest"],expected_sha256=p["trellis_manifest_sha256"],device=device)
    tr=dict(p["trellis_request"]);tr["mesh_to_a"]=torch.tensor(tr["mesh_to_a"],dtype=torch.float32)
    req=TrellisShapeRequestV1(checkpoint_manifest_sha256=p["trellis_manifest_sha256"],
        canonical_generator_sha256=pins["stage_a"],**tr)
    operators=tuple(p["executable_constraint_operators"])
    bootstrap=dict(**reference_pose_policy_fields_v8(reference_policy),
        stage_a_checkpoint_sha256=pins["stage_a"],stage_b_checkpoint_sha256=pins["stage_b"],
        canonicalization_policy_sha256=producer.policy_sha256,stage_b=b,
        virtual_cameras=torch.tensor(p["virtual_cameras"],dtype=torch.float32),
        camera_frame_evidence_sha256=p["camera_frame_evidence_sha256"],trellis_runtime=trellis,trellis_request=req,
        budget=SingleReferenceRecordBudgetV1(**p["bootstrap_budget"]),executable_constraint_operators=operators)
    finalize=dict(p["finalize_options"]);finalize["search_budget"]=MaterialEditSearchBudgetV1(**finalize["search_budget"])
    finalize["executable_constraint_operators"]=operators
    model._pinned_neural_bundle=SimpleNamespace(checkpoint_sha256=pin)
    if model.axis.config!=consumer.axis_config:
        raise ValueError("NATIVE_V8_AXIS_CONFIG_DRIFT")
    return SingleReferenceRuntimeV1(model,consumer,producer,bootstrap,finalize)
