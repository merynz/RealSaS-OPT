from __future__ import annotations

"""Source-only native D inputs; no student topology or source encoder leakage.

Independent review of the archived native targets is required here; D itself
still checks its own frozen-H/codec receipt and the existing full-skin ABI.
"""
from dataclasses import dataclass
from collections.abc import Mapping
from hashlib import sha256, file_digest
from pathlib import Path
import json
import numpy as np
import torch
from .native_rig_materialized_binding_v1 import NativeRigInputsV1,frame_digest_v1
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1

SCHEMA="RealSaS.RSSvNext.NativeCodecMaterializedInputs.v1"
ADMISSION="QUALIFIED_NATIVE_CODEC_MATERIALIZED_INPUTS"


@dataclass(frozen=True)
class NativeCodecInputsV1:
    rig:NativeRigInputsV1
    witness:NativeFaceLayerSamplesV1
    weights:torch.Tensor


def _hex(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def load_native_codec_inputs_v1(*,model,rig,surface_directory,registry,review_key,
                               manifest_sha256,device="cpu"):
    from .training_engine import architecture_digest,axis_teacher_sequence_sha256_v6
    from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    if (not isinstance(rig,NativeRigInputsV1) or not _hex(manifest_sha256)
        or not model.cfg.component_signed_field_enabled
        or model.cfg.skin_decoder_mode!="POINT_QUERY_CROSS_ATTENTION"):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_POLICY")
    schema=model.cfg.semantic_role_schema()
    row=registry.get(review_key)
    expected=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256=manifest_sha256,
        source_asset_sha256=rig.source_asset_sha256,
        source_qualification_key=rig.source_qualification_key,
        architecture_sha256=architecture_digest(model.cfg),
        native_receipt_sha256=rig.native_receipt_sha256,
        canonical_frame_sha256=rig.canonical_frame_sha256,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(rig.sequence),
        source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,
        native_skin_full_coverage_independently_verified=True,
        source_slr_namespace_independently_verified=True,
        role_schema_id=schema.schema_id,role_names=list(schema.roles),
        source_geometry_as_encoder_input=False)
    if (not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items())
        or any(not _hex(row.get(k)) for k in (
            "surface_report_sha256","surface_targets_sha256","layer_namespace_sha256"))):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_REVIEW_REQUIRED")
    root=Path(surface_directory).resolve()
    raw=(root/"REPORT.json").read_bytes()
    if sha256(raw).hexdigest()!=row["surface_report_sha256"]:
        raise ValueError("NATIVE_CODEC_MATERIALIZED_REPORT_DRIFT")
    report=json.loads(raw)
    checks=dict(schema="BUSTED.NativeSurfaceTeacherMaterialization.v1",
        source_asset_sha256=rig.source_asset_sha256,
        native_receipt_sha256=rig.native_receipt_sha256,
        targets_sha256=row["surface_targets_sha256"],
        teacher_admission=False,model_batch_bound=False)
    if (any(report.get(k)!=v for k,v in checks.items())
        or frame_digest_v1(report)!=rig.canonical_frame_sha256):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_REPORT_DOMAIN")
    if report.get("skin_state")!="NUMERIC_READY_AXIS_ORDER_HOLD":
        raise ValueError("NATIVE_CODEC_MATERIALIZED_FULL_SKIN_HOLD")
    with (root/"NATIVE_SURFACE_TARGETS.npz").open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=row["surface_targets_sha256"]:
            raise ValueError("NATIVE_CODEC_MATERIALIZED_ARCHIVE_DRIFT")
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as archive:
            arrays={k:archive[k].copy() for k in archive.files}
    fields=("vertices","faces","face_layer_ids","face_component_ids",
            "sample_face_ids","sample_barycentric")
    witness=NativeFaceLayerSamplesV1(**{k:torch.from_numpy(arrays[k]).to(device) for k in fields},
        source_asset_sha256=rig.source_asset_sha256,
        layer_namespace_sha256=row["layer_namespace_sha256"])
    xyz,layers,_=witness.replay(require_layer_partition=False)
    target=torch.from_numpy(arrays["sample_xyz"]).to(device)
    mask=arrays["trainer_mask"]
    known=arrays["slr_numeric_known"]
    if (xyz.dtype!=torch.float32 or target.dtype!=xyz.dtype or target.shape!=xyz.shape
        or not torch.allclose(xyz,target,atol=2e-6,rtol=0)
        or bool((witness.face_layer_ids>=len(schema.roles)).any())
        or known.dtype!=np.bool_ or not np.array_equal(known,(layers>=0).cpu().numpy())
        or mask.dtype!=np.bool_ or mask.shape!=(len(xyz),) or mask.any()):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_SURFACE_REPLAY")
    palette=arrays["native_palette_nodes"]
    skin=arrays["native_skin_palette_order"]
    support=arrays["native_vertex_skin_numeric_known"]
    if (palette.ndim!=1 or palette.dtype.kind not in "iu"
        or len(np.unique(palette))!=len(palette)
        or set(map(int,palette))!=set(rig.native_node_ids)
        or skin.dtype!=np.float32 or skin.shape!=(len(witness.vertices),len(palette))
        or not np.isfinite(skin).all() or (skin<0).any()
        or not np.allclose(skin.sum(1),1.,atol=1e-6,rtol=0)
        or support.dtype!=np.bool_ or support.shape!=(len(witness.vertices),)
        or not support.all()):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_SKIN_ADDRESS_HOLD")
    qualify_humanoid_skin_capacity_v1(vertex_count=len(witness.vertices),
                                     joint_count=len(palette))
    lookup={int(node):i for i,node in enumerate(palette)}
    weights=torch.from_numpy(skin[:,[lookup[node] for node in rig.native_node_ids]].copy()).to(device)[None]
    if rig.sequence.kind_ids.device!=weights.device:
        raise ValueError("NATIVE_CODEC_MATERIALIZED_DEVICE_DRIFT")
    return NativeCodecInputsV1(rig,witness,weights)


def bind_materialized_native_codec_batch_v1(*,model,state,inputs,
                                           source_binding_sha256,admission_key):
    """Existing D ABI; no alternative trainer or automatically minted receipt."""
    from .mira_embedded_codec_source_training_v1 import RSSvNextEmbeddedMIRACodecBatchV1
    if (not isinstance(inputs,NativeCodecInputsV1)
        or not _hex(source_binding_sha256) or not admission_key
        or any(module.training for module in model.modules())
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None or state.generated_view_count!=6
        or inputs.weights.device!=state.scene_triplanes.device
        or inputs.weights.dtype!=state.scene_triplanes.dtype):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_STATE")
    with torch.no_grad():
        structural=model._structural_memory(state,None)
    return RSSvNextEmbeddedMIRACodecBatchV1(scene=state,structural_memory=structural,
        topology_teacher_tokens=None,axis_teacher_sequence=inputs.rig.sequence,
        source_dense_weights=inputs.weights,source_binding_sha256=source_binding_sha256,
        source_qualification_key=inputs.rig.source_qualification_key,
        admission_key=admission_key,native_face_witness=inputs.witness)
