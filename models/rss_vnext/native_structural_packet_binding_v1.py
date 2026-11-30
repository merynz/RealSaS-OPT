from __future__ import annotations

"""First97 assembly packet -> existing source-native R3 and AXIS batch ABI.

No admission issuance. The existing independent R3 registry must pin the
packet report and exact archive bytes, the reviewed sample mask, the native
rig order and the actual sequence. Source geometry is loss-only.
"""
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch

from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1, tensor_sha256_v1
from .native_rig_materialized_binding_v1 import NativeRigInputsV1, bind_native_axis_prefix_batch_v1
from .native_codec_materialized_binding_v1 import GEOMETRY_ONLY_NAMESPACE_SHA256
from .native_source_skin_field_v1 import (
    ADMISSION, CSR_SCHEMA, load_native_r3_csr_teacher_v1,
)

PACKET_SCHEMA = "BUSTED.First97StructuralSourceAssembly.v2"


def _hex(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def load_structural_packet_r3_v1(
    *, directory, rig_inputs, sequence, sample_mask, layer_namespace_sha256,
    manifest_sha256, trusted_registry, device="cpu", max_samples_per_step=4096,
):
    """Consume an independently reviewed, exact R3 packet.

    The passed sequence may replace only the independently reviewed rig
    scaffold's SKIN_CODE payloads, e.g. from stationary D. No numeric candidate
    is promoted to a role, control, signed field or FSQ label here.
    """
    from .training_engine import axis_teacher_sequence_sha256_v6 as seq_digest
    if not isinstance(rig_inputs,NativeRigInputsV1):
        raise ValueError("STRUCTURAL_PACKET_FULL_RIG_INPUTS_REQUIRED")
    key=rig_inputs.source_qualification_key
    row=trusted_registry.get(key+":native_r3_csr")
    expected=dict(schema=CSR_SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256=manifest_sha256,
        source_asset_sha256=rig_inputs.source_asset_sha256,
        native_source_receipt_sha256=rig_inputs.native_receipt_sha256)
    if (not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items())
        or not all(_hex(row.get(k)) for k in ("structural_packet_report_sha256",
            "native_skin_archive_sha256","native_surface_report_sha256"))
        or not _hex(layer_namespace_sha256) or not _hex(manifest_sha256)):
        raise ValueError("STRUCTURAL_PACKET_INDEPENDENT_R3_REVIEW_REQUIRED")
    if (type(sequence) is not type(rig_inputs.sequence)
        or seq_digest(replace(sequence,skin_code_ids=rig_inputs.sequence.skin_code_ids))
            !=seq_digest(rig_inputs.sequence)):
        raise ValueError("STRUCTURAL_PACKET_SEQUENCE_PREFIX_DRIFT")
    root=Path(directory).resolve()
    raw=(root/"REPORT.json").read_bytes()
    if sha256(raw).hexdigest()!=row["structural_packet_report_sha256"]:
        raise ValueError("STRUCTURAL_PACKET_REPORT_DRIFT")
    report=json.loads(raw)
    checks=dict(schema=PACKET_SCHEMA,source_asset_sha256=rig_inputs.source_asset_sha256,
        native_receipt_sha256=rig_inputs.native_receipt_sha256,
        canonical_frame_sha256=rig_inputs.canonical_frame_sha256,
        archive_sha256=row["native_skin_archive_sha256"],
        surface_report_sha256=row["native_surface_report_sha256"],
        source_geometry_loss_only=True,teacher_admission=False,model_batch_bound=False,
        training_started=False)
    if any(report.get(k)!=v for k,v in checks.items()) or report.get("state")!="SOURCE_NUMERIC_REPLAY_READY":
        raise ValueError("STRUCTURAL_PACKET_REPORT_DOMAIN")
    with (root/"STRUCTURAL_SOURCE.npz").open("rb") as stream:
        from hashlib import file_digest
        if file_digest(stream,"sha256").hexdigest()!=row["native_skin_archive_sha256"]:
            raise ValueError("STRUCTURAL_PACKET_ARCHIVE_DRIFT")
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as z:
            arrays={k:z[k].copy() for k in z.files}
    def t(name,dtype):
        value=torch.from_numpy(arrays[name])
        if value.dtype!=dtype:
            raise ValueError("STRUCTURAL_PACKET_TENSOR_DTYPE:"+name)
        return value.to(device=device)
    nodes=t("axis_native_nodes",torch.long)
    if (nodes.ndim!=1 or tuple(nodes.tolist())!=rig_inputs.native_node_ids
        or sequence.kind_ids.device!=nodes.device
        or rig_inputs.sequence.kind_ids.device!=nodes.device):
        raise ValueError("STRUCTURAL_PACKET_AXIS_ORDER_DRIFT")
    face_ids=t("native_face_ids",torch.long)
    sample_native=t("sample_face_ids",torch.long)
    sample_rows=t("sample_local_face_rows",torch.long)
    if (face_ids.ndim!=1 or len(face_ids)!=len(torch.unique(face_ids))
        or sample_rows.ndim!=1 or not len(sample_rows)
        or bool(((sample_rows<0)|(sample_rows>=len(face_ids))).any())
        or not torch.equal(face_ids[sample_rows],sample_native)):
        raise ValueError("STRUCTURAL_PACKET_NATIVE_FACE_ADDRESS_DRIFT")
    layers=t("face_layer_ids",torch.long)
    if bool((layers < -1).any()):
        raise ValueError("STRUCTURAL_PACKET_LAYER_DOMAIN")
    if layer_namespace_sha256==GEOMETRY_ONLY_NAMESPACE_SHA256:
        layers=torch.full_like(layers,-1)
    elif (row.get("source_slr_namespace_independently_verified") is not True
            or row.get("layer_namespace_sha256")!=layer_namespace_sha256):
        raise ValueError("STRUCTURAL_PACKET_SLR_REVIEW_REQUIRED")
    w=NativeFaceLayerSamplesV1(
        vertices=t("vertices",torch.float32),faces=t("faces",torch.long),
        face_layer_ids=layers,
        face_component_ids=t("face_component_ids",torch.long),
        sample_face_ids=sample_rows,sample_barycentric=t("sample_barycentric",torch.float32),
        source_asset_sha256=rig_inputs.source_asset_sha256,
        layer_namespace_sha256=layer_namespace_sha256)
    if len(face_ids)!=len(w.faces):
        raise ValueError("STRUCTURAL_PACKET_FACE_COUNT_DRIFT")
    xyz,_,_=w.replay(require_layer_partition=False)
    stored=t("sample_xyz",torch.float32)
    if stored.shape!=xyz.shape or not torch.allclose(stored,xyz,atol=1e-6,rtol=0):
        raise ValueError("STRUCTURAL_PACKET_SAMPLE_XYZ_DRIFT")
    support=t("support",torch.bool)
    full=t("sample_full_corner_support",torch.bool)
    if (support.shape!=(len(w.vertices),) or full.shape!=sample_rows.shape
        or not torch.equal(full,support[w.faces[sample_rows]].all(-1))
        or not isinstance(sample_mask,torch.Tensor) or sample_mask.dtype!=torch.bool
        or sample_mask.shape!=full.shape or sample_mask.device!=full.device
        or not bool(sample_mask.any()) or bool((sample_mask&~full).any())):
        raise ValueError("STRUCTURAL_PACKET_REVIEWED_SAMPLE_MASK")
    return load_native_r3_csr_teacher_v1(
        witness=w,vertex_skin_indptr=t("indptr",torch.long),
        vertex_skin_palette_column=t("columns",torch.long),
        vertex_skin_weight=t("weights",torch.float32),
        native_vertex_skin_numeric_known=support,
        native_palette_nodes=t("native_palette_nodes",torch.long),axis_native_nodes=nodes,
        native_vertex_rows=t("native_vertex_rows",torch.long),
        sample_skin_numeric_known=t("native_sample_skin_numeric_known",torch.bool),
        sample_mask=sample_mask,source_qualification_key=key,
        native_source_receipt_sha256=rig_inputs.native_receipt_sha256,
        native_skin_archive_sha256=row["native_skin_archive_sha256"],
        native_surface_report_sha256=row["native_surface_report_sha256"],
        axis_teacher_sequence_sha256=seq_digest(sequence),
        native_skin_joint_order_sha256=tensor_sha256_v1(nodes),
        dataset_manifest_sha256=manifest_sha256,trusted_registry=trusted_registry,
        max_samples_per_step=max_samples_per_step,require_layer_partition=False)


def bind_structural_packet_native_mira_v1(
    batch, *, directory, rig_inputs, prefix_admission_key, final_sequence,
    sample_mask, layer_namespace_sha256, manifest_sha256, trusted_registry,
    max_samples_per_step=4096,
):
    """Attach only loss-side fields to an existing E batch.

    Stationary D / partial-code receipts and live conditioning remain checked
    by the existing training_engine and native_mira_independent_objective.
    """
    if batch.native_mira_field_teacher is not None or batch.native_mira_final_sequence is not None:
        raise ValueError("STRUCTURAL_PACKET_MIRA_ALREADY_BOUND")
    bound=bind_native_axis_prefix_batch_v1(batch,rig_inputs,admission_key=prefix_admission_key)
    sequence=rig_inputs.sequence if final_sequence is None else final_sequence
    field=load_structural_packet_r3_v1(directory=directory,rig_inputs=rig_inputs,
        sequence=sequence,sample_mask=sample_mask,layer_namespace_sha256=layer_namespace_sha256,
        manifest_sha256=manifest_sha256,trusted_registry=trusted_registry,
        device=batch.rgba.device,max_samples_per_step=max_samples_per_step)
    partial=not bool(field.native_vertex_skin_mask.all())
    if partial!=(final_sequence is None):
        raise ValueError("STRUCTURAL_PACKET_MIRA_CODE_POLICY")
    return replace(bound,native_mira_field_teacher=field,native_mira_final_sequence=final_sequence)
