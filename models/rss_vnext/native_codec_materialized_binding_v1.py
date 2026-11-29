"""Direct archive-to-existing native D codec and AXIS prefix inputs.

No second teacher schema for the optimizer. Archive admission is independent
of generated conditioning and D/E loss receipts. This binder never writes a
registry, promotes a numeric candidate or starts training.
"""
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import torch
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from .premesh_axis_training_v1 import (
    PreMeshAxisTeacherV1,build_native_axis_codec_scaffold_v1,
)
from .mira_embedded_codec_source_training_v1 import RSSvNextEmbeddedMIRACodecBatchV1


@dataclass(frozen=True)
class NativeCodecInputsV1:
    witness:NativeFaceLayerSamplesV1
    axis_scaffold:object
    weights:torch.Tensor
    native_node_ids:tuple[int,...]
    source_asset_sha256:str
    source_qualification_key:str
    native_receipt_sha256:str


def _hex(s):
    return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def _checked_archive(directory,archive_name,expected_report,expected_archive,native_receipt,schema):
    root=Path(directory).resolve()
    with (root/"REPORT.json").open("rb") as fh:
        raw=fh.read()
    if sha256(raw).hexdigest()!=expected_report:
        raise ValueError("NATIVE_CODEC_MATERIALIZED_REPORT_DRIFT")
    report=json.loads(raw)
    if (report.get("schema")!=schema or report.get("native_receipt_sha256")!=native_receipt
        or report.get("targets_sha256")!=expected_archive
        or report.get("teacher_admission") is not False or report.get("model_batch_bound") is not False):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_REPORT_DOMAIN")
    with (root/archive_name).open("rb") as fh:
        from hashlib import file_digest
        if file_digest(fh,"sha256").hexdigest()!=expected_archive:
            raise ValueError("NATIVE_CODEC_MATERIALIZED_ARCHIVE_DRIFT")
        fh.seek(0)
        with np.load(fh,allow_pickle=False) as z:
            arrays={k:z[k].copy() for k in z.files}
    return arrays,report


def load_native_codec_inputs_v1(*,model,surface_directory,rig_directory,
        registry,review_key,manifest_sha256,source_asset_sha256,
        source_qualification_key,device="cpu"):
    """Replay exact native arrays and palette permutation under reviewed authority.

    UNKNOWN SLR is preserved. The review must independently bind the
    coordinate frame and namespace, and native rig/skin source targets.
    This is distinct from the frozen scene/FSQ admission in the D trainer.
    """
    from .training_engine import architecture_digest
    if not model.cfg.hybrid_scoped_fields_v3 or not _hex(manifest_sha256) or not _hex(source_asset_sha256):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_POLICY")
    row=registry.get(review_key)
    schema=model.cfg.semantic_role_schema()
    expected=dict(admission_status="QUALIFIED_NATIVE_CODEC_MATERIALIZED_INPUTS",
        dataset_manifest_sha256=manifest_sha256,source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        architecture_sha256=architecture_digest(model.cfg),
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        native_joint_frame_prefix_independently_verified=True,
        native_skin_full_coverage_independently_verified=True,
        source_slr_namespace_independently_verified=True,
        role_schema_id=schema.schema_id,role_names=list(schema.roles),
        source_geometry_as_encoder_input=False)
    digests=("native_receipt_sha256","surface_report_sha256","surface_targets_sha256",
             "rig_report_sha256","rig_targets_sha256","layer_namespace_sha256")
    if (not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items())
        or any(not _hex(row.get(k)) for k in digests)):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_REVIEW_REQUIRED")
    native=row["native_receipt_sha256"]
    surface,sreport=_checked_archive(surface_directory,"NATIVE_SURFACE_TARGETS.npz",
        row["surface_report_sha256"],row["surface_targets_sha256"],native,
        "BUSTED.NativeSurfaceTeacherMaterialization.v1")
    rig,rreport=_checked_archive(rig_directory,"NATIVE_RIG_TARGETS.npz",
        row["rig_report_sha256"],row["rig_targets_sha256"],native,
        "BUSTED.NativeRigTeacherMaterialization.v1")
    if (sreport["frame"]["canonical_from_reference_yup"]!=rreport["frame"]["canonical_from_reference_yup"]
        or sreport.get("skin_state")!="NUMERIC_READY_AXIS_ORDER_HOLD"
        or rreport.get("native_affine_transforms_preserved") is not True
        or rreport.get("fsq_codes_materialized") is not False
        or rreport.get("axis_program_admitted") is not False
        or surface["trainer_mask"].dtype!=np.bool_ or surface["trainer_mask"].any()
        or rig["joint_role_teacher_mask"].dtype!=np.bool_ or rig["joint_role_teacher_mask"].any()):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_PARENT_OR_AUTHORITY_DRIFT")
    # Explicitly review role and non-role addresses before a dynamic graph
    # receives the corresponding prefix labels. Never derive them from names.
    dynamic=model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    reviewed=row.get("joint_role_bindings_source_reviewed") is True and row.get("nonrole_joint_addresses_reviewed") is True
    if dynamic and not reviewed:
        raise ValueError("NATIVE_CODEC_MATERIALIZED_ROLE_REVIEW_REQUIRED")
    fields=("vertices","faces","face_layer_ids","face_component_ids","sample_face_ids","sample_barycentric")
    witness=NativeFaceLayerSamplesV1(**{k:torch.from_numpy(surface[k]).to(device) for k in fields},
        source_asset_sha256=source_asset_sha256,layer_namespace_sha256=row["layer_namespace_sha256"])
    xyz,labels,_=witness.replay(require_layer_partition=False)
    target=torch.from_numpy(surface["sample_xyz"]).to(device)
    if (xyz.dtype!=torch.float32 or target.dtype!=xyz.dtype or xyz.shape!=target.shape
        or not torch.allclose(xyz,target,atol=2e-6,rtol=0)
        or (labels>=schema.count).any() or (witness.face_layer_ids>=schema.count).any()
        or not torch.equal(labels>=0,torch.from_numpy(surface["slr_numeric_known"]).to(device))):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_SURFACE_REPLAY")
    sequence,weights,meta=build_native_axis_codec_scaffold_v1(model=model,rig_arrays=rig,
        surface_arrays=surface,role_addresses_reviewed=reviewed,device=device)
    if (weights.shape[1]!=len(witness.vertices) or not meta["skin_codes_are_unqualified_placeholders"]
        or meta["axis_ce_admitted"] or not surface["native_vertex_skin_numeric_known"].all()):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_SKIN_ADDRESS_DRIFT")
    return NativeCodecInputsV1(witness,sequence,weights,
        tuple(map(int,rig["native_node_ids"])),source_asset_sha256,source_qualification_key,native)


def native_skeleton_prefix_teacher_v1(inputs,*,admission_key):
    """Separate prefix loss receipt is required by the actual trainer."""
    return PreMeshAxisTeacherV1(inputs.axis_scaffold,admission_key,skeleton_prefix_only=True)


def bind_materialized_native_codec_batch_v1(*,model,state,inputs,source_binding_sha256,admission_key):
    """Use the existing D trainer ABI; the trainer still checks its own receipt."""
    if (not isinstance(inputs,NativeCodecInputsV1) or model.training or not _hex(source_binding_sha256)
        or not isinstance(admission_key,str) or not admission_key
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or inputs.weights.device!=state.scene_triplanes.device
        or inputs.weights.dtype!=state.scene_triplanes.dtype):
        raise ValueError("NATIVE_CODEC_MATERIALIZED_STATE")
    with torch.no_grad():
        structural=model._structural_memory(state,None)
    return RSSvNextEmbeddedMIRACodecBatchV1(scene=state,structural_memory=structural,
        topology_teacher_tokens=None,axis_teacher_sequence=inputs.axis_scaffold,
        source_dense_weights=inputs.weights,source_binding_sha256=source_binding_sha256,
        source_qualification_key=inputs.source_qualification_key,
        admission_key=admission_key,native_face_witness=inputs.witness)
