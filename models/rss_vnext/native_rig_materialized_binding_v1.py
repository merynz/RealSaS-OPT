from __future__ import annotations

"""Bind independently reviewed numeric rig archives to the existing AXIS ABI.

Skeleton and D skin binding are separate. Neither numeric candidates nor
this adapter grant qualification, invent controls or infer role absence.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256, file_digest
from pathlib import Path
import json
import numpy as np
import torch
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, RigProgramEventV6 as Event, RigTokenKindV6 as K,
)

SCHEMA = "RealSaS.RSSvNext.NativeRigMaterializedInputs.v1"
ADMISSION = "QUALIFIED_NATIVE_RIG_MATERIALIZED_INPUTS"
PARTIAL_SCHEMA = "RealSaS.RSSvNext.NativePartialRigMaterializedInputs.v1"
PARTIAL_ADMISSION = "QUALIFIED_NATIVE_JOINT_GRAPH_AND_MASKED_ROTATION_ROWS"


@dataclass(frozen=True)
class NativeRigInputsV1:
    sequence: AXISSequenceV6
    native_node_ids: tuple[int, ...]
    source_asset_sha256: str
    source_qualification_key: str
    native_receipt_sha256: str
    canonical_frame_sha256: str


@dataclass(frozen=True)
class NativePartialRigInputsV1:
    # Deliberately NOT a subclass of the fully qualified codec input type.
    sequence: AXISSequenceV6
    native_node_ids: tuple[int, ...]
    source_asset_sha256: str
    source_qualification_key: str
    native_receipt_sha256: str
    canonical_frame_sha256: str
    frame_known_event_mask: torch.Tensor


def _hex(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def frame_digest_v1(report):
    transform=np.asarray(report["frame"]["canonical_from_reference_yup"],dtype=np.float64)
    if transform.shape!=(4,4) or not np.isfinite(transform).all():
        raise ValueError("NATIVE_RIG_MATERIALIZED_FRAME_DOMAIN")
    return sha256(json.dumps(transform.tolist(),separators=(",",":"),allow_nan=False).encode()).hexdigest()


def build_native_axis_scaffold_v1(*,model,rig_arrays,role_addresses_reviewed=False,device="cpu",
                                  allow_partial_frames=False):
    """Tokenize native joint/frame targets only; a full grammar scaffold is
    necessary for the old decoder, but its zero FSQ suffix has NO authority."""
    if type(role_addresses_reviewed) is not bool or type(allow_partial_frames) is not bool:
        raise ValueError("NATIVE_RIG_SCAFFOLD_ROLE_POLICY")
    cfg=model.axis.config
    nodes=np.asarray(rig_arrays["native_node_ids"])
    parents=np.asarray(rig_arrays["parent_joint_index"])
    xyz=np.asarray(rig_arrays["joint_xyz"],np.float64)
    frames=np.asarray(rig_arrays["joint_rotation_candidate"],np.float64)
    valid=np.asarray(rig_arrays["joint_rotation_numeric_valid"])
    roles=np.asarray(rig_arrays["joint_role_anchor_candidate"])
    n=len(nodes)
    if (nodes.ndim!=1 or nodes.dtype.kind not in "iu" or (nodes<0).any()
        or len(np.unique(nodes))!=n or n<2
        or n>cfg.max_pointer_entities
        or 8+n*(2+model.cfg.skin_tokens_per_joint)>cfg.max_sequence_length
        or parents.shape!=(n,) or parents.dtype.kind!="i"
        or parents[0]!=-1 or any(not (-1 if cfg.root_policy=="NATIVE_FOREST_V1" else 0)<=p<i for i,p in enumerate(parents[1:],1))
        or xyz.shape!=(n,3) or not np.isfinite(xyz).all()
        or frames.shape!=(n,6) or not np.isfinite(frames).all()
        or valid.shape!=(n,) or valid.dtype!=np.bool_ or (not allow_partial_frames and not valid.all())
        or roles.shape!=(n,) or roles.dtype.kind!="i"):
        raise ValueError("NATIVE_RIG_SCAFFOLD_DOMAIN_HOLD")
    # The candidate must carry a genuine proper orthonormal pair.
    if allow_partial_frames and (valid.all() or np.any(frames[~valid]!=0)):
        raise ValueError("NATIVE_RIG_SCAFFOLD_PARTIAL_FRAME_SENTINEL")
    a,b=frames[valid,:3],frames[valid,3:]
    if (not np.allclose(np.linalg.norm(a,axis=1),1.,atol=2e-6,rtol=0)
        or not np.allclose(np.linalg.norm(b,axis=1),1.,atol=2e-6,rtol=0)
        or not np.allclose((a*b).sum(1),0.,atol=2e-6,rtol=0)):
        raise ValueError("NATIVE_RIG_SCAFFOLD_ROTATION_HOLD")
    if (xyz<cfg.coord_min).any() or (xyz>cfg.coord_max).any():
        raise ValueError("NATIVE_RIG_SCAFFOLD_COORDINATE_RANGE_HOLD")
    fine_payload=np.zeros((n,4),np.float32)
    if cfg.coordinate_policy=="CORE_TAIL_REFINED_V1":
        from .experts.axis.rig_coordinate_lattice_v1 import RigCoordinateLatticeV1
        from .experts.axis.rig_coordinate_refinement_v1 import RigCoordinateRefinementV1
        coords,fine=RigCoordinateRefinementV1(RigCoordinateLatticeV1().grid()).encode(xyz)
        fine_payload[:,:3]=fine
        fine_payload[:,3]=1.
    elif cfg.coordinate_policy=="CORE_TAIL_V1":
        from .experts.axis.rig_coordinate_lattice_v1 import RigCoordinateLatticeV1
        coords=RigCoordinateLatticeV1().encode(xyz)
    else:
        coords=np.rint((xyz-cfg.coord_min)/(cfg.coord_max-cfg.coord_min)*
                       (cfg.coord_bins-1)).astype(np.int64)
    if role_addresses_reviewed:
        if model.cfg.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            raise ValueError("NATIVE_RIG_SCAFFOLD_ROLE_SCHEMA")
        from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
        source_body_path_mask_v2(joint_parents=torch.from_numpy(parents.astype(np.int64)),
            joint_roles=torch.from_numpy(roles.astype(np.int64)),
            role_parents=model.cfg.humanoid_body_template_parents,
            allow_forest=cfg.root_policy=="NATIVE_FOREST_V1")
    else:
        # Unknown, not a reviewed non-role label. The objective must not
        # enable role CE for this scaffold.
        roles=np.full(n,-1,np.int64)
    events=[Event(K.BOS)]
    events.extend(Event(K.JOINT,pointer_a=int(parents[i]),pointer_b=int(roles[i]),
        coord_indices=tuple(map(int,coords[i])),scalar_params=tuple(map(float,fine_payload[i]))) for i in range(n))
    events.append(Event(K.FRAMES_START))
    events.extend(Event(K.FRAME,pointer_a=i,frame_6d=tuple(map(float,frames[i]))) for i in range(n))
    events.extend(Event(k) for k in (K.CONTROLS_START,K.CHAINS_START,K.CONSTRAINTS_START,
                                    K.ANCHORS_START,K.SKIN_START))
    events.extend(Event(K.SKIN_CODE,skin_code_id=0)
                  for _ in range(n*model.cfg.skin_tokens_per_joint))
    events.append(Event(K.EOS))
    seq=AXISSequenceV6.from_events(events,device=torch.device(device))
    seq.validate(cfg)
    return seq,tuple(map(int,nodes))


def load_native_rig_inputs_v1(*,model,rig_directory,registry,review_key,
        manifest_sha256,source_asset_sha256,source_qualification_key,device="cpu"):
    from .training_engine import architecture_digest
    if not _hex(manifest_sha256) or not _hex(source_asset_sha256) or not source_qualification_key:
        raise ValueError("NATIVE_RIG_MATERIALIZED_IDENTITY")
    row=registry.get(review_key)
    expected=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256=manifest_sha256,source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        architecture_sha256=architecture_digest(model.cfg),
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        native_joint_frame_prefix_independently_verified=True,
        source_rig_as_encoder_input=False)
    partial=isinstance(row,Mapping) and row.get("schema")==PARTIAL_SCHEMA
    if partial:
        expected.update(schema=PARTIAL_SCHEMA,admission_status=PARTIAL_ADMISSION,
                        native_joint_frame_prefix_independently_verified=False,
                        source_joint_graph_independently_verified=True,
                        source_known_rotation_rows_independently_verified=True)
    if (not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items())
        or any(not _hex(row.get(k)) for k in ("native_receipt_sha256","rig_report_sha256",
                                               "rig_targets_sha256"))):
        raise ValueError("NATIVE_RIG_MATERIALIZED_REVIEW_REQUIRED")
    root=Path(rig_directory).resolve()
    raw=(root/"REPORT.json").read_bytes()
    if sha256(raw).hexdigest()!=row["rig_report_sha256"]:
        raise ValueError("NATIVE_RIG_MATERIALIZED_REPORT_DRIFT")
    report=json.loads(raw)
    checks=dict(schema="BUSTED.NativeRigTeacherMaterialization.v1",
        source_asset_sha256=source_asset_sha256,
        native_receipt_sha256=row["native_receipt_sha256"],
        targets_sha256=row["rig_targets_sha256"],
        native_affine_transforms_preserved=True,fsq_codes_materialized=False,
        axis_program_admitted=False,teacher_admission=False,model_batch_bound=False)
    if any(report.get(k)!=v for k,v in checks.items()):
        raise ValueError("NATIVE_RIG_MATERIALIZED_REPORT_DOMAIN")
    with (root/"NATIVE_RIG_TARGETS.npz").open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=row["rig_targets_sha256"]:
            raise ValueError("NATIVE_RIG_MATERIALIZED_ARCHIVE_DRIFT")
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as archive:
            arrays={k:archive[k].copy() for k in archive.files}
    mask=arrays["joint_role_teacher_mask"]
    if mask.dtype!=np.bool_ or mask.shape!=arrays["native_node_ids"].shape or mask.any():
        raise ValueError("NATIVE_RIG_MATERIALIZED_AUTHORITY_DRIFT")
    reviewed=(row.get("joint_role_bindings_source_reviewed") is True
              and row.get("nonrole_joint_addresses_reviewed") is True)
    if reviewed and row.get("template_sha256")!=model.cfg.humanoid_body_template_sha256:
        raise ValueError("NATIVE_RIG_MATERIALIZED_ROLE_NAMESPACE")
    seq,nodes=build_native_axis_scaffold_v1(model=model,rig_arrays=arrays,
                        role_addresses_reviewed=reviewed,device=device,allow_partial_frames=partial)
    if report.get("joint_count")!=len(nodes):
        raise ValueError("NATIVE_RIG_MATERIALIZED_COUNT_DRIFT")
    if partial:
        from .training_engine import source_surface_tensor_sha256 as digest
        frames=seq.kind_ids==int(K.FRAME)
        known=frames&(seq.frame_6d!=0).any(-1)
        if row.get("source_frame_known_event_mask_sha256")!=digest(known):
            raise ValueError("NATIVE_RIG_MATERIALIZED_PARTIAL_FRAME_MASK_DRIFT")
        return NativePartialRigInputsV1(seq,nodes,source_asset_sha256,
            source_qualification_key,row["native_receipt_sha256"],frame_digest_v1(report),known)
    return NativeRigInputsV1(seq,nodes,source_asset_sha256,
                             source_qualification_key,row["native_receipt_sha256"],
                             frame_digest_v1(report))


def bind_native_axis_prefix_batch_v1(batch,inputs,*,admission_key):
    """Bind addresses only; the actual trainer verifies its independent loss receipt."""
    from dataclasses import replace
    if (not isinstance(inputs,(NativeRigInputsV1,NativePartialRigInputsV1))
        or not isinstance(admission_key,str) or not admission_key
        or batch.source_qualification_key!=inputs.source_qualification_key
        or batch.seeded_tessa_source_teacher is None
        or batch.seeded_tessa_source_teacher.source_asset_sha256!=inputs.source_asset_sha256
        or inputs.sequence.kind_ids.device!=batch.rgba.device
        or batch.native_axis_prefix_sequence is not None
        or batch.native_axis_prefix_admission_key):
        raise ValueError("NATIVE_RIG_PREFIX_BATCH_BINDING")
    return replace(batch,native_axis_prefix_sequence=inputs.sequence,
                   native_axis_prefix_admission_key=admission_key)

def bind_native_axis_prefix_slrm_batch_v1(batch,inputs,*,admission_key,render_registry):
    """Bind reviewed rig targets to C's independently admitted render asset.

    This does not produce a prefix or render receipt. C verifies both
    receipts against the same actual observed/generated input before fitting.
    """
    from dataclasses import replace
    from .realsas_slrm_training_driver_v1 import RealSaSSLRMBatchV1
    if not isinstance(batch,RealSaSSLRMBatchV1) or not isinstance(inputs,(NativeRigInputsV1,NativePartialRigInputsV1)):
        raise ValueError("NATIVE_RIG_PREFIX_SLRM_BATCH_BINDING")
    render=render_registry.get(batch.admitted_3d_render_key)
    if (not isinstance(render,Mapping)
        or render.get("source_asset_sha256")!=inputs.source_asset_sha256
        or not isinstance(admission_key,str) or not admission_key
        or inputs.sequence.kind_ids.device!=batch.conditioning_rgba.device
        or batch.native_axis_prefix_sequence is not None
        or batch.native_axis_prefix_admission_key
        or batch.native_axis_prefix_source_qualification_key):
        raise ValueError("NATIVE_RIG_PREFIX_SLRM_BATCH_BINDING")
    return replace(batch,native_axis_prefix_sequence=inputs.sequence,
                   native_axis_prefix_admission_key=admission_key,
                   native_axis_prefix_source_qualification_key=inputs.source_qualification_key)
