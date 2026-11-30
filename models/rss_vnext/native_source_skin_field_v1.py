from __future__ import annotations

"""AniGen-class source-surface supervision for ONE shared IRIS/AXIS/MIRA field.

The target locations are SOURCE-native triangle+barycentric samples; they are
NOT a projection onto the predicted M* and do not require source and student
mesh topology to match. The STUDENT queries only its own H(x) and predicted
causal AXIS/MIRA codes at these locations. GT XYZ/weights never enter H(x),
AXIS scene memory or the inference input as privileged source attributes.

Training-only source spatial queries use ground-truth coordinates ONLY as
loss-evaluation locations. Product inference queries the SAME decoder at
predicted final M* vertices. BVH nearest-surface remains a separately
audited candidate option, not the foundation of this route.

Missing or ambiguous source evidence is never synthesized; no motion or
control teacher is implied by native skin weights alone.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

import torch
from torch import Tensor
import torch.nn.functional as F

from .native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)

from .native_csr_skin_rows_v1 import NativeCSRSourceSkinRowsV1,native_skin_identity_v1
from .skin_surface_measure_loss_v1 import surface_skin_smooth_l1_v1
from .native_indexed_authored_pose_v1 import (
    NativeIndexedAuthoredPoseV1,native_indexed_authored_pose_loss_v1,
)
from .seeded_surface_sampling_v1 import component_spatial_sample_indices_v1

SCHEMA = "RealSaS.RSSvNext.SourceNativeR3SurfaceSkinField.v1"
ADMISSION = "QUALIFIED_NATIVE_R3_SKIN_FIELD_TEACHER"
CSR_SCHEMA = "RealSaS.RSSvNext.SourceNativeR3SurfaceSkinFieldCSR.v1"


def _sha64(x: object) -> bool:
    return type(x) is str and len(x) == 64 and all(
        c in "0123456789abcdef" for c in x
    )


@dataclass(frozen=True)
class SourceNativeR3SkinFieldTeacherV1:
    """One registered source geometry + rig + skin, same source identity."""

    source_face_witness: NativeFaceLayerSamplesV1
    native_skin: Tensor | NativeCSRSourceSkinRowsV1  # source rows in verified AXIS order
    source_qualification_key: str
    axis_teacher_sequence_sha256: str
    native_skin_joint_order_sha256: str
    sample_mask: Tensor                        # [M] bool source-qualified
    max_samples_per_step: int = 4096
    native_humanoid_labels: Tensor | None = None
    native_humanoid_mask: Tensor | None = None
    native_authored_pose: NativeIndexedAuthoredPoseV1 | None = None
    # None preserves the historical full-simplex receipt ABI. Explicit support
    # is independently reviewed; unknown rows are never normalized or imputed.
    native_vertex_skin_mask: Tensor | None = None
    # CSR-specific evidence. The independent receipt binds the archive's
    # native row order to the witness's local vertex order and AXIS sequence.
    native_source_receipt_sha256: str | None = None
    native_skin_archive_sha256: str | None = None
    native_surface_report_sha256: str | None = None
    native_vertex_rows: Tensor | None = None
    native_sample_skin_numeric_known: Tensor | None = None

    def csr_evidence_fields(self) -> dict:
        if not isinstance(self.native_skin,NativeCSRSourceSkinRowsV1):
            return {}
        hashes=(self.native_source_receipt_sha256,self.native_skin_archive_sha256,
                self.native_surface_report_sha256)
        if not all(_sha64(x) for x in hashes):
            raise ValueError("RSS_VNEXT_SOURCE_R3_CSR_PROVENANCE")
        rows=self.native_vertex_rows
        known=self.native_sample_skin_numeric_known
        w=self.source_face_witness
        if (not isinstance(rows,Tensor) or rows.dtype!=torch.long
            or rows.shape!=(len(w.vertices),) or rows.device!=w.vertices.device
            or bool((rows<0).any()) or len(torch.unique(rows))!=len(rows)
            or not isinstance(known,Tensor) or known.dtype!=torch.bool
            or known.shape!=w.sample_face_ids.shape or known.device!=w.vertices.device):
            raise ValueError("RSS_VNEXT_SOURCE_R3_CSR_ADDRESS")
        return dict(native_source_receipt_sha256=hashes[0],
                    native_skin_archive_sha256=hashes[1],
                    native_surface_report_sha256=hashes[2],
                    native_vertex_rows_sha256=tensor_sha256_v1(rows),
                    native_sample_skin_numeric_known_sha256=tensor_sha256_v1(known),
                    native_skin_storage_policy="NATIVE_CSR_AXIS_PERMUTATION_V1",
                    native_vertex_order_matches_source_witness=True)

    def receipt_sha256(self) -> str:
        payload = {
            "schema": CSR_SCHEMA if isinstance(self.native_skin,NativeCSRSourceSkinRowsV1) else SCHEMA,
            "source_face_witness_sha256":
                self.source_face_witness.receipt_sha256(),
            "source_asset_sha256":
                self.source_face_witness.source_asset_sha256,
            "native_skin_sha256": native_skin_identity_v1(self.native_skin),
            "sample_mask_sha256": tensor_sha256_v1(self.sample_mask),
            "axis_teacher_sequence_sha256":
                self.axis_teacher_sequence_sha256,
            "native_skin_joint_order_sha256":
                self.native_skin_joint_order_sha256,
        }
        if self.native_vertex_skin_mask is not None:
            payload["native_vertex_skin_mask_sha256"]=tensor_sha256_v1(self.native_vertex_skin_mask)
        payload.update(self.csr_evidence_fields())
        return sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()

    def replay(
        self, *,
        trusted_registry: Mapping[str, Mapping[str, object]],
        dataset_manifest_sha256: str,
        expected_axis_sequence_sha256: str,
        sample_indices: Tensor | None = None,
        require_layer_partition: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return teacher-only (xyz[1,M,3], normals[1,M,3],
        weights[1,M,J], qualified_mask[1,M]) in native AXIS joint order.
        """
        w = self.source_face_witness
        xyz, _, _ = w.replay(require_layer_partition=require_layer_partition)
        v = self.native_skin
        csr=isinstance(v,NativeCSRSourceSkinRowsV1)
        storage=v.weights if csr else v
        mask = self.sample_mask
        if (
            not _sha64(dataset_manifest_sha256)
            or not _sha64(self.axis_teacher_sequence_sha256)
            or not _sha64(self.native_skin_joint_order_sha256)
            or self.axis_teacher_sequence_sha256 != expected_axis_sequence_sha256
            or len(v.shape) != 2 or v.shape[0] != len(w.vertices)
            or v.shape[1] < 1 or storage.dtype != w.vertices.dtype
            or storage.device != w.vertices.device
            or mask.shape != (len(xyz),) or mask.dtype != torch.bool
            or mask.device != storage.device or not bool(mask.any())
            or type(self.max_samples_per_step) is not int
            or not 1 <= self.max_samples_per_step <= 65536
            or (not csr and (not bool(torch.isfinite(v).all())
                             or bool((v < -1.e-7).any())))
        ):
            raise ValueError("RSS_VNEXT_SOURCE_R3_SKIN_DOMAIN")
        vertex_mask=self.native_vertex_skin_mask
        if csr:
            # Direct construction and tensor mutation must not bypass domain
            # checks. Linear in NNZ; never expand the native source matrix.
            v.validate()
            self.csr_evidence_fields()
            if vertex_mask is None or not torch.equal(vertex_mask,v.support):
                raise ValueError("RSS_VNEXT_SOURCE_R3_CSR_VERTEX_SUPPORT")
            # Foundry numeric support permits zero-weight unknown corners.
            # R3/LBS uses the stronger full-corner policy below.
            numeric=(v.support[w.faces[w.sample_face_ids]] |
                     (w.sample_barycentric==0)).all(-1)
            if not torch.equal(numeric,self.native_sample_skin_numeric_known):
                raise ValueError("RSS_VNEXT_SOURCE_R3_CSR_NUMERIC_SUPPORT_DRIFT")
        if vertex_mask is None:
            vertex_mask=torch.ones(v.shape[0],dtype=torch.bool,device=storage.device)
        elif (vertex_mask.dtype!=torch.bool or vertex_mask.shape!=(v.shape[0],)
            or vertex_mask.device!=storage.device or not bool(vertex_mask.any())):
            raise ValueError("RSS_VNEXT_SOURCE_R3_VERTEX_SKIN_MASK_DOMAIN")
        if not csr and not bool(torch.allclose(v[vertex_mask].sum(-1),
            torch.ones_like(v[vertex_mask,0]),atol=1.e-5,rtol=0.)):
            raise ValueError("RSS_VNEXT_SOURCE_R3_SKIN_DOMAIN")
        # Conservative full-triangle support: the same mask serves skin,
        # chain and authored/probe LBS. No unknown corner is treated as GT.
        if bool((mask & ~vertex_mask[w.faces[w.sample_face_ids]].all(-1)).any()):
            raise ValueError("RSS_VNEXT_SOURCE_R3_SAMPLE_SKIN_SUPPORT_DRIFT")
        # Independent native-query and candidate-transport receipts may coexist.
        scoped_key=self.source_qualification_key+":native_r3"
        receipt = (trusted_registry.get(self.source_qualification_key+":native_r3_csr")
                   if csr else trusted_registry.get(scoped_key, trusted_registry.get(self.source_qualification_key)))
        expected = {
            "schema": CSR_SCHEMA if csr else SCHEMA,
            "admission_status": ADMISSION,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "source_asset_sha256": w.source_asset_sha256,
            "source_face_witness_sha256": w.receipt_sha256(),
            "teacher_receipt_sha256": self.receipt_sha256(),
            "native_skin_sha256": native_skin_identity_v1(v),
            "axis_teacher_sequence_sha256": expected_axis_sequence_sha256,
            "native_skin_joint_order_sha256":
                self.native_skin_joint_order_sha256,
            "source_geometry_rig_skin_share_original_asset_identity": True,
            "source_surface_barycentric_is_native_not_student_nearest": True,
            "source_skin_visible_only_to_loss": True,
            "rights_source_qualified": True,
        }
        expected.update(self.csr_evidence_fields())
        if self.native_vertex_skin_mask is not None:
            expected.update(native_vertex_skin_mask_sha256=tensor_sha256_v1(vertex_mask),
                            native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1")
        if (
            not isinstance(receipt, Mapping)
            or any(receipt.get(k) != value for k, value in expected.items())
        ):
            raise ValueError("RSS_VNEXT_SOURCE_R3_TEACHER_NOT_ADMITTED")
        ids=w.sample_face_ids
        barycentric=w.sample_barycentric
        if sample_indices is not None:
            if (sample_indices.ndim!=1 or sample_indices.dtype!=torch.long
                or sample_indices.device!=storage.device or not sample_indices.numel()
                or bool((sample_indices<0).any())
                or int(sample_indices.max())>=len(ids)
                or not bool(mask[sample_indices].all())
                or torch.unique(sample_indices).numel()!=sample_indices.numel()):
                raise ValueError("RSS_VNEXT_SOURCE_R3_SAMPLE_SELECTION")
            ids=ids[sample_indices]
            barycentric=barycentric[sample_indices]
            xyz=xyz[sample_indices]
            mask=mask[sample_indices]
        triangles=w.faces[ids]
        # Avoid allocating [sample,3,joint] on dense rigs.
        if csr:
            # A caller must select bounded admitted samples before replay.
            target_skin,known=v.barycentric(triangles,barycentric)
            if bool((mask & ~known).any()):
                raise ValueError("RSS_VNEXT_SOURCE_R3_CSR_QUERY_SUPPORT")
        else:
            target_skin=sum(
                v[triangles[:,k]]*barycentric[:,k,None] for k in range(3)
            )
        area = torch.cross(
            w.vertices[triangles[:, 1]] - w.vertices[triangles[:, 0]],
            w.vertices[triangles[:, 2]] - w.vertices[triangles[:, 0]],
            dim=-1,
        )
        normals = F.normalize(area, dim=-1)
        if not bool(torch.isfinite(normals).all()):
            raise ValueError("RSS_VNEXT_SOURCE_R3_NORMAL_INVALID")
        return (
            xyz[None], normals[None], target_skin[None], mask[None],
        )


def load_native_r3_sparse_teacher_v1(
    *, witness:NativeFaceLayerSamplesV1, native_joint_indices:Tensor,
    native_joint_weights:Tensor, native_joint_count:int, sample_mask:Tensor,
    source_qualification_key:str, axis_teacher_sequence_sha256:str,
    native_skin_joint_order_sha256:str, dataset_manifest_sha256:str,
    trusted_registry:Mapping[str,Mapping[str,object]], max_samples_per_step:int=4096,
    require_layer_partition:bool=True,
    native_vertex_skin_mask:Tensor|None=None,
)->SourceNativeR3SkinFieldTeacherV1:
    """Decode Foundry sparse native rows without an M0/M* correspondence.

    External native R3 receipt must pin the decoded dense tensor and source
    witness. This adapter NEVER issues or upgrades a qualification receipt.
    """
    n=len(witness.vertices)
    if (type(native_joint_count) is not int or not 1<=native_joint_count<=4096
        or native_joint_indices.ndim!=2 or native_joint_indices.shape[0]!=n
        or not 1<=native_joint_indices.shape[1]<=8
        or native_joint_weights.shape!=native_joint_indices.shape
        or native_joint_indices.dtype!=torch.long
        or native_joint_weights.dtype!=witness.vertices.dtype
        or native_joint_indices.device!=witness.vertices.device
        or native_joint_weights.device!=witness.vertices.device
        or not bool(torch.isfinite(native_joint_weights).all())
        or bool((native_joint_indices<0).any())
        or bool((native_joint_indices>=native_joint_count).any())
        or bool((native_joint_weights<0).any())
):
        raise ValueError("RSS_VNEXT_NATIVE_R3_SPARSE_LOADER_DOMAIN")
    support=native_vertex_skin_mask
    if support is None:
        support=torch.ones(n,dtype=torch.bool,device=witness.vertices.device)
    if (support.shape!=(n,) or support.dtype!=torch.bool
        or support.device!=witness.vertices.device or not bool(support.any())
        or not bool(torch.allclose(native_joint_weights[support].sum(-1),
            torch.ones_like(native_joint_weights[support,0]),atol=1.e-5,rtol=0.))):
        raise ValueError("RSS_VNEXT_NATIVE_R3_SPARSE_LOADER_DOMAIN")
    from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    qualify_humanoid_skin_capacity_v1(vertex_count=n,joint_count=native_joint_count)
    for i in range(1,native_joint_indices.shape[1]):
        if bool(((native_joint_indices[:,:i]==native_joint_indices[:,i:i+1]) &
                 (native_joint_weights[:,:i]>0) & (native_joint_weights[:,i:i+1]>0)).any()):
            raise ValueError("RSS_VNEXT_NATIVE_R3_SPARSE_DUPLICATE_JOINT")
    with torch.no_grad():
        dense=native_joint_weights.new_zeros(n,native_joint_count).scatter_add_(
            1,native_joint_indices,native_joint_weights)
        teacher=SourceNativeR3SkinFieldTeacherV1(
            source_face_witness=witness,native_skin=dense,
            source_qualification_key=source_qualification_key,
            axis_teacher_sequence_sha256=axis_teacher_sequence_sha256,
            native_skin_joint_order_sha256=native_skin_joint_order_sha256,
            sample_mask=sample_mask,max_samples_per_step=max_samples_per_step,
            native_vertex_skin_mask=native_vertex_skin_mask)
        # Validate external receipt before returning any trainable batch payload.
        idx=torch.where(sample_mask)[0][:1]
        teacher.replay(trusted_registry=trusted_registry,
            dataset_manifest_sha256=dataset_manifest_sha256,
            expected_axis_sequence_sha256=axis_teacher_sequence_sha256,
            sample_indices=idx,require_layer_partition=require_layer_partition)
    return teacher


def load_native_r3_csr_teacher_v1(
    *, witness:NativeFaceLayerSamplesV1,
    vertex_skin_indptr:Tensor,vertex_skin_palette_column:Tensor,
    vertex_skin_weight:Tensor,native_vertex_skin_numeric_known:Tensor,
    native_palette_nodes:Tensor,axis_native_nodes:Tensor,
    native_vertex_rows:Tensor,sample_skin_numeric_known:Tensor,
    sample_mask:Tensor,source_qualification_key:str,
    native_source_receipt_sha256:str,native_skin_archive_sha256:str,
    native_surface_report_sha256:str,axis_teacher_sequence_sha256:str,
    native_skin_joint_order_sha256:str,dataset_manifest_sha256:str,
    trusted_registry:Mapping[str,Mapping[str,object]],max_samples_per_step:int=4096,
    require_layer_partition:bool=True,
)->SourceNativeR3SkinFieldTeacherV1:
    """Load exact Foundry CSR keys; no dense source allocation or admission issuance.

    The independently reviewed registry must bind source-native archive hashes,
    local vertex addresses, source witness, AXIS sequence and palette ordering.
    sample_mask is the independently qualified full-corner coverage, not simply
    the Foundry numeric sample mask. No unknown row is imputed.
    """
    csr=NativeCSRSourceSkinRowsV1(vertex_skin_indptr,vertex_skin_palette_column,
        vertex_skin_weight,native_vertex_skin_numeric_known,native_palette_nodes,
        axis_native_nodes)
    teacher=SourceNativeR3SkinFieldTeacherV1(
        source_face_witness=witness,native_skin=csr,
        source_qualification_key=source_qualification_key,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256,
        native_skin_joint_order_sha256=native_skin_joint_order_sha256,
        sample_mask=sample_mask,max_samples_per_step=max_samples_per_step,
        native_vertex_skin_mask=native_vertex_skin_numeric_known,
        native_source_receipt_sha256=native_source_receipt_sha256,
        native_skin_archive_sha256=native_skin_archive_sha256,
        native_surface_report_sha256=native_surface_report_sha256,
        native_vertex_rows=native_vertex_rows,
        native_sample_skin_numeric_known=sample_skin_numeric_known)
    teacher.replay(trusted_registry=trusted_registry,
        dataset_manifest_sha256=dataset_manifest_sha256,
        expected_axis_sequence_sha256=axis_teacher_sequence_sha256,
        sample_indices=torch.where(sample_mask)[0][:1],
        require_layer_partition=require_layer_partition)
    return teacher


def native_r3_mira_skin_loss_v1(
    *, model, state, axis_hidden: Tensor,
    axis_skin_code_logits: Tensor, axis_teacher_sequence,
    teacher: SourceNativeR3SkinFieldTeacherV1,
    registry: Mapping[str, Mapping[str, object]],
    dataset_manifest_sha256: str, axis_sequence_sha256: str,
    kl_weight: float = 1., l1_weight: float = 1.,
    native_probe_seed: int = 0, native_probe_sequence=None,
    native_part_graph=None, native_authored_pose_weight:float=0.,
    live_mstar_mesh=None,live_component_court=None,
    student_rollout=None,student_rollout_weight:float=0.,
    student_rollout_pose_weight:float=0.,
    native_predicted_code_replay:bool=False,
) -> tuple[Tensor, dict[str, Tensor | int]]:
    """Same learned MIRA field at source positions; inference ABI unchanged.

    The source surface is queried through IRIS at the sample XYZ, NOT through
    GT mesh vertices as features. No gradients flow into the sample locations.
    Joint and skin codes come from the student's causal AXIS state.
    """
    if not (0 <= kl_weight <= 8 and 0 <= l1_weight <= 8) or (
        kl_weight == 0 and l1_weight == 0
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_LOSS_POLICY")
    if not 0<=native_authored_pose_weight<=8 or (
        (teacher.native_authored_pose is not None)!=(native_authored_pose_weight>0)
    ):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_WEIGHT_OR_TRUTH")
    if (live_mstar_mesh is None)!=(live_component_court is None):
        raise ValueError("RSS_VNEXT_LIVE_MSTAR_OBSERVATION_INCOMPLETE")
    if not 0<=student_rollout_pose_weight<=1 or (student_rollout_pose_weight>0 and (student_rollout_weight<=0 or native_authored_pose_weight<=0)):
        raise ValueError("RSS_VNEXT_NATIVE_ROLLOUT_POSE_POLICY")
    if not 0<=student_rollout_weight<=1 or (student_rollout is not None and student_rollout_weight<=0):
        raise ValueError("RSS_VNEXT_NATIVE_ROLLOUT_LOSS_POLICY")
    if (type(native_predicted_code_replay) is not bool
        or (native_predicted_code_replay and (
            getattr(model.mira,"hierarchical_skin",None) is None
            or teacher.native_vertex_skin_mask is None
            or bool(teacher.native_vertex_skin_mask.all())
            or live_mstar_mesh is not None or student_rollout is not None
            or native_probe_sequence is None))):
        raise ValueError("RSS_VNEXT_NATIVE_R3_PREDICTED_CODE_DOMAIN")
    if getattr(model.mira,"hierarchical_skin",None) is not None:
        return _native_indexed_mira_skin_loss_v1(
            model=model,state=state,axis_hidden=axis_hidden,
            axis_skin_code_logits=axis_skin_code_logits,
            axis_teacher_sequence=axis_teacher_sequence,teacher=teacher,
            registry=registry,dataset_manifest_sha256=dataset_manifest_sha256,
            axis_sequence_sha256=axis_sequence_sha256,
            kl_weight=kl_weight,l1_weight=l1_weight,
            native_probe_seed=native_probe_seed,
            native_probe_sequence=native_probe_sequence,native_part_graph=native_part_graph,
            native_authored_pose_weight=native_authored_pose_weight,
            live_mstar_mesh=live_mstar_mesh,live_component_court=live_component_court,
            student_rollout=student_rollout,student_rollout_weight=student_rollout_weight,
            student_rollout_pose_weight=student_rollout_pose_weight,
            native_predicted_code_replay=native_predicted_code_replay,
        )
    if isinstance(teacher.native_skin,NativeCSRSourceSkinRowsV1):
        raise ValueError("RSS_VNEXT_SOURCE_R3_CSR_REQUIRES_INDEXED_HIERARCHY")
    if live_mstar_mesh is not None or student_rollout is not None:
        raise ValueError("RSS_VNEXT_LIVE_MSTAR_REQUIRES_INDEXED_HIERARCHY")
    if (teacher.native_humanoid_labels is not None or teacher.native_humanoid_mask is not None
        or native_part_graph is not None or teacher.native_authored_pose is not None):
        raise ValueError("RSS_VNEXT_NATIVE_INDEXED_AUX_REQUIRES_INDEXED_HIERARCHY")
    xyz, normals, gt, mask = teacher.replay(
        trusted_registry=registry,
        dataset_manifest_sha256=dataset_manifest_sha256,
        expected_axis_sequence_sha256=axis_sequence_sha256,
    )
    # R3 is not an identity-bearing manifold. Two independent SLR surfaces
    # can coincide in XYZ while demanding DIFFERENT skin. A plain H(x)
    # query has no surface-instance address, so reject contradictory targets
    # rather than leaking source component IDs into student conditioning.
    # Different nearby but not coincident surfaces remain independently
    # testable; the indexed same-M* SLR-aware path is the preferred owner
    # for overlapping surface identity.
    eligible = torch.nonzero(mask[0], as_tuple=False).flatten()
    points = xyz[0, eligible]
    strata = torch.stack((
        teacher.source_face_witness.face_layer_ids[
            teacher.source_face_witness.sample_face_ids[eligible]
        ],
        teacher.source_face_witness.face_component_ids[
            teacher.source_face_witness.sample_face_ids[eligible]
        ],
    ), dim=-1)
    span = (
        teacher.source_face_witness.vertices.max(0).values
        - teacher.source_face_witness.vertices.min(0).values
    ).norm().clamp_min(1.e-6)
    quant = torch.round((points-points.min(0).values) / (span*1.e-7))
    _, inverse = torch.unique(quant, dim=0, return_inverse=True)
    for slot in torch.unique(inverse):
        members = (inverse == slot).nonzero(as_tuple=False).flatten()
        if len(members) > 1 and (
            not bool((strata[members] == strata[members[0]]).all())
            and not bool(torch.allclose(
                gt[0, eligible[members]],
                gt[0, eligible[members[0]]].expand(len(members), -1),
                atol=1.e-5, rtol=0.,
            ))
        ):
            raise ValueError("RSS_VNEXT_SOURCE_R3_OVERLAPPING_SLR_IDENTITY_REQUIRED")
    if xyz.device != state.scene_triplanes.device:
        raise ValueError("RSS_VNEXT_SOURCE_R3_DEVICE_MISMATCH")
    if gt.shape[-1] != int(
        (axis_teacher_sequence.kind_ids[0] == 2).sum().item()
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_JOINT_ADDRESS_MISMATCH")
    idx = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
    # Bounded source point sampling is stable across steps: this is a
    # deterministic teacher-only subset, NEVER inference-time source data.
    if len(idx) > teacher.max_samples_per_step:
        picks = torch.linspace(
            0, len(idx)-1, teacher.max_samples_per_step,
            device=idx.device,
        ).round().long()
        idx = idx[picks]
    sample_xyz = xyz[:, idx].detach()
    source_skin = gt[:, idx].detach()
    local_h = model.iris.query(state.scene_triplanes, sample_xyz)["H"]
    if (
        local_h.shape != (
            1, sample_xyz.shape[1], model.cfg.iris.local_feature_dim,
        )
        or not bool(torch.isfinite(local_h).all())
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_SHARED_H_DRIFT")
    student_skin, valid, _ = model.mira(
        local_h, sample_xyz, axis_hidden,
        axis_skin_code_logits, axis_teacher_sequence,
        # GT native normals are teacher evidence, not student features.
        # MIRA receives only the same H(x)/XYZ inputs it can compute at
        # inference. An independently learned predicted-normal sampler may
        # be added later, never the source-authoritative GT normals.
        vertex_normals=None,
    )
    if (
        student_skin.shape != source_skin.shape
        or valid.shape != (1, source_skin.shape[-1])
        or not bool(valid.all())
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_STUDENT_SKIN_ADDRESS")
    # KL sees support in all source-positive joints even when the production
    # sparse top-K truncates outputs: the hard forward remains production
    # accurate; straight-through gradients remain enabled in MIRA.
    target = source_skin.float().clamp_min(0)
    predicted = student_skin.float().clamp_min(1.e-8)
    kl = (target*(target.clamp_min(1.e-8).log()-predicted.log())).sum(-1).mean()
    l1 = surface_skin_smooth_l1_v1(
        student_skin,source_skin,student_skin.new_ones(student_skin.shape[:2]),
    )
    total = kl_weight * kl + l1_weight * l1
    if not bool(torch.isfinite(total)):
        raise ValueError("RSS_VNEXT_SOURCE_R3_LOSS_NONFINITE")
    return total, {"kl": kl, "l1": l1, "qualified_point_count": len(idx)}



def _reject_aliased_indexed_samples_v1(witness, sample_indices, target):
    """Reject exact duplicate indexed components with contradictory sample labels.

    Component numbers are partition addresses, not identifying model inputs.
    This conservative check is invariant to vertex/face ordering and cyclic
    triangle rotations for components with unique XYZ within each component.
    It is not a general test for all approximate or partial aliases.
    """
    import numpy as np

    with torch.no_grad():
        xyz=witness.vertices.detach().double().cpu().numpy()
        faces=witness.faces.detach().cpu().numpy()
        components=witness.face_component_ids.detach().cpu().numpy()
        if np.unique(components).size<2:
            return
        _,coord_id=np.unique(xyz,axis=0,return_inverse=True)
        coord_id=coord_id.reshape(-1)
        if np.unique(coord_id).size==len(xyz):
            return
        face_coords=coord_id[faces]
        # Preserve winding: use only cyclic rotations, not a vertex sort.
        order=(face_coords.argmin(axis=1)[:,None]+np.arange(3)[None])%3
        canonical_faces=np.take_along_axis(face_coords,order,axis=1)
        group_order=np.argsort(components,kind="stable")
        grouped=components[group_order]
        cuts=np.flatnonzero(grouped[1:]!=grouped[:-1])+1
        fingerprints={}
        duplicate_keys=set()
        first={}
        for rows in np.split(group_order,cuts):
            vertices=np.unique(faces[rows])
            coordinates=np.sort(coord_id[vertices])
            if np.unique(coordinates).size!=len(vertices):
                # Coincident vertices within one component can carry distinct
                # connectivity. Do not claim equivalence in this case.
                continue
            tri=canonical_faces[rows]
            tri=tri[np.lexsort((tri[:,2],tri[:,1],tri[:,0]))]
            key=(coordinates.tobytes(),tri.tobytes())
            component=int(components[rows[0]])
            fingerprints[component]=key
            if key in first:
                duplicate_keys.add(key)
            else:
                first[key]=component
        if not duplicate_keys:
            return
        ids=witness.sample_face_ids[sample_indices].detach().cpu().numpy()
        bary=witness.sample_barycentric[sample_indices].detach().double().cpu().numpy()
        bary=np.take_along_axis(bary,order[ids],axis=1)
        weights=target[0].detach().float().cpu().numpy()
        seen={}
        for i,face in enumerate(ids):
            component=int(components[face])
            fingerprint=fingerprints.get(component)
            if fingerprint not in duplicate_keys:
                continue
            key=(fingerprint,tuple(canonical_faces[face]),tuple(bary[i]))
            previous=seen.get(key)
            if previous is not None and previous[0]!=component and not np.allclose(
                weights[i],previous[1],atol=1.e-5,rtol=0.,
            ):
                raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_COMPONENT_ALIAS_CONFLICT")
            if previous is None:
                seen[key]=(component,weights[i])


def _native_indexed_mira_skin_loss_v1(
    *,model,state,axis_hidden:Tensor,axis_skin_code_logits:Tensor,
    axis_teacher_sequence,teacher:SourceNativeR3SkinFieldTeacherV1,
    registry:Mapping[str,Mapping[str,object]],dataset_manifest_sha256:str,
    axis_sequence_sha256:str,kl_weight:float,l1_weight:float,
    native_probe_seed:int=0,native_probe_sequence=None,native_part_graph=None,
    native_authored_pose_weight:float=0.,
    live_mstar_mesh=None,live_component_court=None,
    student_rollout=None,student_rollout_weight:float=0.,
    student_rollout_pose_weight:float=0.,
    native_predicted_code_replay:bool=False,
)->tuple[Tensor,dict[str,Tensor|int]]:
    """Geometry-backed native supervision, no candidate-index receipt needed.

    Native indexed geometry is an explicit *training query domain*, not
    an alternative product mesh or input to AXIS memory. The very same
    learned H, mechanics context and geodesic MIRA are evaluated on it.
    Only qualified native barycentric samples contribute target loss.
    Native semantic labels and native skin never condition the prediction.
    """
    from .animation_ready_mesh import _normals_indexed
    from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    w=teacher.source_face_witness
    j=teacher.native_skin.shape[-1]
    qualify_humanoid_skin_capacity_v1(vertex_count=len(w.vertices),joint_count=j)
    # Bound sampled target workspace before gathering skin rows.
    mask=teacher.sample_mask
    if (mask.ndim!=1 or mask.dtype!=torch.bool or mask.shape!=w.sample_face_ids.shape
        or not bool(mask.any()) or type(teacher.max_samples_per_step) is not int
        or not 1<=teacher.max_samples_per_step<=65536):
        raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_SAMPLE_POLICY")
    idx=torch.where(mask)[0]
    cap=min(teacher.max_samples_per_step,max(1,4_000_000//j))
    if len(idx)>cap:
        # Sample admitted native addresses, not M* or source vertex ordinals.
        # Keep at least one sample per represented component and rotate
        # spatial coverage with the same checkpointed step as pose probes.
        with torch.no_grad():
            fids=w.sample_face_ids[idx]
            points=(w.vertices[w.faces[fids]]*
                    w.sample_barycentric[idx,:,None]).sum(dim=1)
            chosen=component_spatial_sample_indices_v1(
                points,w.face_component_ids[fids],budget=cap,
                step=native_probe_seed,minimum=1,
            )
            idx=idx[chosen]
    _,_,target,qualified=teacher.replay(
        trusted_registry=registry,dataset_manifest_sha256=dataset_manifest_sha256,
        expected_axis_sequence_sha256=axis_sequence_sha256,sample_indices=idx,
        # The native indexed query itself requires no complete SLR partition.
        # Candidate transport retains the original strict layer contract.
        require_layer_partition=live_mstar_mesh is not None,
    )
    if not bool(qualified.all()) or int((axis_teacher_sequence.kind_ids[0]==2).sum())!=j:
        raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_JOINT_ADDRESS")
    _reject_aliased_indexed_samples_v1(w,idx,target)
    planes=state.scene_triplanes
    if w.vertices.device!=planes.device or bool((w.vertices.abs()>1.+1.e-5).any()):
        raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_CANONICAL_DOMAIN")
    xyz=w.vertices.detach()[None].to(planes.dtype)
    faces=w.faces.detach()
    h=model.iris.query(planes,xyz)["H"]
    xyz=xyz.to(h.dtype)
    # Normals/partition derive from the query geometry, just as product
    # normals and partition derive from predicted indexed geometry.
    normal_dtype=torch.float64 if xyz.dtype==torch.float64 else torch.float32
    normals=_normals_indexed(xyz.to(normal_dtype),faces).to(h.dtype)
    component=torch.empty(len(w.vertices),dtype=torch.long,device=faces.device)
    component.scatter_(0,faces.reshape(-1),w.face_component_ids.repeat_interleave(3))
    context=model.surface_mechanics_context.forward_indexed(
        h=h,xyz=xyz,faces=faces,normals=normals,
        roles=model.presentation_role_head(h),regions=model.semantic(h),
        afford=model.affordance(h),vertex_component_ids=component,
        face_component_ids=w.face_component_ids,
    )
    # Source-indexed supervision may keep detached geodesic cues on CPU.
    # The same MIRA probability kernels consume exact per-chunk distances.
    # This is a workspace policy, not a change to the learned field or cap.
    from .humanoid_reciprocal_skin_v1 import ExactGeodesicReplayWorkspaceV1
    source_geodesic_workspace=ExactGeodesicReplayWorkspaceV1(host_resident=xyz.is_cuda)
    face_ids=w.sample_face_ids[idx]
    tri=faces[face_ids]
    bary=w.sample_barycentric[idx].detach().float()
    # Only output addresses shrink; the full native graph still supplies
    # global reciprocal context. Keep the legacy dense teacher route intact.
    output_ids=None
    student_tri=tri
    if isinstance(teacher.native_skin,NativeCSRSourceSkinRowsV1):
        unique,inverse=torch.unique(tri.flatten(),sorted=True,return_inverse=True)
        if len(unique)<len(w.vertices):
            output_ids=unique
            student_tri=inverse.reshape_as(tri)
    output_count=len(w.vertices) if output_ids is None else len(output_ids)
    output_kw={} if output_ids is None else {"output_vertex_ids":output_ids}
    skin,valid,_,dense=model.mira(
        context,xyz,axis_hidden,axis_skin_code_logits,axis_teacher_sequence,
        vertex_normals=normals,faces=faces,return_dense_weights=True,
        geodesic_workspace=source_geodesic_workspace,
        use_emitted_skin_codes=native_predicted_code_replay,**output_kw,
    )
    if (skin.shape!=(1,output_count,j) or dense.shape!=skin.shape
        or valid.shape!=(1,j) or not bool(valid.all())):
        raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_SKIN_DOMAIN")
    # Reconstruct the field on exact native sample addresses, not nearest
    # student vertices, and integrate per sampled source-face area.
    def observe(values):
        return sum(values[:,student_tri[:,k]].float()*bary[None,:,k,None] for k in range(3))
    p=observe(dense)
    q=observe(skin)
    gt=target.detach().float().clamp_min(0)
    with torch.no_grad():
        tx=w.vertices.detach().float()[faces]
        face_area=.5*torch.linalg.cross(tx[:,1]-tx[:,0],tx[:,2]-tx[:,0]).norm(dim=-1)
        counts=torch.bincount(face_ids,minlength=len(faces))
        mass=face_area[face_ids]/counts[face_ids]
        area_total=face_area.sum()
        represented=face_area[counts>0].sum()
        if (not bool(torch.isfinite(mass).all()) or not bool(mass.sum()>0)
            or not bool(torch.isfinite(area_total)) or not bool(area_total>0)):
            raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_AREA_DOMAIN")
        mass=mass/mass.sum()
    kl=(mass*(gt*(gt.clamp_min(1.e-8).log()-p.clamp_min(1.e-8).log())).sum(-1)[0]).sum()
    l1=surface_skin_smooth_l1_v1(q,gt,mass[None])
    from .native_indexed_chain_deformation_v1 import native_indexed_chain_deformation_v1
    from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
    probe_seq=axis_teacher_sequence if native_probe_sequence is None else native_probe_sequence
    pivots,parents=axis_joint_rest_from_sequence_v1(probe_seq,model.axis.config)
    chain,deform=native_indexed_chain_deformation_v1(
        xyz=xyz,faces=faces,tri=tri,bary=bary,mass=mass,dense=dense,skin=skin,
        native_skin=teacher.native_skin,pivots=pivots,parents=parents,seed=native_probe_seed,
        allow_forest=model.axis.config.root_policy=="NATIVE_FOREST_V1",
        student_vertex_ids=output_ids,
    )
    total=kl_weight*kl+l1_weight*l1+chain+deform
    # The base is a real graph node, not a detached or reconstructed scalar.
    base_skin=total
    from .native_indexed_semantic_part_v1 import (
        native_indexed_semantic_loss_v1,native_sampled_component_part_loss_v1,
    )
    extra={"native_base_skin":base_skin,"native_student_output_vertices":output_count}
    if student_rollout is not None:
        from .axis_rollout_skin_correspondence_v1 import (
            rollout_skin_column_view_v1,partial_rollout_skin_loss_v1,
        )
        generated,court,hidden,code_logits,coord_logits=student_rollout
        rs,rv,_,rd=model.mira(
            context,xyz,hidden,code_logits,generated,
            vertex_normals=normals,faces=faces,return_dense_weights=True,
            geodesic_workspace=source_geodesic_workspace,
            use_emitted_skin_codes=True,**output_kw,
        )
        if (rs.shape!=(1,output_count,court.student_joint_count)
            or rd.shape!=rs.shape or rv.shape!=(1,court.student_joint_count)
            or not bool(rv.all())):
            raise ValueError("RSS_VNEXT_NATIVE_ROLLOUT_SKIN_DOMAIN")
        if court.source_to_student is not None:
            # Gather sampled points before reordering: avoid extra V x J copies.
            rp=rollout_skin_column_view_v1(observe(rd),court)
            rq=rollout_skin_column_view_v1(observe(rs),court)
            rkl=(mass*(gt*(gt.clamp_min(1.e-8).log()-rp.clamp_min(1.e-8).log())).sum(-1)[0]).sum()
            rl1=surface_skin_smooth_l1_v1(rq,gt,mass[None])
            rollout_loss=kl_weight*rkl+l1_weight*rl1
        else:
            rollout_loss,covered,influence=partial_rollout_skin_loss_v1(
                target=gt,dense=observe(rd),sparse=observe(rs),mass=mass,
                court=court,kl_weight=kl_weight,l1_weight=l1_weight,
            )
            extra.update(native_rollout_partial_area_fraction=covered,
                         native_rollout_matched_influence=influence)
        if rollout_loss is not None:
            total=total+student_rollout_weight*rollout_loss
            extra["native_rollout_skin"]=rollout_loss
        if student_rollout_pose_weight>0 and court.source_to_student is not None:
            from .axis_rollout_pose_fk_v1 import rollout_pivots_source_order_v1
            cfg=model.axis.config
            locked=(len(model.cfg.humanoid_body_template_joint_names)
                    if model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" else 0)
            student_pivots=rollout_pivots_source_order_v1(
                generated,cfg,coord_logits,court,locked_count=locked,
                refinement_head=getattr(model.axis,"coordinate_refinement",None),axis_hidden=hidden)
            fk_metric_ready=True
            if cfg.coordinate_policy=="LINEAR_V6":
                tolerance=3.**.5*(cfg.coord_max-cfg.coord_min)/(cfg.coord_bins-1)+1.e-5
            else:
                from .axis_rollout_pose_fk_v1 import source_fk_quantization_tolerance_v1
                tolerance,eligible=source_fk_quantization_tolerance_v1(probe_seq,cfg)
                fk_metric_ready=bool(eligible.all())
                extra["native_rollout_fk_wide_cell_holds"]=int((~eligible).sum())
            result,n_poses,n_samples=None,0,0
            if fk_metric_ready:
                result,n_poses,n_samples=native_indexed_authored_pose_loss_v1(
                    pose=teacher.native_authored_pose,witness=w,native_skin=teacher.native_skin,
                    student_skin=rollout_skin_column_view_v1(rs,court),
                    tri=tri,bary=bary,mass=mass,registry=registry,
                    manifest=dataset_manifest_sha256,source_key=teacher.source_qualification_key,
                    axis_sequence_sha256=axis_sequence_sha256,
                    native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
                    step=native_probe_seed,student_fk=(pivots,student_pivots,parents,tolerance),
                    student_vertex_ids=output_ids,
                )
            extra.update(native_rollout_pose_count=n_poses,
                         native_rollout_pose_samples=n_samples)
            if result is not None:
                total=total+student_rollout_pose_weight*result
                extra["native_rollout_pose"]=result
    if live_mstar_mesh is not None:
        from .live_mstar_native_observation_v1 import (
            propose_live_mstar_observation_v1,live_mstar_skin_observation_loss_v1,
        )
        m=live_mstar_mesh
        # Only loss association sees source component identities. MIRA
        # receives the exact live product mesh and predicted AXIS features.
        source_points=(w.vertices[tri]*bary[:,:,None]).sum(dim=1)
        source_normals=torch.nn.functional.normalize(
            torch.cross(w.vertices[tri[:,1]]-w.vertices[tri[:,0]],
                        w.vertices[tri[:,2]]-w.vertices[tri[:,0]],dim=-1),dim=-1)
        support=propose_live_mstar_observation_v1(
            candidate_xyz=m.rest_vertices_iris[0],candidate_faces=m.faces,
            candidate_face_components=m.face_component_ids,
            source_xyz=source_points,source_normals=source_normals,
            source_components=w.face_component_ids[face_ids],
            student_to_native=live_component_court.student_to_native,
            policy=model.cfg.material_address_policy,
            source_span=float((w.vertices.max(0).values-w.vertices.min(0).values).norm().item()),
        )
        coverage=mass[support.accepted].sum()/mass.sum()
        extra["live_mstar_observation_coverage"]=coverage
        if support.address_status is not None:
            from .qualified_material_address_v1 import MaterialAddressStatusV1 as AddressStatus
            for label in AddressStatus:
                extra["qmas_"+label.name.lower()+"_area_fraction"]=(
                    mass[support.address_status==int(label)].sum()/mass.sum())
        if bool(coverage>0):
            current,valid,_=model.mira(
                m.mechanics_local_features,m.rest_vertices_iris,
                axis_hidden,axis_skin_code_logits,axis_teacher_sequence,
                vertex_normals=m.normals,faces=m.faces,
            )
            if current.shape!=(1,m.rest_vertices_iris.shape[1],j) or not bool(valid.all()):
                raise ValueError("RSS_VNEXT_LIVE_MSTAR_SKIN_ADDRESS_DRIFT")
            derived,coverage=live_mstar_skin_observation_loss_v1(
                support=support,candidate_faces=m.faces,candidate_skin=current,
                target_skin=gt,source_mass=mass,
            )
            if derived is not None:
                # Conservative auxiliary objective, never native evidence
                # replacement or exact candidate transport certification.
                total=total+.25*derived
                extra["live_mstar_skin_observation"]=derived
    if native_authored_pose_weight>0:
        authored,n_poses,n_samples=native_indexed_authored_pose_loss_v1(
            pose=teacher.native_authored_pose,witness=w,
            native_skin=teacher.native_skin,student_skin=skin,
            tri=tri,bary=bary,mass=mass,registry=registry,
            manifest=dataset_manifest_sha256,source_key=teacher.source_qualification_key,
            axis_sequence_sha256=axis_sequence_sha256,
            native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
            step=native_probe_seed,student_vertex_ids=output_ids,
        )
        total=total+native_authored_pose_weight*authored
        extra.update(native_authored_pose=authored,
                     native_authored_pose_count=n_poses,
                     native_authored_pose_samples=n_samples)
    if teacher.native_humanoid_labels is not None or teacher.native_humanoid_mask is not None:
        sem,n,area=native_indexed_semantic_loss_v1(
            head=getattr(model,"humanoid_semantic_auxiliary",None),h=h,witness=w,
            labels=teacher.native_humanoid_labels,mask=teacher.native_humanoid_mask,
            receipt=registry.get(teacher.source_qualification_key+":native_semantic"),
            manifest=dataset_manifest_sha256,source_key=teacher.source_qualification_key,
        )
        total=total+sem
        extra.update(native_semantic=sem,native_semantic_vertices=n,native_semantic_area=area)
    if native_part_graph is not None:
        part,n=native_sampled_component_part_loss_v1(
            predicted=q,target=gt,sample_component_ids=w.face_component_ids[face_ids],
            mass=mass,part_graph=native_part_graph)
        total=total+part
        extra.update(native_component_part=part,native_component_count=n)
    if not bool(torch.isfinite(total)):
        raise ValueError("RSS_VNEXT_SOURCE_R3_INDEXED_LOSS_NONFINITE")
    return total,{"kl":kl,"l1":l1,"chain_kl":chain,"probe_deformation":deform,
                  "qualified_point_count":len(idx),
                  "source_sampled_area_fraction":represented/area_total,**extra}


__all__ = [
    "SCHEMA", "ADMISSION", "SourceNativeR3SkinFieldTeacherV1",
    "native_r3_mira_skin_loss_v1", "load_native_r3_sparse_teacher_v1",
    "CSR_SCHEMA", "load_native_r3_csr_teacher_v1",
]


def native_r3_gradient_partition_v1(total,parts,weights):
    """Read-only disjoint R3 gradient tasks with actual per-batch coefficients.

    Keep legacy point-domain R3 aggregate intact. Never treat absent rollout
    observations as zero targets or count nested terms twice.
    """
    if total is None:
        if parts:
            raise ValueError("RSS_VNEXT_NATIVE_R3_GRADIENT_ORPHAN_PARTS")
        return {}
    if not isinstance(total,Tensor) or total.numel()!=1:
        raise ValueError("RSS_VNEXT_NATIVE_R3_GRADIENT_TOTAL_DOMAIN")
    if not parts or "native_base_skin" not in parts:
        return {"source_r3_skin":(total,float(weights.source_r3_skin))}
    coefficients={
        "native_base_skin":1.,
        "native_rollout_skin":weights.native_rollout_skin,
        "native_rollout_role_pivot":weights.native_rollout_skin,
        "native_rollout_pose":weights.native_rollout_pose,
        "live_mstar_skin_observation":.25,
        "native_authored_pose":weights.native_authored_pose,
        "native_semantic":1.,
        "native_component_part":1.,
    }
    output={}
    for key,c in coefficients.items():
        if key not in parts:
            continue
        value=parts[key]
        if (not isinstance(value,Tensor) or value.numel()!=1
            or not bool(torch.isfinite(value.detach()).all()) or c<=0):
            raise ValueError("RSS_VNEXT_NATIVE_R3_GRADIENT_PART_DOMAIN:"+key)
        output[key]=(value,float(c)*float(weights.source_r3_skin))
    if weights.source_r3_skin<=0:
        raise ValueError("RSS_VNEXT_NATIVE_R3_GRADIENT_WEIGHT_DOMAIN")
    # Compare weighted sums without creating additional autograd edges.
    with torch.no_grad():
        reconstructed=sum((value.detach()*c for value,c in output.values()),
                          torch.zeros_like(total))
        if not bool(torch.allclose(reconstructed,total.detach()*weights.source_r3_skin,
                                   atol=1.e-6,rtol=1.e-5)):
            raise ValueError("RSS_VNEXT_NATIVE_R3_GRADIENT_PARTITION_DRIFT")
    return output
