from __future__ import annotations

"""Canonical native AXIS payloads on unchanged actor-local event addresses."""
from dataclasses import dataclass, replace
from collections.abc import Mapping
import torch
from torch import Tensor
from models.axis.rig_program_model_v6 import AXISSequenceV6, RigTokenKindV6
from .material_canonical_frame_v1 import (
    CanonicalGridAdapterV1, canonical_axis_bins_v1, canonical_axis_local_bins_v1,
)
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1

SCHEMA = "RSSvNext.NativeCanonicalAXISSequence.v1"


@dataclass(frozen=True)
class NativeCanonicalAXISPayloadV1:
    adapter: CanonicalGridAdapterV1
    control_xyz: Tensor  # independently qualified anatomical world points
    anchor_local: Tensor  # independently qualified host-local vectors
    constraint_parameters: Tensor  # actual operator-unit values, not XYZ

    def _derive(self, source: AXISSequenceV6, config, joints: Tensor, frames: Tensor):
        source.validate(config)
        if (source.kind_ids.shape[0] != 1 or not bool(source.attention_mask.all())
                or not isinstance(self.adapter, CanonicalGridAdapterV1)):
            raise ValueError("CANONICAL_AXIS_SEQUENCE_DOMAIN")
        kind = source.kind_ids[0]
        def positions(k):
            return torch.where(kind == int(k))[0]
        jp, fp, cp, ap, qp = [positions(k) for k in (
            RigTokenKindV6.JOINT, RigTokenKindV6.FRAME, RigTokenKindV6.CONTROL,
            RigTokenKindV6.ANCHOR, RigTokenKindV6.CONSTRAINT)]
        j = len(jp)
        owners = source.pointer_a[0, fp]
        if (not j or len(fp) != j
                or not torch.equal(owners.sort().values, torch.arange(j, device=kind.device))):
            raise ValueError("CANONICAL_AXIS_FRAME_ADDRESS")
        for x, shape in ((joints, (j, 3)), (frames, (j, 6)),
                         (self.control_xyz, (len(cp), 3)),
                         (self.anchor_local, (len(ap), 3)),
                         (self.constraint_parameters, (len(qp), 4))):
            if (x.shape != shape or x.device != kind.device or not x.is_floating_point()
                    or not bool(torch.isfinite(x).all())):
                raise ValueError("CANONICAL_AXIS_PAYLOAD_DOMAIN")
        if self.adapter.center.device != kind.device:
            raise ValueError("CANONICAL_AXIS_ADAPTER_DEVICE")
        kw = dict(coord_min=config.coord_min, coord_max=config.coord_max,
                  coord_bins=config.coord_bins)
        coords = source.coord_indices.clone()
        coords[0, jp] = canonical_axis_bins_v1(joints, self.adapter, **kw)
        coords[0, cp] = canonical_axis_bins_v1(self.control_xyz, self.adapter, **kw)
        coords[0, ap] = canonical_axis_local_bins_v1(self.anchor_local, self.adapter, **kw)
        bases = source.frame_6d.clone()
        bases[0, fp] = frames[owners].to(bases)
        scalars = source.scalar_params.clone()
        scalars[0, qp] = self.constraint_parameters.to(scalars)
        # No topology, role, host pointer, DOF or source address replacement.
        return replace(source, coord_indices=coords, frame_6d=bases, scalar_params=scalars)

    def receipt_fields(self, source, config, geometry, witness, skin, *, manifest, source_key):
        from .training_engine import axis_teacher_sequence_sha256_v6
        if not isinstance(geometry, NativeCanonicalRecordGeometryV1):
            raise ValueError("CANONICAL_AXIS_GEOMETRY_REQUIRED")
        return dict(schema=SCHEMA, dataset_manifest_sha256=manifest,
                    source_qualification_key=source_key,
                    source_sequence_sha256=axis_teacher_sequence_sha256_v6(source),
                    source_witness_sha256=witness.receipt_sha256(),
                    native_skin_sha256=tensor_sha256_v1(skin),
                    native_joint_order_sha256=geometry.native_joint_order_sha256,
                    anatomical_frame_sha256=geometry.frame.sha256(),
                    profile_sha256=geometry.frame.profile_sha256,
                    reference_pose_sha256=tensor_sha256_v1(geometry.posed_global),
                    adapter_sha256=self.adapter.sha256(),
                    axis_bin_policy=[config.coord_min,config.coord_max,config.coord_bins],
                    control_xyz_sha256=tensor_sha256_v1(self.control_xyz),
                    anchor_local_sha256=tensor_sha256_v1(self.anchor_local),
                    constraint_parameters_sha256=tensor_sha256_v1(self.constraint_parameters),
                    reference_joint_frames_and_order_qualified=True,
                    reference_control_world_points_qualified=True,
                    reference_host_local_anchors_qualified=True,
                    constraint_operator_units_qualified=True,
                    dof_and_structural_relations_preserved_qualified=True,
                    source_rights_qualified=True)

    def admit(self, source, config, geometry, witness, skin, *, manifest, source_key, registry):
        expected = self.receipt_fields(source, config, geometry, witness, skin,
                                       manifest=manifest, source_key=source_key)
        row = registry.get(source_key + ":native_canonical_axis")
        if not isinstance(row, Mapping) or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError("CANONICAL_AXIS_RECEIPT_HOLD")
        xyz, joints, frames = geometry.admit(witness, skin, manifest=manifest,
                                             source_key=source_key, registry=registry)
        self.adapter.require_support(xyz)
        return self._derive(source, config, joints, frames)
