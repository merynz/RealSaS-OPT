from __future__ import annotations

"""Native loss-side canonical evaluation. Same indexed actor, no new mesh truth."""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
from .material_canonical_frame_v1 import AnatomicalFrameV1
from .material_record_pose_v1 import native_reference_replay_v1
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1, tensor_sha256_v1

SCHEMA = "RSSvNext.NativeCanonicalRecordGeometry.v1"
SPACE = "ANATOMICAL_REFERENCE_V1"


@dataclass(frozen=True)
class NativeCanonicalRecordGeometryV1:
    frame: AnatomicalFrameV1
    posed_global: Tensor
    inverse_bind: Tensor
    observed_reference_xyz: Tensor
    native_joint_order_sha256: str
    reference_program_sha256: str | None = None

    def evaluate(self, witness: NativeFaceLayerSamplesV1, skin: Tensor):
        """Actual native source LBS, then anatomy. Source bind remains intact.

        This initial full-reference channel requires rigid joint frames and
        independently supplied reference vertices. It does not qualify other
        channels, infer role mapping or solve a reference pose.
        """
        if not isinstance(witness, NativeFaceLayerSamplesV1):
            raise ValueError("CANONICAL_NATIVE_WITNESS_REQUIRED")
        witness.replay()
        if (not isinstance(self.frame, AnatomicalFrameV1)
                or self.observed_reference_xyz.shape != witness.vertices.shape
                or self.observed_reference_xyz.device != witness.vertices.device
                or not self.observed_reference_xyz.is_floating_point()
                or not bool(torch.isfinite(self.observed_reference_xyz).all())
                or (self.reference_program_sha256 is not None and (
                    type(self.reference_program_sha256) is not str
                    or len(self.reference_program_sha256) != 64
                    or any(c not in '0123456789abcdef' for c in self.reference_program_sha256)))
                or type(self.native_joint_order_sha256) is not str
                or len(self.native_joint_order_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.native_joint_order_sha256)):
            raise ValueError("CANONICAL_NATIVE_REFERENCE_DOMAIN")
        with torch.no_grad():
            y = native_reference_replay_v1(witness.vertices, skin, self.posed_global,
                                           self.inverse_bind, self.frame)
            observed = self.frame.to_anatomical(self.observed_reference_xyz)
            if not bool(((y - observed).norm(dim=-1) <= 2e-5).all()):
                raise ValueError("CANONICAL_NATIVE_INDEPENDENT_REPLAY_HOLD")
            r = self.frame.rotation.T @ self.posed_global[:, :3, :3].double()
            eye = torch.eye(3, dtype=r.dtype, device=r.device).expand_as(r)
            if (not torch.allclose(r.transpose(-1, -2) @ r, eye, atol=1e-5, rtol=0)
                    or bool((torch.linalg.det(r) <= 0).any())):
                raise ValueError("CANONICAL_NATIVE_NONRIGID_FRAME_HOLD")
            joints = self.frame.to_anatomical(self.posed_global[:, :3, 3])
            # AXIS rotation6d stores two physical basis vectors consecutively;
            # rotation_6d_to_basis_v6 returns these vectors as rows.
            frames = torch.cat((r[:, :, 0], r[:, :, 1]), dim=-1)
            return y, joints, frames

    def receipt_fields(self, witness, skin, *, manifest, source_key):
        fields = dict(schema=SCHEMA, dataset_manifest_sha256=manifest,
                    source_qualification_key=source_key,
                    source_witness_sha256=witness.receipt_sha256(),
                    native_skin_sha256=tensor_sha256_v1(skin),
                    native_joint_order_sha256=self.native_joint_order_sha256,
                    anatomical_frame_sha256=self.frame.sha256(),
                    profile_sha256=self.frame.profile_sha256,
                    posed_global_sha256=tensor_sha256_v1(self.posed_global),
                    inverse_bind_sha256=tensor_sha256_v1(self.inverse_bind),
                    independent_reference_xyz_sha256=tensor_sha256_v1(self.observed_reference_xyz),
                    coordinate_space=SPACE,
                    source_reference_pose_and_frame_qualified=True,
                    same_index_native_lbs_reference_qualified=True,
                    reference_full_geometry_supported=True,
                    rights_source_qualified=True)
        if self.reference_program_sha256 is not None:
            fields['reference_program_sha256'] = self.reference_program_sha256
        return fields

    def admit(self, witness, skin, *, manifest, source_key, registry: Mapping):
        expected = self.receipt_fields(witness, skin, manifest=manifest, source_key=source_key)
        row = registry.get(source_key + ":native_canonical_geometry")
        if not isinstance(row, Mapping) or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError("CANONICAL_NATIVE_REFERENCE_NOT_ADMITTED")
        return self.evaluate(witness, skin)


    def bind_evaluation(self, witness, skin, *, manifest, source_key, registry):
        """Rigid bind channel, independently admitted reference and joint order."""
        self.admit(witness, skin, manifest=manifest, source_key=source_key, registry=registry)
        with torch.no_grad():
            b,info=torch.linalg.inv_ex(self.inverse_bind.double())
            if bool((info!=0).any()) or not bool(torch.isfinite(b).all()):
                raise ValueError("CANONICAL_NATIVE_BIND_MATRIX_HOLD")
            r=self.frame.rotation.T @ b[:,:3,:3]
            eye=torch.eye(3,dtype=r.dtype,device=r.device).expand_as(r)
            if (not torch.allclose(r.transpose(-1,-2)@r,eye,atol=1e-5,rtol=0)
                    or bool((torch.linalg.det(r)<=0).any())):
                raise ValueError("CANONICAL_NATIVE_BIND_NONRIGID_HOLD")
            return self.frame.to_anatomical(witness.vertices),self.frame.to_anatomical(b[:,:3,3]),r
