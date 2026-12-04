from __future__ import annotations

"""V8 control-event bind relation in the existing Compiler convention.

Compiler control rest frames are identity oriented. Reference rotation
is relative to that rest convention, not an absolute anatomical joint frame.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor,nn
import torch.nn.functional as F
from models.axis.rig_program_model_v6 import RigTokenKindV6
from .material_bind_relation_v1 import basis6d_v1
from .material_canonical_frame_v1 import canonical_axis_unbins_v1
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1


@dataclass(frozen=True)
class MaterialControlRelationV1:
    event_indices: tuple[int,...]
    parent_indices: tuple[int,...]
    bind_xyz: Tensor
    reference_xyz: Tensor
    reference_rotation: Tensor


class MaterialControlRelationHeadV1(nn.Module):
    def __init__(self,axis_width):
        super().__init__()
        self.read=nn.Sequential(nn.LayerNorm(axis_width),nn.Linear(axis_width,9))
        with torch.no_grad():
            self.read[-1].weight.mul_(.01)
            self.read[-1].bias.copy_(torch.tensor([0.,0.,0.,1.,0.,0.,0.,1.,0.]))

    def forward(self,sequence,control,adapter,config):
        mask=sequence.attention_mask[0].bool()
        ix=torch.where(mask&(sequence.kind_ids[0]==int(RigTokenKindV6.CONTROL)))[0]
        h=control["hidden"]
        if (sequence.kind_ids.shape[0]!=1 or h.ndim!=3 or h.shape[:2]!=sequence.kind_ids.shape
                or ix.device!=h.device):
            raise ValueError("MATERIAL_CONTROL_RELATION_ADDRESS")
        parents=tuple(sequence.pointer_a[0,ix].tolist())
        if any(p< -1 or p>=i for i,p in enumerate(parents)):
            raise ValueError("MATERIAL_CONTROL_RELATION_PARENT")
        if not len(ix):
            x=h.new_zeros((0,3),dtype=torch.float32)
            return MaterialControlRelationV1((),(),x,x,h.new_zeros((0,3,3),dtype=torch.float32))
        ref=canonical_axis_unbins_v1(sequence.coord_indices[0,ix],adapter,
            coord_min=config.coord_min,coord_max=config.coord_max,coord_bins=config.coord_bins).float()
        p=self.read(h[0,ix]).float()
        b=ref+p[:,:3]
        r=basis6d_v1(p[:,3:])
        if not bool(torch.isfinite(b).all() and torch.isfinite(r).all()):
            raise ValueError("MATERIAL_CONTROL_RELATION_NONFINITE")
        return MaterialControlRelationV1(tuple(ix.tolist()),parents,b,ref,r)


@dataclass(frozen=True)
class NativeControlRelationTargetsV1:
    bind_xyz: Tensor
    reference_rotation: Tensor # columns; relative to identity-oriented Compiler rest
    known: Tensor # independently verified rigid unit scale

    def receipt_fields(self,witness,source_sequence,canonical,canonical_axis,*,manifest,source_key):
        return dict(schema="RSSvNext.NativeCanonicalControlRelation.v1",
            source_qualification_key=source_key,dataset_manifest_sha256=manifest,
            source_witness_sha256=witness.receipt_sha256(),
            source_axis_sequence_sha256=axis_sequence_digest_v1(source_sequence),
            anatomical_frame_sha256=canonical.frame.sha256(),
            reference_pose_sha256=tensor_sha256_v1(canonical.posed_global),
            reference_control_xyz_sha256=tensor_sha256_v1(canonical_axis.control_xyz),
            bind_control_xyz_sha256=tensor_sha256_v1(self.bind_xyz),
            reference_rotation_sha256=tensor_sha256_v1(self.reference_rotation),
            known_sha256=tensor_sha256_v1(self.known),
            same_control_event_order_independently_qualified=True,
            compiler_identity_rest_basis_and_rigid_unit_scale_qualified=True,
            independent_bind_and_reference_control_frames_qualified=True,
            rights_source_qualified=True)


def native_control_relation_losses_v1(pred,targets,witness,source_sequence,canonical,canonical_axis,
        *,manifest,source_key,registry):
    if type(targets) is not NativeControlRelationTargetsV1:
        raise ValueError("MATERIAL_CONTROL_RELATION_TARGET_REQUIRED")
    fields=targets.receipt_fields(witness,source_sequence,canonical,canonical_axis,
        manifest=manifest,source_key=source_key)
    row=registry.get(source_key+":native_control_relation")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
        raise ValueError("MATERIAL_CONTROL_RELATION_SOURCE_RECEIPT_HOLD")
    n=len(pred.event_indices)
    b,r,m=targets.bind_xyz,targets.reference_rotation,targets.known
    ix=tuple(torch.where(source_sequence.attention_mask[0].bool()&
        (source_sequence.kind_ids[0]==int(RigTokenKindV6.CONTROL)))[0].tolist())
    if (ix!=pred.event_indices or b.shape!=(n,3) or r.shape!=(n,3,3) or m.shape!=(n,)
            or m.dtype!=torch.bool or not bool(m.any())
            or any(t.device!=pred.bind_xyz.device for t in (b,r,m))
            or not bool(torch.isfinite(b[m]).all() and torch.isfinite(r[m]).all())):
        raise ValueError("MATERIAL_CONTROL_RELATION_TARGET_DOMAIN")
    R=r[m].double()
    if not torch.allclose(R.transpose(-1,-2)@R,torch.eye(3,device=R.device,dtype=R.dtype).expand_as(R),
                         atol=1e-6,rtol=0) or bool((torch.linalg.det(R)<=0).any()):
        raise ValueError("MATERIAL_CONTROL_RELATION_TARGET_RIGID_HOLD")
    return dict(control_bind_position=F.mse_loss(pred.bind_xyz[m],b[m].detach().to(pred.bind_xyz)),
        control_reference_rotation=F.mse_loss(pred.reference_rotation[m],r[m].detach().to(pred.reference_rotation)))
