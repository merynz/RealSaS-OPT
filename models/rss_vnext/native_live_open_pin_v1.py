from __future__ import annotations

"""Source-indexed open-boundary pin labels, live loss-only observation.

Neither a geometric match nor a pin prediction confers physical authority.
Unknown source boundary vertices participate in ambiguity checks but never
supply labels. No target is minted from current student geometry.
"""
from dataclasses import dataclass
from typing import Mapping
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from .attachment_face_correspondence_v1 import (
    _digest_tensor,mesh_topology_digest_v1,axis_sequence_digest_v1,
    RSSvNextSocketFaceCorrespondenceHeadV1,
)
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from .native_layer_open_boundary_v1 import NativeLayerOpenBoundaryV1
from .product_open_pin_vertex_head_v1 import (
    OpenPinVertexNeuralOutputV1,AUTHORITY,_sha,open_hem_boundary_mask_v1,
)

ADMISSION="QUALIFIED_SOURCE_NATIVE_OPEN_PIN_BOUNDARY"
SCHEMA="RealSaS.RSSvNext.NativeOpenPinBoundary.v1"


@dataclass(frozen=True)
class NativeOpenPinBoundaryTeacherV1:
    source_asset_sha256: str
    source_qualification_key: str
    native_pin_witness_sha256: str
    heldout_host_only_intervention_sha256: str
    pin_targets: Tensor  # [A,K], exact native boundary_vertex_ids order
    known_mask: Tensor   # [A,K], unknown is never negative


@torch.no_grad()
def mutual_boundary_pairs_v1(source:Tensor,student:Tensor,*,span:float):
    """Mutual unique nearest boundary vertices using bounded spatial trees."""
    from scipy.spatial import cKDTree
    if (source.ndim!=2 or source.shape[-1]!=3 or student.ndim!=2
        or student.shape[-1]!=3 or source.device!=student.device
        or not np.isfinite(span) or span<=0
        or not bool(torch.isfinite(source).all()) or not bool(torch.isfinite(student).all())):
        raise ValueError("RSS_VNEXT_LIVE_PIN_BOUNDARY_DOMAIN")
    if not len(source) or not len(student):
        return torch.empty((0,2),dtype=torch.long,device=source.device)
    x=source.detach().double().cpu().numpy()
    y=student.detach().double().cpu().numpy()
    d,i=cKDTree(y).query(x,k=2)
    e,j=cKDTree(x).query(y,k=2)
    nearest=i[:,0]
    # k=2 yields inf when a set has only one vertex.
    ok=(d[:,0]<=.01*span)&((d[:,1]-d[:,0])>=.002*span)
    ok &= (j[nearest,0]==np.arange(len(x)))
    ok &= ((e[nearest,1]-e[nearest,0])>=.002*span)
    ids=np.flatnonzero(ok)
    return torch.as_tensor(np.stack((ids,nearest[ids]),axis=-1),
                           dtype=torch.long,device=source.device)


def native_live_open_pin_loss_v1(*,output,mesh,sequence,teacher,witness,boundary,
        source_anchor_face_targets,source_anchor_face_mask,socket_accepted_mask,
        student_to_native,receipt:Mapping,dataset_manifest_sha256,
        source_asset_sha256,source_qualification_key,original_rgba_sha256,
        original_camera_sha256,combined_generation_checkpoint_sha256):
    if (not isinstance(teacher,NativeOpenPinBoundaryTeacherV1)
        or not isinstance(witness,NativeFaceLayerSamplesV1)
        or not isinstance(boundary,NativeLayerOpenBoundaryV1)
        or not isinstance(output,OpenPinVertexNeuralOutputV1)
        or not isinstance(receipt,Mapping)):
        raise ValueError("RSS_VNEXT_LIVE_PIN_SOURCE_REQUIRED")
    xyz,_=boundary.replay(witness)
    a,v=output.pin_logits.shape
    k=len(xyz)
    targets,known=teacher.pin_targets,teacher.known_mask
    faces,mask=source_anchor_face_targets,source_anchor_face_mask
    indices,_,_=RSSvNextSocketFaceCorrespondenceHeadV1._socket_anchor_positions(sequence)
    if (output.anchor_event_indices!=indices or a!=len(indices)
        or v!=mesh.rest_vertices_iris.shape[1]
        or not torch.equal(output.open_boundary_mask,open_hem_boundary_mask_v1(mesh))
        or teacher.source_asset_sha256!=source_asset_sha256
        or witness.source_asset_sha256!=source_asset_sha256
        or teacher.source_qualification_key!=source_qualification_key
        or not all(_sha(s) for s in (source_asset_sha256,dataset_manifest_sha256,
            teacher.native_pin_witness_sha256,teacher.heldout_host_only_intervention_sha256,
            original_rgba_sha256,original_camera_sha256,combined_generation_checkpoint_sha256))
        or output.authority!=AUTHORITY or output.source_pin_truth_qualified
        or output.automatic_physics_activation
        or output.mesh_topology_digest!=mesh_topology_digest_v1(mesh)
        or output.axis_sequence_digest!=axis_sequence_digest_v1(sequence)
        or output.open_boundary_mask.shape!=(v,) or output.open_boundary_mask.dtype!=torch.bool
        or not torch.equal(output.vertex_component_ids,mesh.vertex_component_ids)
        or not torch.equal(output.face_component_ids,mesh.face_component_ids)
        or targets.shape!=(a,k) or known.shape!=(a,k)
        or targets.dtype!=torch.bool or known.dtype!=torch.bool
        or not bool(known.any()) or bool((targets&~known).any())
        or bool((targets.sum(-1)>8).any())
        or bool((known.any(-1)&~targets.any(-1)).any())
        or faces.shape!=(a,2) or mask.shape!=(a,2)
        or faces.dtype!=torch.long or mask.dtype!=torch.bool
        or socket_accepted_mask.shape!=(a,2) or socket_accepted_mask.dtype!=torch.bool
        or any(t.device!=output.pin_logits.device for t in (
            targets,known,faces,mask,socket_accepted_mask,xyz))
        or not bool(torch.isfinite(output.pin_logits).all())):
        raise ValueError("RSS_VNEXT_LIVE_PIN_TARGET_DOMAIN")
    active=known.any(-1)
    if not bool(mask[active].all()) or bool(((faces[active]<0)|
                                               (faces[active]>=len(witness.faces))).any()):
        raise ValueError("RSS_VNEXT_LIVE_PIN_HELD_HOLDER_REQUIRED")
    comp=torch.empty(len(witness.vertices),dtype=torch.long,device=xyz.device)
    comp.scatter_(0,witness.faces.flatten(),witness.face_component_ids.repeat_interleave(3))
    bc=comp[boundary.boundary_vertex_ids]
    owners=witness.face_component_ids[faces[active,0]]
    holders=witness.face_component_ids[faces[active,1]]
    if bool((owners==holders).any()) or bool((known[active]&
                                                (bc[None]!=owners[:,None])).any()):
        raise ValueError("RSS_VNEXT_LIVE_PIN_COMPONENT_DRIFT")
    expected={
        "schema":SCHEMA,"admission_status":ADMISSION,
        "dataset_manifest_sha256":dataset_manifest_sha256,
        "source_asset_sha256":source_asset_sha256,
        "source_qualification_key":source_qualification_key,
        "native_face_witness_sha256":witness.receipt_sha256(),
        "native_open_hem_sha256":boundary.receipt_sha256(),
        "native_pin_witness_sha256":teacher.native_pin_witness_sha256,
        "heldout_host_only_intervention_sha256":teacher.heldout_host_only_intervention_sha256,
        "axis_sequence_digest":output.axis_sequence_digest,
        "source_anchor_face_targets_sha256":_digest_tensor(faces),
        "source_anchor_face_mask_sha256":_digest_tensor(mask),
        "source_pin_targets_sha256":_digest_tensor(targets),
        "source_known_mask_sha256":_digest_tensor(known),
        "original_rgba_sha256":original_rgba_sha256,
        "original_camera_sha256":original_camera_sha256,
        "combined_generation_checkpoint_sha256":combined_generation_checkpoint_sha256,
        "source_native_host_intervention_verified":True,
        "source_native_boundary_pin_labels_reviewed":True,
        "generated_views_as_pin_truth":False,
        "physical_material_or_xpbd_authority":False,
    }
    if any(receipt.get(key)!=value for key,value in expected.items()):
        raise ValueError("RSS_VNEXT_LIVE_PIN_RECEIPT_DRIFT")
    if student_to_native is None:
        return None,0
    if (not isinstance(student_to_native,tuple)
        or len(set(student_to_native))!=len(student_to_native)):
        raise ValueError("RSS_VNEXT_LIVE_PIN_COMPONENT_MAP")
    span=float((witness.vertices.amax(0)-witness.vertices.amin(0)).norm())
    losses=[]; count=0
    # Cache only within this forward; match ALL native hem vertices (unknown
    # included) to avoid moving a known label through an ambiguous neighbor.
    for student,native in enumerate(student_to_native):
        src=torch.where(bc==native)[0]
        dst=torch.where(output.open_boundary_mask&
                        (output.vertex_component_ids==student))[0]
        pairs=mutual_boundary_pairs_v1(xyz[src],mesh.rest_vertices_iris[0,dst],span=span)
        if not len(pairs):
            continue
        si,di=src[pairs[:,0]],dst[pairs[:,1]]
        for anchor in torch.where(active & socket_accepted_mask.all(-1))[0].tolist():
            if int(witness.face_component_ids[faces[anchor,0]])!=native:
                continue
            keep=known[anchor,si]
            # Require at least one observed positive before training
            # negatives on this attachment. A lost pin isn't a no-pin hem.
            if not bool((keep&targets[anchor,si]).any()):
                continue
            pred=output.pin_logits[anchor,di[keep]].float()
            truth=targets[anchor,si[keep]].float()
            losses.append(F.binary_cross_entropy_with_logits(pred,truth,reduction="sum"))
            count+=int(keep.sum())
    return (sum(losses)/int(known.sum()),count) if losses else (None,0)
