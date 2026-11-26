from __future__ import annotations

"""Loss-only native directed socket evidence observed on current Mstar.

No candidate topology digest is minted as a source receipt. Association
is component-restricted and recomputed on every forward. Unobserved
source faces and failed geometric observations are never NO_FACE.
"""
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor
import torch.nn.functional as F
from .attachment_face_correspondence_v1 import (
    RSSvNextSocketFaceNeuralOutputV1,RSSvNextSocketFaceCorrespondenceHeadV1,
    axis_sequence_digest_v1,_digest_tensor,mesh_topology_digest_v1,_AUTHORITY,
)
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from .live_mstar_native_observation_v1 import propose_live_mstar_observation_v1

ADMISSION="QUALIFIED_SOURCE_NATIVE_DIRECTED_SOCKET_FACE"
SEMANTICS="NATIVE_RIG_ATTACHMENT_HELD_HOLDER_FACE_OR_VERIFIED_NO_FACE"


@dataclass(frozen=True)
class LiveNativeSocketLossV1:
    loss: Tensor | None
    eligible_held: int
    eligible_holder: int
    eligible_negative: int
    known_count: int
    accepted_mask: Tensor


def live_native_socket_loss_v1(*,output,mesh,sequence,witness,source_face_targets,
        source_face_mask,receipt:Mapping,source_asset_sha256,dataset_manifest_sha256,
        source_qualification_key,student_to_native,
        material_address_policy="GEOMETRIC_NEAREST_V1")->LiveNativeSocketLossV1:
    if not isinstance(witness,NativeFaceLayerSamplesV1) or not isinstance(
        output,RSSvNextSocketFaceNeuralOutputV1):
        raise ValueError("RSS_VNEXT_NATIVE_SOCKET_WITNESS_REQUIRED")
    witness.replay()
    a,fplus=output.held_face_logits.shape
    nf=len(witness.faces)
    targets,mask=source_face_targets,source_face_mask
    indices,_,controls=RSSvNextSocketFaceCorrespondenceHeadV1._socket_anchor_positions(sequence)
    if (output.anchor_event_indices!=indices or output.socket_control_indices!=controls
        or a!=len(indices) or output.authority!=_AUTHORITY
        or output.source_correspondence_qualified or output.executable_attachment_qualified
        or a<1 or fplus!=len(mesh.faces)+1 or output.holder_face_logits.shape!=(a,fplus)
        or output.mesh_topology_digest!=mesh_topology_digest_v1(mesh)
        or output.axis_sequence_digest!=axis_sequence_digest_v1(sequence)
        or targets.shape!=(a,2) or mask.shape!=(a,2)
        or targets.dtype!=torch.long or mask.dtype!=torch.bool
        or targets.device!=output.held_face_logits.device or mask.device!=targets.device
        or witness.vertices.device!=targets.device or not bool(mask.any())
        or bool(((targets[mask]<0)|(targets[mask]>nf)).any())
        or not torch.equal(output.face_component_ids,mesh.face_component_ids)
        or any(not bool(torch.isfinite(x).all()) for x in (
            output.held_face_logits,output.holder_face_logits))):
        raise ValueError("RSS_VNEXT_NATIVE_SOCKET_TARGET_DOMAIN")
    expected={
        "admission_status":ADMISSION,"source_semantics":SEMANTICS,
        "source_asset_sha256":source_asset_sha256,
        "dataset_manifest_sha256":dataset_manifest_sha256,
        "source_qualification_key":source_qualification_key,
        "native_face_witness_sha256":witness.receipt_sha256(),
        "axis_teacher_sequence_sha256":axis_sequence_digest_v1(sequence),
        "source_face_targets_sha256":_digest_tensor(targets),
        "source_face_mask_sha256":_digest_tensor(mask),
        "source_native_directed_contact_reviewed":True,
        "source_native_face_addresses_verified":True,
        "source_no_face_labels_explicitly_verified":True,
        "generated_views_as_attachment_truth":False,
    }
    if witness.source_asset_sha256!=source_asset_sha256 or any(
        receipt.get(k)!=v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_NATIVE_SOCKET_SOURCE_RECEIPT_DRIFT")
    both=mask.all(-1)&(targets<nf).all(-1)
    if bool(both.any()):
        c=witness.face_component_ids[targets[both]]
        if bool((c[:,0]==c[:,1]).any()):
            raise ValueError("RSS_VNEXT_NATIVE_SOCKET_SAME_COMPONENT")
    # None class is a positive source observation, never a failed transfer.
    with torch.no_grad():
        accepted=mask & (targets==nf)
        mapped=torch.full_like(targets,fplus-1)
        real=mask & (targets<nf)
        if student_to_native is not None and bool(real.any()):
            associated=torch.tensor(student_to_native,device=targets.device,dtype=torch.long)
            rows=real.nonzero()
            ids=targets[real]
            native_components=witness.face_component_ids[ids]
            covered=torch.isin(native_components,associated)
            rows,ids=rows[covered],ids[covered]
            if len(ids):
                tri=witness.vertices[witness.faces[ids]]
                normals=torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)
                support=propose_live_mstar_observation_v1(
                    candidate_xyz=mesh.rest_vertices_iris[0],candidate_faces=mesh.faces,
                    candidate_face_components=mesh.face_component_ids,
                    source_xyz=tri.mean(1),source_normals=normals,
                    source_components=witness.face_component_ids[ids],
                    student_to_native=student_to_native,
                    policy=material_address_policy,address_scope="FACE",
                    source_span=float((witness.vertices.amax(0)-witness.vertices.amin(0)).norm()),
                )
                rr=rows[support.accepted]
                accepted[rr[:,0],rr[:,1]]=True
                mapped[rr[:,0],rr[:,1]]=support.candidate_face_ids[support.accepted]
    known=int(mask.sum())
    losses=[]
    for i,logits in enumerate((output.held_face_logits,output.holder_face_logits)):
        keep=accepted[:,i]
        if bool(keep.any()):
            losses.append(F.cross_entropy(logits[keep].float(),mapped[keep,i],reduction="sum"))
    loss=sum(losses)/known if losses else None
    return LiveNativeSocketLossV1(loss,int(accepted[:,0].sum()),
        int(accepted[:,1].sum()),int((accepted&(targets==nf)).sum()),known,accepted)
