from __future__ import annotations

"""Direct native record socket supervision and generated indexed readout."""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
import torch.nn.functional as F
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1,_digest_tensor,_digest_fields
from .native_face_layer_truth_v1 import tensor_sha256_v1


def indexed_socket_readout_v1(model,out,faces,sequence,control):
    from .native_material_training_v1 import _component_ids,_normals_indexed
    h=out.surface_h
    x=out.xyz
    ids=_component_ids(faces,x.shape[1])
    normal=_normals_indexed(x.float(),faces).to(h)
    fc=ids[faces[:,0]]
    if not bool((ids[faces]==fc[:,None]).all()):
        raise ValueError("MATERIAL_SOCKET_COMPONENT_DOMAIN")
    extra=None
    if model.cfg.material_slr_policy=="E3_PREDICTED_CONDITIONING":
        slr=model.tessa.material_domain.record_slr
        extra,_=slr.mechanical_context(slr(out,faces),x,faces)
    if model.axis.config.coord_bins!=256:
        raise ValueError("MATERIAL_SOCKET_ANCHOR_BIN_ABI_HOLD")
    pin=_digest_fields(dict(coordinate_space="ANATOMICAL_REFERENCE_V1",
        faces=_digest_tensor(faces),xyz=_digest_tensor(x),components=_digest_tensor(ids)))
    return model.anchor_face_correspondence.forward_indexed(faces=faces,xyz_rows=x.to(h),
        local_features=h,normals=normal,semantic_logits=model.semantic(h),
        vertex_component_ids=ids,face_component_ids=fc,
        presentation_role_logits=model.presentation_role_head(h),
        presentation_role_schema_id=model.cfg.semantic_role_schema_id,
        topology_digest=pin,axis_hidden=control["hidden"].to(h),axis_sequence=sequence,
        face_context=extra)


@dataclass(frozen=True)
class NativeIndexedSocketTargetsV1:
    face_targets: Tensor # [A,2], F explicitly reviewed NO_FACE
    known: Tensor       # [A,2], unknown masked

    def receipt_fields(self,witness,source_sequence,canonical,*,manifest,source_key):
        return dict(schema="RSSvNext.NativeCanonicalIndexedSocketFace.v1",
            dataset_manifest_sha256=manifest,source_qualification_key=source_key,
            source_witness_sha256=witness.receipt_sha256(),
            source_axis_sequence_sha256=axis_sequence_digest_v1(source_sequence),
            canonical_frame_sha256=canonical.frame.sha256(),
            native_joint_order_sha256=canonical.native_joint_order_sha256,
            face_targets_sha256=tensor_sha256_v1(self.face_targets),
            known_sha256=tensor_sha256_v1(self.known),
            native_directed_socket_face_addresses_independently_qualified=True,
            explicit_no_face_independently_qualified=True,
            same_native_anchor_event_order_qualified=True,
            unknown_is_not_no_face=True,rights_source_qualified=True)


def native_indexed_socket_loss_v1(model,out,witness,source_sequence,sequence,control,canonical,
        targets,*,manifest,source_key,registry):
    if type(targets) is not NativeIndexedSocketTargetsV1:
        raise ValueError("MATERIAL_SOCKET_TARGET_REQUIRED")
    row=registry.get(source_key+":native_indexed_socket")
    fields=targets.receipt_fields(witness,source_sequence,canonical,manifest=manifest,source_key=source_key)
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
        raise ValueError("MATERIAL_SOCKET_NATIVE_RECEIPT_HOLD")
    head=model.anchor_face_correspondence
    if head._socket_anchor_positions(source_sequence)!=head._socket_anchor_positions(sequence):
        raise ValueError("MATERIAL_SOCKET_ANCHOR_ADDRESS_DRIFT")
    prediction=indexed_socket_readout_v1(model,out,witness.faces,sequence,control)
    t,m=targets.face_targets,targets.known
    n=len(witness.faces); a=len(prediction.anchor_event_indices)
    if (not a or t.shape!=(a,2) or m.shape!=t.shape or t.dtype!=torch.long or m.dtype!=torch.bool
            or t.device!=out.xyz.device or m.device!=t.device or not bool(m.any())
            or bool(((t[m]<0)|(t[m]>n)).any())):
        raise ValueError("MATERIAL_SOCKET_NATIVE_TARGET_DOMAIN")
    losses=[]
    for i,logits in enumerate((prediction.held_face_logits,prediction.holder_face_logits)):
        if bool(m[:,i].any()):
            losses.append(F.cross_entropy(logits[m[:,i]].float(),t[m[:,i],i]))
    return torch.stack(losses).mean()
