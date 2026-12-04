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


def indexed_open_pin_readout_v1(model,out,faces,sequence,control):
    """Raw indexed boundary proposal, not physical hem or pin authority."""
    from .native_material_training_v1 import _component_ids,_normals_indexed
    h=out.surface_h
    x=out.xyz
    ids=_component_ids(faces,x.shape[1])
    if model.axis.config.coord_bins!=256:
        raise ValueError("MATERIAL_PIN_ANCHOR_BIN_ABI_HOLD")
    pin=_digest_fields(dict(coordinate_space="ANATOMICAL_REFERENCE_V1",
        faces=_digest_tensor(faces),xyz=_digest_tensor(x),components=_digest_tensor(ids)))
    return model.open_pin_vertex.forward_indexed(xyz=x.to(h),features=h,
        normals=_normals_indexed(x.float(),faces).to(h),faces=faces,
        vertex_components=ids,topology_digest=pin,
        axis_hidden=control["hidden"].to(h),axis_sequence=sequence)


@dataclass(frozen=True)
class NativeIndexedOpenPinTargetsV1:
    native_pin_witness_sha256: str
    heldout_host_only_intervention_sha256: str
    pin_targets: Tensor # [A,V], exact native raw material IDs
    known: Tensor       # [A,V], unknown is not negative

    def receipt_fields(self,witness,source_sequence,canonical,socket_targets,*,manifest,source_key):
        return dict(schema="RSSvNext.NativeCanonicalIndexedOpenPin.v1",
            dataset_manifest_sha256=manifest,source_qualification_key=source_key,
            source_witness_sha256=witness.receipt_sha256(),
            source_axis_sequence_sha256=axis_sequence_digest_v1(source_sequence),
            canonical_frame_sha256=canonical.frame.sha256(),
            native_joint_order_sha256=canonical.native_joint_order_sha256,
            native_pin_witness_sha256=self.native_pin_witness_sha256,
            heldout_host_only_intervention_sha256=self.heldout_host_only_intervention_sha256,
            pin_targets_sha256=tensor_sha256_v1(self.pin_targets),
            known_sha256=tensor_sha256_v1(self.known),
            socket_face_targets_sha256=tensor_sha256_v1(socket_targets.face_targets),
            socket_face_known_sha256=tensor_sha256_v1(socket_targets.known),
            raw_native_material_vertex_order_qualified=True,
            native_physical_hem_and_pin_labels_reviewed=True,
            native_host_only_intervention_independently_verified=True,
            generated_views_as_pin_truth=False,
            unknown_is_not_negative=True,rights_source_qualified=True,
            physical_material_or_xpbd_authority=False)


def native_indexed_open_pin_loss_v1(model,out,witness,source_sequence,sequence,control,canonical,
        targets,socket_targets,*,manifest,source_key,registry):
    from .native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
    from .product_open_pin_vertex_head_v1 import _sha
    if (type(targets) is not NativeIndexedOpenPinTargetsV1
            or type(socket_targets) is not NativeIndexedSocketTargetsV1
            or not _sha(targets.native_pin_witness_sha256)
            or not _sha(targets.heldout_host_only_intervention_sha256)):
        raise ValueError("MATERIAL_PIN_NATIVE_TARGET_REQUIRED")
    fields=targets.receipt_fields(witness,source_sequence,canonical,socket_targets,
        manifest=manifest,source_key=source_key)
    row=registry.get(source_key+":native_indexed_open_pin")
    if not isinstance(row,Mapping) or any(
            (row.get(k) is not v if type(v) is bool else row.get(k)!=v) for k,v in fields.items()):
        raise ValueError("MATERIAL_PIN_NATIVE_RECEIPT_HOLD")
    socket_row=registry.get(source_key+":native_indexed_socket")
    if not isinstance(socket_row,Mapping) or any(socket_row.get(k)!=v for k,v in
            socket_targets.receipt_fields(witness,source_sequence,canonical,
                manifest=manifest,source_key=source_key).items()):
        raise ValueError("MATERIAL_PIN_SOCKET_RECEIPT_HOLD")
    head=model.anchor_face_correspondence
    if head._socket_anchor_positions(source_sequence)!=head._socket_anchor_positions(sequence):
        raise ValueError("MATERIAL_PIN_ANCHOR_ADDRESS_DRIFT")
    pred=indexed_open_pin_readout_v1(model,out,witness.faces,sequence,control)
    t,m=targets.pin_targets,targets.known
    a,v=pred.pin_logits.shape
    f=socket_targets.face_targets; known=socket_targets.known
    if (not a or t.shape!=(a,v) or m.shape!=t.shape or t.dtype!=torch.bool
            or m.dtype!=torch.bool or t.device!=pred.pin_logits.device or m.device!=t.device
            or f.shape!=(a,2) or known.shape!=f.shape or f.dtype!=torch.long
            or known.dtype!=torch.bool or f.device!=t.device or known.device!=t.device
            or not bool(m.any()) or bool((t&~m).any())
            or bool((m&~pred.open_boundary_mask[None]).any())
            or not bool(torch.isfinite(pred.pin_logits).all())):
        raise ValueError("MATERIAL_PIN_NATIVE_DOMAIN")
    active=m.any(-1)
    if (not bool(known[active].all()) or bool(((f[active]<0)|(f[active]>=len(witness.faces))).any())):
        raise ValueError("MATERIAL_PIN_DIRECTED_SOCKET_REQUIRED")
    # Native incidence is independently qualified; a raw UV seam is not
    # automatically a physical hem. No representative-to-raw label transport:
    # only exact raw IDs on both boundary graphs can supervise this version.
    physical_edges=exact_open_boundary_edges_v1(witness.incidence_faces())
    physical=torch.zeros(v,dtype=torch.bool,device=t.device)
    physical[physical_edges.flatten()]=True
    if bool((m&~physical[None]).any()):
        raise ValueError("MATERIAL_PIN_NATIVE_PHYSICAL_HEM_HOLD")
    held=pred.face_component_ids[f[active,0]]
    holder=pred.face_component_ids[f[active,1]]
    if (bool((held==holder).any())
            or bool((m[active]&(pred.vertex_component_ids[None]!=held[:,None])).any())):
        raise ValueError("MATERIAL_PIN_HELD_COMPONENT_DRIFT")
    return F.binary_cross_entropy_with_logits(pred.pin_logits[m].float(),t[m].float())
