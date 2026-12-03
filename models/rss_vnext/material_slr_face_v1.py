from __future__ import annotations

"""One material SLR face field for mechanics and Graphics, independent labels."""
from collections.abc import Mapping
import torch
from torch import Tensor
import torch.nn.functional as F
from .native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA="RSSvNext.NativeMaterialSLRFace.v1"
ADMISSION="QUALIFIED_SOURCE_NATIVE_SLR_FACE"


def material_slr_readout_v1(head,xyz:Tensor,h:Tensor,faces:Tensor):
    # Face addresses, not a global XYZ query. Mean feature is invariant to
    # cyclic order; actual different face neighborhoods may have distinct
    # roles even at shared raw vertices. No source role enters this readout.
    if (xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3
        or h.ndim!=3 or h.shape[:2]!=xyz.shape[:2]
        or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces)
        or faces.dtype!=torch.long or int(faces.min())<0 or int(faces.max())>=xyz.shape[1]):
        raise ValueError("MATERIAL_SLR_ADDRESS_DOMAIN")
    face_logits=head((h[:,faces[:,0]]+h[:,faces[:,1]]+h[:,faces[:,2]])/3.)[0]
    with torch.autocast(device_type=h.device.type,enabled=False):
        dtype=torch.float64 if h.dtype==torch.float64 else torch.float32
        p=face_logits.to(dtype).softmax(-1)
        tri=xyz[0,faces].to(dtype)
        # Fixed area measure for aggregation: do not incentivize shrinking
        # an incorrectly classified face to escape semantic supervision.
        area=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1).detach()
        if not bool(torch.isfinite(p).all()) or not bool((area>0).all()):
            raise ValueError("MATERIAL_SLR_FACE_DOMAIN")
        v=xyz.shape[1]
        mass=area.new_zeros(v)
        moment=p.new_zeros(v,p.shape[-1])
        for k in range(3):
            mass=mass.index_add(0,faces[:,k],area)
            moment=moment.index_add(0,faces[:,k],p*area[:,None])
        if not bool((mass>0).all()):
            raise ValueError("MATERIAL_SLR_UNREFERENCED_VERTEX")
        vertex_logits=(moment/mass[:,None]).clamp_min(torch.finfo(dtype).tiny).log()
    return face_logits,vertex_logits[None].to(h.dtype)


def native_material_slr_fields_v1(model,witness,labels,mask,*,manifest,source_key):
    # Derive expected receipt only, never issue approval. The mask records
    # independently reviewed positive labels, not name hints or predictions.
    return dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256=manifest,source_qualification_key=source_key,
        source_asset_sha256=witness.source_asset_sha256,
        source_face_witness_sha256=witness.receipt_sha256(),
        role_schema_id=model.cfg.semantic_role_schema_id,
        role_names=list(model.cfg.semantic_role_names),
        native_face_labels_sha256=tensor_sha256_v1(labels),
        native_face_mask_sha256=tensor_sha256_v1(mask),
        source_role_annotations_independently_reviewed=True,
        source_teacher_is_loss_only=True)


def native_material_slr_loss_v1(model,*,witness,face_logits,labels,mask,registry,manifest,source_key):
    f=witness.faces
    k=len(model.cfg.semantic_role_names)
    if (not isinstance(labels,Tensor) or not isinstance(mask,Tensor)
        or labels.shape!=(len(f),) or labels.dtype!=torch.long
        or mask.shape!=(len(f),) or mask.dtype!=torch.bool
        or labels.device!=face_logits.device or mask.device!=face_logits.device
        or face_logits.shape!=(len(f),k) or not bool(mask.any())
        or bool(((labels[mask]<0)|(labels[mask]>=k)).any())):
        raise ValueError("MATERIAL_SLR_REVIEW_DOMAIN")
    expected=native_material_slr_fields_v1(model,witness,labels,mask,
        manifest=manifest,source_key=source_key)
    row=registry.get(source_key+":native_material_slr")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_SLR_RECEIPT_DRIFT")
    tri=witness.vertices.detach().float()[f[mask]]
    area=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    if not bool((area>0).all()):
        raise ValueError("MATERIAL_SLR_REVIEW_AREA")
    return (area*F.cross_entropy(face_logits[mask].float(),labels[mask],reduction="none")).sum()/area.sum()
