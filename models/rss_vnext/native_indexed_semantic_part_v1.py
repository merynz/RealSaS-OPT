from __future__ import annotations

"""Native indexed semantic and declared PART losses, without M* addresses."""
import torch
from torch import Tensor
import torch.nn.functional as F
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from .axis_mechanical_part_graph_v1 import declared_joint_part_ids_v1

SEMANTIC_SCHEMA="RSSvNext.NativeIndexedHumanoidSemantic.v1"
SEMANTIC_ADMISSION="QUALIFIED_SOURCE_NATIVE_INDEXED_HUMANOID_SEMANTICS"


def native_indexed_semantic_loss_v1(*,head,h:Tensor,witness,labels:Tensor,
        mask:Tensor,receipt,manifest:str,source_key:str):
    """Spatial H(x) caller; equal XYZ must have compatible labels."""
    return _native_semantic_loss(head=head,h=h,witness=witness,labels=labels,mask=mask,
        receipt=receipt,manifest=manifest,source_key=source_key,material_indexed=False)


def native_material_semantic_loss_v1(*,head,decoded,witness,labels:Tensor,mask:Tensor,
        receipt,manifest:str,source_key:str,fan_to_raw=None):
    """Actor-local decoded vertex bank; coincident raw indices remain distinct.

    Source-index association exists ONLY within native codec reconstruction.
    Never apply this to an unrelated image-generated mesh or spatial H(x).
    """
    from .material_domain_v1 import MaterialDecodeV1
    n=len(witness.vertices) if fan_to_raw is None else len(fan_to_raw)
    if not isinstance(decoded,MaterialDecodeV1) or decoded.xyz.shape!=(1,n,3):
        raise ValueError("RSS_VNEXT_NATIVE_MATERIAL_SEMANTIC_ADDRESS")
    return _native_semantic_loss(head=head,h=decoded.surface_h,witness=witness,labels=labels,mask=mask,
        receipt=receipt,manifest=manifest,source_key=source_key,material_indexed=True,
        fan_to_raw=fan_to_raw)


def _native_semantic_loss(*,head,h,witness,labels,mask,receipt,manifest,source_key,material_indexed,fan_to_raw=None):
    n=len(witness.vertices)
    if (head is None or not isinstance(labels,Tensor) or not isinstance(mask,Tensor)
        or labels.shape!=(n,) or mask.shape!=(n,) or labels.dtype!=torch.long
        or mask.dtype!=torch.bool or not bool(mask.any())
        or labels.device!=h.device or mask.device!=h.device
        or h.shape[:2]!=(1,n if fan_to_raw is None else len(fan_to_raw))):
        raise ValueError("RSS_VNEXT_NATIVE_INDEXED_SEMANTIC_DOMAIN")
    expected={
        "schema":SEMANTIC_SCHEMA,"admission_status":SEMANTIC_ADMISSION,
        "dataset_manifest_sha256":manifest,"source_qualification_key":source_key,
        "source_asset_sha256":witness.source_asset_sha256,
        "source_face_witness_sha256":witness.receipt_sha256(),
        "taxonomy_sha256":head.taxonomy_sha256,
        "native_vertex_labels_sha256":tensor_sha256_v1(labels),
        "native_vertex_mask_sha256":tensor_sha256_v1(mask),
        "source_teacher_is_loss_only":True,
    }
    from collections.abc import Mapping
    if not isinstance(receipt,Mapping) or any(receipt.get(k)!=v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_NATIVE_INDEXED_SEMANTIC_RECEIPT_DRIFT")
    if fan_to_raw is not None:
        if not material_indexed:
            raise ValueError("NATIVE_SEMANTIC_FAN_POLICY")
        from .native_face_layer_truth_v1 import material_fan_witness_v1
        witness,raw=material_fan_witness_v1(witness,expected_fan_to_raw=fan_to_raw)
        labels,mask=labels[raw],mask[raw]
    known=labels[mask]
    if bool(((known<0)|(known>=head.category_count)).any()):
        raise ValueError("RSS_VNEXT_NATIVE_INDEXED_SEMANTIC_CLASS")
    # The same H(x)-only classifier cannot distinguish contradictory labels
    # at identical XYZ. Reject instead of inventing a component ID feature.
    with torch.no_grad():
        _,inverse=torch.unique(witness.vertices[mask],dim=0,return_inverse=True)
        size=int(inverse.max())+1
        low=torch.full((size,),head.category_count,device=h.device,dtype=torch.long)
        high=torch.full_like(low,-1)
        low.scatter_reduce_(0,inverse,known,reduce="amin",include_self=True)
        high.scatter_reduce_(0,inverse,known,reduce="amax",include_self=True)
        if not material_indexed and bool((low!=high).any()):
            raise ValueError("RSS_VNEXT_NATIVE_INDEXED_SEMANTIC_ALIAS_CONFLICT")
        mass=tessa_vertex_surface_mass_v1(witness.vertices[None],witness.faces)[0]
        area=mass[mask].sum()
        if not bool(area>0):
            raise ValueError("RSS_VNEXT_NATIVE_INDEXED_SEMANTIC_NO_AREA")
    logits=head(h).vertex_logits[0,mask].float()
    loss=(mass[mask]*F.cross_entropy(logits,known,reduction="none")).sum()/area
    return loss,int(mask.sum()),area


def native_sampled_component_part_loss_v1(*,predicted:Tensor,target:Tensor,
        sample_component_ids:Tensor,mass:Tensor,part_graph):
    """Equal component weight, native sample quadrature within each component.

    No candidate component ordinal is compared with a source ordinal.
    Unclaimed/shared joints contribute to a residual bucket.
    """
    ids=declared_joint_part_ids_v1(part_graph)
    k=part_graph.declared_part_count
    if (k<1 or not bool((ids>=0).any()) or predicted.ndim!=3
        or predicted.shape[0]!=1 or target.shape!=predicted.shape
        or ids.shape!=(predicted.shape[-1],)
        or sample_component_ids.shape!=(predicted.shape[1],)
        or mass.shape!=sample_component_ids.shape
        or not bool(torch.isfinite(mass).all()) or bool((mass<=0).any())):
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_PART_DOMAIN")
    group=torch.where(ids>=0,ids,k)
    terms=[]
    for cid in torch.unique(sample_component_ids,sorted=True):
        local=sample_component_ids==cid
        w=mass[local]/mass[local].sum()
        def aggregate(x):
            per_joint=(x[0,local].float()*w[:,None]).sum(0)
            return per_joint.new_zeros(k+1).scatter_add(0,group,per_joint)
        terms.append((aggregate(predicted)-aggregate(target.detach())).abs().sum())
    if not terms:
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_PART_NO_SUPPORT")
    return torch.stack(terms).mean(),len(terms)
