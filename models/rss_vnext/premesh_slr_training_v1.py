"""Partial native SLR supervision on exact face samples and the shared H.

Use the existing presentation role schema/head. Native face labels are
loss targets only, not decoder inputs or geometric component identities.
Unknown and conflicting samples do not become negative labels.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from .semantic_geometry_prior import masked_qualified_surface_role_loss

SCHEMA="RealSaS.RSSvNext.NativeSLRSurfaceTeacher.v1"


@dataclass(frozen=True)
class NativeSLRSurfaceTeacherV1:
    witness:NativeFaceLayerSamplesV1
    sample_mask:Tensor
    admission_key:str


def native_slr_surface_objective_v1(*,model,state,teacher,registry,manifest_sha256,
        source_asset_sha256,source_qualification_key,source_binding_sha256,
        generation_checkpoint_sha256,tensor_digest,chunk_size=4096):
    if (type(teacher) is not NativeSLRSurfaceTeacherV1
        or type(teacher.witness) is not NativeFaceLayerSamplesV1
        or not model.cfg.hybrid_scoped_fields_v3 or not model.training
        or not torch.is_grad_enabled()
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.generating_checkpoint_sha256!=generation_checkpoint_sha256
        or state.scene_triplanes.shape[0]!=1
        or type(chunk_size) is not int or chunk_size<1):
        raise ValueError("NATIVE_SLR_STATE")
    w=teacher.witness
    xyz,roles,_=w.replay(require_layer_partition=False)
    mask=teacher.sample_mask
    schema=model.cfg.semantic_role_schema()
    if (w.source_asset_sha256!=source_asset_sha256
        or not isinstance(mask,Tensor) or mask.dtype!=torch.bool
        or mask.shape!=roles.shape or not mask.any()
        or mask.device!=xyz.device or xyz.device!=state.scene_triplanes.device
        or xyz.dtype!=state.scene_triplanes.dtype or w.vertices.requires_grad
        or w.sample_barycentric.requires_grad or (xyz.abs()>1).any()
        or (roles>=schema.count).any() or (mask & (roles<0)).any()):
        raise ValueError("NATIVE_SLR_SAMPLE_DOMAIN")
    expected=dict(schema=SCHEMA,admission_status="QUALIFIED_NATIVE_PARTIAL_SLR_SURFACE",
        dataset_manifest_sha256=manifest_sha256,source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256,
        observed_rgba_sha256=tensor_digest(state.observed_rgba),
        role_schema_id=schema.schema_id,role_names=list(schema.roles),
        layer_namespace_sha256=w.layer_namespace_sha256,
        native_face_witness_sha256=w.receipt_sha256(),sample_mask_sha256=tensor_digest(mask),
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        native_role_labels_independently_reviewed=True,source_geometry_as_encoder_input=False,
        generated_views_as_semantic_teacher=False)
    row=registry.get(teacher.admission_key)
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("NATIVE_SLR_RECEIPT_DRIFT")
    # A spatial head cannot assign different categorical labels to the same
    # position. Refuse contradictory admitted exact addresses, not average or
    # silently resolve them. Near/coincident unsampled interfaces remain an
    # independent coverage concern, not proved by this check.
    q=xyz[mask].detach();y=roles[mask]
    _,ix=torch.unique(q,dim=0,return_inverse=True)
    lo=torch.full((int(ix.max())+1,),schema.count,device=y.device,dtype=torch.long)
    hi=torch.full_like(lo,-1)
    lo.scatter_reduce_(0,ix,y,reduce="amin")
    hi.scatter_reduce_(0,ix,y,reduce="amax")
    if not torch.equal(lo,hi):
        raise ValueError("NATIVE_SLR_COINCIDENT_ROLE_CONFLICT")
    total=state.scene_triplanes.new_zeros(())
    for start in range(0,len(q),chunk_size):
        x=q[start:start+chunk_size][None];t=y[start:start+chunk_size][None]
        logits=model.presentation_role_head(model.iris.query(state.scene_triplanes,x)["H"])
        loss=masked_qualified_surface_role_loss(logits,t,torch.ones_like(t,dtype=torch.bool),schema=schema)
        total=total+loss*(t.numel()/len(q))
    if not torch.isfinite(total):
        raise ValueError("NATIVE_SLR_NONFINITE")
    return total,dict(admitted_samples=len(q),unknown_samples=int((roles<0).sum()),
        masked_samples=int((~mask).sum()),student_mesh_required=False)
