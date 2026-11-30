"""Hybrid spatial fields on the existing IRIS carrier.

The signed scope is a qualified solid-boundary domain, NOT a global sign for
mixed geometry. The complement is unsigned, NOT necessarily an open surface.
No native shell IDs, component slots, or source geometry enter the encoder.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor, nn
from torch.nn import functional as F

HYBRID_FIELD_ABI_V3 = "HYBRID_SCOPED_SURFACE_FIELDS_V3"


class HybridSurfaceFieldHeadsV3(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.complement = nn.Linear(width, 1)
        self.presence = nn.Linear(width, 2)

    def forward(self, local: Mapping[str, Tensor], global_udf_head: nn.Module,
                scene_h: Tensor) -> dict[str, Tensor]:
        h = local["H"]
        return {
            "global_udf": F.softplus(global_udf_head(h)).squeeze(-1),
            "closed_sdf": local["field"],
            "unsigned_complement_udf": F.softplus(self.complement(h)).squeeze(-1),
            "scope_presence_logits": self.presence(scene_h.mean(dim=1)),
        }


@dataclass(frozen=True)
class HybridSurfaceTeacherV3:
    query_xyz: Tensor  # [1,Q,3], normalized source, loss addresses only
    global_udf: Tensor
    global_mask: Tensor
    closed_sdf: Tensor
    closed_mask: Tensor
    complement_udf: Tensor
    complement_mask: Tensor
    # Order CLOSED, COMPLEMENT. -1 unknown, 0 independently absent, 1 present.
    scope_presence: Tensor  # [1,2], long
    partition_complete: bool
    admission_key: str

    @classmethod
    def global_only_v4(cls,query_xyz:Tensor,global_udf:Tensor,global_mask:Tensor,*,admission_key:str):
        """No signed qualification available: unknown is neither absent nor OPEN.
        The caller must supply independently admitted canonical query tensors.
        This constructor grants no source or training authority.
        """
        z=torch.zeros_like(global_udf)
        m=torch.zeros_like(global_mask,dtype=torch.bool)
        presence=torch.full((1,2),-1,dtype=torch.long,device=query_xyz.device)
        out=cls(query_xyz,global_udf,global_mask,z,m,z.clone(),m.clone(),
                presence,False,admission_key)
        out.validate()
        return out

    def validate(self):
        q = self.query_xyz
        if (q.ndim != 3 or q.shape[0] != 1 or q.shape[1] == 0 or q.shape[2] != 3
            or not q.is_floating_point() or q.requires_grad
            or not torch.isfinite(q).all() or (q.abs()>1).any()
            or type(self.partition_complete) is not bool
            or not isinstance(self.admission_key,str) or not self.admission_key):
            raise ValueError("HYBRID_FIELD_QUERY_DOMAIN")
        p = self.scope_presence
        if (p.shape != (1,2) or p.dtype != torch.long or p.device != q.device
            or ((p < -1)|(p > 1)).any()):
            raise ValueError("HYBRID_FIELD_SCOPE_PRESENCE")
        for v,m,unsigned in ((self.global_udf,self.global_mask,True),
                             (self.closed_sdf,self.closed_mask,False),
                             (self.complement_udf,self.complement_mask,True)):
            if (v.shape != q.shape[:2] or m.shape != v.shape or m.dtype != torch.bool
                or v.dtype != q.dtype or v.device != q.device or m.device != q.device
                or v.requires_grad or not torch.isfinite(v).all()
                or (unsigned and (v[m]<0).any())):
                raise ValueError("HYBRID_FIELD_TARGET_DOMAIN")
        if not self.global_mask.any():
            raise ValueError("HYBRID_FIELD_GLOBAL_REQUIRED")
        for i,m in enumerate((self.closed_mask,self.complement_mask)):
            if bool(m.any()) != bool(p[0,i]==1):
                raise ValueError("HYBRID_FIELD_SCOPE_MASK_CONFLICT")
        if self.closed_mask.any():
            s=self.closed_sdf[self.closed_mask]
            if not ((s<0).any() and (s>0).any()):
                raise ValueError("HYBRID_FIELD_CLOSED_BOTH_SIGNS_REQUIRED")
        if self.partition_complete:
            if (p<0).any() or not (p==1).any():
                raise ValueError("HYBRID_FIELD_COMPLETE_PARTITION_UNKNOWN")
            common=self.global_mask.clone()
            scopes=[]
            if p[0,0]==1:
                common &= self.closed_mask
                scopes.append(self.closed_sdf.abs())
            if p[0,1]==1:
                common &= self.complement_mask
                scopes.append(self.complement_udf)
            if not common.any():
                raise ValueError("HYBRID_FIELD_NO_COMMON_PARTITION_PROBE")
            expected=scopes[0] if len(scopes)==1 else torch.minimum(*scopes)
            if not torch.allclose(self.global_udf[common],expected[common],
                                  atol=2e-6,rtol=2e-5):
                raise ValueError("HYBRID_FIELD_UNION_TARGET_CONTRADICTION")

    def tensor_fields(self):
        return {k:v for k,v in vars(self).items() if isinstance(v,Tensor)}


def hybrid_field_objective_v3(*,model,state,teacher,registry,source_asset_sha256,
                              source_qualification_key,manifest_sha256,
                              source_binding_sha256,generation_checkpoint_sha256,
                              observed_rgba,camera_features,tensor_digest,
                              chunk_size=4096):
    """Loss-only source queries, independent admission and direct gradients to H.

    This is a bootstrap objective: it does not authorize M0, M*, rig/skin,
    topology, or product training. No fake signed target for absent scopes.
    """
    teacher.validate()
    if (type(chunk_size) is not int or not 1<=chunk_size<=65536
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None or camera_features is not None
        or state.generated_view_count!=6
        or state.generating_checkpoint_sha256!=generation_checkpoint_sha256
        or tensor_digest(state.observed_rgba)!=tensor_digest(observed_rgba)
        or not getattr(model.cfg,"hybrid_scoped_fields_v3",False)
        or not model.training or not torch.is_grad_enabled()
        or teacher.query_xyz.device!=state.scene_triplanes.device
        or teacher.query_xyz.dtype!=state.scene_triplanes.dtype):
        raise ValueError("HYBRID_FIELD_BOOTSTRAP_STATE")
    signed_present=bool(teacher.scope_presence[0,0]==1)
    expected=dict(schema="RealSaS.RSSvNext.HybridSurfaceTeacher.v3",
        admission_status="QUALIFIED_HYBRID_SCOPED_NATIVE_FIELDS",
        dataset_manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256,
        observed_rgba_sha256=tensor_digest(observed_rgba),
        original_camera_sha256=tensor_digest(camera_features) if camera_features is not None else None,
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        partition_complete=teacher.partition_complete,
        source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,
        exact_distance_independently_verified=True,
        closed_solid_independently_verified=signed_present,
        scope_presence_independently_verified=bool((teacher.scope_presence>=0).any()),
        source_geometry_as_encoder_input=False,
        native_component_ids_as_model_inputs=False,
        generated_views_as_geometry_teacher=False,
        tensor_sha256={k:tensor_digest(v) for k,v in teacher.tensor_fields().items()})
    row=registry.get(teacher.admission_key)
    if not isinstance(row,Mapping) or any(k not in row or row[k]!=v for k,v in expected.items()):
        raise ValueError("HYBRID_FIELD_RECEIPT_DRIFT")
    specs=(("global_udf",teacher.global_udf,teacher.global_mask),
           ("closed_sdf",teacher.closed_sdf,teacher.closed_mask),
           ("unsigned_complement_udf",teacher.complement_udf,teacher.complement_mask))
    sums={k:state.scene_triplanes.new_zeros(()) for k,_,m in specs if m.any()}
    union_sum=state.scene_triplanes.new_zeros(())
    union_count=0
    presence=None
    for i in range(0,teacher.query_xyz.shape[1],chunk_size):
        sl=slice(i,i+chunk_size)
        pred=model.query_hybrid_surface_fields_v3(state,teacher.query_xyz[:,sl])
        if presence is None: presence=pred["scope_presence_logits"]
        for k,t,m in specs:
            value=pred[k]
            if value.shape!=t[:,sl].shape or not torch.isfinite(value).all():
                raise ValueError("HYBRID_FIELD_PREDICTION_DOMAIN")
            valid=m[:,sl]
            if k in sums and valid.any():
                sums[k]=sums[k]+F.smooth_l1_loss(value[valid],t[:,sl][valid],reduction="sum",beta=.01)
        if teacher.partition_complete:
            common=teacher.global_mask[:,sl].clone()
            scope_values=[]
            if teacher.scope_presence[0,0]==1:
                common &= teacher.closed_mask[:,sl]
                scope_values.append(pred["closed_sdf"].abs())
            if teacher.scope_presence[0,1]==1:
                common &= teacher.complement_mask[:,sl]
                scope_values.append(pred["unsigned_complement_udf"])
            if common.any():
                union=scope_values[0] if len(scope_values)==1 else torch.minimum(*scope_values)
                union_sum=union_sum+F.smooth_l1_loss(pred["global_udf"][common],union[common],
                                                   reduction="sum",beta=.01)
                union_count+=int(common.sum())
    result={k:sums[k]/int(m.sum()) for k,_,m in specs if k in sums}
    known=teacher.scope_presence>=0
    if known.any():
        if presence.shape!=known.shape or not torch.isfinite(presence).all():
            raise ValueError("HYBRID_FIELD_PRESENCE_PREDICTION")
        result["scope_presence"]=F.binary_cross_entropy_with_logits(
            presence[known],teacher.scope_presence[known].to(presence.dtype))
    if union_count:
        result["union_consistency"]=union_sum/union_count
    result["total"]=torch.stack(tuple(result.values())).sum()
    return result
