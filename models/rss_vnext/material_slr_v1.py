from __future__ import annotations

"""Final indexed-surface SLR readout. Roles, instances and visibility differ."""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .native_face_layer_truth_v1 import tensor_sha256_v1

ROLES=("anatomy","garment","equipment","hair_fur")
SCHEMA="RSSvNext.IndexedSurfaceSLR.FourPhysicalRoles.v1"


@dataclass(frozen=True)
class MaterialSLRReadoutV1:
    role_logits: Tensor       # [F,4]; no physical UNKNOWN class
    instance_embedding: Tensor # [F,D]; actor-local relation, no global ordinal


class MaterialSLRHeadV1(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.face=nn.Sequential(nn.Linear(2*width+7,width),nn.GELU(),nn.LayerNorm(width))
        self.role=nn.Linear(width,len(ROLES))
        self.instance=nn.Linear(width,32)

    def forward(self,out,faces):
        x,h=out.xyz[0],out.surface_h[0]
        if (faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
                or not len(faces) or faces.device!=x.device or bool(((faces<0)|(faces>=len(x))).any())
                or h.shape[0]!=len(x) or not bool(torch.isfinite(x).all() and torch.isfinite(h).all())):
            raise ValueError("MATERIAL_SLR_FACE_DOMAIN")
        t=x[faces].float()
        cross=torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1)
        area=cross.norm(dim=-1,keepdim=True)
        if bool((area<=1e-12).any()):
            raise ValueError("MATERIAL_SLR_DEGENERATE_FACE_HOLD")
        q=h[faces]
        # Symmetric feature pooling, oriented normal and reference address.
        v=self.face(torch.cat((q.mean(1),q.amax(1),
            torch.cat((t.mean(1),cross/area,area.log()),-1).to(h)),-1))
        return MaterialSLRReadoutV1(self.role(v),F.normalize(self.instance(v).float(),dim=-1))

    @staticmethod
    def relation_logits(pred,pairs):
        return 8.*(pred.instance_embedding[pairs[:,0]]*pred.instance_embedding[pairs[:,1]]).sum(-1)-4.


@dataclass(frozen=True)
class NativeMaterialSLRTargetsV1:
    role_ids: Tensor # [F], -1 unknown
    instance_ids: Tensor # [F], -1 unknown; independent removable surface identity
    reviewed_pairs: Tensor # [P,2], explicit independently reviewed relation support

    def receipt_fields(self,witness,*,manifest,source_key):
        return dict(schema=SCHEMA,dataset_manifest_sha256=manifest,
            source_qualification_key=source_key,source_witness_sha256=witness.receipt_sha256(),
            physical_roles=list(ROLES),role_ids_sha256=tensor_sha256_v1(self.role_ids),
            instance_ids_sha256=tensor_sha256_v1(self.instance_ids),
            reviewed_pairs_sha256=tensor_sha256_v1(self.reviewed_pairs),
            role_mapping_independently_qualified=True,
            removable_instance_identity_independently_qualified=True,
            reviewed_pair_support_independently_qualified=True,
            raw_component_is_not_instance=True,unknown_is_not_negative=True,
            rights_source_qualified=True)

    def admit(self,witness,*,manifest,source_key,registry):
        f=witness.faces
        r,i,p=self.role_ids,self.instance_ids,self.reviewed_pairs
        if (r.shape!=(len(f),) or i.shape!=r.shape or p.ndim!=2 or p.shape[-1]!=2
                or any(t.dtype!=torch.long or t.device!=f.device for t in (r,i,p))
                or bool(((r<-1)|(r>=len(ROLES))).any()) or bool((i<-1).any())
                or bool(((p<0)|(p>=len(f))).any()) or bool((p[:,0]>=p[:,1]).any())
                or len(torch.unique(p,dim=0))!=len(p)
                or bool((i[p]<0).any())):
            raise ValueError("MATERIAL_SLR_TARGET_DOMAIN")
        fields=self.receipt_fields(witness,manifest=manifest,source_key=source_key)
        row=registry.get(source_key+":native_material_slr")
        if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
            raise ValueError("MATERIAL_SLR_SOURCE_RECEIPT_HOLD")
        return self


def native_material_slr_loss_v1(head,pred,witness,targets,*,manifest,source_key,registry):
    if not isinstance(targets,NativeMaterialSLRTargetsV1):
        raise ValueError("MATERIAL_SLR_TARGET_REQUIRED")
    targets.admit(witness,manifest=manifest,source_key=source_key,registry=registry)
    r,i,p=targets.role_ids,targets.instance_ids,targets.reviewed_pairs
    tri=witness.vertices.detach().double()[witness.faces]
    mass=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    terms={}
    known=r>=0
    if bool(known.any()):
        a=mass[known]
        if not bool((a>0).all()):
            raise ValueError("MATERIAL_SLR_BIND_AREA_HOLD")
        ce=F.cross_entropy(pred.role_logits[known].float(),r[known],reduction="none")
        terms["slr_role"]=(ce*a/a.sum()).sum()
    if len(p):
        y=i[p[:,0]]==i[p[:,1]]
        logits=head.relation_logits(pred,p)
        # Balanced positive/negative reviewed channels. A missing channel
        # supplies no inferred negative; no global actor instance labels.
        losses=F.binary_cross_entropy_with_logits(logits,y.float(),reduction="none")
        terms["slr_instance"]=torch.stack([losses[y==k].mean() for k in (True,False) if bool((y==k).any())]).mean()
    return terms
