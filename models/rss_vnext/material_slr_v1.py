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
from .busted_humanoid_taxonomy_v2 import SLR_ROLES_V8 as ROLES_V8
SCHEMA_V8="RSSvNext.IndexedSurfaceSLR.FourHairAccessoryRoles.v8"

def slr_schema_v1(roles):
    if roles==ROLES:return SCHEMA
    if roles==ROLES_V8:return SCHEMA_V8
    raise ValueError("MATERIAL_SLR_ROLE_SCHEMA_DOMAIN")


@dataclass(frozen=True)
class MaterialSLRReadoutV1:
    role_logits: Tensor       # [F,4]; no physical UNKNOWN class
    instance_embedding: Tensor # [F,D]; actor-local relation, no global ordinal
    role_names: tuple[str,...]=ROLES


class MaterialSLRHeadV1(nn.Module):
    def __init__(self,width,*,role_names=ROLES):
        super().__init__()
        self.role_names=role_names
        self.role_schema=slr_schema_v1(role_names)
        self.face=nn.Sequential(nn.Linear(2*width+7,width),nn.GELU(),nn.LayerNorm(width))
        self.role=nn.Linear(width,len(role_names))
        self.instance=nn.Linear(width,32)
        self.mechanical_projection=nn.Linear(32+len(role_names),width,bias=False)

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
        return MaterialSLRReadoutV1(self.role(v),F.normalize(self.instance(v).float(),dim=-1),self.role_names)

    def mechanical_context(self,pred,xyz,faces):
        """Soft predicted role/instance evidence, not hard instance identity."""
        if pred.role_names!=self.role_names or pred.role_logits.shape[-1]!=len(self.role_names):
            raise ValueError("MATERIAL_SLR_ROLE_SCHEMA_DRIFT")
        features=torch.cat((pred.role_logits.float().softmax(-1),pred.instance_embedding),-1)
        h=self.mechanical_projection(features.to(self.mechanical_projection.weight))
        tri=xyz[0,faces].float()
        mass=torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1).detach()
        ids=faces.flatten()
        sums=h.float().new_zeros(xyz.shape[1],h.shape[-1]).index_add(0,ids,
            (h.float()*mass[:,None]).repeat_interleave(3,dim=0))
        den=mass.new_zeros(xyz.shape[1]).index_add(0,ids,mass.repeat_interleave(3))
        return h,(sums/den.clamp_min(1e-12)[:,None]).to(h)[None]

    @staticmethod
    def relation_logits(pred,pairs):
        return 8.*(pred.instance_embedding[pairs[:,0]]*pred.instance_embedding[pairs[:,1]]).sum(-1)-4.


@dataclass(frozen=True)
class NativeMaterialSLRTargetsV1:
    role_ids: Tensor # [F], -1 unknown
    instance_ids: Tensor # [F], -1 unknown; independent removable surface identity
    reviewed_pairs: Tensor # [P,2], explicit independently reviewed relation support
    role_names: tuple[str,...]=ROLES

    def receipt_fields(self,witness,*,manifest,source_key):
        return dict(schema=slr_schema_v1(self.role_names),dataset_manifest_sha256=manifest,
            source_qualification_key=source_key,source_witness_sha256=witness.receipt_sha256(),
            physical_roles=list(self.role_names),role_ids_sha256=tensor_sha256_v1(self.role_ids),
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
                or bool(((r<-1)|(r>=len(self.role_names))).any()) or bool((i<-1).any())
                or bool(((p<0)|(p>=len(f))).any()) or bool((p[:,0]>=p[:,1]).any())
                or len(torch.unique(p,dim=0))!=len(p)
                or bool((i[p]<0).any())):
            raise ValueError("MATERIAL_SLR_TARGET_DOMAIN")
        fields=self.receipt_fields(witness,manifest=manifest,source_key=source_key)
        row=registry.get(source_key+":native_material_slr")
        if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
            raise ValueError("MATERIAL_SLR_SOURCE_RECEIPT_HOLD")
        return self


def _native_slr_role_risk_v1(head,logits,roles,mass):
    if not bool((mass>0).all()):
        raise ValueError("MATERIAL_SLR_BIND_AREA_HOLD")
    ce=F.cross_entropy(logits.float(),roles,reduction="none")
    if head.role_names==ROLES_V8:
        from .native_semantic_measure_v8 import class_balanced_area_mean_v8
        return class_balanced_area_mean_v8(ce,roles,mass)
    return (ce*mass/mass.sum()).sum()


def native_material_slr_role_candidate_loss_v1(head,out,witness,role_ids):
    """Role-only loss after caller replays a pinned candidate binding.

    Only known faces are read. Unknowns do not enter the role risk or
    create instance relations. No production receipt is issued here.
    Degenerate predicted reviewed faces remain an explicit geometry HOLD.
    """
    f=witness.faces
    if (head.role_names!=ROLES_V8 or role_ids.shape!=(len(f),)
            or role_ids.dtype!=torch.long or role_ids.device!=f.device
            or bool(((role_ids<-1)|(role_ids>=len(ROLES_V8))).any())):
        raise ValueError("MATERIAL_SLR_ROLE_CANDIDATE_DOMAIN")
    known=role_ids>=0
    if not bool(known.any()):
        return {}
    tri=witness.vertices.detach().double()[f[known]]
    mass=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    pred=head(out,f[known])
    return {"slr_role":_native_slr_role_risk_v1(head,pred.role_logits,role_ids[known],mass)}


def _native_slr_pair_risk_v1(head,pred,instance_ids,pairs):
    y=instance_ids[pairs[:,0]]==instance_ids[pairs[:,1]]
    logits=head.relation_logits(pred,pairs)
    losses=F.binary_cross_entropy_with_logits(logits,y.float(),reduction="none")
    return torch.stack([losses[y==k].mean() for k in (True,False) if bool((y==k).any())]).mean()


def native_material_slr_instance_candidate_loss_v1(head,out,witness,instance_ids,reviewed_pairs):
    """Candidate pair supervision after independent structural/instance replay.

    Only explicitly reviewed endpoints enter the existing SLR head/risk.
    No inferred negatives, role labels, physical authority or admission.
    """
    f=witness.faces;i=instance_ids;p=reviewed_pairs
    if (head.role_names!=ROLES_V8 or i.shape!=(len(f),) or p.ndim!=2 or p.shape[-1]!=2
            or any(t.dtype!=torch.long or t.device!=f.device for t in (i,p))
            or bool((i<-1).any()) or bool(((p<0)|(p>=len(f))).any())
            or bool((p[:,0]>=p[:,1]).any()) or len(torch.unique(p,dim=0))!=len(p)
            or bool((i[p]<0).any())):
        raise ValueError("MATERIAL_SLR_INSTANCE_CANDIDATE_DOMAIN")
    if not len(p):
        return {}
    used,inverse=torch.unique(p.flatten(),sorted=True,return_inverse=True)
    pred=head(out,f[used])
    return {"slr_instance":_native_slr_pair_risk_v1(head,pred,i[used],inverse.reshape(-1,2))}


def native_material_slr_loss_v1(head,pred,witness,targets,*,manifest,source_key,registry,
                                role_supervision=True):
    if not isinstance(targets,NativeMaterialSLRTargetsV1):
        raise ValueError("MATERIAL_SLR_TARGET_REQUIRED")
    if targets.role_names!=head.role_names or pred.role_names!=head.role_names:
        raise ValueError("MATERIAL_SLR_ROLE_SCHEMA_DRIFT")
    targets.admit(witness,manifest=manifest,source_key=source_key,registry=registry)
    r,i,p=targets.role_ids,targets.instance_ids,targets.reviewed_pairs
    tri=witness.vertices.detach().double()[witness.faces]
    mass=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    terms={}
    known=r>=0
    if role_supervision and bool(known.any()):
        terms["slr_role"]=_native_slr_role_risk_v1(head,pred.role_logits[known],r[known],mass[known])
    if len(p):
        # Same balanced reviewed relation risk as the candidate route.
        terms["slr_instance"]=_native_slr_pair_risk_v1(head,pred,i,p)
    return terms


@dataclass(frozen=True)
class MaterialSLRPartitionPolicyV1:
    positive_logit: float
    negative_logit: float
    max_pair_evaluations: int
    chunk: int = 256

    def validate(self):
        import math
        if (any(type(v) not in (float,int) or not math.isfinite(v)
                for v in (self.positive_logit,self.negative_logit))
                or not -12.<self.negative_logit<self.positive_logit<4.
                or type(self.max_pair_evaluations) is not int or self.max_pair_evaluations<1
                or type(self.chunk) is not int or not 1<=self.chunk<=2048):
            raise ValueError("MATERIAL_SLR_PARTITION_POLICY")


@dataclass(frozen=True)
class MaterialSLRPartitionV1:
    face_instance_ids: Tensor
    face_role_ids: Tensor
    instance_count: int
    pair_evaluations: int
    authority: str = "PREDICTED_SLR_PARTITION_NOT_ATTACHMENT_AUTHORITY"
    face_sha256: str = ""
    readout_sha256: str = ""


@torch.no_grad()
def partition_material_slr_v1(pred, *, policy, faces=None):
    """Decode an equivalence relation without a fixed instance count.

    Same-instance logits must be positive and all cross-instance logits
    negative under caller-selected separated thresholds. Ambiguity/non-
    transitivity HOLD; no singleton fallback, connectivity or role heuristic.
    Ball bounds certify blocks cheaply; otherwise compare exact FP64 blocks.
    Worst case quadratic work is explicit and budgeted.
    """
    if type(policy) is not MaterialSLRPartitionPolicyV1:
        raise ValueError("MATERIAL_SLR_PARTITION_POLICY")
    policy.validate()
    slr_schema_v1(pred.role_names)
    e=pred.instance_embedding.detach().double()
    role=pred.role_logits.detach()
    n=len(e)
    if (e.ndim!=2 or not n or not e.shape[1] or role.shape!=(n,len(pred.role_names))
            or e.device!=role.device or not bool(torch.isfinite(e).all() and torch.isfinite(role).all())
            or bool(((e.norm(dim=-1)-1).abs()>1e-5).any())):
        raise ValueError("MATERIAL_SLR_PARTITION_DOMAIN")
    pos=(policy.positive_logit+4.)/8.
    neg=(policy.negative_logit+4.)/8.
    remaining=torch.arange(n,device=e.device)
    ids=torch.full((n,),-1,device=e.device,dtype=torch.long)
    groups=[]; work=0
    def spend(k):
        nonlocal work
        work+=k
        if work>policy.max_pair_evaluations:
            raise ValueError("MATERIAL_SLR_PARTITION_BUDGET_HOLD")
    def verify(a,b,same):
        ca=a.mean(0); cb=b.mean(0)
        ra=(a-ca).norm(dim=-1).max(); rb=(b-cb).norm(dim=-1).max()
        middle=ca@cb
        bound=ca.norm()*rb+cb.norm()*ra+ra*rb
        # Conservative bound includes explicit margin for FP64 rounding.
        if bool(middle-bound>pos+1e-12) if same else bool(middle+bound<neg-1e-12):
            return
        for x in a.split(policy.chunk):
            for y in b.split(policy.chunk):
                spend(len(x)*len(y))
                d=x@y.T
                if not bool((d>pos).all() if same else (d<neg).all()):
                    raise ValueError("MATERIAL_SLR_PARTITION_NONTRANSITIVE_OR_AMBIGUOUS_HOLD")
    while len(remaining):
        spend(len(remaining))
        v=e[remaining]@e[remaining[0]]
        same=v>pos
        if not bool((same|(v<neg)).all()) or not bool(same[0]):
            raise ValueError("MATERIAL_SLR_PARTITION_AMBIGUOUS_HOLD")
        ix=remaining[same]
        g=e[ix]
        verify(g,g,True)
        for previous in groups:
            verify(g,previous,False)
        ids[ix]=len(groups)
        groups.append(g)
        remaining=remaining[~same]
    face_pin=""
    if faces is not None:
        if faces.shape!=(n,3) or faces.dtype!=torch.long or faces.device!=e.device:
            raise ValueError("MATERIAL_SLR_PARTITION_FACE_DOMAIN")
        face_pin=tensor_sha256_v1(faces)
    return MaterialSLRPartitionV1(ids,role.argmax(-1),len(groups),work,
        face_sha256=face_pin,readout_sha256=slr_readout_sha256_v1(pred))


def slr_readout_sha256_v1(pred):
    from hashlib import sha256
    # Preserve historical four-role receipt hashes.
    role_pin="" if pred.role_names==ROLES else slr_schema_v1(pred.role_names)
    return sha256((role_pin+tensor_sha256_v1(pred.role_logits)+
                   tensor_sha256_v1(pred.instance_embedding)).encode()).hexdigest()


def material_slr_removal_reveal_v1(outcome,partition,*,camera,remove_instances,
                                  height,width,max_faces):
    """Opaque geometric visibility on the exact same posed indexed candidate.
    Does not treat transparent coverage or unobserved geometry as source truth.
    """
    from .student_layered_raster_v1 import opaque_subset_face_owner_v1
    from .native_face_layer_truth_v1 import tensor_sha256_v1
    x=outcome["canonical_xyz"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    if (type(partition) is not MaterialSLRPartitionV1 or faces is None
            or partition.face_instance_ids.shape!=(len(faces),)
            or partition.face_instance_ids.device!=faces.device
            or type(remove_instances) is not tuple or len(set(remove_instances))!=len(remove_instances)
            or any(type(i) is not int or not 0<=i<partition.instance_count for i in remove_instances)
            or camera.shape!=(13,) or camera.device!=x.device
            or not bool(torch.isfinite(camera).all()) or not bool(camera[12]>0)):
        raise ValueError("MATERIAL_SLR_REVEAL_DOMAIN")
    pred=outcome.get("slr_prediction")
    if (pred is None or partition.face_sha256!=tensor_sha256_v1(faces)
            or partition.readout_sha256!=slr_readout_sha256_v1(pred)):
        raise ValueError("MATERIAL_SLR_REVEAL_PARTITION_BINDING_HOLD")
    from .realsas_flexicubes_mesh_render_v1 import _camera_check
    _camera_check(camera[None,None])
    d=x.float()-camera[:3].float()
    z=d@camera[9:12].float()
    lo,hi=z.min()-.05,z.max()+.05
    clip=torch.stack(((d@camera[3:6].float())/camera[12],
        (d@camera[6:9].float())/camera[12],(z-lo)*2/(hi-lo)-1,
        torch.ones_like(z)),-1)[None]
    keep=torch.ones(len(faces),dtype=torch.bool,device=faces.device)
    for i in remove_instances:
        keep &= partition.face_instance_ids!=i
    full=opaque_subset_face_owner_v1(clip=clip,faces=faces,keep=torch.ones_like(keep),
        height=height,width=width,max_faces=max_faces)
    subset=opaque_subset_face_owner_v1(clip=clip,faces=faces,keep=keep,
        height=height,width=width,max_faces=max_faces)
    # A changed non-background owner is an actually revealed candidate face.
    # Background only means no candidate hit, not verified source absence.
    return dict(full_face_owner=full,subset_face_owner=subset,
        revealed=(subset>=0)&(full!=subset),removed_to_background=(full>=0)&(subset<0),
        removed_instances=remove_instances,face_sha256=tensor_sha256_v1(faces),
        posed_xyz_sha256=tensor_sha256_v1(x),camera_sha256=tensor_sha256_v1(camera),
        authority="CANDIDATE_OPAQUE_GEOMETRIC_REVEAL_NOT_SOURCE_TRUTH")
