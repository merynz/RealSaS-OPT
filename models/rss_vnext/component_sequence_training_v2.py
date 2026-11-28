"""Loss-only source leaf assignment for the same-H variable-cardinality candidate.
Independently qualified field/relationship receipts are mandatory. Native IDs,
field targets and count never enter recurrent conditioning. Training unroll
length is a loss-side target; inference must reach STOP without that target.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .component_sequence_candidate_v2 import STOP, OPEN, CLOSED, stop_loss
from .native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA="RealSaS.RSSvNext.SourceLeafFieldInventory.v2"

@dataclass(frozen=True)
class SourceLeafFieldInventoryV2:
    source_asset_sha256: str
    qualification_key: str
    inventory_sha256: str
    query_xyz: Tensor
    native_leaf_ids: Tensor
    kinds: Tensor
    udf: Tensor
    udf_mask: Tensor
    sdf: Tensor
    sdf_mask: Tensor
    domain_ids: Tensor  # -1 means independently unresolved; never infer from semantics

    def qualify(self, registry):
        q,ids,k,u,um,s,sm,g=(self.query_xyz,self.native_leaf_ids,self.kinds,self.udf,self.udf_mask,self.sdf,self.sdf_mask,self.domain_ids)
        if any(not isinstance(x,Tensor) for x in (q,ids,k,u,um,s,sm,g)):
            raise ValueError("LEAF_V2_TENSOR")
        if any(type(h) is not str or len(h)!=64 or any(c not in "0123456789abcdef" for c in h) for h in (self.source_asset_sha256,self.inventory_sha256)):
            raise ValueError("LEAF_V2_IDENTITY")
        if (q.ndim!=2 or q.shape[-1]!=3 or not len(q) or ids.ndim!=1 or not len(ids)
            or ids.dtype!=torch.long or ids.unique().numel()!=len(ids) or (ids<0).any()
            or k.shape!=ids.shape or k.dtype!=torch.long or not ((k==OPEN)|(k==CLOSED)).all()
            or g.shape!=ids.shape or g.dtype!=torch.long or (g < -1).any()
            or u.shape!=(len(ids),len(q)) or s.shape!=u.shape or um.shape!=u.shape or sm.shape!=u.shape
            or um.dtype!=torch.bool or sm.dtype!=torch.bool or not um.any(1).all()
            or (sm & ~um).any() or sm[k==OPEN].any()
            or q.dtype!=u.dtype or u.dtype!=s.dtype or not q.is_floating_point()
            or any(x.device!=q.device or x.requires_grad for x in (q,ids,k,u,um,s,sm,g))
            or not all(torch.isfinite(x).all() for x in (q,u,s)) or (u<0).any()):
            raise ValueError("LEAF_V2_FIELD_DOMAIN")
        if sm.any() and not torch.allclose(s[sm].abs(),u[sm],atol=1e-5,rtol=1e-4):
            raise ValueError("LEAF_V2_SIGN_DISTANCE")
        for i in torch.where(k==CLOSED)[0].tolist():
            v=s[i,sm[i]]
            if not len(v) or not ((v<0).any() and (v>0).any()):
                raise ValueError("LEAF_V2_SIGN_COVERAGE")
        row=registry.get(self.qualification_key)
        expected={"schema":SCHEMA,"source_asset_sha256":self.source_asset_sha256,
            "inventory_sha256":self.inventory_sha256,"independently_complete_inventory":True,
            "source_rights_independently_verified":True,"canonical_frame_independently_verified":True,
            "per_leaf_fields_independently_verified":True}
        if not isinstance(row,dict) or any(row.get(k)!=v for k,v in expected.items()):
            raise ValueError("LEAF_V2_INDEPENDENT_SOURCE_REQUIRED")
        for name in ("query_xyz","native_leaf_ids","kinds","udf","udf_mask","sdf","sdf_mask","domain_ids"):
            if row.get(name+"_sha256")!=tensor_sha256_v1(getattr(self,name)):
                raise ValueError("LEAF_V2_RECEIPT_BYTES_DRIFT")
        if (g>=0).any() and row.get("geometric_domain_relations_independently_verified") is not True:
            raise ValueError("LEAF_V2_DOMAIN_RELATION_AUTHORITY")
        return self

def masked_mse_cost(pred, target, mask):
    # Rows = proposed slots, columns = source leaves. No [C,C,Q] allocation.
    p,t,m=pred.detach().float(),target.detach().float(),mask.float()
    return ((p.square()@m.T - 2*p@(t*m).T + (t.square()*m).sum(1)[None])
            /m.sum(1).clamp_min(1)[None]).clamp_min(0)

def matched_leaf_objective(model,*,h,point_h,source_query_xyz,teacher,registry,
                           query_chunk=1024,relation_chunk=256):
    """Complete source inventory, permutation-invariant assignment, STOP target.
    O(C*Q + C*C) detached cost storage; checkpointed differentiable fields.
    Resource failures must be handled by caller as HOLD, never dropping leaves.
    """
    from scipy.optimize import linear_sum_assignment
    teacher.qualify(registry)
    if tensor_sha256_v1(source_query_xyz)!=tensor_sha256_v1(teacher.query_xyz):
        raise ValueError("LEAF_V2_QUERY_DRIFT")
    if (point_h.shape[:2]!=(1,len(teacher.query_xyz)) or point_h.shape[-1]!=model.width
        or point_h.device!=h.device or teacher.query_xyz.device!=h.device
        or type(query_chunk) is not int or query_chunk<1 or type(relation_chunk) is not int or relation_chunk<1):
        raise ValueError("LEAF_V2_SHARED_H_OR_RESOURCE")
    n=len(teacher.native_leaf_ids)
    slots,logits=model.unroll(h,n+1)
    with torch.no_grad():
        up=torch.stack([model.query_leaf(point_h,slots[:,i],chunk=query_chunk)[0] for i in range(n)])
        sp=torch.stack([model.query_leaf(point_h,slots[:,i],signed=True,chunk=query_chunk)[0] for i in range(n)])
        cost=masked_mse_cost(up,teacher.udf,teacher.udf_mask)+masked_mse_cost(sp,teacher.sdf,teacher.sdf_mask)
        cost=cost-.15*logits[0,:n].detach().float().log_softmax(-1)[:,teacher.kinds]
        if not torch.isfinite(cost).all():
            raise ValueError("LEAF_V2_ASSIGNMENT_NONFINITE")
        pi,ti=linear_sum_assignment(cost.cpu().numpy())
        if len(pi)!=n or tuple(pi.tolist())!=tuple(range(n)) or len(set(ti.tolist()))!=n:
            raise ValueError("LEAF_V2_ASSIGNMENT_INCOMPLETE")
    order=torch.as_tensor(ti,dtype=torch.long,device=h.device)
    kinds=teacher.kinds[order]
    kind_loss=stop_loss(logits,kinds,complete_inventory=True)
    udf_losses=[];sdf_losses=[]
    for i,j in enumerate(ti.tolist()):
        slot=slots[:,i]
        u=checkpoint(lambda x,z:model.query_leaf(x,z,chunk=query_chunk),point_h,slot,use_reentrant=False)[0]
        um=teacher.udf_mask[j]
        udf_losses.append(F.mse_loss(u[um],teacher.udf[j,um]))
        sm=teacher.sdf_mask[j]
        if sm.any():
            s=checkpoint(lambda x,z:model.query_leaf(x,z,signed=True,chunk=query_chunk),point_h,slot,use_reentrant=False)[0]
            sdf_losses.append(F.mse_loss(s[sm],teacher.sdf[j,sm]))
    udf_loss=torch.stack(udf_losses).mean()
    sdf_loss=torch.stack(sdf_losses).mean() if sdf_losses else udf_loss*0
    # Pair labels only where both logical geometric memberships are known.
    group=teacher.domain_ids[order]
    relation_sum=slots.sum()*0
    relation_count=0
    for i in range(n):
        if group[i]<0:
            continue
        js=torch.where((torch.arange(n,device=h.device)>i)&(group>=0))[0]
        for j in js.split(relation_chunk):
            if not len(j):
                continue
            a=slots[0,i].expand(len(j),-1)
            b=slots[0,j]
            y=(group[i]==group[j]).to(a.dtype)
            relation_sum=relation_sum+F.binary_cross_entropy_with_logits(model.domain_pair_logits(a,b),y,reduction="sum")
            relation_count+=len(j)
    relation_loss=relation_sum/max(relation_count,1)
    total=udf_loss+sdf_loss+kind_loss+relation_loss
    if not torch.isfinite(total):
        raise ValueError("LEAF_V2_OBJECTIVE_NONFINITE")
    return dict(loss=total,udf=udf_loss,sdf=sdf_loss,stop_and_kind=kind_loss,
                geometric_relation=relation_loss,matched_source_rows=tuple(ti.tolist()),
                known_relation_pairs=relation_count)
