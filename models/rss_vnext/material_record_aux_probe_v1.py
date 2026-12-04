from __future__ import annotations

"""Region-addressed AUX instance probes; no cross-actor joint/part IDs."""
from dataclasses import dataclass
import math
import torch
from torch import Tensor


@dataclass(frozen=True)
class AuxiliaryRotationProbeV1:
    category: int
    region_min: tuple[float, float, float]
    region_max: tuple[float, float, float]
    axis: int
    radians: float

    def validate(self, category_count):
        if (type(self.category) is not int or not 0 <= self.category < category_count
                or type(self.axis) is not int or not 0 <= self.axis < 3
                or type(self.radians) not in (float, int) or not math.isfinite(self.radians)
                or not 0 < abs(self.radians) <= math.pi
                or any(type(b) is not tuple or len(b) != 3 or any(type(v) not in (float, int) or not math.isfinite(v) for v in b)
                       for b in (self.region_min, self.region_max))
                or any(a >= b for a,b in zip(self.region_min,self.region_max))):
            raise ValueError('MATERIAL_AUX_PROBE_ACTION_DOMAIN')


def select_auxiliary_root_v1(probe: AuxiliaryRotationProbeV1, *, pivots: Tensor,
        parents: tuple[int,...], part_ids: Tensor, body_roles: Tensor,
        category_probabilities: Tensor, min_probability: float) -> int:
    """Find a unique isolated declared-part subtree root in a shared region.

    Closed-subtree restriction is deliberate for this independent probe;
    shared roots, coupled parts and ambiguous instances HOLD, not repaired.
    Category confidence is a trial policy, not a calibrated qualification.
    """
    j=len(pivots)
    if (type(probe) is not AuxiliaryRotationProbeV1 or pivots.shape!=(j,3) or not j
            or type(parents) is not tuple or len(parents)!=j
            or any(type(p) is not int or not -1<=p<i for i,p in enumerate(parents))
            or part_ids.shape!=(j,) or body_roles.shape!=(j,) or part_ids.dtype!=torch.long or body_roles.dtype!=torch.long
            or bool((part_ids< -1).any()) or bool((body_roles< -1).any())
            or category_probabilities.ndim!=2 or category_probabilities.shape[0]!=j or category_probabilities.shape[1]<2
            or any(t.device!=pivots.device for t in (part_ids,body_roles,category_probabilities))
            or any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (pivots,category_probabilities))
            or bool((category_probabilities<0).any()) or bool(((category_probabilities.sum(-1)-1).abs()>1e-5).any())
            or type(min_probability) not in (float,int) or not .5<min_probability<=1):
        raise ValueError('MATERIAL_AUX_PROBE_GRAPH_DOMAIN')
    probe.validate(category_probabilities.shape[1]-1)
    ids=part_ids.detach().cpu().tolist(); roles=body_roles.detach().cpu().tolist()
    inside=((pivots.detach()>=pivots.new_tensor(probe.region_min)) & (pivots.detach()<pivots.new_tensor(probe.region_max))).all(-1).tolist()
    # A region must distinguish the root even when category predictions are
    # uncertain. Never break ties by raw part ordinal or nearest native pivot.
    roots=[i for i,p in enumerate(parents) if ids[i]>=0 and (p<0 or ids[p]!=ids[i]) and inside[i]]
    candidates=[i for i in roots if float(category_probabilities[i,probe.category].detach())>=min_probability]
    if len(candidates)!=1 or any(i not in candidates and float(category_probabilities[i,-1].detach())>=.5 for i in roots):
        raise ValueError('MATERIAL_AUX_PROBE_AMBIGUOUS_INSTANCE_HOLD')
    root=candidates[0]; part=ids[root]
    subtree={root}
    for i in range(root+1,j):
        if parents[i] in subtree: subtree.add(i)
    members={i for i in range(j) if ids[i]==part}
    if subtree!=members or any(roles[i]>=0 for i in subtree):
        raise ValueError('MATERIAL_AUX_PROBE_COUPLED_PART_HOLD')
    return root


def rotate_joint_probe_v1(bind: Tensor, skin: Tensor, pivots: Tensor, parents: tuple[int,...],
        *, joint: int, axis: Tensor, radians: float, reference_matrices=None):
    """One local rotation at given pivots; optional reference-to-action
    composition on original bind vertices, never sequential vertex LBS."""
    from .material_record_pose_v1 import predicted_canonical_skin_matrices_v1,bind_to_canonical_v1
    if (type(joint) is not int or not 0<=joint<len(pivots) or axis.shape!=(3,) or axis.device!=pivots.device
            or not axis.is_floating_point() or not bool(torch.isfinite(axis).all())
            or not bool((axis.norm()-1).abs()<1e-5) or type(radians) not in (int,float)
            or not math.isfinite(radians) or not 0<abs(radians)<=math.pi):
        raise ValueError('MATERIAL_AUX_PROBE_ROTATION_DOMAIN')
    u,v,w=axis.to(pivots).unbind(); z=u*0
    cross=torch.stack((z,-w,v,w,z,-u,-v,u,z)).reshape(3,3)
    eye=torch.eye(3,device=pivots.device,dtype=pivots.dtype)
    r=eye+math.sin(radians)*cross+(1-math.cos(radians))*(cross@cross)
    local=eye.expand(len(pivots),3,3).clone(); local[joint]=r
    rot=torch.cat((local[:,:,0],local[:,:,1]),-1)
    matrices=predicted_canonical_skin_matrices_v1(pivots,parents,rot,torch.zeros_like(pivots))
    if reference_matrices is not None:
        from .material_record_pose_v1 import _skin_domain
        _skin_domain(bind,skin,reference_matrices)
        matrices=matrices.to(reference_matrices)@reference_matrices
    return bind_to_canonical_v1(bind,skin,matrices)
