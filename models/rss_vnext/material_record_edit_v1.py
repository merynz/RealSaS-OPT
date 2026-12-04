from __future__ import annotations

"""Actor-local indexed edit execution; no native correspondence or welding.

All edit geometry lives in predicted canonical A, not bind space. New record
slots require explicit predicted A positions from the pose bridge. The edit
executor never treats decoded bind coordinates as A coordinates by default.
"""
from dataclasses import dataclass

import torch
from torch import Tensor

from .material_record_codec_v1 import OpenMaterialRecordsV1, RealizedMaterialRecordsV1, MaterialOrientedPointerV1
from .material_record_condition_v1 import MaterialShapeProposalV1


@dataclass(frozen=True)
class MaterialSplitV1:
    vertex: int
    corners: tuple[tuple[int,int], ...]  # original face row, original corner


@dataclass(frozen=True)
class MaterialEditPlanV1:
    splits: tuple[MaterialSplitV1, ...] = ()
    delete_faces: tuple[int, ...] = ()
    add_records: tuple[int, ...] = ()


@dataclass(frozen=True)
class MaterialEditSurfaceV1:
    bank: RealizedMaterialRecordsV1  # shared pointer addresses, in A frame
    retained_faces: Tensor
    vertex_lineage: Tensor  # [V,3]: kind 0 original/1 split/2 decoded; source vertex or record; slot or -1
    face_lineage: Tensor  # [F,2]: kind 0 original/1 pointer; row in original/candidate face table
    original_corner_ids: Tensor  # [F,3], -1 for added
    generated_bind_xyz: Tensor  # legacy bind-first ADD only; empty in V8
    coordinate_space: str = "SOURCE_BIND_V1"  # legacy A-grid edit ABI


def _indices(values, cap, name):
    if (type(values) is not tuple or any(type(v) is not int or not 0<=v<cap for v in values)
            or len(set(values))!=len(values)):
        raise ValueError('MATERIAL_EDIT_'+name+'_DOMAIN')
    return values


def prepare_material_edit_v1(proposal: MaterialShapeProposalV1, features: Tensor,
        plan: MaterialEditPlanV1, *, opened: OpenMaterialRecordsV1 | None = None,
        predicted_a_xyz: Tensor | None = None, delta_a: Tensor | None = None,
        record_capacity: int, max_vertices: int, max_faces: int,
        observation_frame=None) -> MaterialEditSurfaceV1:
    """Execute KEEP/SPLIT/DELETE/EDIT and open selected learned ADD records.

    Original vertices retain addresses, even when all incident faces are
    deleted. Split corners use original face IDs, never a compacted face row.
    New slots use free predicted counts. No arbitrary vertex/face payload.
    """
    if type(proposal) is not MaterialShapeProposalV1 or type(plan) is not MaterialEditPlanV1:
        raise ValueError('MATERIAL_EDIT_TYPED_INPUT_REQUIRED')
    if any(type(v) is not int or v<1 for v in (record_capacity,max_vertices,max_faces)):
        raise ValueError('MATERIAL_EDIT_BUDGET_DOMAIN')
    _,xyz=proposal.validate(); f=proposal.faces
    canonical=observation_frame is not None
    if canonical:
        from .material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
        if not isinstance(observation_frame,ObservationAnatomicalFrameV1):
            raise ValueError("MATERIAL_EDIT_OBSERVATION_FRAME_DOMAIN")
        xyz=observation_frame.points(xyz)
    n=len(xyz); device=xyz.device
    if n>max_vertices or len(f)>max_faces:
        raise ValueError('MATERIAL_EDIT_INPUT_BUDGET_HOLD')
    if (features.ndim!=2 or len(features)!=n or not features.shape[1] or features.device!=device
            or not features.is_floating_point() or not bool(torch.isfinite(features).all())):
        raise ValueError('MATERIAL_EDIT_FEATURE_DOMAIN')
    deletes=_indices(plan.delete_faces,len(f),'DELETE')
    if type(plan.splits) is not tuple:
        raise ValueError('MATERIAL_EDIT_SPLIT_DOMAIN')
    if n+len(plan.splits)>max_vertices:
        raise ValueError('MATERIAL_EDIT_VERTEX_BUDGET_HOLD')
    deleted=set(deletes); touched=set(); split_sources=[]; redirected=f.clone()
    for i,s in enumerate(plan.splits):
        if (type(s) is not MaterialSplitV1 or type(s.vertex) is not int or not 0<=s.vertex<n
                or type(s.corners) is not tuple or not s.corners):
            raise ValueError('MATERIAL_EDIT_SPLIT_DOMAIN')
        for corner in s.corners:
            if (type(corner) is not tuple or len(corner)!=2
                    or any(type(v) is not int for v in corner)):
                raise ValueError('MATERIAL_EDIT_CORNER_DOMAIN')
            row,c=corner
            if not 0<=row<len(f) or not 0<=c<3 or row in deleted or corner in touched or int(f[row,c])!=s.vertex:
                raise ValueError('MATERIAL_EDIT_CORNER_DOMAIN')
            touched.add(corner);redirected[row,c]=n+i
        split_sources.append(s.vertex)
    # Do not turn a split into an implicit deletion/rename of the old vertex.
    keep=torch.ones(len(f),dtype=torch.bool,device=device)
    if deletes: keep[list(deletes)]=False
    retained=redirected[keep]
    if split_sources:
        surviving=torch.bincount(retained.flatten(),minlength=n+len(split_sources))
        if not bool((surviving[split_sources]>0).all()):
            raise ValueError('MATERIAL_EDIT_SPLIT_EMPTY_ORIGINAL_HOLD')
    sources=torch.cat((torch.arange(n,device=device),torch.tensor(split_sources,dtype=torch.long,device=device)))
    x=xyz[sources]; h=features[sources]
    old=len(x)
    lineage=torch.stack(((torch.arange(old,device=device)>=n).long(),sources,torch.full_like(sources,-1)),1)
    # Contiguous blocks are execution addresses for retained vertices; not
    # physical seams, learned native supports, or source correspondence.
    counts=torch.tensor([min(record_capacity,old-i) for i in range(0,old,record_capacity)],device=device,dtype=torch.long)
    record_h=torch.stack([a.mean(0) for a in h.split(record_capacity)])
    bind=x.new_empty((0,3))
    if plan.add_records:
        if type(opened) is not OpenMaterialRecordsV1 or predicted_a_xyz is None:
            raise ValueError('MATERIAL_EDIT_ADD_POSE_BRIDGE_REQUIRED')
        if opened.count_logits.ndim!=2 or opened.count_logits.shape[1]!=record_capacity:
            raise ValueError('MATERIAL_EDIT_ADD_RECORD_DOMAIN')
        ix=_indices(plan.add_records,len(opened.count_logits),'ADD_RECORD')
        new=opened.realize()
        if (predicted_a_xyz.shape!=new.xyz.shape or predicted_a_xyz.device!=device
                or not predicted_a_xyz.is_floating_point() or not bool(torch.isfinite(predicted_a_xyz).all())
                or new.features.device!=device or new.features.dtype!=h.dtype
                or new.features.shape[-1]!=h.shape[-1] or new.record_features.shape[-1]!=h.shape[-1]):
            raise ValueError('MATERIAL_EDIT_ADD_RECORD_DOMAIN')
        num=new.offsets.diff(); chosen=num[list(ix)]
        if old+int(chosen.sum())>max_vertices: raise ValueError('MATERIAL_EDIT_VERTEX_BUDGET_HOLD')
        flat=torch.cat([torch.arange(new.offsets[i],new.offsets[i+1],device=device) for i in ix])
        rid=torch.tensor(ix,device=device).repeat_interleave(chosen)
        slot=flat-new.offsets[rid]
        lineage=torch.cat((lineage,torch.stack((torch.full_like(rid,2),rid,slot),1)))
        if canonical:
            if not torch.equal(predicted_a_xyz,new.xyz):
                raise ValueError("MATERIAL_EDIT_CANONICAL_ADD_DOUBLE_POSE_HOLD")
        else:
            bind=new.xyz[flat]
        x=torch.cat((x,predicted_a_xyz[flat].to(x)));h=torch.cat((h,new.features[flat]))
        counts=torch.cat((counts,chosen));record_h=torch.cat((record_h,new.record_features[list(ix)]))
    elif opened is not None or predicted_a_xyz is not None or type(plan.add_records) is not tuple:
        raise ValueError('MATERIAL_EDIT_UNUSED_ADD_PAYLOAD')
    if delta_a is not None:
        if (delta_a.shape!=x.shape or delta_a.device!=device or not delta_a.is_floating_point()
                or not bool(torch.isfinite(delta_a).all())):
            raise ValueError('MATERIAL_EDIT_DELTA_DOMAIN')
        x=x+delta_a.to(x)
    if not bool(torch.isfinite(x).all()) or (not canonical and bool((x.abs()>1.00001).any())):
        raise ValueError('MATERIAL_EDIT_FRAME_HOLD')
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    rows=torch.arange(len(f),device=device)[keep]
    return MaterialEditSurfaceV1(RealizedMaterialRecordsV1(x,h,record_h,offsets),retained,lineage,
        torch.stack((torch.zeros_like(rows),rows),1),torch.arange(f.numel(),device=device).reshape_as(f)[keep],bind,
        "ANATOMICAL_REFERENCE_V1" if canonical else "SOURCE_BIND_V1")


@torch.no_grad()
def propose_material_add_faces_v1(surface: MaterialEditSurfaceV1, pointer: MaterialOrientedPointerV1,
        *,max_faces:int,max_steps_per_owner:int,chunk:int=512) -> Tensor:
    """Use the exact native pointer on combined retained and opened addresses."""
    if type(pointer) is not MaterialOrientedPointerV1 or type(surface) is not MaterialEditSurfaceV1:
        raise ValueError('MATERIAL_EDIT_NATIVE_POINTER_REQUIRED')
    return pointer.emit(surface.bank,max_faces=max_faces,max_steps_per_owner=max_steps_per_owner,chunk=chunk)


def apply_material_add_faces_v1(surface: MaterialEditSurfaceV1, pointer: MaterialOrientedPointerV1,
        selected: tuple[int,...],*,max_candidate_faces:int,max_steps_per_owner:int,max_faces:int,chunk:int=512):
    """Replay actual pointer emission, then append selected candidate rows.

    No supplied arbitrary face table. Existing winding/multiplicity is exact.
    Candidate selection is a discrete action, not a differentiable face ID.
    """
    if type(max_faces) is not int or max_faces<1: raise ValueError('MATERIAL_EDIT_BUDGET_DOMAIN')
    if selected:
        candidates=propose_material_add_faces_v1(surface,pointer,max_faces=max_candidate_faces,
            max_steps_per_owner=max_steps_per_owner,chunk=chunk)
        ix=_indices(selected,len(candidates),'ADD_FACE')
        if len(surface.retained_faces)+len(ix)>max_faces: raise ValueError('MATERIAL_EDIT_FACE_BUDGET_HOLD')
        idx=torch.tensor(ix,device=candidates.device,dtype=torch.long)
        added=candidates[idx]
        return MaterialEditSurfaceV1(surface.bank,torch.cat((surface.retained_faces,added)),surface.vertex_lineage,
            torch.cat((surface.face_lineage,torch.stack((torch.ones_like(idx),idx),1))),
            torch.cat((surface.original_corner_ids,torch.full_like(added,-1))),surface.generated_bind_xyz,
            surface.coordinate_space)
    if type(selected) is not tuple or len(surface.retained_faces)>max_faces:
        raise ValueError('MATERIAL_EDIT_ADD_FACE_DOMAIN')
    return surface
