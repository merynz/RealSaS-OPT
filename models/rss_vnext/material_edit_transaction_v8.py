"""Append-only V8 material edit transactions, shared by model and Compiler.

Vertex rows are stable for the lifetime of an edit program. Face addresses
are (origin, monotonically issued id), encoded as nonnegative original rows
or negative generated ids. Pointer candidate rows are transaction-local.
No native correspondence, welding, topology repair by relabeling or neural
qualification. V1 DELETE may not orphan a supported vertex; V2 keeps
retired ledger addresses but excludes them from all execution carriers.
"""
from dataclasses import dataclass,replace
import torch
from .material_record_edit_v1 import MaterialEditSurfaceV1,MaterialEditPlanV1,MaterialSplitV1,apply_material_add_faces_v1
from .material_record_codec_v1 import OpenMaterialRecordsV1,RealizedMaterialRecordsV1
from .material_record_edit_policy_v1 import MaterialEditChoiceV1
from .material_corner_fans_v1 import measure_material_static_carrier_v1

POLICY="V8_APPEND_ONLY_INDEXED_EDIT_TRANSACTIONS_V1"
RETIREMENT_POLICY="V8_APPEND_ONLY_INDEXED_EDIT_TRANSACTIONS_V2"

CANDIDATE_REJECTION_CODES_V8=frozenset({
    "MATERIAL_TRANSACTION_DELETE_ORPHAN_HOLD",
    "MATERIAL_TRANSACTION_SPLIT_ORPHAN_HOLD",
    "MATERIAL_TRANSACTION_ADD_TOPOLOGY_HOLD",
    "MATERIAL_TRANSACTION_DEGENERATE_FACE_HOLD",
    "MATERIAL_TRANSACTION_STATIC_TOPOLOGY_HOLD",
})

class MaterialEditCandidateRejectedV8(ValueError):
    """Well-formed action with an illegal geometric/topological result."""
    def __init__(self,code):
        if code not in CANDIDATE_REJECTION_CODES_V8:
            raise ValueError("MATERIAL_TRANSACTION_REJECTION_CODE_DOMAIN")
        super().__init__(code)


@dataclass(frozen=True)
class MaterialEditTransactionStateV8:
    surface:MaterialEditSurfaceV1
    next_face_id:int=0
    allow_retirement:bool=False


def face_addresses_v8(surface):
    line=surface.face_lineage
    return torch.where(line[:,0]==0,line[:,1],-1-line[:,1])


def _row(surface,address):
    if type(address) is not int:raise ValueError("MATERIAL_TRANSACTION_FACE_ADDRESS")
    match=torch.where(face_addresses_v8(surface)==address)[0]
    if len(match)!=1:raise ValueError("MATERIAL_TRANSACTION_FACE_ADDRESS")
    return int(match[0])


def _validate(state,max_vertices,max_faces):
    if type(state) is not MaterialEditTransactionStateV8 or type(state.surface) is not MaterialEditSurfaceV1:
        raise ValueError("MATERIAL_TRANSACTION_STATE")
    s=state.surface;b=s.bank;n=len(b.xyz);f=s.retained_faces
    if (s.coordinate_space!="ANATOMICAL_REFERENCE_V1" or s.generated_bind_xyz.numel()
        or type(state.next_face_id) is not int or state.next_face_id<0
        or type(state.allow_retirement) is not bool
        or type(max_vertices) is not int or type(max_faces) is not int or not 1<=n<=max_vertices
        or not 1<=len(f)<=max_faces or f.dtype!=torch.long or f.shape!=(len(f),3)
        or bool(((f<0)|(f>=n)).any()) or bool((f==f.roll(1,1)).any())
        or b.xyz.shape!=(n,3) or b.features.ndim!=2 or len(b.features)!=n
        or b.record_features.shape!=(len(b.offsets)-1,b.features.shape[1])
        or b.offsets.dtype!=torch.long or b.offsets.ndim!=1 or len(b.offsets)<2
        or int(b.offsets[0])!=0 or int(b.offsets[-1])!=n or bool((b.offsets.diff()<=0).any())
        or s.vertex_lineage.shape!=(n,3) or s.face_lineage.shape!=(len(f),2)
        or s.original_corner_ids.shape!=f.shape
        or any(v.dtype!=torch.long for v in (s.vertex_lineage,s.face_lineage,s.original_corner_ids))
        or bool(((s.face_lineage[:,0]<0)|(s.face_lineage[:,0]>1)|(s.face_lineage[:,1]<0)).any())
        or bool((s.face_lineage[s.face_lineage[:,0]==1,1]>=state.next_face_id).any())
        or len(torch.unique(face_addresses_v8(s)))!=len(f)
        or any(v.device!=b.xyz.device for v in (b.features,b.record_features,b.offsets,f,s.vertex_lineage,s.face_lineage,s.original_corner_ids))
        or not all(bool(torch.isfinite(v).all()) for v in (b.xyz,b.features,b.record_features))):
        raise ValueError("MATERIAL_TRANSACTION_STATE_DOMAIN")
    return s


def project_live_surface_v8(surface,*,new_vertex_start=None):
    """Compact execution rows without changing persistent ledger IDs.

    Unreferenced historical rows are retired. Only the newly opened suffix
    of a preview may be temporarily unreferenced. Keep routing keys of
    surviving record groups, not recomputed means or welded coordinates.
    """
    s=surface;b=s.bank;n=len(b.xyz);f=s.retained_faces
    live=torch.bincount(f.flatten(),minlength=n)>0
    if new_vertex_start is not None:
        if type(new_vertex_start) is not int or not 0<=new_vertex_start<=n:
            raise ValueError("MATERIAL_TRANSACTION_PROJECTION_DOMAIN")
        live[new_vertex_start:]=True
    ids=torch.where(live)[0]
    if len(ids)==n:return s,ids
    inverse=torch.full((n,),-1,dtype=torch.long,device=f.device)
    inverse[ids]=torch.arange(len(ids),device=f.device)
    prefix=torch.cat((b.offsets.new_zeros(1),live.long().cumsum(0)))
    counts=prefix[b.offsets[1:]]-prefix[b.offsets[:-1]]
    keep=counts>0
    bank=RealizedMaterialRecordsV1(b.xyz[ids],b.features[ids],b.record_features[keep],
        torch.cat((b.offsets.new_zeros(1),counts[keep].cumsum(0))))
    return replace(s,bank=bank,retained_faces=inverse[f],vertex_lineage=s.vertex_lineage[ids]),ids


def _append_bank(bank,xyz,features,record_features,counts):
    return RealizedMaterialRecordsV1(torch.cat((bank.xyz,xyz.to(bank.xyz))),
        torch.cat((bank.features,features.to(bank.features))),
        torch.cat((bank.record_features,record_features.to(bank.record_features))),
        torch.cat((bank.offsets,bank.offsets[-1]+counts.cumsum(0))))


def preview_live_add_v8(state,record_ids,*,opened=None,max_vertices,max_faces):
    s=_validate(state,max_vertices,max_faces)
    if type(record_ids) is not tuple or len(set(record_ids))!=len(record_ids):
        raise ValueError("MATERIAL_TRANSACTION_ADD_ADDRESS")
    if not record_ids:
        if opened is not None:raise ValueError("MATERIAL_TRANSACTION_ADD_UNUSED")
        return s
    if (type(opened) is not OpenMaterialRecordsV1
        or any(type(i) is not int or not 0<=i<len(opened.count_logits) for i in record_ids)):
        raise ValueError("MATERIAL_TRANSACTION_ADD_ADDRESS")
    used=set(s.vertex_lineage[s.vertex_lineage[:,0]==2,1].detach().cpu().tolist())
    if used.intersection(record_ids):raise ValueError("MATERIAL_TRANSACTION_ADD_REOPEN")
    r=opened.realize();counts=r.offsets.diff();num=counts[list(record_ids)]
    if len(s.bank.xyz)+int(num.sum())>max_vertices:
        raise ValueError("MATERIAL_TRANSACTION_VERTEX_BUDGET")
    ix=torch.cat([torch.arange(r.offsets[i],r.offsets[i+1],device=r.xyz.device) for i in record_ids])
    rid=torch.tensor(record_ids,dtype=torch.long,device=r.xyz.device).repeat_interleave(num)
    line=torch.stack((torch.full_like(rid,2),rid,ix-r.offsets[rid]),1)
    if (r.xyz.device!=s.bank.xyz.device or r.features.dtype!=s.bank.features.dtype
        or r.features.shape[-1]!=s.bank.features.shape[-1]):
        raise ValueError("MATERIAL_TRANSACTION_ADD_BANK_DOMAIN")
    b=_append_bank(s.bank,r.xyz[ix],r.features[ix],r.record_features[list(record_ids)],num)
    return replace(s,bank=b,vertex_lineage=torch.cat((s.vertex_lineage,line)))


def apply_live_edit_v8(state,choice,*,max_vertices,max_faces,max_delta,
        displacement=None,opened=None,pointer=None,max_candidate_faces=1,max_steps_per_owner=1,
        enforce_static_topology=False):
    """One deterministic action. EDIT displacement is packed in selected-id order.

    All ADD faces are re-emitted from the current mixed bank, not supplied
    triangles. New face IDs are monotonically assigned in selected-row order.
    """
    import math
    if type(enforce_static_topology) is not bool:
        raise ValueError("MATERIAL_TRANSACTION_STATIC_POLICY_DOMAIN")
    s=_validate(state,max_vertices,max_faces);b=s.bank;f=s.retained_faces;n=len(b.xyz)
    if type(choice) is not MaterialEditChoiceV1 or choice.kind=="KEEP":
        raise ValueError("MATERIAL_TRANSACTION_ACTION")
    choice.validate(n);p=choice.plan
    if choice.kind!="EDIT" and displacement is not None or choice.kind!="ADD" and (opened is not None or pointer is not None):
        raise ValueError("MATERIAL_TRANSACTION_FOREIGN_INPUT")
    if choice.kind=="EDIT":
        ids=choice.edit_vertices
        if (not isinstance(displacement,torch.Tensor) or displacement.shape!=(len(ids),3)
            or displacement.device!=b.xyz.device or not displacement.is_floating_point()
            or not bool(torch.isfinite(displacement).all())
            or type(max_delta) not in (float,int) or not math.isfinite(max_delta) or max_delta<=0
            or bool((displacement.abs()>max_delta+1e-7).any())
            or bool((torch.bincount(f.flatten(),minlength=n)[list(ids)]==0).any())):
            raise ValueError("MATERIAL_TRANSACTION_EDIT_DOMAIN")
        index=torch.tensor(ids,dtype=torch.long,device=b.xyz.device)
        result=replace(s,bank=replace(b,xyz=b.xyz.index_add(0,index,displacement.to(b.xyz))))
    elif choice.kind=="DELETE":
        if len(set(p.delete_faces))!=len(p.delete_faces):raise ValueError("MATERIAL_TRANSACTION_DELETE_DOMAIN")
        rows=[_row(s,i) for i in p.delete_faces]
        keep=torch.ones(len(f),dtype=torch.bool,device=f.device);keep[rows]=False
        before=torch.bincount(f.flatten(),minlength=n);after=torch.bincount(f[keep].flatten(),minlength=n)
        if not bool(keep.any()) or (not state.allow_retirement and bool(((before>0)&(after==0)).any())):
            raise MaterialEditCandidateRejectedV8("MATERIAL_TRANSACTION_DELETE_ORPHAN_HOLD")
        result=replace(s,retained_faces=f[keep],face_lineage=s.face_lineage[keep],original_corner_ids=s.original_corner_ids[keep])
    elif choice.kind=="SPLIT":
        if n+len(p.splits)>max_vertices:raise ValueError("MATERIAL_TRANSACTION_VERTEX_BUDGET")
        redirected=f.clone();sources=[];seen=set()
        for split in p.splits:
            if (type(split) is not MaterialSplitV1 or type(split.vertex) is not int
                or not 0<=split.vertex<n or type(split.corners) is not tuple or not split.corners):
                raise ValueError("MATERIAL_TRANSACTION_SPLIT_DOMAIN")
            for address,corner in split.corners:
                row=_row(s,address)
                if type(corner) is not int or not 0<=corner<3 or (row,corner) in seen or int(f[row,corner])!=split.vertex:
                    raise ValueError("MATERIAL_TRANSACTION_SPLIT_CORNER")
                seen.add((row,corner));redirected[row,corner]=n+len(sources)
            sources.append(split.vertex)
        if bool((torch.bincount(redirected.flatten(),minlength=n+len(sources))[sources]==0).any()):
            raise MaterialEditCandidateRejectedV8("MATERIAL_TRANSACTION_SPLIT_ORPHAN_HOLD")
        src=torch.tensor(sources,dtype=torch.long,device=f.device)
        line=torch.stack((torch.ones_like(src),src,torch.full_like(src,-1)),1)
        bank=_append_bank(b,b.xyz[src],b.features[src],b.features[src],torch.ones_like(src))
        result=replace(s,bank=bank,retained_faces=redirected,vertex_lineage=torch.cat((s.vertex_lineage,line)))
    elif choice.kind=="ADD":
        preview=preview_live_add_v8(state,p.add_records,opened=opened,max_vertices=max_vertices,max_faces=max_faces)
        if state.allow_retirement:
            bank_view,ids=project_live_surface_v8(preview,new_vertex_start=n)
        else:
            bank_view=preview;ids=torch.arange(len(preview.bank.xyz),device=f.device)
        result_view=apply_material_add_faces_v1(bank_view,pointer,choice.add_faces,max_candidate_faces=max_candidate_faces,
            max_steps_per_owner=max_steps_per_owner,max_faces=max_faces)
        # The compact pointer indices never become transaction addresses.
        result=replace(preview,retained_faces=ids[result_view.retained_faces],
            face_lineage=result_view.face_lineage,original_corner_ids=result_view.original_corner_ids)
        added=len(result.retained_faces)-len(f)
        if added!=len(choice.add_faces) or not added:
            raise ValueError("MATERIAL_TRANSACTION_ADD_FACE_DOMAIN")
        ids=torch.arange(state.next_face_id,state.next_face_id+added,device=f.device)
        result=replace(result,face_lineage=torch.cat((s.face_lineage,torch.stack((torch.ones_like(ids),ids),1))))
        if not measure_material_static_carrier_v1(result_view.retained_faces,len(result_view.bank.xyz))["static_topology_eligible"]:
            raise MaterialEditCandidateRejectedV8("MATERIAL_TRANSACTION_ADD_TOPOLOGY_HOLD")
        state=replace(state,next_face_id=state.next_face_id+added)
    else:raise ValueError("MATERIAL_TRANSACTION_ACTION")
    result_state=replace(state,surface=result)
    _validate(result_state,max_vertices,max_faces)
    tri=result.bank.xyz.double()[result.retained_faces]
    if bool((torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)<=1e-10).any()):
        raise MaterialEditCandidateRejectedV8("MATERIAL_TRANSACTION_DEGENERATE_FACE_HOLD")
    if enforce_static_topology:
        live=project_live_surface_v8(result)[0] if state.allow_retirement else result
        if not measure_material_static_carrier_v1(live.retained_faces,len(live.bank.xyz))["static_topology_eligible"]:
            raise MaterialEditCandidateRejectedV8("MATERIAL_TRANSACTION_STATIC_TOPOLOGY_HOLD")
    return result_state
