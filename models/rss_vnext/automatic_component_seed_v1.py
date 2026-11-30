from __future__ import annotations

"""Source-free topology inventory and independent slot assembly.

No native labels, semantic layer partition, caller component IDs or global
SDF fallback. The slot list is a prediction, not persistent source identity.
"""
from dataclasses import dataclass
from hashlib import sha256
import torch
from .component_conditioned_udf_v1 import KIND_CLOSED,KIND_OPEN,KIND_UNKNOWN
from .component_signed_surface_seed_v1 import propose_independent_closed_component_seed_v1
from .open_udf_surface_v1 import extract_open_udf_surface_v1,tensor_bytes_sha256_v1
from .tessa_seeded_surface_v1 import TESSASeededSurfaceV1,build_tessa_seeded_surface_v1

AUTHORITY="UNQUALIFIED_SAME_H_AUTOMATIC_COMPONENT_INVENTORY_V1"
CONTEXT_AUTHORITY="UNQUALIFIED_SAME_H_STOP_TERMINATED_COMPONENT_CONTEXTS_V1"
DEFAULT_CONTEXT_STEP_BUDGET=1024
CLOSED="SIGNED_IRIS_H_CLOSED"
OPEN="UDF_IRIS_H_OPEN"

@dataclass(frozen=True)
class AutomaticComponentSeedV1:
    seed:TESSASeededSurfaceV1
    slots:tuple[int,...]
    kinds:tuple[str,...]
    field_sha256s:tuple[str,...]
    product_admission_claimed:bool=False
    authority:str=AUTHORITY

def valid_component_inventory_addresses_v1(authority,slots):
    """Legacy slots are bounded hypotheses; emitted contexts are a
    complete permutation of STOP-terminated sequence addresses.
    Physical mesh and extraction work budgets are checked separately.
    """
    if (type(slots) not in (tuple,list) or not slots
        or any(type(i) is not int or i<0 for i in slots)
        or len(set(slots))!=len(slots)):
        return False
    if authority==AUTHORITY:
        return len(slots)<=32 and max(slots)<256
    if authority==CONTEXT_AUTHORITY:
        return max(slots)==len(slots)-1
    return False


def select_component_inventory_v1(logits):
    if (not isinstance(logits,torch.Tensor) or logits.ndim!=3
        or logits.shape[0]!=1 or not 1<=logits.shape[1]<=256
        or logits.shape[2]!=3 or not bool(torch.isfinite(logits).all())):
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_KIND_DOMAIN")
    p=logits[0].detach().float().softmax(-1)
    values,ids=p.topk(2,dim=-1)
    # UNKNOWN is a learned unused-slot proposal, not a proof of absence.
    # Ambiguous slots cannot be silently discarded.
    if bool(((values[:,0]<.75)|((values[:,0]-values[:,1])<.2)).any()):
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_INVENTORY_UNCERTAIN")
    closed=tuple(torch.where(ids[:,0]==KIND_CLOSED)[0].tolist())
    opened=tuple(torch.where(ids[:,0]==KIND_OPEN)[0].tolist())
    if not closed and not opened:
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_INVENTORY_EMPTY")
    if len(closed)+len(opened)>32 or len(opened)>15:
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_INVENTORY_CAPACITY")
    return closed,opened

def propose_automatic_component_seed_v1(*,model,state,extractor,high_resolution_training=False,context_step_budget=None):
    if (not model.cfg.component_signed_field_enabled or extractor is None
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None):
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_SCENE_REQUIRED")
    contexts=None
    if getattr(model.cfg,"component_context_sequence_enabled",False):
        # Inference cardinality is predicted by EMIT/STOP, never by the
        # training inventory size or native component addresses.
        if type(context_step_budget) is not int or context_step_budget<2:
            raise ValueError("RSS_VNEXT_CONTEXT_EXTRACTION_BUDGET_REQUIRED")
        # In training the discrete proposal must use eval-mode recurrence,
        # not the GT-sized loss unroll. Restore all nested training flags.
        # Re-evaluate the predicted count through live H for extraction.
        if high_resolution_training or getattr(model,"training",False):
            sequence=model.component_udf.context_sequence
            flags=[(m,m.training) for m in model.component_udf.modules()]
            try:
                model.component_udf.eval()
                proposal=model.propose_geometric_contexts_v1(state,step_budget=context_step_budget)
            finally:
                for m,flag in flags:
                    m.training=flag
        else:
            proposal=model.propose_geometric_contexts_v1(state,step_budget=context_step_budget)
        if (not proposal.stopped or len(proposal.kinds)!=proposal.contexts.shape[1]
            or not proposal.kinds or any(k not in (KIND_OPEN,KIND_CLOSED) for k in proposal.kinds)):
            raise ValueError("RSS_VNEXT_CONTEXT_EXTRACTION_UNKNOWN_KIND_ABSTAIN")
        contexts=proposal.contexts
        if getattr(model,"training",False):
            contexts,_=model.component_udf.context_sequence.unroll(
                state.local_features,steps=len(proposal.kinds),step_budget=context_step_budget)
        closed=tuple(i for i,k in enumerate(proposal.kinds) if k==KIND_CLOSED)
        opened=tuple(i for i,k in enumerate(proposal.kinds) if k==KIND_OPEN)
    else:
        if context_step_budget is not None:
            raise ValueError("RSS_VNEXT_CONTEXT_EXTRACTION_DISABLED")
        closed,opened=select_component_inventory_v1(model.query_component_topology_kind_logits(state))
    scene=state.scene_triplanes
    scene_hash=tensor_bytes_sha256_v1(scene)
    xs=[];fs=[];cs=[];slots=[];kinds=[];hashes=[]
    offset=0;face_count=0
    def append(x,f,c,ss,kk,hh):
        nonlocal offset,face_count
        if offset+x.shape[1]>2_000_000 or face_count+len(f)>2_000_000:
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_ASSEMBLY_CAPACITY")
        if not torch.equal(c.unique(sorted=True),torch.arange(len(ss),device=c.device)):
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_INDEX_DRIFT")
        xs.append(x);fs.append(f+offset);cs.append(c+len(slots))
        slots.extend(ss);kinds.extend(kk);hashes.extend(hh)
        offset+=x.shape[1];face_count+=len(f)
    if closed:
        result=propose_independent_closed_component_seed_v1(
            model=model,state=state,extractor=extractor,slot_indices=closed,
            high_resolution_training=high_resolution_training,
            **({"context_features":contexts} if contexts is not None else {}),
        )
        seed=result.seed
        if seed.scene_sha256!=scene_hash:
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_SCENE_DRIFT")
        append(seed.xyz,seed.faces,seed.vertex_component_ids,
               closed,(CLOSED,)*len(closed),result.field_sha256s)
    probes=torch.cartesian_prod(*[
        torch.linspace(-.9,.9,6,device=scene.device,dtype=scene.dtype)
        for _ in range(3)])
    probe_fields=[]
    for slot in opened:
        def query(points,selected=slot):
            if contexts is not None:
                from .component_context_sequence_v1 import query_component_context_field_v1
                h=model.iris.query(scene,points[None])["H"]
                return query_component_context_field_v1(model.component_udf,h,contexts,index=selected)[0]
            return model.query_component_unsigned_distance(
                state,points[None],slot_index=selected,
            )[0]
        values=query(probes).detach().float()
        if any(bool(((v-values).abs()<=.001).all()) for v in probe_fields):
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_OPEN_DUPLICATE")
        probe_fields.append(values)
        candidate=extract_open_udf_surface_v1(
            scene_triplanes=scene,query_unsigned_distance=query,
            resolution=(24,24,24),query_chunk=4096,max_output_vertices=65536,
        )
        candidate.validate()
        if candidate.scene_sha256!=scene_hash or len(candidate.component_ids.unique())!=1:
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_OPEN_MULTI_SHELL_OR_SCENE")
        append(candidate.xyz,candidate.faces,candidate.component_ids,
               (slot,),(OPEN,),(candidate.sampled_udf_sha256,))
    x,f,c=torch.cat(xs,1),torch.cat(fs,0),torch.cat(cs,0)
    seed=build_tessa_seeded_surface_v1(
        iris_surface_xyz=x,iris_surface_faces=f,component_ids_by_vertex=c,
        scene_sha256=scene_hash,original_surface_sha256=sha256((
            tensor_bytes_sha256_v1(x)+tensor_bytes_sha256_v1(f)+tensor_bytes_sha256_v1(c)
        ).encode()).hexdigest(),
    )
    return AutomaticComponentSeedV1(seed,tuple(slots),tuple(kinds),tuple(hashes),
        authority=CONTEXT_AUTHORITY if contexts is not None else AUTHORITY)
