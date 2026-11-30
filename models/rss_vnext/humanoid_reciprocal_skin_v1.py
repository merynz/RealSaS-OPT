from __future__ import annotations

"""One-M* humanoid hierarchical chain -> bone skinning.

A cleanroom TailorRig-inspired mechanism, adapted to BUSTED's existing
hard FSQ SkinTokens and causal AXIS rig identity. Its geometry cue is
deterministic **surface graph shortest path from a bone-segment seed** on
each connected component, NOT a fabricated source semantic label.

Reciprocal 4x chain / 8x bone attention runs on actual final M* and the
same ordered AXIS joints for both differentiable training and hard replay.
This module does not decode a second skeleton, infer attachment/XPBD
authority, or pretend to be an exact upstream TailorRig reimplementation.

Surface-geodesic seed approximation (one closest seed per bone and mesh
component) is explicit and MUST be benchmarked against richer multi-seed
geodesic and source pose results before product quality admission.
"""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .humanoid_skin_capacity_v1 import (
    MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS,
    qualify_humanoid_skin_capacity_v1,
    geodesic_dijkstra_joint_chunk_v1,
)

GEO_SCHEMA="BUSTED.HumanoidBoneSeedSurfaceGeodesic.v1"
SKIN_SCHEMA="BUSTED.HumanoidChainBoneReciprocalSkin.v1"


def axis_joint_geometry_v1(
    *, coord_indices: Tensor, parents: Tensor | Sequence[int],
    coord_min: float, coord_max: float, coord_bins: int,
    coordinate_config=None, fine_payload: Tensor | None=None,
) -> tuple[Tensor, tuple[int,...]]:
    if (
        not isinstance(coord_indices,Tensor)
        or coord_indices.ndim!=2 or coord_indices.shape[-1]!=3
        or coord_indices.dtype!=torch.long or coord_indices.shape[0]<1
        or coord_bins<2 or not math.isfinite(coord_min)
        or not math.isfinite(coord_max) or coord_min>=coord_max
        or bool(((coord_indices<0)|(coord_indices>=coord_bins)).any())
    ):
        raise ValueError("HUMANOID_GEODESIC_JOINT_COORD_DOMAIN")
    if isinstance(parents,Tensor):
        if parents.ndim!=1 or parents.dtype!=torch.long:
            raise ValueError("HUMANOID_GEODESIC_PARENT_VECTOR_TYPE")
        parent_tuple=tuple(int(x) for x in parents.tolist())
    else:
        parent_tuple=tuple(parents)
    if (
        len(parent_tuple)!=coord_indices.shape[0]
        or any(type(p) is not int or p< -1 or p>=i or (
            i==0 and p!=-1
        ) or (i>0 and p<0 and getattr(coordinate_config,"root_policy","SINGLE_ROOT_V6")!="NATIVE_FOREST_V1")
            for i,p in enumerate(parent_tuple))
    ):
        raise ValueError("HUMANOID_GEODESIC_PARENT_GRAPH_INVALID")
    if coordinate_config is not None:
        if (coordinate_config.coord_min,coordinate_config.coord_max,coordinate_config.coord_bins)!=(coord_min,coord_max,coord_bins):
            raise ValueError("HUMANOID_GEODESIC_COORDINATE_CONFIG_DRIFT")
        if coordinate_config.coordinate_policy=="CORE_TAIL_REFINED_V1":
            if (fine_payload is None or fine_payload.shape!=(len(coord_indices),4)
                or fine_payload.device!=coord_indices.device
                or not bool(torch.isfinite(fine_payload).all())
                or bool((fine_payload[:,3]!=1).any())
                or bool((fine_payload[:,:3]!=fine_payload[:,:3].round()).any())
                or bool(((fine_payload[:,:3]<0)|(fine_payload[:,:3]>1024)).any())):
                raise ValueError("HUMANOID_GEODESIC_REFINED_COORDINATE_PAYLOAD")
            grid=coordinate_config.coordinate_grid(device=coord_indices.device,dtype=torch.float64)
            center=grid[coord_indices]
            lo=.5*(center-grid[(coord_indices-1).clamp(min=0)])
            hi=.5*(grid[(coord_indices+1).clamp(max=1023)]-center)
            fine=fine_payload[:,:3].double()
            active=torch.maximum(lo,hi)>1./255.+1e-12
            if (bool((fine[~active]!=512).any()) or
                bool((((fine<512)&(lo==0))|((fine>512)&(hi==0))).any())):
                raise ValueError("HUMANOID_GEODESIC_REFINED_COORDINATE_CELL")
            delta=(fine-512)/512
            xyz=(center+delta*torch.where(delta<0,lo,hi)).float()
        else:
            if fine_payload is not None:
                raise ValueError("HUMANOID_GEODESIC_UNEXPECTED_FINE_PAYLOAD")
            xyz=coordinate_config.decode_coordinates(coord_indices)
    else:
        if fine_payload is not None:
            raise ValueError("HUMANOID_GEODESIC_UNEXPECTED_FINE_PAYLOAD")
        xyz=coord_min+coord_indices.to(torch.float32)/(
            coord_bins-1
        )*(coord_max-coord_min)
    return xyz,parent_tuple


def axis_joint_rest_from_sequence_v1(
    sequence, config, *, batch_index: int = 0,
) -> tuple[Tensor, tuple[int,...]]:
    """Same causal JOINT coordinates for teacher forcing and free-running."""
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,RigTokenKindV6,
    )
    if (
        not isinstance(sequence,AXISSequenceV6)
        or type(batch_index) is not int
        or not 0<=batch_index<sequence.kind_ids.shape[0]
    ):
        raise ValueError("HUMANOID_MIRA_CAUSAL_JOINT_SEQUENCE_REQUIRED")
    kind=sequence.kind_ids[batch_index]
    valid=sequence.attention_mask[batch_index].bool()
    index=torch.where(valid & (kind==int(RigTokenKindV6.JOINT)))[0]
    if index.numel()<1:
        raise ValueError("HUMANOID_MIRA_CAUSAL_JOINT_ORDER_EMPTY")
    return axis_joint_geometry_v1(
        coord_indices=sequence.coord_indices[batch_index,index],
        parents=sequence.pointer_a[batch_index,index],
        coord_min=config.coord_min,coord_max=config.coord_max,
        coord_bins=config.coord_bins,coordinate_config=config,
        fine_payload=sequence.scalar_params[batch_index,index]
            if config.coordinate_policy=="CORE_TAIL_REFINED_V1" else None,
    )


def axis_joint_rest_from_cas_events_v1(
    events: Sequence[dict], config,
) -> tuple[Tensor, tuple[int,...]]:
    """Independent Compiler replay uses immutable persisted AXIS JOINT events."""
    from models.axis.rig_program_model_v6 import RigTokenKindV6
    if not isinstance(events,(list,tuple)) or not events:
        raise ValueError("HUMANOID_MIRA_CAUSAL_CAS_EVENT_LIST_REQUIRED")
    rows=[e for e in events if isinstance(e,dict) and
          e.get("kind")==int(RigTokenKindV6.JOINT)]
    if not rows or any(
        type(e.get("pointer_a")) is not int or
        type(e.get("coord_indices")) not in (list,tuple)
        or len(e["coord_indices"])!=3
        or any(type(c) is not int for c in e["coord_indices"])
        for e in rows
    ):
        raise ValueError("HUMANOID_MIRA_CAUSAL_CAS_JOINT_INVALID")
    fine_payload=None
    if config.coordinate_policy=="CORE_TAIL_REFINED_V1":
        if any(type(e.get("scalar_params")) not in (list,tuple) or len(e["scalar_params"])!=4
               or any(type(v) not in (float,int) for v in e["scalar_params"]) for e in rows):
            raise ValueError("HUMANOID_GEODESIC_REFINED_CAS_PAYLOAD")
        fine_payload=torch.tensor([e["scalar_params"] for e in rows],dtype=torch.float64)
    return axis_joint_geometry_v1(
        coord_indices=torch.tensor(
            [e["coord_indices"] for e in rows],dtype=torch.long,
        ),
        parents=tuple(e["pointer_a"] for e in rows),
        coord_min=config.coord_min,coord_max=config.coord_max,
        coord_bins=config.coord_bins,coordinate_config=config,fine_payload=fine_payload,
    )


@torch.no_grad()
def surface_bone_segment_geodesic_v1(
    *, vertex_xyz: Tensor, faces: Tensor, joint_xyz: Tensor,
    joint_parents: Sequence[int],
    maximum_pairs: int = MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS,
    return_component_ids: bool = False,
    allow_forest: bool = False,
    host_resident: bool = False,
) -> Tensor | tuple[Tensor,Tensor]:
    """Shortest mesh-edge paths, not Euclidean shortcut across garments.

    For every connected M* shell and bone segment, a virtual bone node
    connects to the nearest native vertex on that shell with the physical
    Euclidean offset. Dijkstra then follows only real mesh edges.
    The directed virtual edges prevent artificial shortcuts via joints or
    other disconnected layers. The single-seed approximation is explicit.
    """
    if (
        vertex_xyz.ndim!=2 or vertex_xyz.shape[-1]!=3
        or faces.ndim!=2 or faces.shape[-1]!=3
        or faces.dtype!=torch.long
        or joint_xyz.ndim!=2 or joint_xyz.shape[-1]!=3
        or joint_xyz.device!=vertex_xyz.device or faces.device!=vertex_xyz.device
        or vertex_xyz.shape[0]<3 or faces.shape[0]<1 or joint_xyz.shape[0]<1
        or len(joint_parents)!=joint_xyz.shape[0]
        or maximum_pairs != MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS
        or type(return_component_ids) is not bool or type(allow_forest) is not bool
        or type(host_resident) is not bool
        or vertex_xyz.shape[0]*joint_xyz.shape[0]>maximum_pairs
        or max(vertex_xyz.shape[0],faces.shape[0],joint_xyz.shape[0])>1_000_000
        or bool((faces<0).any()) or bool((faces>=vertex_xyz.shape[0]).any())
        or not bool(torch.isfinite(vertex_xyz).all())
        or not bool(torch.isfinite(joint_xyz).all())
        or any(type(p) is not int or p< -1 or p>=i or (
            i==0 and p!=-1
        ) or (i>0 and p<0 and not allow_forest)
            for i,p in enumerate(joint_parents))
    ):
        raise ValueError("HUMANOID_GEODESIC_MSTAR_OR_BONE_INVALID")
    qualify_humanoid_skin_capacity_v1(
        vertex_count=int(vertex_xyz.shape[0]),
        joint_count=int(joint_xyz.shape[0]),
    )
    # SciPy is required only by the explicitly selected TailorRig geodesic
    # checkpoint. Older SkinTokens/chain-mixture releases must remain
    # importable without an optional geodesic runtime dependency.
    try:
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components,dijkstra
    except ImportError as exc:
        raise RuntimeError("HUMANOID_GEODESIC_SCIPY_REQUIRED_FOR_MODE") from exc
    v_np=vertex_xyz.detach().double().cpu().numpy()
    f_np=faces.detach().cpu().numpy().astype(np.int64)
    j_np=joint_xyz.detach().double().cpu().numpy()
    v=len(v_np)
    j=len(j_np)
    edges=np.concatenate((
        f_np[:,[0,1]],f_np[:,[1,2]],f_np[:,[2,0]],
    ),axis=0)
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    if bool((edges[:,0]==edges[:,1]).any()):
        raise ValueError("HUMANOID_GEODESIC_DEGENERATE_EDGE")
    length=np.linalg.norm(
        v_np[edges[:,0]]-v_np[edges[:,1]],axis=-1
    )
    if not np.isfinite(length).all() or (length<1.e-10).any():
        raise ValueError("HUMANOID_GEODESIC_ZERO_LENGTH_EDGE")
    source=np.concatenate((edges[:,0],edges[:,1]))
    target=np.concatenate((edges[:,1],edges[:,0]))
    weights=np.concatenate((length,length))
    edge_graph=sp.csr_matrix(
        (weights,(source,target)),shape=(v,v),
    )
    nc,labels=connected_components(edge_graph,directed=False)
    # Stable grouping preserves original vertex tie-break exactly while
    # avoiding O(V*C) scans on fragmented garments/equipment.
    order=np.argsort(labels,kind="stable")
    counts=np.bincount(labels,minlength=nc)
    comps=np.split(order,np.cumsum(counts)[:-1])
    virtual_rows=[]
    virtual_cols=[]
    virtual_weights=[]
    for bone in range(j):
        parent=joint_parents[bone]
        start=j_np[parent if parent>=0 else bone]
        end=j_np[bone]
        vec=end-start
        sq=float(vec@vec)
        for subset in comps:
            coords=v_np[subset]
            t=(
                np.clip(((coords-start)@vec)/sq,0.,1.)
                if sq>1.e-14 else np.zeros(len(subset))
            )
            projected=start+t[:,None]*vec
            dist=np.linalg.norm(coords-projected,axis=-1)
            nearest=int(np.argmin(dist))
            virtual_rows.append(v+bone)
            virtual_cols.append(int(subset[nearest]))
            virtual_weights.append(max(float(dist[nearest]),1.e-9))
    graph=sp.csr_matrix(
        (np.concatenate((
            weights,np.asarray(virtual_weights,dtype=np.float64),
        )),(
            np.concatenate((
                source,np.asarray(virtual_rows,dtype=np.int64),
            )),
            np.concatenate((
                target,np.asarray(virtual_cols,dtype=np.int64),
            )),
        )),shape=(v+j,v+j),
    )
    # SciPy returns FP64 including the virtual nodes. Stream joint rows
    # directly into the required FP32 V x J result; avoid a second full
    # transposed FP64 copy and full-matrix dtype conversion.
    chunk=geodesic_dijkstra_joint_chunk_v1(vertex_count=v,joint_count=j)
    distances=np.empty((v,j),dtype=np.float32)
    for start in range(0,j,chunk):
        stop=min(start+chunk,j)
        block=dijkstra(
            graph,directed=True,indices=np.arange(v+start,v+stop),
            return_predecessors=False,
        )[:,:v]
        if block.shape!=(stop-start,v) or not np.isfinite(block).all():
            raise ValueError("HUMANOID_GEODESIC_UNREACHABLE_MSTAR_COMPONENT")
        distances[:,start:stop]=block.T
        del block
    # Distance cues must not be rounded to FP16/BF16 before the
    # hierarchy's FP32 probability computation.
    distance_dtype=(torch.float64 if vertex_xyz.dtype==torch.float64
                    else torch.float32)
    result=torch.from_numpy(distances).to(
        device="cpu" if host_resident else vertex_xyz.device,dtype=distance_dtype,
    )
    if return_component_ids:
        components=torch.as_tensor(
            labels,dtype=torch.long,device=vertex_xyz.device,
        )
        return result,components
    return result


def surface_bone_geodesic_for_policy_v1(*, policy: str, **kwargs):
    if policy == "VERTEX_EDGE_V1":
        return surface_bone_segment_geodesic_v1(**kwargs)
    if policy == "TRIANGLE_STEINER_V2":
        from .surface_intrinsic_geodesic_v2 import surface_intrinsic_geodesic_v2
        return surface_intrinsic_geodesic_v2(**kwargs)
    raise ValueError("RSS_VNEXT_SURFACE_GEODESIC_POLICY_INVALID")


class ExactGeodesicReplayWorkspaceV1:
    """One objective-local detached geometry cache, never a model attribute.

    Reuse requires exact input values, dtype, device, ordered faces and
    causal parents. A changed coordinate (even on the same topology)
    invalidates reuse. No state_dict entries or cross-step lifetime.
    """
    def __init__(self,*,host_resident:bool=False):
        if type(host_resident) is not bool:
            raise ValueError("RSS_VNEXT_GEODESIC_STORAGE_POLICY")
        self._host_resident=host_resident
        self._entry=None

    @torch.no_grad()
    def evaluate(self,*,vertex_xyz,faces,joint_xyz,joint_parents,policy="VERTEX_EDGE_V1",allow_forest=False):
        inputs=(vertex_xyz,faces,joint_xyz)
        if self._entry is not None:
            old,parents,old_policy,old_forest,old_host,result=self._entry
            if (old_policy==policy and old_forest==allow_forest and old_host==self._host_resident
                and parents==tuple(joint_parents)
                and all(a.shape==b.shape and a.dtype==b.dtype and a.device==b.device
                        and torch.equal(a,b) for a,b in zip(old,inputs))):
                return result
        result=surface_bone_geodesic_for_policy_v1(
            policy=policy,vertex_xyz=vertex_xyz,faces=faces,joint_xyz=joint_xyz,
            joint_parents=joint_parents,return_component_ids=True,allow_forest=allow_forest,
            host_resident=self._host_resident,
        )
        self._entry=(tuple(t.detach().clone() for t in inputs),
                     tuple(joint_parents),policy,allow_forest,self._host_resident,result)
        return result

    def clear(self):
        self._entry=None


def chunked_bone_distribution_v1(*,vertex_queries,joint_features,joint_logits,
        bone_geodesic,chain_prob,group_ids,base_scale,distance_scale,
        component_prior=None,component_ids=None,chunk=512):
    """Same conditional bone simplex, bounded scoring and backward workspace.

    Dense final probabilities are still required by the existing ABI. Keep
    global joint ordering; neither pruning nor component-local softmax changes
    the learned distribution. Group indices have already been qualified by
    the hierarchy.
    """
    from torch.utils.checkpoint import checkpoint
    groups=[torch.where(group_ids==g)[0] for g in range(chain_prob.shape[1])]
    reorder=torch.argsort(torch.cat(groups))
    def evaluate(q,keys,base,dist,prob,bs,ds,cp,owner):
        # Copy only this detached host distance block, inside checkpoint.
        dist=dist.to(device=q.device,dtype=q.dtype)
        logits=bs.exp()*base+(q@keys.T)/math.sqrt(q.shape[-1])-torch.nn.functional.softplus(ds)*dist
        if cp is not None:
            logits=logits+cp.index_select(0,owner)
        parts=[prob[:,g,None]*torch.softmax(logits.index_select(1,ix),dim=-1)
               for g,ix in enumerate(groups)]
        return torch.cat(parts,dim=1).index_select(1,reorder)
    rows=[]
    for start in range(0,len(vertex_queries),chunk):
        stop=start+chunk
        args=(vertex_queries[start:stop],joint_features,joint_logits[start:stop],
              bone_geodesic[start:stop],chain_prob[start:stop],base_scale,distance_scale,
              component_prior,None if component_ids is None else component_ids[start:stop])
        rows.append(checkpoint(evaluate,*args,use_reentrant=False)
                    if torch.is_grad_enabled() and len(vertex_queries)>chunk else evaluate(*args))
    return torch.cat(rows,dim=0)


class _ReciprocalLayer(nn.Module):
    """Memory-bounded vertex-to-structure and structure-to-vertex mixing."""

    def __init__(self, width: int, chunk: int) -> None:
        super().__init__()
        self.chunk=chunk
        self.vertex_norm=nn.LayerNorm(width)
        self.structure_norm=nn.LayerNorm(width)
        self.vertex_delta=nn.Linear(width,width)
        self.structure_delta=nn.Linear(width,width)

    def forward(
        self, vertices: Tensor, structural: Tensor, distances: Tensor,
        distance_temperature: Tensor, *, group_prior: Tensor | None = None,
        vertex_mass: Tensor | None = None,
        group_prior_joint_ids: Tensor | None = None,
    ) -> tuple[Tensor,Tensor]:
        vs=self.vertex_norm(vertices)
        st=self.structure_norm(structural)
        n,d=vs.shape
        increments=[]
        numerator=None
        mass=None

        # Uniform mass is retained only for standalone diagnostic callers.
        # Production supplies detached canonical triangle-area quadrature.
        if vertex_mass is None:
            vertex_mass=vs.new_ones(n)
        if (vertex_mass.shape!=(n,) or vertex_mass.device!=vs.device
            or not bool(torch.isfinite(vertex_mass).all())
            or bool((vertex_mass<0).any()) or not bool((vertex_mass>0).any())):
            raise ValueError("HUMANOID_RECIPROCAL_SURFACE_MASS_INVALID")
        vertex_mass=vertex_mass.detach().to(vs.dtype)

        if group_prior_joint_ids is not None and (
            group_prior is None or group_prior_joint_ids.shape!=(st.shape[0],)
            or group_prior_joint_ids.dtype!=torch.long
            or group_prior_joint_ids.device!=vs.device
            or group_prior.shape[0]!=n
            or bool((group_prior_joint_ids<0).any())
            or int(group_prior_joint_ids.max())>=group_prior.shape[1]
        ):
            raise ValueError("HUMANOID_RECIPROCAL_COMPACT_PRIOR_DOMAIN")

        def reduce_chunk(query, structure, distance, temperature, prior, measure, joint_groups):
            scores=query@structure.transpose(0,1)/math.sqrt(d)
            distance=distance.to(device=query.device,dtype=query.dtype)
            scores=scores-F.softplus(temperature)*distance
            if prior is not None:
                scores=scores+(prior if joint_groups is None else prior.index_select(1,joint_groups))
            probabilities=torch.softmax(scores,dim=-1)
            # Only sufficient statistics cross chunk boundaries. In
            # training recompute attention on backward instead of keeping
            # every vertex-by-joint probability matrix alive.
            weighted=probabilities*measure[:,None]
            return (
                probabilities@structure,
                weighted.transpose(0,1)@query,
                weighted.sum(dim=0),
            )

        for start in range(0,n,self.chunk):
            stop=start+self.chunk
            args=(
                vs[start:stop],st,distances[start:stop],
                distance_temperature,
                None if group_prior is None else group_prior[start:stop],
                vertex_mass[start:stop],group_prior_joint_ids,
            )
            if torch.is_grad_enabled() and n>self.chunk:
                from torch.utils.checkpoint import checkpoint
                delta,partial,mass_chunk=checkpoint(
                    reduce_chunk,*args,use_reentrant=False,
                )
            else:
                delta,partial,mass_chunk=reduce_chunk(*args)
            increments.append(delta)
            numerator=partial if numerator is None else numerator+partial
            mass=mass_chunk if mass is None else mass+mass_chunk
        updated_v=vertices+self.vertex_delta(torch.cat(increments,dim=0))
        structure_from_vertices=numerator/mass.clamp_min(torch.finfo(mass.dtype).tiny).unsqueeze(-1)
        updated_structure=structural+self.structure_delta(structure_from_vertices)
        return updated_v,updated_structure


class HumanoidReciprocalChainBoneSkinV1(nn.Module):
    """Trainable 4+8 co-/fine reciprocal attention inside ONE MIRA skinner."""

    def __init__(
        self, *, vertex_feature_dim: int, joint_feature_dim: int,
        hidden_dim: int, coarse_rounds: int = 4, fine_rounds: int = 8,
        chunk: int = 512,
    ) -> None:
        super().__init__()
        if (min(vertex_feature_dim,joint_feature_dim,hidden_dim,chunk)<1
            or not 1<=coarse_rounds<=8 or not 1<=fine_rounds<=12):
            raise ValueError("HUMANOID_HIERARCHICAL_SKIN_CONFIG_INVALID")
        self.coarse_rounds=coarse_rounds
        self.fine_rounds=fine_rounds
        self.vertex_in=nn.Sequential(
            nn.LayerNorm(vertex_feature_dim),
            nn.Linear(vertex_feature_dim,hidden_dim),nn.GELU(),
        )
        self.joint_in=nn.Sequential(
            nn.LayerNorm(joint_feature_dim),
            nn.Linear(joint_feature_dim,hidden_dim),nn.GELU(),
        )
        self.coarse=nn.ModuleList(
            _ReciprocalLayer(hidden_dim,chunk) for _ in range(coarse_rounds)
        )
        self.fine=nn.ModuleList(
            _ReciprocalLayer(hidden_dim,chunk) for _ in range(fine_rounds)
        )
        self.coarse_scale=nn.Parameter(torch.tensor(0.0))
        self.fine_scale=nn.Parameter(torch.tensor(0.0))
        self.chain_scorer=nn.Linear(hidden_dim,hidden_dim,bias=False)
        self.bone_scorer=nn.Linear(hidden_dim,hidden_dim,bias=False)
        # The native FSQ/cross-query per-bone score remains a trainable
        # *continuous* prior; this does not produce a second skin owner.
        self.base_logit_scale=nn.Parameter(torch.tensor(0.0))
        # Each disconnected final-M* shell gets its own learned permission
        # distribution over the SAME AXIS joints. Source native skin
        # supplies supervision through pre-topK KL; surface role names
        # NEVER assign physical category or automatic host ownership.
        self.component_query=nn.Linear(hidden_dim,hidden_dim,bias=False)
        self.component_joint_key=nn.Linear(hidden_dim,hidden_dim,bias=False)
        self.component_gain=nn.Parameter(torch.tensor(0.0))

    def forward(
        self, *, joint_logits: Tensor, vertex_features: Tensor,
        joint_features: Tensor, joint_group_ids: Tensor,
        bone_geodesic: Tensor,
        vertex_component_ids: Tensor | None = None,
        vertex_mass: Tensor | None = None,
        output_vertex_ids: Tensor | None = None,
    ) -> Tensor:
        # The reciprocal mass denominators, log-chain prior and final
        # simplex are probability arithmetic. In FP16, 1e-8 and 1e-9
        # clamp floors round to zero; BF16 loses meaningful small mass.
        # Keep this shared train/replay island FP32 under autocast.
        # Preserve explicit FP64 reference tests. A model converted
        # wholesale to half is not the supported AMP parameter policy.
        dtype=self.vertex_in[1].weight.dtype
        if dtype not in (torch.float32,torch.float64):
            raise ValueError("HUMANOID_HIERARCHICAL_SKIN_FP32_PARAMETERS_REQUIRED")
        if not all(isinstance(x,Tensor) and x.is_floating_point() for x in (
            joint_logits,vertex_features,joint_features,bone_geodesic,
        )):
            raise ValueError("HUMANOID_HIERARCHICAL_SKIN_FLOAT_DOMAIN")
        with torch.autocast(device_type=joint_logits.device.type,enabled=False):
            return self._forward_probability_v1(
                joint_logits=joint_logits.to(dtype),
                vertex_features=vertex_features.to(dtype),
                joint_features=joint_features.to(dtype),
                joint_group_ids=joint_group_ids,
                bone_geodesic=bone_geodesic.to(dtype),
                vertex_component_ids=vertex_component_ids,
                vertex_mass=vertex_mass,output_vertex_ids=output_vertex_ids,
            )

    def _forward_probability_v1(
        self, *, joint_logits: Tensor, vertex_features: Tensor,
        joint_features: Tensor, joint_group_ids: Tensor,
        bone_geodesic: Tensor,
        vertex_component_ids: Tensor | None = None,
        vertex_mass: Tensor | None = None,
        output_vertex_ids: Tensor | None = None,
    ) -> Tensor:
        n=vertex_features.shape[0]
        if output_vertex_ids is not None and (
            output_vertex_ids.ndim!=1 or output_vertex_ids.dtype!=torch.long
            or output_vertex_ids.device!=joint_logits.device or not output_vertex_ids.numel()
            or bool(((output_vertex_ids<0)|(output_vertex_ids>=n)).any())
            or bool((output_vertex_ids[1:]<=output_vertex_ids[:-1]).any())):
            raise ValueError("HUMANOID_HIERARCHICAL_OUTPUT_VERTEX_ADDRESS")
        output_count=n if output_vertex_ids is None else len(output_vertex_ids)
        if (
            joint_logits.ndim!=2 or not joint_logits.numel()
            or vertex_features.ndim!=2 or joint_features.ndim!=2
            or output_count!=joint_logits.shape[0]
            or joint_features.shape[0]!=joint_logits.shape[1]
            or vertex_features.shape[1]!=self.vertex_in[0].normalized_shape[0]
            or joint_features.shape[1]!=self.joint_in[0].normalized_shape[0]
            or bone_geodesic.shape!=(n,joint_logits.shape[1])
            or joint_group_ids.shape!=(joint_logits.shape[1],)
            or joint_group_ids.dtype!=torch.long
            or bool((joint_group_ids<-1).any())
            or any(x.device!=joint_logits.device for x in (
                vertex_features,joint_features,joint_group_ids,
            ))
            or (bone_geodesic.device!=joint_logits.device and (
                bone_geodesic.device.type!="cpu" or joint_logits.device.type!="cuda"
                or bone_geodesic.requires_grad))
            or not all(bool(torch.isfinite(t).all()) for t in (
                joint_logits,vertex_features,joint_features,bone_geodesic,
            ))
            or bool((bone_geodesic<0).any())
            or (
                vertex_component_ids is not None
                and (vertex_component_ids.shape!=(n,)
                     or vertex_component_ids.dtype!=torch.long
                     or vertex_component_ids.device!=joint_logits.device
                     or bool((vertex_component_ids<0).any()))
            )
        ):
            raise ValueError("HUMANOID_HIERARCHICAL_SKIN_MSTAR_DOMAIN_INVALID")
        if vertex_mass is None:
            vertex_mass=joint_logits.new_ones(n)
        if (not isinstance(vertex_mass,Tensor) or vertex_mass.shape!=(n,)
            or vertex_mass.device!=joint_logits.device
            or not vertex_mass.is_floating_point()
            or not bool(torch.isfinite(vertex_mass).all())
            or bool((vertex_mass<0).any()) or not bool((vertex_mass>0).any())):
            raise ValueError("HUMANOID_HIERARCHICAL_SURFACE_MASS_INVALID")
        vertex_mass=vertex_mass.detach().to(joint_logits.dtype)
        _,inverse=torch.unique(
            joint_group_ids,sorted=True,return_inverse=True,
        )
        k=int(inverse.max().item())+1
        vh=self.vertex_in(vertex_features)
        jh=self.joint_in(joint_features)
        indices=[torch.where(inverse==idx)[0] for idx in range(k)]
        component_bone_prior=None
        component_chain_prior=None
        component_owners=None
        if vertex_component_ids is not None:
            _,owners=torch.unique(
                vertex_component_ids,sorted=True,return_inverse=True,
            )
            component_count=int(owners.max().item())+1
            # Pooled H remains differentiable and is reconstructed from the
            # exact mesh-face incidence on both soft and Compiler hard replay.
            if component_count>1:
                pooled=torch.zeros(
                    (component_count,vh.shape[-1]),
                    device=vh.device,dtype=vh.dtype,
                ).index_add_(0,owners,vh*vertex_mass[:,None])
                mass=vh.new_zeros(component_count).index_add_(0,owners,vertex_mass)
                # Zero-area shells supply no evidence to the component gate.
                pooled=pooled/mass.clamp_min(torch.finfo(vh.dtype).tiny)[:,None]
                support=(
                    self.component_query(pooled)
                    @self.component_joint_key(jh).transpose(0,1)
                )/math.sqrt(vh.shape[-1])
                # Keep the permission field on C x J, not V x J.
                # Logsumexp commutes with the vertex owner lookup.
                support=F.logsigmoid(self.component_gain.exp()*support)
                component_bone_prior=support
                component_owners=owners
                component_chain_prior=torch.stack([
                    torch.logsumexp(
                        support.index_select(1,group),dim=1,
                    )-math.log(len(group))
                    for group in indices
                ],dim=1)
        ch=torch.stack([jh.index_select(0,group).mean(0) for group in indices])
        # Reduce all bones of a chain, preserving the original min and order.
        # Host geodesic mode keeps both V x J and V x K distances on CPU;
        # group addresses move once, not once for each surface chunk.
        geo_groups=[ix.to(bone_geodesic.device) for ix in indices]
        geo_chunk=self.coarse[0].chunk
        gd=torch.cat([
            torch.stack([bone_geodesic[start:start+geo_chunk].index_select(1,ix).amin(dim=1)
                         for ix in geo_groups],dim=1)
            for start in range(0,n,geo_chunk)
        ],dim=0)
        for layer in self.coarse:
            vh,ch=layer(vh,ch,gd,self.coarse_scale,vertex_mass=vertex_mass)
        # Global chain softmax over ALL K groups per vertex. Component
        # permissions remain C x K; never expand them across the full V.
        # Checkpoint retains the host distance slices, not GPU copies.
        from torch.utils.checkpoint import checkpoint
        def chain_chunk(q,keys,dist,scale,component_prior,owner):
            scores=(q@keys.T)/math.sqrt(q.shape[-1])
            if component_prior is not None:
                scores=scores+component_prior.index_select(0,owner)
            return torch.softmax(scores-F.softplus(scale)*dist.to(
                device=q.device,dtype=q.dtype),dim=-1)
        queries=self.chain_scorer(vh)
        probs=[]
        for start in range(0,n,geo_chunk):
            stop=start+geo_chunk
            args=(queries[start:stop],ch,gd[start:stop],self.coarse_scale,
                  component_chain_prior,
                  None if component_chain_prior is None else component_owners[start:stop])
            probs.append(checkpoint(chain_chunk,*args,use_reentrant=False)
                if torch.is_grad_enabled() and n>geo_chunk else chain_chunk(*args))
        chain_prob=torch.cat(probs,dim=0)
        # Continuous coarse chain mass is explicitly passed to the
        # bone refinement stages as log(P(chain|vertex)).
        # Expand the chain prior to joint columns only inside each chunk.
        prior=torch.log(chain_prob.clamp_min(1.e-9))
        for layer in self.fine:
            vh,jh=layer(
                vh,jh,bone_geodesic,self.fine_scale,group_prior=prior,
                vertex_mass=vertex_mass,group_prior_joint_ids=inverse,
            )
        # The global reciprocal state above still includes every vertex.
        # Base spatial logits are consumed only here, so their row domain
        # can be restricted to exact output addresses without altering context.
        if output_vertex_ids is not None:
            vh=vh.index_select(0,output_vertex_ids)
            chain_prob=chain_prob.index_select(0,output_vertex_ids)
            bone_geodesic=bone_geodesic.index_select(0,output_vertex_ids.to(bone_geodesic.device))
            if component_owners is not None:
                component_owners=component_owners.index_select(0,output_vertex_ids)
        out=chunked_bone_distribution_v1(
            vertex_queries=self.bone_scorer(vh),joint_features=jh,
            joint_logits=joint_logits,bone_geodesic=bone_geodesic,
            chain_prob=chain_prob,group_ids=inverse,
            base_scale=self.base_logit_scale,distance_scale=self.fine_scale,
            component_prior=component_bone_prior,component_ids=component_owners,
            chunk=self.fine[0].chunk,
        )
        if (
            not bool(torch.isfinite(out).all())
            or not bool(torch.allclose(
                out.sum(dim=1),torch.ones_like(out[:,0]),
                atol=1.e-5,rtol=0.,
            ))
        ):
            raise RuntimeError("HUMANOID_HIERARCHICAL_SKIN_SIMPLEX_DRIFT")
        return out


__all__=[
    "GEO_SCHEMA","SKIN_SCHEMA","axis_joint_geometry_v1",
    "surface_bone_segment_geodesic_v1",
    "HumanoidReciprocalChainBoneSkinV1",
    "axis_joint_rest_from_sequence_v1",
    "axis_joint_rest_from_cas_events_v1",
]
