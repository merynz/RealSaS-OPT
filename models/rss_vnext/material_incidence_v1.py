from __future__ import annotations

"""Actor-local geometric equivalence on raw material addresses.

A qualified source representative map supplies labels, never an ordinal
embedding. Missing maps are UNKNOWN, not identity supervision. Generated
equivalence is a proposal; never move/weld vertices or overwrite raw skin,
UV, corner, or connectivity addresses.
"""
import torch
from torch import Tensor
from torch.nn import functional as F

POLICY="LEARNED_METRIC_QUOTIENT_CLIQUE_V1"


def _within_groups(ids:Tensor,*,max_pairs:int)->Tensor:
    """Every unordered within-group pair, exact, bounded before allocation."""
    if (ids.ndim!=1 or ids.dtype!=torch.long or not len(ids)
        or type(max_pairs) is not int or not 1<=max_pairs<=20_000_000):
        raise ValueError("MATERIAL_INCIDENCE_PAIR_DOMAIN")
    order=ids.argsort(stable=True)
    _,counts=torch.unique_consecutive(ids[order],return_counts=True)
    total=int((counts*(counts-1)//2).sum())
    if total>max_pairs:
        raise ValueError("MATERIAL_INCIDENCE_PAIR_BUDGET_HOLD")
    if not total:
        return ids.new_empty((0,2))
    # Vectorize all groups: avoid one CUDA launch and tiny triangular
    # allocation per seam vertex class. Workspace O(N + emitted pairs).
    pos=torch.arange(len(ids),device=ids.device)
    end=torch.repeat_interleave(counts.cumsum(0),counts,output_size=len(ids))
    row_counts=end-pos-1
    left=torch.repeat_interleave(pos,row_counts,output_size=total)
    starts=row_counts.cumsum(0)-row_counts
    right=left+1+torch.arange(total,device=ids.device)-starts[left]
    return torch.stack((order[left],order[right]),-1).sort(-1).values


def native_incidence_relation_loss_v1(embedding:Tensor,witness,*,negative_budget:int,seed:int,
                                      max_pairs:int=2_000_000):
    """Exact positive and coincident-negative relations, sampled other negatives.

    Source XYZ selects hard negatives only. Labels ALWAYS come from the
    independently admitted equivalence map. Learned unitless metric radius
    one, not a physical distance tolerance. No quadratic dense matrix.
    """
    rep=witness.incidence_vertex_representatives
    if rep is None:
        return None
    witness.incidence_faces()
    n=len(rep)
    if (embedding.ndim!=2 or embedding.shape[0]!=n
        or embedding.device!=rep.device or not bool(torch.isfinite(embedding).all())
        or type(negative_budget) is not int or not 1<=negative_budget<=4_000_000
        or type(seed) is not int or not 0<=seed<2**63):
        raise ValueError("MATERIAL_INCIDENCE_LOSS_DOMAIN")
    positives=_within_groups(rep,max_pairs=max_pairs)
    _,coord=torch.unique(witness.vertices.detach(),dim=0,return_inverse=True)
    aliases=_within_groups(coord,max_pairs=max_pairs)
    hard=aliases[rep[aliases[:,0]]!=rep[aliases[:,1]]]
    # Uniform complement sampling uses the existing exact rank sampler when
    # there are positives. The empty-positive case needs no exclusion table.
    from .surface_topology_context_v1 import sample_explicit_non_edges_v1
    if len(positives):
        neg=sample_explicit_non_edges_v1(vertex_count=n,positive_edges=positives,
            negative_budget=negative_budget,seed=seed)
    else:
        if n*(n-1)//2<=negative_budget:
            neg=torch.triu_indices(n,n,1,device=rep.device).T
        else:
            gen=torch.Generator(device="cpu").manual_seed(seed)
            i=torch.randint(n,(negative_budget,),generator=gen).to(rep.device)
            j=torch.randint(n-1,(negative_budget,),generator=gen).to(rep.device)
            j=j+(j>=i)
            neg=torch.stack((i,j),-1).sort(-1).values
    def reduce(pairs,positive):
        total=embedding.new_zeros((),dtype=torch.float32)
        for ix in pairs.split(8192):
            if not len(ix):
                continue
            def block(e,ix=ix):
                with torch.autocast(device_type=e.device.type,enabled=False):
                    d=(e[ix[:,0]].float()-e[ix[:,1]].float()).square().sum(-1)
                    return (d if positive else F.softplus(1.-d)).sum()
            if torch.is_grad_enabled() and embedding.requires_grad:
                from torch.utils.checkpoint import checkpoint
                total=total+checkpoint(block,embedding,use_reentrant=False)
            else:
                total=total+block(embedding)
        return total/max(1,len(pairs))
    p=reduce(positives,True)
    q=reduce(neg,False)
    h=reduce(hard,False)
    if len(hard):
        q=(q+h)*.5 if len(neg) else h
    loss=(p+q)*.5 if len(positives) and (len(neg) or len(hard)) else p+q
    if not bool(torch.isfinite(loss)):
        raise ValueError("MATERIAL_INCIDENCE_LOSS_NONFINITE")
    return dict(loss=loss,positive_count=len(positives),coincident_negative_count=len(hard),
                negative_draws=len(neg))


@torch.no_grad()
def propose_material_incidence_v1(embedding:Tensor,xyz:Tensor,faces:Tensor,*,max_pairs:int):
    """Exact learned metric relation; reject non-clique closure and invalid quotient.

    A clique is required, not single-linkage transitive welding. This is an
    unqualified local-address proposal. Coordinate gaps are reported, not
    snapped. A relation alone never authorizes mechanics or appearance.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .surface_topology_context_v1 import validate_material_surface_fans_v1
    n=len(embedding)
    if (embedding.ndim!=2 or not 3<=n<=1_000_000
        or xyz.shape!=(1,n,3) or faces.ndim!=2 or faces.shape[-1]!=3
        or faces.dtype!=torch.long or not len(faces)
        or int(faces.min())<0 or int(faces.max())>=n
        or any(t.device!=embedding.device for t in (xyz,faces))
        or not bool(torch.isfinite(embedding).all() and torch.isfinite(xyz).all())
        or type(max_pairs) is not int or not 1<=max_pairs<=20_000_000):
        raise ValueError("MATERIAL_INCIDENCE_PROPOSAL_DOMAIN")
    def hold(reason):
        return dict(authority="NEURAL_INCIDENCE_NOT_PHYSICAL_AUTHORITY",
                    status=reason,representatives=None)
    e=embedding.detach().double().cpu().numpy()
    tree=cKDTree(e)
    # Conservative radius: strict distance test below owns decision.
    radius=1.+64*np.finfo(np.float64).eps
    count=tree.query_ball_point(e,radius,return_length=True)
    if (int(count.sum())-n)//2>max_pairs:
        return hold("INCIDENCE_PAIR_BUDGET_HOLD")
    pairs=tree.query_pairs(radius,output_type="ndarray").reshape(-1,2)
    d=((e[pairs[:,0]]-e[pairs[:,1]])**2).sum(-1)
    if np.any(d==1.):
        return hold("INCIDENCE_METRIC_BOUNDARY_HOLD")
    pairs=pairs[d<1.]
    graph=coo_matrix((np.ones(len(pairs),dtype=np.uint8),(pairs[:,0],pairs[:,1])),
                     shape=(n,n)).tocsr()
    k,labels=connected_components(graph,directed=False,return_labels=True)
    sizes=np.bincount(labels,minlength=k)
    if int((sizes*(sizes-1)//2).sum())!=len(pairs):
        return hold("INCIDENCE_NONTRANSITIVE_HOLD")
    # Stable representative is only a local name; equality relation is
    # invariant to a permutation of raw vertex addresses.
    mins=np.full(k,n,dtype=np.int64)
    np.minimum.at(mins,labels,np.arange(n,dtype=np.int64))
    reps=torch.from_numpy(mins[labels]).to(faces.device)
    _,compact=torch.unique(reps,sorted=True,return_inverse=True)
    quotient=compact[faces]
    try:
        fan=validate_material_surface_fans_v1(quotient,k)
    except ValueError as exc:
        return hold("INCIDENCE_QUOTIENT_HOLD:"+str(exc))
    gap=(xyz[0].double()-xyz[0,reps].double()).norm(dim=-1).max()
    return dict(authority="NEURAL_INCIDENCE_NOT_PHYSICAL_AUTHORITY",
                status="UNQUALIFIED_INCIDENCE_PROPOSAL",representatives=reps,
                raw_vertex_count=n,quotient_vertex_count=k,quotient_fan=fan,
                max_representative_gap=float(gap),exact_coordinate_agreement=bool(gap==0.))


def _quotient_index_v1(representatives:Tensor,n:int,device):
    r=representatives
    if (r.shape!=(n,) or r.dtype!=torch.long or r.device!=device
        or bool((r<0).any()) or bool((r>=n).any()) or not torch.equal(r[r],r)):
        raise ValueError("MATERIAL_QUOTIENT_ADDRESS_DOMAIN")
    _,inverse,counts=torch.unique(r,sorted=True,return_inverse=True,return_counts=True)
    return inverse,counts


def material_common_rest_v1(xyz:Tensor,representatives:Tensor)->Tensor:
    """One geometric rest point per class, lifted to all original raw rows.

    Orthogonal projection onto equality constraints; no vertex/face deletion,
    no proximity relation creation, no skin/normal/UV averaging. Differentiable
    in XYZ only. Generated callers replay on CPU FP64 before AXIS/MIRA.
    """
    if (xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3
        or not xyz.is_floating_point() or not bool(torch.isfinite(xyz).all())):
        raise ValueError("MATERIAL_COMMON_REST_DOMAIN")
    inverse,counts=_quotient_index_v1(representatives,xyz.shape[1],xyz.device)
    if bool((counts==1).all()):
        return xyz
    with torch.autocast(device_type=xyz.device.type,enabled=False):
        summed=xyz.new_zeros(len(counts),3,dtype=torch.float64).index_add(
            0,inverse,xyz[0].double())
        common=(summed/counts[:,None]).to(xyz.dtype)[inverse][None]
    return common


def native_material_seam_skin_loss_v1(*,predicted:Tensor,target:Tensor,witness):
    """Match measured within-class skin contrasts, not assumed equality.

    Source geometric incidence alone does not establish deformation equality.
    Compare centered weights in every multiply represented class. Classes
    have equal weight, source rows are loss-only. Chunk joint width, no V^2.
    For a source seam with equal weights this penalizes differential skin;
    a measured nonzero contrast is preserved, not forcibly averaged.
    """
    r=witness.incidence_vertex_representatives
    if r is None:
        return None,0
    witness.incidence_faces()
    if (predicted.ndim!=3 or predicted.shape[0]!=1
        or predicted.shape[1:]!=target.shape or len(target)!=len(r)
        or target.device!=predicted.device
        or any(not t.is_floating_point() or not bool(torch.isfinite(t).all())
               or bool((t<0).any()) or not bool(((t.float().sum(-1)-1.).abs()<1.e-4).all())
               for t in (predicted,target))):
        raise ValueError("MATERIAL_SEAM_SKIN_DOMAIN")
    inverse,counts=_quotient_index_v1(r,len(target),predicted.device)
    shared=counts>1
    n=int(shared.sum())
    if not n:
        return None,0
    # Center the difference: exactly the difference of centered fields,
    # with equal class weighting rather than equal raw-copy weighting.
    active=shared[inverse]
    ids=torch.where(active)[0]
    local=inverse[ids]
    denom=counts[local].float()
    loss=predicted.new_zeros((),dtype=torch.float32)
    with torch.autocast(device_type=predicted.device.type,enabled=False):
        for start in range(0,target.shape[-1],64):
            end=min(start+64,target.shape[-1])
            def block(p,t,start=start,end=end):
                delta=p[0,ids,start:end].float()-t[ids,start:end].float()
                mean=delta.new_zeros(len(counts),end-start).index_add(0,local,delta)
                centered=delta-mean[local]/denom[:,None]
                return (centered.square().sum(-1)/denom).sum()
            if torch.is_grad_enabled() and predicted.requires_grad:
                from torch.utils.checkpoint import checkpoint
                loss=loss+checkpoint(block,predicted,target.detach(),use_reentrant=False)
            else:
                loss=loss+block(predicted,target.detach())
    return loss/n,n


@torch.no_grad()
def audit_material_seam_skin_v1(xyz:Tensor,skin:Tensor,representatives:Tensor):
    """Sufficient algebraic LBS continuity witness, never source/physics truth.

    Equal rest coordinates AND equal joint rows imply equal LBS results for
    every shared joint matrix program. Inequality is an unqualified contrast,
    not proof that some legal motion necessarily cracks the seam.
    """
    n=xyz.shape[1] if xyz.ndim==3 else 0
    if (xyz.shape!=(1,n,3) or skin.ndim!=3 or skin.shape[:2]!=(1,n)
        or skin.device!=xyz.device or not bool(torch.isfinite(xyz).all() and torch.isfinite(skin).all())
        or bool((skin<0).any()) or not bool(((skin.float().sum(-1)-1.).abs()<1.e-4).all())):
        raise ValueError("MATERIAL_SEAM_AUDIT_DOMAIN")
    _,counts=_quotient_index_v1(representatives,n,xyz.device)
    ids=torch.where(representatives!=torch.arange(n,device=xyz.device))[0]
    max_l1=0.
    max_gap=0.
    equal=True
    for ix in ids.split(1024):
        if not len(ix):
            continue
        other=representatives[ix]
        a,b=skin[0,ix],skin[0,other]
        equal=equal and torch.equal(a,b)
        max_l1=max(max_l1,float((a.double()-b.double()).abs().sum(-1).max()))
        max_gap=max(max_gap,float((xyz[0,ix].double()-xyz[0,other].double()).norm(dim=-1).max()))
    return dict(shared_class_count=int((counts>1).sum()),
        exact_common_rest=max_gap==0.,max_representative_rest_gap=max_gap,
        exact_shared_skin=equal,max_representative_skin_l1=max_l1,
        algebraic_lbs_identity_sufficient=bool(len(ids) and equal and max_gap==0.),
        authority="PREDICTED_ALGEBRAIC_CONSISTENCY_NOT_PHYSICAL_QUALIFICATION")


MATERIAL_INCIDENCE_REPLAY_POLICY="EXPLICIT_QUOTIENT_CPU_REPLAY_V1"


@torch.no_grad()
def replay_material_incidence_geometry_v1(*,raw_xyz:Tensor,rest_xyz:Tensor,
        edge_embedding:Tensor,face_embedding:Tensor,incidence_embedding:Tensor,
        representatives:Tensor,faces:Tensor,max_candidates:int,max_wedges:int):
    """Independent hard geometry replay from archived proposal tensors.

    Validate raw AND common rest topology, reconstruct the relation from
    descriptors, then reconstruct coordinates; never trust a model summary.
    CPU representation preserves exact serialized FP32/FP64 values.
    """
    from .material_domain_v1 import assemble_material_surface_v1
    raw,rest,edge,face,inc,reps,f=(q.detach().cpu() for q in (
        raw_xyz,rest_xyz,edge_embedding,face_embedding,incidence_embedding,
        representatives,faces))
    if (raw.ndim!=3 or raw.shape[0]!=1 or raw.shape[-1]!=3
        or raw.dtype not in (torch.float32,torch.float64) or rest.dtype!=raw.dtype
        or raw.shape!=rest.shape or inc.shape!=(raw.shape[1],16)
        or reps.dtype!=torch.long or f.dtype!=torch.long):
        raise ValueError("MATERIAL_INCIDENCE_REPLAY_DOMAIN")
    raw_faces=assemble_material_surface_v1(raw,edge,face,
        max_candidates=max_candidates,max_wedges=max_wedges)
    if not torch.equal(raw_faces,f):
        raise ValueError("MATERIAL_INCIDENCE_RAW_FACE_REPLAY_DRIFT")
    proposal=propose_material_incidence_v1(inc,raw,f,max_pairs=max_candidates)
    if proposal["representatives"] is None:
        raise ValueError("MATERIAL_INCIDENCE_RELATION_REPLAY_HOLD:"+proposal["status"])
    if not torch.equal(proposal["representatives"],reps):
        raise ValueError("MATERIAL_INCIDENCE_REPRESENTATIVE_REPLAY_DRIFT")
    common=material_common_rest_v1(raw,reps)
    if not torch.equal(common,rest):
        raise ValueError("MATERIAL_INCIDENCE_COMMON_REST_REPLAY_DRIFT")
    common_faces=assemble_material_surface_v1(rest,edge,face,
        max_candidates=max_candidates,max_wedges=max_wedges)
    if not torch.equal(common_faces,f):
        raise ValueError("MATERIAL_INCIDENCE_COMMON_FACE_REPLAY_DRIFT")
    return dict(policy=MATERIAL_INCIDENCE_REPLAY_POLICY,
        authority="REPLAYED_NEURAL_RELATION_NOT_PHYSICAL_QUALIFICATION",
        raw_vertex_count=proposal["raw_vertex_count"],
        quotient_vertex_count=proposal["quotient_vertex_count"],
        quotient_fan=proposal["quotient_fan"],
        preprojection_max_representative_gap=proposal["max_representative_gap"],
        max_projection_displacement=float((common.double()-raw.double()).norm(dim=-1).max()),
        exact_common_rest=True,source_incidence_qualified=False)
