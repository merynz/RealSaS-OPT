from __future__ import annotations

"""Material instance support measured on the actual emitted hard skin."""
from dataclasses import dataclass
import torch
from torch import Tensor
from .material_slr_v1 import MaterialSLRPartitionV1,slr_readout_sha256_v1
from .native_face_layer_truth_v1 import tensor_sha256_v1


@dataclass(frozen=True)
class InstanceMechanicalSupportV1:
    bind_area: Tensor             # [I]
    joint_mass: Tensor            # [I,J], integral of P1 skin
    rigid_joint_candidate: Tensor # [I], -1 unless every incident vertex is exactly one-hot to one joint
    face_instance_ids: Tensor
    shared_raw_vertex_mask: Tensor
    face_sha256: str
    bind_sha256: str
    skin_sha256: str
    instance_sha256: str
    authority: str="MEASURED_PREDICTED_SKIN_SUPPORT_NOT_ATTACHMENT_AUTHORITY"


def measure_instance_mechanics_v1(outcome,*,max_instance_joint_entries:int,face_chunk:int=512):
    faces=outcome.get("faces",outcome.get("bind_faces"))
    partition=outcome.get("slr_partition")
    pred=outcome.get("slr_prediction")
    x=outcome["bind_view"].xyz[0]
    w=outcome["mechanics"]["hard"][0]
    if (type(partition) is not MaterialSLRPartitionV1 or pred is None
            or partition.face_sha256!=tensor_sha256_v1(faces)
            or partition.readout_sha256!=slr_readout_sha256_v1(pred)):
        raise ValueError("MATERIAL_INSTANCE_SUPPORT_BINDING_HOLD")
    ids=partition.face_instance_ids
    k,j=partition.instance_count,w.shape[-1]
    if (faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
            or not len(faces) or x.ndim!=2 or x.shape[-1]!=3
            or w.ndim!=2 or w.shape[0]!=len(x) or not j
            or ids.shape!=(len(faces),) or ids.dtype!=torch.long or not k
            or any(t.device!=x.device for t in (faces,ids,w))
            or bool(((faces<0)|(faces>=len(x))).any())
            or not torch.equal(torch.unique(ids),torch.arange(k,device=ids.device))
            or not bool(torch.isfinite(x).all() and torch.isfinite(w).all())
            or bool((w<0).any()) or bool(((w.sum(-1)-1).abs()>1e-5).any())
            or type(max_instance_joint_entries) is not int or max_instance_joint_entries<1
            or k*j>max_instance_joint_entries or type(face_chunk) is not int or face_chunk<1):
        raise ValueError("MATERIAL_INSTANCE_SUPPORT_DOMAIN_OR_BUDGET")
    area=x.new_zeros(k,dtype=torch.double)
    mass=x.new_zeros((k,j),dtype=torch.double)
    for f,g in zip(faces.split(face_chunk),ids.split(face_chunk)):
        t=x.double()[f]
        a=.5*torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1).norm(dim=-1)
        if not bool((a>1e-12).all()):
            raise ValueError("MATERIAL_INSTANCE_BIND_AREA_HOLD")
        area=area.index_add(0,g,a)
        mass=mass.index_add(0,g,w[f].double().mean(1)*a[:,None])
    # Check every incident vertex, not just a dominant integrated joint.
    # Shared material vertex is a separate topological fact, not attachment.
    with torch.no_grad():
        mx,joint=w.max(-1)
        onehot=(mx==1)&((w>0).sum(-1)==1)
        own=torch.where(onehot,joint,-1)
        rows=ids.repeat_interleave(3); flat=faces.flatten()
        lo=torch.full((k,),j,device=x.device,dtype=torch.long)
        hi=torch.full((k,),-2,device=x.device,dtype=torch.long)
        lo.scatter_reduce_(0,rows,own[flat],reduce="amin",include_self=True)
        hi.scatter_reduce_(0,rows,own[flat],reduce="amax",include_self=True)
        rigid=torch.where((lo==hi)&(lo>=0),lo,-1)
        vmin=torch.full((len(x),),k,device=x.device,dtype=torch.long)
        vmax=torch.full((len(x),),-1,device=x.device,dtype=torch.long)
        vmin.scatter_reduce_(0,flat,rows,reduce="amin",include_self=True)
        vmax.scatter_reduce_(0,flat,rows,reduce="amax",include_self=True)
        shared=(vmax>=0)&(vmin!=vmax)
    return InstanceMechanicalSupportV1(area,mass,rigid,ids,shared,
        tensor_sha256_v1(faces),tensor_sha256_v1(x),tensor_sha256_v1(w),tensor_sha256_v1(ids))


@dataclass(frozen=True)
class InstanceRelationDiscoveryPolicyV1:
    max_instance_pairs:int=4096
    max_samples:int=400000
    max_sample_queries:int=4000000
    max_candidates_per_pair:int=8
    relative_radius:float=.02
    max_broadphase_checks:int=1000000
    patch_radius_fraction:float=.5  # zero retains the V99 distinct-face-pair baseline


@torch.no_grad()
def discover_indexed_instance_relations_v1(xyz,faces,skin,instance_ids,*,policy):
    """Bounded, anchor-free geometric hypotheses on exact material addresses.

    No source anchor, part ID, physical label, or true relationship count.
    Cross-instance means SLR instance when supplied by the generated owner;
    a topological component is only an explicitly labeled diagnostic proxy.
    The four samples per face are vertices and centroid, not exact surface
    distance. Distinct face pairs are ranked by sampled distance, with
    optional two-endpoint spatial patch suppression before the per-pair cap.
    A patch is a proposal region, not one mechanical relation: local refinement
    may revisit all native addresses; neither endpoints nor topology are welded. Same
    exact single-carrier support is flagged, not a new rigid constraint.
    Unknown instance -1 is withheld. No negative labels from missing pairs.
    Pair budget counts radius-overlapping sample AABBs; sweep checks have
    an independent fail-closed budget. Historical V99 is pinned separately.
    """
    import math
    import numpy as np
    from scipy.spatial import cKDTree
    if (type(policy) is not InstanceRelationDiscoveryPolicyV1
        or any(type(v) is not int or v<1 for v in (policy.max_instance_pairs,policy.max_samples,
            policy.max_sample_queries,policy.max_candidates_per_pair,policy.max_broadphase_checks))
        or policy.max_candidates_per_pair>64 or not math.isfinite(policy.relative_radius)
        or not 0<policy.relative_radius<=.2
        or not math.isfinite(policy.patch_radius_fraction)
        or not 0<=policy.patch_radius_fraction<=1):
        raise ValueError("MATERIAL_INSTANCE_RELATION_POLICY")
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
        or faces.dtype!=torch.long or not len(faces) or skin.ndim!=2 or skin.shape[0]!=len(xyz)
        or not skin.shape[1] or instance_ids.shape!=(len(faces),) or instance_ids.dtype!=torch.long
        or any(q.device!=xyz.device for q in (faces,skin,instance_ids))
        or not bool(torch.isfinite(xyz).all() and torch.isfinite(skin).all())
        or bool((skin<0).any()) or bool(((skin.sum(-1)-1).abs()>1e-5).any())
        or bool(((faces<0)|(faces>=len(xyz))).any()) or bool((instance_ids<-1).any())):
        raise ValueError("MATERIAL_INSTANCE_RELATION_DOMAIN")
    keep=torch.where(instance_ids>=0)[0]
    groups=torch.unique(instance_ids[keep]).tolist()
    if len(keep)*4>policy.max_samples:
        raise ValueError("MATERIAL_INSTANCE_RELATION_BUDGET_HOLD")
    span=float((xyz.amax(0)-xyz.amin(0)).double().norm())
    if not math.isfinite(span) or span<=0:
        raise ValueError("MATERIAL_INSTANCE_RELATION_SPAN")
    radius=span*policy.relative_radius
    beta=np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1/3,1/3,1/3]],dtype=np.float64)
    x=xyz.detach().double().cpu().numpy(); f=faces.cpu().numpy(); ids=instance_ids.cpu().numpy()
    mx,joint=skin.max(-1);owner=torch.where((mx==1)&((skin>0).sum(-1)==1),joint,-1).cpu().numpy()
    banks={}
    for g in groups:
        ix=np.flatnonzero(ids==g);tri=x[f[ix]]
        samples=np.einsum("bc,fcd->fbd",beta,tri).reshape(-1,3)
        banks[g]=(ix,samples,cKDTree(samples),samples.min(0),samples.max(0))
    def carrier(face,b):
        q=owner[f[face]][b>0]
        return int(q[0]) if len(q) and q[0]>=0 and np.all(q==q[0]) else -1
    # Sweep the sample AABBs before charging the expensive pair budget.
    # Bound the sweep itself independently; never silently truncate proposals.
    # Sort retained pairs by original group ID to preserve V99 row ordering.
    sweep=sorted(groups,key=lambda g:(float(banks[g][3][0]),g))
    overlap_pairs=[];broadphase_checks=0
    for i,g in enumerate(sweep):
        alo,ahi=banks[g][3:5]
        for j in range(i+1,len(sweep)):
            h=sweep[j];blo,bhi=banks[h][3:5]
            broadphase_checks+=1
            if broadphase_checks>policy.max_broadphase_checks:
                raise ValueError("MATERIAL_INSTANCE_RELATION_BROADPHASE_BUDGET_HOLD")
            if blo[0]-ahi[0]>radius:break
            if np.linalg.norm(np.maximum(0,np.maximum(alo-bhi,blo-ahi)))>radius:continue
            overlap_pairs.append((min(g,h),max(g,h)))
            if len(overlap_pairs)>policy.max_instance_pairs:
                raise ValueError("MATERIAL_INSTANCE_RELATION_BUDGET_HOLD")
    rows=[];queries=0;tested=0
    patch_radius=radius*policy.patch_radius_fraction
    distinct_count=represented_count=0
    for g,h in sorted(overlap_pairs):
        af,a,at,alo,ahi=banks[g]
        bf,b,bt,blo,bhi=banks[h]
        tested+=1
        queries+=len(a)+len(b)
        if queries>policy.max_sample_queries:raise ValueError("MATERIAL_INSTANCE_RELATION_QUERY_BUDGET_HOLD")
        da,ia=bt.query(a,k=1,distance_upper_bound=radius)
        db,ib=at.query(b,k=1,distance_upper_bound=radius)
        # Both directions avoid a density-dependent one-way query bias.
        pairs=[(float(da[k]),int(k),int(ia[k])) for k in np.flatnonzero(np.isfinite(da))]
        pairs += [(float(db[k]),int(ib[k]),int(k)) for k in np.flatnonzero(np.isfinite(db))]
        seen=set();unique=[]
        for distance,u,v in sorted(pairs):
            fa,fb=int(af[u//4]),int(bf[v//4]);key=(fa,fb)
            if key in seen:continue
            seen.add(key);unique.append((distance,u,v,fa,fb))
        distinct_count+=len(unique)
        if not unique:continue
        if patch_radius==0:
            selected=[(i,1) for i in range(min(len(unique),policy.max_candidates_per_pair))]
        else:
            # A representative covers sampled pairs only when BOTH endpoints
            # lie in its local region. This avoids spending the whole cap
            # on seam/density duplicates around one endpoint pair.
            aa=a[np.asarray([q[1] for q in unique],dtype=np.int64)]
            bb=b[np.asarray([q[2] for q in unique],dtype=np.int64)]
            available=np.ones(len(unique),dtype=bool);selected=[]
            for _ in range(policy.max_candidates_per_pair):
                left=np.flatnonzero(available)
                if not len(left):break
                k=int(left[0])
                covered=available & (np.sum((aa-aa[k])**2,axis=1)<=patch_radius**2) & (
                    np.sum((bb-bb[k])**2,axis=1)<=patch_radius**2)
                selected.append((k,int(covered.sum())))
                available[covered]=False
        for k,member_count in selected:
            distance,u,v,fa,fb=unique[k];ba,bb=beta[u%4],beta[v%4]
            ca,cb=carrier(fa,ba),carrier(fb,bb)
            represented_count+=member_count
            rows.append(dict(instance_ids=(g,h),face_pair=(fa,fb),barycentric=(tuple(ba),tuple(bb)),
                sampled_distance=distance,relative_distance=distance/span,
                exact_endpoint_carriers=(ca,cb),
                primary_transport="SAME_EXACT_CARRIER" if ca>=0 and ca==cb else "NOT_ESTABLISHED",
                patch_member_count=member_count,patch_local_refinement_required=patch_radius>0,
                contact_qualified=False,activation=False))
    return dict(candidates=rows,instance_count=len(groups),unknown_faces=int((instance_ids<0).sum()),
        sampled_points=4*len(keep),instance_pairs_tested=tested,sample_queries=queries,
        broadphase_checks=broadphase_checks,
        proposal_policy="TWO_ENDPOINT_SPATIAL_PATCH_V1" if patch_radius>0 else "DISTINCT_FACE_PAIR_V99",
        patch_radius=patch_radius,distinct_sample_face_pairs=distinct_count,
        represented_sample_face_pairs=represented_count,
        unrepresented_sample_face_pairs=distinct_count-represented_count,
        span=span,radius=radius,face_sha256=tensor_sha256_v1(faces),
        xyz_sha256=tensor_sha256_v1(xyz),skin_sha256=tensor_sha256_v1(skin),
        instance_sha256=tensor_sha256_v1(instance_ids),
        authority="INDEXED_GEOMETRIC_HYPOTHESES_ONLY",physical_authority=False,training_admission=False)


def propose_instance_material_relations_v1(outcome,*,policy):
    """Actual generated SLR/skin consumer, no source segmentation fallback."""
    faces=outcome.get("faces",outcome.get("bind_faces"))
    partition=outcome.get("slr_partition")
    pred=outcome.get("slr_prediction")
    if (type(partition) is not MaterialSLRPartitionV1 or pred is None or faces is None
        or partition.face_sha256!=tensor_sha256_v1(faces)
        or partition.readout_sha256!=slr_readout_sha256_v1(pred)):
        raise ValueError("MATERIAL_INSTANCE_RELATION_BINDING_HOLD")
    return discover_indexed_instance_relations_v1(outcome["canonical_xyz"],faces,
        outcome["mechanics"]["hard"][0],partition.face_instance_ids,policy=policy)
