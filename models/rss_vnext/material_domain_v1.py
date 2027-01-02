from __future__ import annotations

"""Actor-local explicit material and articulation latents, owned by TESSA.

Native encoding is privileged ONLY in the native representation stage.
Generation uses independent Gaussian sets and image-conditioned H. Neither
the native nor generated set receives an arbitrary vertex/joint ordinal
embedding. The same decoder is used in both stages. This is not Compiler
admission and does not replace the old product worker until release courts
are migrated. Budgets fail closed; there is no nearest-source transfer.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .surface_topology_context_v1 import (
    iris_surface_incidence_v1, balanced_sampled_explicit_edge_loss_v1,
    bounded_explicit_edge_inference_v1,validate_material_surface_fans_v1,
)
from .surface_conditioning_measure_v1 import native_bone_surface_pool_v1


@dataclass(frozen=True)
class MaterialLatentsV1:
    surface: Tensor  # [1,V,3+D], xyz state + learned material code
    articulation: Tensor  # [1,J,3+D], pivot state + learned mechanics code


@dataclass(frozen=True)
class MaterialDecodeV1:
    xyz: Tensor
    surface_h: Tensor
    articulation_h: Tensor
    edge_embedding: Tensor
    face_embedding: Tensor
    surface_memory: Tensor
    incidence_embedding: Tensor | None = None


def _mean_messages(x:Tensor,edges:Tensor,*,directed:bool=False)->Tensor:
    src,dst=edges.unbind(-1)
    if not directed:
        src,dst=torch.cat((src,dst)),torch.cat((dst,src))
    total=torch.zeros_like(x).index_add(1,dst,x[:,src])
    count=x.new_zeros(x.shape[1]).index_add(0,dst,x.new_ones(len(dst)))
    return total/count.clamp_min(1)[None,:,None]


def _require_native_parent_forest_v1(parents:Tensor,*,allow_forest:bool):
    """Native graph addresses need not be in AXIS causal emission order.

    A parent vector is a rooted forest iff all paths terminate at -1.
    Check in O(J) time/space, without synthetic roots or reindexing.
    The caller validates the tensor shape, integer dtype and index range.
    """
    rows=parents.detach().cpu().tolist()
    roots=rows.count(-1)
    if roots<1 or (not allow_forest and roots!=1):
        raise ValueError("MATERIAL_NATIVE_ENCODER_DOMAIN")
    # 0 unseen, 1 active path, 2 verified root-reaching path.
    marks=[0]*len(rows)
    for i in range(len(rows)):
        j=i;path=[]
        while j!=-1 and marks[j]==0:
            marks[j]=1;path.append(j);j=rows[j]
        if j!=-1 and marks[j]==1:
            raise ValueError("MATERIAL_NATIVE_ENCODER_PARENT_CYCLE")
        for k in path:
            marks[k]=2


@dataclass(frozen=True)
class MaterialRecordMechanicsViewV1:
    """Native teacher-forced serialization view, not free-running topology."""
    xyz: Tensor
    surface_h: Tensor
    articulation_h: Tensor
    surface_memory: Tensor
    incidence_embedding: Tensor


class _SetExchange(nn.Module):
    """Fixed-size global relay, not VxV attention or fixed vertex slots.

    All outputs are equivariant under independent row permutations of the
    two banks. Learned relay queries are aggregate memory, never source
    vertex addresses. Both banks read the same pre-exchange summaries.
    """
    def __init__(self,h,heads,slots):
        super().__init__()
        self.s_queries=nn.Parameter(torch.randn(1,slots,h)/math.sqrt(h))
        self.a_queries=nn.Parameter(torch.randn(1,slots,h)/math.sqrt(h))
        self.s_pool=nn.MultiheadAttention(h,heads,batch_first=True)
        self.a_pool=nn.MultiheadAttention(h,heads,batch_first=True)
        self.s_read=nn.MultiheadAttention(h,heads,batch_first=True)
        self.a_read=nn.MultiheadAttention(h,heads,batch_first=True)
        self.s_norm=nn.LayerNorm(h)
        self.a_norm=nn.LayerNorm(h)
        self.s_ff=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,4*h),nn.GELU(),nn.Linear(4*h,h))
        self.a_ff=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,4*h),nn.GELU(),nn.Linear(4*h,h))

    def forward(self,s,a):
        sn,an=self.s_norm(s),self.a_norm(a)
        sp=self.s_pool(self.s_queries,sn,sn,need_weights=False)[0]
        ap=self.a_pool(self.a_queries,an,an,need_weights=False)[0]
        bank=torch.cat((sp,ap),dim=1)
        s=s+self.s_read(sn,bank,bank,need_weights=False)[0]
        a=a+self.a_read(an,bank,bank,need_weights=False)[0]
        return s+self.s_ff(s),a+self.a_ff(a)


def oriented_triangle_candidates_v1(edges:Tensor,vertex_count:int,*,max_wedges:int)->Tensor:
    """Enumerate exactly the three-cliques of a bounded indexed edge graph.

    No geometry proximity or position welding. Source true faces are a
    subset of the native graph's cliques. Learned edges can propose spurious
    cliques; the directed face head must distinguish them. Explicit HOLD for
    a graph that exceeds the wedge work budget.
    """
    if (edges.ndim!=2 or edges.shape[-1]!=2 or edges.dtype!=torch.long
        or type(vertex_count) is not int or vertex_count<3
        or type(max_wedges) is not int or max_wedges<1
        or bool((edges<0).any()) or bool((edges>=vertex_count).any())
        or bool((edges[:,0]>=edges[:,1]).any())):
        raise ValueError("MATERIAL_FACE_CANDIDATE_DOMAIN")
    adj=[set() for _ in range(vertex_count)]
    for i,j in edges.detach().cpu().tolist():
        if j in adj[i]:
            raise ValueError("MATERIAL_DUPLICATE_EDGE")
        adj[i].add(j);adj[j].add(i)
    if sum(len(x)*(len(x)-1)//2 for x in adj)>max_wedges:
        raise ValueError("MATERIAL_FACE_WEDGE_BUDGET_HOLD")
    rows=[]
    for i,ns in enumerate(adj):
        for j in sorted(k for k in ns if k>i):
            rows.extend((i,j,k) for k in sorted(ns & adj[j]) if k>j)
    return torch.tensor(rows,device=edges.device,dtype=torch.long).reshape(-1,3)


def oriented_triangle_targets_v1(faces:Tensor,edges:Tensor,vertex_count:int,*,max_wedges:int):
    candidates=oriented_triangle_candidates_v1(edges,vertex_count,max_wedges=max_wedges)
    # Canonical unordered triple is a lookup ADDRESS only, not learned input.
    # Class 1: even orientation. Class 2: odd orientation. 0: no face.
    truth={}
    for row in faces.detach().cpu().tolist():
        key=tuple(sorted(row))
        if key in truth:
            raise ValueError("MATERIAL_DUPLICATE_UNORDERED_FACE_HOLD")
        odd=sum(row[i]>row[j] for i in range(3) for j in range(i+1,3))%2
        truth[key]=1+odd
    rows=candidates.cpu().tolist()
    target=torch.tensor([truth.get(tuple(x),0) for x in rows],device=faces.device,dtype=torch.long)
    if int((target>0).sum())!=len(faces):
        raise ValueError("MATERIAL_NATIVE_FACE_NOT_IN_EDGE_GRAPH")
    return candidates,target


def augment_oriented_triangle_targets_v1(triangles:Tensor,targets:Tensor,edges:Tensor,
        vertex_count:int,*,negative_budget:int,seed:int):
    """Teach rejection beyond cliques of the teacher-forced native graph.

    Every native face and native clique label is retained. Additional
    triples are sampled from an edge plus a third vertex, and uniformly
    from all vertices; neither XYZ proximity nor component IDs define
    negatives. An exact native-clique lookup excludes every existing
    candidate, so no true face can be mislabeled. For small graphs use
    the exact complement when the budget permits. Sampling is bounded,
    CPU-seeded and may return fewer negatives than requested.
    """
    if (type(vertex_count) is not int or not 3<=vertex_count<=1_000_000
        or type(negative_budget) is not int or not 1<=negative_budget<=262144
        or type(seed) is not int or not 0<=seed<2**63
        or not len(edges) or not len(triangles) or targets.shape!=(len(triangles),)):
        raise ValueError("MATERIAL_FACE_NEGATIVE_POLICY")
    n=vertex_count
    device=triangles.device
    rng=torch.Generator(device="cpu").manual_seed(seed)
    def rank(x):
        return (x[:,0]*n+x[:,1])*n+x[:,2]
    if n<=32:
        candidates=torch.combinations(torch.arange(n,dtype=torch.long),r=3)
    else:
        source=edges.detach().cpu()
        a=negative_budget//2
        sampled=source[torch.randint(len(source),(a,),generator=rng)]
        edge_third=torch.cat((sampled,torch.randint(n,(a,1),generator=rng)),dim=1)
        uniform=torch.randint(n,(negative_budget-a,3),generator=rng)
        candidates=torch.cat((edge_third,uniform)).sort(dim=-1).values
        candidates=candidates[(candidates[:,0]<candidates[:,1])&
                              (candidates[:,1]<candidates[:,2])]
    keys=torch.unique(rank(candidates),sorted=True)
    existing=rank(triangles.detach().cpu()).sort().values
    ix=torch.searchsorted(existing,keys)
    keys=keys[(ix==len(existing))|(existing[ix.clamp_max(len(existing)-1)]!=keys)]
    if len(keys)>negative_budget:
        keys=keys[torch.randperm(len(keys),generator=rng)[:negative_budget]]
    extra=torch.stack((keys//(n*n),keys//n%n,keys%n),dim=-1).to(device)
    return torch.cat((triangles,extra)),torch.cat((targets,targets.new_zeros(len(extra))))


def directed_face_logits_v1(embedding:Tensor,triangles:Tensor)->Tensor:
    """Cyclic orientation score; odd permutations swap the two face logits."""
    z=embedding[0,triangles] # [F,3,3,D]
    z=z if z.dtype==torch.float64 else z.float()
    def score(p):
        return sum((z[:,p[i],0]*z[:,p[(i+1)%3],1]*z[:,p[(i+2)%3],2]).sum(-1)
                   for i in range(3))/(3*math.sqrt(z.shape[-1]))
    even,odd=score((0,1,2)),score((0,2,1))
    return torch.stack((torch.zeros_like(even),even,odd),-1)


def directed_face_loss_v1(embedding,triangles,target,*,chunk=8192):
    from torch.utils.checkpoint import checkpoint
    if not len(triangles) or target.shape!=(len(triangles),):
        raise ValueError("MATERIAL_FACE_LOSS_DOMAIN")
    # Equal existing-face / nonface mass. Orientation remains categorical.
    counts=torch.stack(((target==0).sum(),(target>0).sum()))
    if not bool(counts[1]>0):
        raise ValueError("MATERIAL_FACE_NO_SOURCE_POSITIVE")
    sums=[]
    for c,t in zip(triangles.split(chunk),target.split(chunk)):
        def block(e,c=c,t=t):
            loss=F.cross_entropy(directed_face_logits_v1(e,c),t,reduction="none")
            return torch.stack((loss[t==0].sum(),loss[t>0].sum()))
        sums.append(checkpoint(block,embedding,use_reentrant=False))
    total=torch.stack(sums).sum(0)
    active=counts>0
    return (total[active]/counts[active]).mean()


class MaterialJointFlowV1(nn.Module):
    """Joint rectified flow in two exchangeable, variable-cardinality sets."""
    def __init__(self,*,width,latent,heads,slots,layers,vertex_cap,joint_cap,plane_channels):
        super().__init__()
        self.vertex_cap=vertex_cap
        self.joint_cap=joint_cap
        self.latent=latent
        self.s_in=nn.Linear(latent,width)
        self.a_in=nn.Linear(latent,width)
        self.time=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width))
        # H samples are an unordered bank unless paired with their physical
        # canonical addresses. A nonlinear joint readout also makes the
        # pooled count condition sensitive to feature/location association.
        self.condition_address=nn.Sequential(nn.Linear(width+3,width),nn.SiLU(),
                                             nn.Linear(width,width))
        # Read every addressed cell of the SAME IRIS carrier in addition
        # to sparse H samples. No fabricated missing-axis XYZ, no new scene.
        self.condition_plane_channels=plane_channels
        self.condition_plane=nn.Linear(plane_channels+5,width)
        self.condition_bank_type=nn.Parameter(torch.zeros(2,width))
        self.s_image=nn.MultiheadAttention(width,heads,batch_first=True)
        self.a_image=nn.MultiheadAttention(width,heads,batch_first=True)
        self.blocks=nn.ModuleList(_SetExchange(width,heads,slots) for _ in range(layers))
        self.s_out=nn.Linear(width,latent)
        self.a_out=nn.Linear(width,latent)
        self.count=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,2))

    def _condition_memory(self,condition:Tensor,query_xyz:Tensor,scene_triplanes:Tensor)->Tensor:
        if (not isinstance(condition,Tensor) or not isinstance(query_xyz,Tensor)
            or condition.ndim!=3 or condition.shape[0]!=1 or not condition.shape[1]
            or condition.shape[-1]!=self.s_in.out_features
            or query_xyz.shape!=(*condition.shape[:2],3)
            or not condition.is_floating_point()
            or query_xyz.dtype not in (torch.float32,torch.float64)
            or query_xyz.device!=condition.device
            or not bool(torch.isfinite(condition).all())
            or not bool(torch.isfinite(query_xyz).all())
            or bool((query_xyz.abs()>1.00001).any())):
            raise ValueError("MATERIAL_FLOW_CONDITION_ADDRESS_DOMAIN")
        # The canonical coordinate tensor stays exact in the receipt; only
        # this feature projection uses the carrier's neural arithmetic dtype.
        position=query_xyz.detach().to(dtype=condition.dtype)
        if (not isinstance(scene_triplanes,Tensor) or scene_triplanes.ndim!=5
            or scene_triplanes.shape[:3]!=(1,3,self.condition_plane_channels)
            or min(scene_triplanes.shape[-2:])<1 or max(scene_triplanes.shape[-2:])>128
            or scene_triplanes.device!=condition.device or not scene_triplanes.is_floating_point()
            or not bool(torch.isfinite(scene_triplanes).all())):
            raise ValueError("MATERIAL_FLOW_CONDITION_PLANE_DOMAIN")
        from models.iris.vnext.coordinate_contract_v1 import triplane_addressed_scene_tokens_v1
        # Existing coordinate convention: exact cell centers in TESSA
        # units plus plane one-hot. Use FP32 addresses even in BF16.
        carrier=scene_triplanes.to(torch.float64 if scene_triplanes.dtype==torch.float64 else torch.float32)
        tokens=triplane_addressed_scene_tokens_v1(carrier)
        plane=self.condition_plane(tokens.to(condition.dtype))+self.condition_bank_type[1].to(condition.dtype)
        local=condition+self.condition_address(torch.cat((condition,position),dim=-1))
        local=local+self.condition_bank_type[0].to(condition.dtype)
        return torch.cat((local,plane),dim=1)

    def velocity(self,z:MaterialLatentsV1,t:Tensor,condition:Tensor,*,query_xyz:Tensor,
                 scene_triplanes:Tensor)->MaterialLatentsV1:
        return self._velocity(z,t,self._condition_memory(condition,query_xyz,scene_triplanes))

    def _velocity(self,z:MaterialLatentsV1,t:Tensor,condition:Tensor)->MaterialLatentsV1:
        s,a=z.surface,z.articulation
        if (s.ndim!=3 or a.ndim!=3 or s.shape[0]!=1 or a.shape[0]!=1
            or s.shape[-1]!=self.latent or a.shape[-1]!=self.latent
            or not 3<=s.shape[1]<=self.vertex_cap or not 1<=a.shape[1]<=self.joint_cap
            or condition.ndim!=3 or condition.shape[0]!=1 or not condition.shape[1]
            or t.numel()!=1 or not bool(torch.isfinite(t).all())
            or bool((t<0).any()) or bool((t>1).any())):
            raise ValueError("MATERIAL_FLOW_STATE")
        time=self.time(torch.stack((t.reshape(()),torch.sin(math.pi*t.reshape(())),
                                    torch.cos(math.pi*t.reshape(()))))[None,None].to(s))
        s,a=self.s_in(s)+time,self.a_in(a)+time
        s=s+self.s_image(s,condition,condition,need_weights=False)[0]
        a=a+self.a_image(a,condition,condition,need_weights=False)[0]
        for block in self.blocks:
            s,a=block(s,a)
        return MaterialLatentsV1(self.s_out(s),self.a_out(a))

    def loss(self,clean:MaterialLatentsV1,condition:Tensor,*,query_xyz:Tensor,
             scene_triplanes:Tensor,generator=None):
        condition=self._condition_memory(condition,query_xyz,scene_triplanes)
        s,a=clean.surface.detach(),clean.articulation.detach()
        e=torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=generator)
        f=torch.randn(a.shape,device=a.device,dtype=a.dtype,generator=generator)
        t=torch.rand((),device=s.device,dtype=s.dtype,generator=generator)
        pred=self._velocity(MaterialLatentsV1((1-t)*e+t*s,(1-t)*f+t*a),t,condition)
        ls=F.mse_loss(pred.surface.float(),(s-e).float())
        la=F.mse_loss(pred.articulation.float(),(a-f).float())
        count=self.count(condition.mean(1))
        lc=F.smooth_l1_loss(count.float(),count.new_tensor(
            [[math.log(s.shape[1]),math.log(a.shape[1])]]).float())
        return dict(loss=ls+la+lc,surface_flow=ls,articulation_flow=la,count=lc)

    @torch.no_grad()
    def generate(self,condition:Tensor,*,query_xyz:Tensor,scene_triplanes:Tensor,
                 steps:int,vertex_count=None,joint_count=None,generator=None):
        condition=self._condition_memory(condition,query_xyz,scene_triplanes)
        if type(steps) is not int or not 1<=steps<=256:
            raise ValueError("MATERIAL_FLOW_STEPS")
        predicted=self.count(condition.mean(1))[0].float()
        if not bool(torch.isfinite(predicted).all()):
            raise ValueError("MATERIAL_FLOW_COUNT_NONFINITE")
        # Fail closed outside trained capacity, not silent clipping.
        if vertex_count is None:
            vertex_count=round(math.exp(float(predicted[0].clamp(max=math.log(self.vertex_cap)+1))))
        if joint_count is None:
            joint_count=round(math.exp(float(predicted[1].clamp(max=math.log(self.joint_cap)+1))))
        if (type(vertex_count) is not int or not 3<=vertex_count<=self.vertex_cap
            or type(joint_count) is not int or not 1<=joint_count<=self.joint_cap):
            raise ValueError("MATERIAL_FLOW_COUNT_BUDGET_HOLD")
        s=torch.randn((1,vertex_count,self.latent),device=condition.device,dtype=condition.dtype,generator=generator)
        a=torch.randn((1,joint_count,self.latent),device=condition.device,dtype=condition.dtype,generator=generator)
        for i in range(steps):
            v=self._velocity(MaterialLatentsV1(s,a),s.new_tensor(i/steps),condition)
            s=s+v.surface/steps
            a=a+v.articulation/steps
        return MaterialLatentsV1(s,a)


class MaterialDomainV1(nn.Module):
    """One native surface codec and one coupled flow, no copied AXIS/MIRA."""
    def __init__(self,*,width,latent_width,heads,pool_tokens,layers,
                 axis_width,axis_surface_tokens,role_count,vertex_cap,joint_cap,plane_channels,
                 record_policy=None,record_code_width=None,record_image_width=None,
                 record_slr_role_names=None,native_only_graph=False,
                 flow_hidden_dim=None,flow_layers=None,flow_heads=None,cell_mixture_components=8,
                 pose_context_layers=0,edit_context_layers=0,structure_modes=0):
        super().__init__()
        self.width=width
        self.latent=latent_width+3
        self.vertex_cap=vertex_cap
        self.joint_cap=joint_cap
        self.role_count=role_count
        self.surface_in=nn.Linear(11,width)
        self.joint_in=nn.Linear(22,width) # xyz, parent offset, root, frame6d, DOF9
        self.role_embedding=nn.Embedding(role_count+1,width)
        self.surface_graph=nn.Linear(2*width,width)
        self.incidence_graph=nn.Linear(width,width,bias=False)
        self.incidence_head=nn.Linear(width,16)
        self.appearance_in=nn.Linear(5,width,bias=False)
        self.appearance_corner=nn.Sequential(nn.Linear(width+4,width),nn.GELU(),nn.Linear(width,width))
        self.appearance_query=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),
            nn.GELU(),nn.Linear(width,5)) # RGB, opacity, residual scale
        self.joint_graph=nn.Linear(3*width,width)
        self.skin_to_surface=nn.Linear(width,width,bias=False)
        self.surface_to_bone=nn.Linear(width+3,width,bias=False)
        if native_only_graph and (record_policy is None or record_policy.coordinate_space!="ANATOMICAL_REFERENCE_V1"):
            raise ValueError("MATERIAL_NATIVE_ONLY_GRAPH_DOMAIN")
        # Preserve historical module construction order, including seed and
        # parameter-order ABI. Native-only configurations omit these modules.
        self.encode_blocks=None if native_only_graph else nn.ModuleList(
            _SetExchange(width,heads,pool_tokens) for _ in range(layers))
        self.surface_code=None if native_only_graph else nn.Sequential(nn.LayerNorm(width),nn.Linear(width,latent_width))
        self.articulation_code=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,latent_width))
        self.surface_decode=None if native_only_graph else nn.Linear(self.latent,width)
        self.articulation_decode=nn.Linear(self.latent,width)
        self.decode_blocks=None if native_only_graph else nn.ModuleList(
            _SetExchange(width,heads,pool_tokens) for _ in range(layers))
        self.xyz_delta=None if native_only_graph else nn.Linear(width,3)
        if self.xyz_delta is not None:
            nn.init.zeros_(self.xyz_delta.weight);nn.init.zeros_(self.xyz_delta.bias)
        self.edge_head=None if native_only_graph else nn.Linear(width,32)
        self.face_head=None if native_only_graph else nn.Linear(width,48)
        self.axis_pool_queries=nn.Parameter(torch.randn(1,axis_surface_tokens,width)/math.sqrt(width))
        self.axis_relay_queries=nn.Parameter(torch.randn(1,pool_tokens,width)/math.sqrt(width))
        self.axis_relay=nn.MultiheadAttention(width,heads,batch_first=True)
        self.axis_pool=nn.MultiheadAttention(width,heads,batch_first=True)
        self.axis_projection=nn.Linear(width,axis_width)
        # Explicit development configuration only. No active unified-model
        # checkpoint or production dispatch selects records before migration.
        if (record_policy is None)!=(record_code_width is None):
            raise ValueError("MATERIAL_RECORD_EXPLICIT_TRIAL_CONFIG")
        self.record_codec=None
        self.record_pointer=None
        self.record_coupler=None
        self.record_pose_bridge=None
        self.record_edit_policy=None
        self.record_bind_relation=None
        self.record_slr=None
        self.record_control_relation=None
        if record_policy is not None:
            if record_policy.coordinate_space=="ANATOMICAL_REFERENCE_V1":
                from .material_bind_relation_v1 import MaterialBindRelationHeadV1
                self.record_bind_relation=MaterialBindRelationHeadV1(width)
                from .material_slr_v1 import MaterialSLRHeadV1
                self.record_slr=MaterialSLRHeadV1(width,**(
                    {} if record_slr_role_names is None else {"role_names":record_slr_role_names}))
                from .material_control_relation_v1 import MaterialControlRelationHeadV1
                self.record_control_relation=MaterialControlRelationHeadV1(axis_width)
            from .material_record_codec_v1 import MaterialRecordCodecV1,MaterialOrientedPointerV1
            self.record_codec=MaterialRecordCodecV1(width=width,code_width=record_code_width,
                                                   heads=heads,policy=record_policy)
            self.record_pointer=MaterialOrientedPointerV1(width)
            from .material_record_exchange_v1 import MaterialRecordArticulationCouplerV1
            self.record_coupler=MaterialRecordArticulationCouplerV1(width,record_code_width,heads,layers)
            from .material_record_pose_v1 import MaterialCanonicalPoseBridgeV1
            self.record_pose_bridge=MaterialCanonicalPoseBridgeV1(width,heads,context_layers=pose_context_layers)
            from .material_record_edit_policy_v1 import MaterialEditPolicyV1
            self.record_edit_policy=MaterialEditPolicyV1(width,heads,context_layers=edit_context_layers)
            from .material_record_flow_v1 import MaterialRecordFlowV1
            self.flow=MaterialRecordFlowV1(width=width,surface_width=record_code_width,
                articulation_width=self.latent,heads=heads,layers=flow_layers or layers,policy=record_policy,
                record_cap=vertex_cap,joint_cap=joint_cap,velocity_width=flow_hidden_dim,
                velocity_heads=flow_heads,cell_mixture_components=cell_mixture_components,
                structure_modes=structure_modes)
            from .material_record_condition_v1 import MaterialRecordConditionerV1
            self.flow.conditioner=MaterialRecordConditionerV1(width=width,
                image_width=width if record_image_width is None else record_image_width,
                plane_channels=plane_channels)
            if record_policy.coordinate_space=="ANATOMICAL_REFERENCE_V1":
                from .material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameHeadV1
                self.flow.observation_frame=ObservationAnatomicalFrameHeadV1(width)
        else:
            self.flow=MaterialJointFlowV1(width=width,latent=self.latent,heads=heads,
                slots=pool_tokens,layers=layers,vertex_cap=vertex_cap,joint_cap=joint_cap,
                plane_channels=plane_channels)

    def record_flow_memory_v1(self,state,proposal,*,return_frame=False,max_tokens=524288,live_h=False):
        """Same observation-only conditioning owner for training and generation."""
        from .contracts import RSSvNextSceneState
        from .material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
        from models.iris.vnext.coordinate_contract_v1 import triplane_addressed_scene_tokens_v1
        if self.record_codec is None or type(proposal) is not MaterialShapeProposalV1:
            raise ValueError("MATERIAL_RECORD_PROPOSAL_REQUIRED")
        if (not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
            or state.observed_rgba.shape[0]!=1 or not state.observed_rgba.shape[1]
            or proposal.source_rgba_sha256!=tensor_pin_v1(state.observed_rgba[:,0])):
            raise ValueError("MATERIAL_RECORD_PROPOSAL_SOURCE_DRIFT")
        # V8 consumes one uncalibrated original and six generated priors.
        # The legacy record branch retains its historical multi-view ABI.
        if self.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1":
            if (state.observed_rgba.shape[:3]!=(1,1,4)
                    or state.observed_image_tokens.ndim!=4
                    or state.observed_image_tokens.shape[:2]!=(1,1)
                    or state.camera_features is not None
                    or state.generated_view_count!=6
                    or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
                    or state.source_view_authority!=("SOURCE_OBSERVED_UNCALIBRATED_0",)
                    or state.source_camera_authority!="UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"):
                raise ValueError("MATERIAL_RECORD_V8_SINGLE_OBSERVATION_REQUIRED")
        if (type(live_h) is not bool or (live_h and (
                self.record_codec.policy.coordinate_space!="ANATOMICAL_REFERENCE_V1"
                or not self.flow.training or not torch.is_grad_enabled()
                or not state.scene_triplanes.requires_grad or not state.local_features.requires_grad
                or state.observed_image_tokens.requires_grad or state.query_xyz.requires_grad))):
            raise ValueError("MATERIAL_RECORD_LIVE_H_DOMAIN")
        planes=state.scene_triplanes
        if (planes.ndim!=5 or planes.shape[:3]!=(1,3,self.flow.conditioner.plane_channels)
            or min(planes.shape[-2:])<1 or max(planes.shape[-2:])>128
            or (planes.requires_grad and not live_h) or not planes.is_floating_point()
            or not bool(torch.isfinite(planes).all())):
            raise ValueError("MATERIAL_RECORD_CONDITION_PLANE_DOMAIN")
        tokens=triplane_addressed_scene_tokens_v1(planes.to(
            torch.float64 if planes.dtype==torch.float64 else torch.float32))
        args=(state.observed_image_tokens,state.local_features,state.query_xyz,tokens,proposal)
        base=self.flow.conditioner(*args,max_tokens=max_tokens,live_h=live_h)
        if self.record_codec.policy.coordinate_space=="SOURCE_BIND_V1":
            if return_frame:
                raise ValueError("MATERIAL_LEGACY_NO_ANATOMICAL_FRAME")
            return base
        frame,token=self.flow.observation_frame(base)
        originals=state.observed_image_tokens.shape[1]*state.observed_image_tokens.shape[2]
        if 2*base.shape[1]-originals+1>max_tokens:
            raise ValueError("MATERIAL_CANONICAL_DUAL_BANK_BUDGET_HOLD")
        aligned=self.flow.conditioner(*args,max_tokens=max_tokens,anatomical_frame=frame,live_h=live_h)
        # Raw grid and original image tokens survive even a bad frame estimate.
        memory=torch.cat((base,aligned[:,originals:]+self.flow.observation_frame.aligned_type,token),dim=1)
        if not bool(torch.isfinite(memory).all()):
            raise ValueError("MATERIAL_CANONICAL_DUAL_BANK_NONFINITE")
        return (memory,frame) if return_frame else memory

    @staticmethod
    def native_record_targets_v1(witness, *, policy, canonical_xyz=None):
        """Same raw faces; explicit learning coordinate, never a decoder input."""
        from .material_record_address_v1 import native_material_record_targets_v1
        if (canonical_xyz is not None) != (policy.coordinate_space == "ANATOMICAL_REFERENCE_V1"):
            raise ValueError("MATERIAL_RECORD_COORDINATE_AUTHORITY")
        xyz = witness.vertices if canonical_xyz is None else canonical_xyz
        if xyz.shape != witness.vertices.shape or xyz.device != witness.vertices.device:
            raise ValueError("MATERIAL_RECORD_COORDINATE_DOMAIN")
        return native_material_record_targets_v1(xyz, witness.faces, policy=policy)

    def encode_native(self,*,witness,skin:Tensor,joint_xyz:Tensor,
                      parents:Tensor,role_ids:Tensor,frames:Tensor,dof:Tensor,
                      appearance=None)->MaterialLatentsV1:
        if self.record_codec is not None:
            raise ValueError("MATERIAL_RECORD_LEGACY_CODEC_DISABLED")
        v,joint_xyz,s,a=self._encode_native_features(witness=witness,skin=skin,
            joint_xyz=joint_xyz,parents=parents,role_ids=role_ids,frames=frames,dof=dof,
            appearance=appearance)
        return MaterialLatentsV1(torch.cat((v[None],self.surface_code(s)),dim=-1),
                                torch.cat((joint_xyz[None],self.articulation_code(a)),dim=-1))

    def encode_native_records_v1(self,*,witness,canonical=None,canonical_authority=None,**kwargs):
        """Existing record encoder with explicit, receipt-bound canonical evaluation.

        Canonical mode preserves bind relation in the same latent. Image flow
        and product dispatch remain held until their coordinate migration.
        """
        if self.record_codec is None:
            raise ValueError("MATERIAL_RECORD_TRIAL_NOT_CONFIGURED")
        policy=self.record_codec.policy
        if (canonical is not None) != (policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"):
            raise ValueError("MATERIAL_RECORD_COORDINATE_AUTHORITY")
        xyz=None
        bind_context=None
        if canonical is not None:
            from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
            if not isinstance(canonical,NativeCanonicalRecordGeometryV1) or canonical_authority is None:
                raise ValueError("MATERIAL_RECORD_CANONICAL_RECEIPT_REQUIRED")
            xyz,joints,frames=canonical.admit(witness,kwargs["skin"],**canonical_authority)
            kwargs=dict(kwargs,joint_xyz=joints,frames=frames)
            b,bj,br=canonical.bind_evaluation(witness,kwargs["skin"],**canonical_authority)
            bind_context=self.record_bind_relation.encode_context(xyz,joints,b,bj,br)
        elif canonical_authority is not None:
            raise ValueError("MATERIAL_RECORD_FOREIGN_CANONICAL_AUTHORITY")
        return self._encode_record_payload_v1(witness=witness,xyz=xyz,bind_context=bind_context,**kwargs)

    def encode_native_trs_record_candidate_v1(self, *, record, payload, role_ids,
            frames, dof, appearance=None,frame_known_mask=None,
            appearance_binding_evidence=None):
        """Diagnostic same-owner encoding of the verified native chart record.

        Anatomical/semantic frame evidence is supplied separately; never
        derive it by polar-projecting a mechanically sheared world matrix.
        No existing trainer/flow receipt is granted by this entry point.
        With explicit appearance_binding_evidence, replay the external candidate
        binding before encoding and return (latent, topology, verified_binding).
        The legacy two-result geometry-only path is unchanged.
        """
        from tools.truth_foundry.native_trs_record_v1 import NativeTRSRecordV1
        from .material_bind_relation_v1 import basis6d_v1
        if (type(record) is not NativeTRSRecordV1 or type(payload) is not dict
                or payload.get("teacher_admission") is not False
                or payload.get("binder_sha256")!=record.candidate_sha256
                or payload.get("source_candidate_sha256")!=record.source_candidate_sha256
                or self.record_codec is None or self.record_bind_relation is None
                or self.record_codec.policy.coordinate_space!="ANATOMICAL_REFERENCE_V1"):
            raise ValueError("MATERIAL_NATIVE_TRS_ENCODER_CANDIDATE_DOMAIN")
        from .native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1,NativeFaceLayerSamplesV1
        w=payload["witness"];skin=payload["skin"]
        from tools.truth_foundry.native_actor_trs_payload_candidate_v1 import resolve_native_trs_candidate_targets_v1
        t,actor_domain=resolve_native_trs_candidate_targets_v1(record,payload)
        geometry_candidate=type(w) is NativeFaceGeometryCandidateV1
        verified_appearance=None
        if appearance_binding_evidence is not None:
            if (not geometry_candidate or appearance is not None or type(appearance_binding_evidence) is not dict
                    or set(appearance_binding_evidence) not in (
                        {"raw_candidate","structural_identity","expected_structural_binding_sha256",
                         "measurement_receipt","measurement_samples","expected_evidence_sha256","identity","expected_binding_sha256"},
                        {"raw_candidate","structural_identity","expected_structural_binding_sha256",
                         "retained_scoped_samples","expected_evidence_sha256","identity","expected_binding_sha256"})):
                raise ValueError("MATERIAL_NATIVE_TRS_APPEARANCE_BINDING_DOMAIN")
            from tools.truth_foundry.native_trs_appearance_binding_candidate_v1 import verify_native_trs_appearance_binding_candidate_v1
            evidence=dict(appearance_binding_evidence)
            raw=evidence.pop("raw_candidate")
            verified_appearance=verify_native_trs_appearance_binding_candidate_v1(
                raw,record,payload,policy=self.record_codec.policy,**evidence)
            appearance=verified_appearance["base_target"]
        if geometry_candidate:
            from tools.truth_foundry.native_carrier_review_v1 import raw_face_components_v1
            components=(raw_face_components_v1(record.arrays["faces"],len(record.arrays["bind_vertices"]))
                        if actor_domain is None else actor_domain["face_component_ids"])
            if (w.source_candidate_sha256!=record.source_candidate_sha256
                    or (appearance is not None and verified_appearance is None)
                    or not torch.equal(w.face_component_ids,torch.as_tensor(components,device=w.vertices.device))):
                raise ValueError("MATERIAL_NATIVE_TRS_GEOMETRY_CANDIDATE_DRIFT")
            w.replay_geometry_v1()
        elif isinstance(w,NativeFaceLayerSamplesV1):
            w.replay()
        else:
            raise ValueError("MATERIAL_NATIVE_TRS_ENCODER_WITNESS_TYPE")
        if (w.source_asset_sha256!=record.source_asset_sha256
                or not torch.equal(w.faces,t["faces"])
                or not torch.equal(w.vertices,t["bind_xyz"].to(w.vertices))
                or not torch.equal(skin,t["skin"].to(skin))
                or tuple(payload["graph"]["axis_nodes"])!=record.node_ids
                or tuple(payload["graph"]["axis_parents"])!=record.parents):
            raise ValueError("MATERIAL_NATIVE_TRS_ENCODER_ADDRESS_DRIFT")
        j=len(record.parents)
        if (frames.shape!=(j,6) or frames.device!=w.vertices.device
                or not frames.is_floating_point() or not bool(torch.isfinite(frames).all())):
            raise ValueError("MATERIAL_NATIVE_TRS_SEMANTIC_FRAME_REQUIRED")
        if frame_known_mask is not None:
            if (not isinstance(frame_known_mask,Tensor) or frame_known_mask.dtype!=torch.bool
                    or frame_known_mask.shape!=(j,) or frame_known_mask.device!=frames.device
                    or bool((frames[~frame_known_mask]!=0).any())):
                raise ValueError("MATERIAL_NATIVE_TRS_UNKNOWN_FRAME_DOMAIN")
            checked_frames=frames[frame_known_mask]
        else:
            checked_frames=frames
        if len(checked_frames):
            basis=basis6d_v1(checked_frames.double())
            eye=torch.eye(3,dtype=basis.dtype,device=basis.device).expand_as(basis)
            if not torch.allclose(basis.transpose(-1,-2)@basis,eye,atol=1e-5,rtol=0):
                raise ValueError("MATERIAL_NATIVE_TRS_SEMANTIC_FRAME_HOLD")
        xyz=t["reference_xyz"].to(w.vertices)
        joints=t["reference_joints"].to(w.vertices)
        pose={k:v.to(w.vertices) for k,v in t["reference_pose"].items()}
        ctx=self.record_bind_relation.encode_native_context(xyz,joints,w.vertices,
            t["bind_parameters"].to(w.vertices),reference_pose=pose)
        encoded=self._encode_record_payload_v1(witness=w,xyz=xyz,bind_context=ctx,
            skin=skin,joint_xyz=joints,parents=torch.tensor(record.parents,device=xyz.device),
            role_ids=role_ids,frames=frames,dof=dof,appearance=appearance,
            geometry_candidate=geometry_candidate)
        return (*encoded,verified_appearance) if verified_appearance is not None else encoded

    def _encode_record_payload_v1(self,*,witness,xyz,bind_context,capture_prepared=False,**kwargs):
        """Shared tensor execution, after authority check in public encoder.
        Diagnostic may relabel an already admitted payload in memory; it
        cannot mint a source receipt or enter the trainer through this owner.
        """
        policy=self.record_codec.policy
        _,joint_xyz,s,a=self._encode_native_features(witness=witness,exchange_vertices=False,
                                                    canonical_xyz=xyz,bind_context=bind_context,**kwargs)
        targets=self.native_record_targets_v1(witness,policy=policy,canonical_xyz=xyz)
        v=witness.vertices if xyz is None else xyz
        z=self._encode_prepared_record_payload_v1(v,s[0],joint_xyz,a[0],targets)
        if capture_prepared:
            if torch.is_grad_enabled():
                raise ValueError("MATERIAL_RECORD_PREPARED_CAPTURE_FROZEN")
            return z,targets,dict(vertices=v,surface_features=s[0],
                joint_xyz=joint_xyz,joint_features=a[0])
        return z,targets

    def _encode_prepared_record_payload_v1(self,vertices,surface_features,joint_xyz,joint_features,targets):
        """Same live record and coupled articulation owners after frozen inputs.

        Internal training/diagnostic seam, not a second encoder or a teacher
        authority. V150 caches inputs BEFORE record encode and coupler.
        """
        z=self.record_codec.encode(vertices.detach(),surface_features,targets)
        return self.record_coupler.encode(self.record_codec,z,joint_xyz,joint_features,
                                          self.articulation_code)

    def decode_native_records_v1(self,latent):
        """Only D,Z enter decoding. Native addresses/counts/faces are not memory."""
        if self.record_codec is None:
            raise ValueError("MATERIAL_RECORD_TRIAL_NOT_CONFIGURED")
        return self.record_coupler.decode(self.record_codec,latent,self.articulation_decode)

    def record_proposal_features_v1(self,state,proposal,iris):
        """Initial A-space H/G read, before any inferred skin is available."""
        if self.record_pose_bridge is None:
            raise ValueError("MATERIAL_RECORD_TRIAL_NOT_CONFIGURED")
        from .material_record_condition_v1 import tensor_pin_v1
        if proposal.source_rgba_sha256!=tensor_pin_v1(state.observed_rgba[:,0]):
            raise ValueError("MATERIAL_RECORD_PROPOSAL_SOURCE_DRIFT")
        _,a=proposal.validate()
        h=iris.query(state.scene_triplanes,a[None].to(state.local_features))["H"][0]
        return self.record_pose_bridge.read_a(proposal,a,h,
            coverage_gated=self.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1")

    def prepare_record_edit_v1(self,latent,proposal,proposal_features,plan,*,
            predicted_skin=None,predicted_pivots=None,parents=None,condition_memory=None,
            material_joint_order=None,delta_a=None,max_faces,observation_frame=None):
        """Shared decoder + pose bridge before ADD. Predicted mechanics inputs
        come from the shared generated AXIS/MIRA bootstrap on the new path.
        No external A coordinate override on this owner.
        """
        from dataclasses import replace
        from .material_record_edit_v1 import MaterialEditPlanV1,prepare_material_edit_v1
        if type(plan) is not MaterialEditPlanV1:
            raise ValueError("MATERIAL_EDIT_TYPED_INPUT_REQUIRED")
        opened,ah=self.decode_native_records_v1(latent)
        a=None
        canonical=self.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
        if canonical != (observation_frame is not None):
            raise ValueError("MATERIAL_EDIT_COORDINATE_AUTHORITY")
        if canonical:
            if any(x is not None for x in (predicted_skin,predicted_pivots,parents,condition_memory,material_joint_order)):
                raise ValueError("MATERIAL_EDIT_CANONICAL_FOREIGN_BIND_PAYLOAD")
            if plan.add_records:
                from .material_record_pose_v1 import fuse_selected_canonical_records_v1
                opened,a,_=fuse_selected_canonical_records_v1(self.record_pose_bridge,
                    proposal,opened,plan.add_records,observation_frame)
        elif plan.add_records:
            if any(x is None for x in (predicted_skin,predicted_pivots,parents,condition_memory,material_joint_order)):
                raise ValueError("MATERIAL_EDIT_ADD_PREDICTED_MECHANICS_REQUIRED")
            from .material_record_joint_order_v1 import emitted_articulation_rows_v1
            realized=opened.realize()
            emitted=emitted_articulation_rows_v1(ah,material_joint_order)
            matrices=self.record_pose_bridge.matrices(emitted,condition_memory,predicted_pivots,parents)
            a,h,_=self.record_pose_bridge.transport(proposal,realized.xyz,realized.features,predicted_skin,matrices)
            valid=torch.arange(opened.count_logits.shape[1],device=h.device)[None]<realized.offsets.diff()[:,None]
            # Feature transport modifies only the free-opened slots. Counts
            # and original bind coordinates remain decoder outputs.
            features=opened.features.clone()
            features[valid]=h
            opened=replace(opened,features=features)
        elif any(x is not None for x in (predicted_skin,predicted_pivots,parents,condition_memory,material_joint_order)):
            raise ValueError("MATERIAL_EDIT_UNUSED_ADD_PAYLOAD")
        surface=prepare_material_edit_v1(proposal,proposal_features,plan,
            opened=opened if plan.add_records else None,predicted_a_xyz=a,
            delta_a=delta_a,record_capacity=self.record_codec.policy.max_vertices,
            max_vertices=self.vertex_cap,max_faces=max_faces,observation_frame=observation_frame)
        return surface,ah

    def apply_record_add_faces_v1(self,surface,selected,**budgets):
        from .material_record_edit_v1 import apply_material_add_faces_v1
        if self.record_codec is None:
            raise ValueError("MATERIAL_RECORD_TRIAL_NOT_CONFIGURED")
        return apply_material_add_faces_v1(surface,self.record_pointer,selected,**budgets)

    def record_edit_decision_v1(self,latent,proposal,proposal_features,condition_memory,choices,*,
            max_choices,max_delta,max_faces,max_candidate_faces,max_steps_per_owner,
            predicted_skin=None,predicted_pivots=None,parents=None,material_joint_order=None,
            evaluate=None,cost_weights=None,observation_frame=None):
        """Shared research execution for training and inference choice scoring.

        The model-level edit objective supplies the actual generated AXIS/MIRA
        rerun. This lower-level research method cannot mint qualification.
        All candidate plans are proposed in actor-local addresses.
        """
        if self.record_edit_policy is None:
            raise ValueError("MATERIAL_RECORD_TRIAL_NOT_CONFIGURED")
        def realize(choice,delta):
            mechanics=dict(predicted_skin=predicted_skin,predicted_pivots=predicted_pivots,
                parents=parents,condition_memory=condition_memory,
                material_joint_order=material_joint_order) if choice.plan.add_records and observation_frame is None else {}
            surface,_=self.prepare_record_edit_v1(latent,proposal,proposal_features,choice.plan,
                delta_a=delta,max_faces=max_faces,observation_frame=observation_frame,**mechanics)
            return self.apply_record_add_faces_v1(surface,choice.add_faces,
                max_candidate_faces=max_candidate_faces,max_steps_per_owner=max_steps_per_owner,
                max_faces=max_faces)
        kw=dict(choices=choices,features=proposal_features,faces=proposal.faces,
            memory=condition_memory,realize=realize,max_choices=max_choices,max_delta=max_delta)
        if evaluate is None:
            if cost_weights is not None:
                raise ValueError("MATERIAL_EDIT_EVALUATOR_REQUIRED")
            logits,surfaces=self.record_edit_policy.alternatives(**kw)
            return logits,surfaces
        return self.record_edit_policy.objective(evaluate=evaluate,cost_weights=cost_weights,**kw)

    def native_record_objective_v1(self,latent,targets,witness,*,negative_budget,seed,
                                   canonical=None,canonical_authority=None,skin=None):
        """Teacher forcing is explicit: compare counts/faces, serialize decoded rows
        to raw native loss addresses for existing AXIS/MIRA objectives. The inverse
        is within the same actor, never a generated-to-native correspondence.
        """
        opened,ah=self.decode_native_records_v1(latent)
        xyz=witness.vertices
        if (canonical is not None) != (targets.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"):
            raise ValueError("MATERIAL_RECORD_COORDINATE_AUTHORITY")
        if canonical is not None:
            from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
            if not isinstance(canonical,NativeCanonicalRecordGeometryV1) or canonical_authority is None or skin is None:
                raise ValueError("MATERIAL_RECORD_CANONICAL_RECEIPT_REQUIRED")
            xyz,_,_=canonical.admit(witness,skin,**canonical_authority)
            expected=self.native_record_targets_v1(witness,policy=targets.policy,canonical_xyz=xyz)
            if any(not torch.equal(getattr(targets,k),getattr(expected,k))
                   for k in ("record_cells","record_offsets","raw_vertex_ids","raw_to_flat",
                             "face_addresses","face_corner_ids","owner_offsets","cross_record")):
                raise ValueError("MATERIAL_RECORD_CANONICAL_TARGET_DRIFT")
        return self._native_record_loss_from_opened_v1(opened,ah,targets,witness,xyz,
            negative_budget=negative_budget,seed=seed)

    def _native_record_loss_from_opened_v1(self,opened,ah,targets,witness,xyz,*,negative_budget,seed):
        """Shared reconstruction owner; caller verifies coordinate authority."""
        canonical_xyz=xyz if targets.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1" else None
        expected=self.native_record_targets_v1(witness,policy=targets.policy,canonical_xyz=canonical_xyz)
        if any(not torch.equal(getattr(targets,k),getattr(expected,k))
                for k in ("record_cells","record_offsets","raw_vertex_ids","raw_to_flat",
                          "face_addresses","face_corner_ids","owner_offsets","cross_record")):
            raise ValueError("MATERIAL_RECORD_TARGET_DRIFT")
        terms=self.record_codec.native_loss(opened,xyz,targets)
        terms["record_count"]=terms.pop("count")
        realized=opened.realize(targets.counts)
        for name,value in self.record_pointer.native_loss(realized,targets).items():
            terms["record_"+name]=value
        out=self.native_record_mechanics_view_v1(realized,ah,targets)
        if witness.incidence_vertex_representatives is not None:
            from .material_incidence_v1 import native_incidence_relation_loss_v1
            terms["incidence_relation"]=native_incidence_relation_loss_v1(
                out.incidence_embedding,witness,negative_budget=negative_budget,seed=seed)["loss"]
        return out,terms

    def record_mechanics_view_v1(self,xyz,sh,ah):
        """Same material feature owner for native and generated addresses."""
        if (xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3
                or not xyz.shape[1] or sh.shape!=(1,xyz.shape[1],self.width)
                or ah.ndim!=3 or ah.shape[0]!=1 or not ah.shape[1] or ah.shape[-1]!=self.width
                or not bool(torch.isfinite(xyz).all() and torch.isfinite(sh).all() and torch.isfinite(ah).all())):
            raise ValueError("MATERIAL_RECORD_MECHANICS_VIEW_DOMAIN")
        relay=self.axis_relay(self.axis_relay_queries,sh,sh,need_weights=False)[0]
        mem=self.axis_projection(self.axis_pool(self.axis_pool_queries,relay,relay,need_weights=False)[0])
        return MaterialRecordMechanicsViewV1(xyz,sh,ah,mem,self.incidence_head(sh)[0])

    def native_record_mechanics_view_v1(self,realized,ah,targets):
        """Same-actor loss serialization; no source address enters generation."""
        if not torch.equal(realized.offsets,targets.record_offsets):
            raise ValueError("MATERIAL_RECORD_MECHANICS_ADDRESS_DRIFT")
        return self.record_mechanics_view_v1(realized.xyz[targets.raw_to_flat][None],
            realized.features[targets.raw_to_flat][None],ah)

    @torch.no_grad()
    def native_record_stationary_view_v1(self,latent,targets,witness,*,max_faces,
            max_steps_per_owner,max_position_error,canonical=None,
            canonical_authority=None,skin=None):
        """Require actual predicted count/topology before native FSQ fitting.
        
        Native face order is reused by existing face-addressed objectives only
        AFTER equality of the oriented face multiset has been established.
        """
        from .material_record_replay_v1 import replay_material_records_v1,require_native_record_topology_v1
        if (type(max_position_error) not in (float,int) or not math.isfinite(max_position_error)
                or max_position_error<0):
            raise ValueError("MATERIAL_RECORD_STATIONARY_POSITION_THRESHOLD")
        opened,ah=self.decode_native_records_v1(latent)
        replay=replay_material_records_v1(opened,self.record_pointer,max_faces=max_faces,
            max_steps_per_owner=max_steps_per_owner,max_vertices=self.vertex_cap)
        require_native_record_topology_v1(replay,targets)
        # Predicted count (no teacher override), exact same serialized candidate slots.
        out=self.native_record_mechanics_view_v1(opened.realize(),ah,targets)
        xyz=witness.vertices
        if (canonical is not None)!=(targets.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"):
            raise ValueError("MATERIAL_RECORD_COORDINATE_AUTHORITY")
        if canonical is not None:
            from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
            if not isinstance(canonical,NativeCanonicalRecordGeometryV1) or canonical_authority is None or skin is None:
                raise ValueError("MATERIAL_RECORD_CANONICAL_RECEIPT_REQUIRED")
            xyz,_,_=canonical.admit(witness,skin,**canonical_authority)
            expected=self.native_record_targets_v1(witness,policy=targets.policy,canonical_xyz=xyz)
            if any(not torch.equal(getattr(targets,k),getattr(expected,k))
                   for k in ("record_cells","record_offsets","raw_vertex_ids","raw_to_flat",
                             "face_addresses","face_corner_ids","owner_offsets","cross_record")):
                raise ValueError("MATERIAL_RECORD_CANONICAL_TARGET_DRIFT")
        error=(out.xyz[0].double()-xyz.detach().double()).norm(dim=-1).max()
        if not bool(error<=float(max_position_error)):
            raise ValueError("MATERIAL_RECORD_STATIONARY_POSITION_HOLD")
        return out,error

    def _encode_native_features(self,*,witness,skin:Tensor,joint_xyz:Tensor,
                      parents:Tensor,role_ids:Tensor,frames:Tensor,dof:Tensor,
                      appearance=None,exchange_vertices=True,canonical_xyz=None,bind_context=None,geometry_candidate=False,generated_candidate=False):
        v=(witness.vertices if canonical_xyz is None else canonical_xyz).detach()
        native_skin=skin.detach()
        f=witness.faces
        n,j=len(v),len(joint_xyz)
        if (not 3<=n<=self.vertex_cap or not 1<=j<=self.joint_cap
            or skin.shape!=(n,j) or parents.shape!=(j,) or role_ids.shape!=(j,)
            or frames.shape!=(j,6) or dof.shape!=(j,9)
            or parents.dtype!=torch.long or role_ids.dtype!=torch.long
            or bool(((parents< -1)|(parents>=j)).any())
            or bool((parents==torch.arange(j,device=parents.device)).any())
            or bool(((role_ids< -1)|(role_ids>=self.role_count)).any())):
            raise ValueError("MATERIAL_NATIVE_ENCODER_DOMAIN")
        # V8 canonical records share AXIS's deform-forest policy. Legacy
        # material profiles retain their single-root contract. Do not impose
        # causal parent-before-child order on permutation-equivariant encoding.
        allow_forest=(self.record_codec is not None and
                      self.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1")
        _require_native_parent_forest_v1(parents,allow_forest=allow_forest)
        dtype=self.surface_in.weight.dtype
        v=v.to(dtype)
        joint_xyz=joint_xyz.detach().to(dtype)
        skin=skin.detach().to(dtype)
        roots=parents<0
        relative=(joint_xyz-joint_xyz[parents.clamp_min(0)])*(~roots)[:,None]
        a=self.joint_in(torch.cat((joint_xyz,relative,roots[:,None].to(dtype),
                                  frames.detach().to(dtype),dof.detach().to(dtype)),dim=-1))[None]
        a=a+self.role_embedding(role_ids+1)[None]
        if bind_context is not None:
            a=a+bind_context[1][None]
        children=torch.where(~roots)[0]
        e=torch.stack((parents[children],children),dim=-1)
        a=a+self.joint_graph(torch.cat((a,_mean_messages(a,e,directed=True),
                                      _mean_messages(a,e.flip(-1),directed=True)),dim=-1))
        incidence_xyz=witness.vertices if canonical_xyz is None else canonical_xyz
        incidence,_=iris_surface_incidence_v1(incidence_xyz.detach()[None].float(),f)
        s=self.surface_in(torch.cat((v[None],incidence.to(dtype)),dim=-1))
        if bind_context is not None:
            s=s+bind_context[0][None]
        edges=witness.explicit_topology_targets_v1()["raw_edges"]
        s=s+self.surface_graph(torch.cat((s,_mean_messages(s,edges)),dim=-1))
        if appearance is not None:
            from .native_material_appearance_v1 import native_material_appearance_context_v1
            context=native_material_appearance_context_v1(witness,appearance)
            s=s+self.appearance_in(context.to(dtype))[None]
        # Optional independently reviewed quotient context. Missing maps
        # supply no identity labels or ordinal embedding. Raw rows survive.
        rep=witness.incidence_vertex_representatives
        if rep is not None:
            witness.incidence_faces()
            total=torch.zeros_like(s).index_add(1,rep,s)
            count=s.new_zeros(n).index_add(0,rep,s.new_ones(n))
            local=count[rep]
            pooled=total[:,rep]/local.clamp_min(1)[None,:,None]
            s=s+self.incidence_graph(pooled)*(local>1)[None,:,None]
        s=s+self.skin_to_surface((skin@a[0])[None])
        # Exact native P1 x P1 integral, no vertex ordinal or nearest transfer.
        pooled=native_bone_surface_pool_v1(witness=witness,vertex_features=s[0],
            vertex_weights=native_skin,centroid_xyz=canonical_xyz,geometry_candidate=geometry_candidate,
            generated_candidate=generated_candidate)
        a=a+self.surface_to_bone(torch.cat((pooled["feature"],pooled["centroid"]),dim=-1).to(dtype))[None]
        if exchange_vertices:
            if self.encode_blocks is None:
                raise ValueError("MATERIAL_LEGACY_VERTEX_CODEC_RETIRED")
            for block in self.encode_blocks:
                s,a=block(s,a)
        return v,joint_xyz,s,a

    def decode(self,z:MaterialLatentsV1)->MaterialDecodeV1:
        if self.record_codec is not None:
            raise ValueError("MATERIAL_RECORD_LEGACY_CODEC_DISABLED")
        s,a=z.surface,z.articulation
        if (s.ndim!=3 or a.ndim!=3 or s.shape[0]!=1 or a.shape[0]!=1
            or s.shape[-1]!=self.latent or a.shape[-1]!=self.latent
            or not 3<=s.shape[1]<=self.vertex_cap or not 1<=a.shape[1]<=self.joint_cap
            or not bool(torch.isfinite(s).all()) or not bool(torch.isfinite(a).all())):
            raise ValueError("MATERIAL_DECODER_DOMAIN")
        sh,ah=self.surface_decode(s),self.articulation_decode(a)
        for block in self.decode_blocks:
            sh,ah=block(sh,ah)
        xyz=s[...,:3]+.05*torch.tanh(self.xyz_delta(sh))
        relay=self.axis_relay(self.axis_relay_queries,sh,sh,need_weights=False)[0]
        mem=self.axis_projection(self.axis_pool(self.axis_pool_queries,relay,relay,need_weights=False)[0])
        return MaterialDecodeV1(xyz,sh,ah,self.edge_head(sh)[0],
                               self.face_head(sh).reshape(1,s.shape[1],3,16),mem,
                               self.incidence_head(sh)[0])

    def query_appearance(self,surface_h:Tensor,xyz:Tensor,tri:Tensor,bary:Tensor)->Tensor:
        """Material-addressed query, invariant to joint corner/bary reorder.

        Relative corner geometry and decoded material features distinguish
        coincident raw sheets; no vertex ordinals or source UV at inference.
        """
        n=surface_h.shape[1]
        if (surface_h.shape!=(1,n,self.width) or xyz.shape!=(1,n,3)
            or tri.ndim!=2 or tri.shape[-1]!=3 or tri.dtype!=torch.long
            or bary.shape!=tri.shape or not len(tri)
            or int(tri.min())<0 or int(tri.max())>=n
            or any(t.device!=surface_h.device for t in (xyz,tri,bary))
            or not bool(torch.isfinite(bary).all())
            or bool((bary< -1.e-6).any())
            or not bool(((bary.float().sum(-1)-1.).abs()<1.e-5).all())):
            raise ValueError("MATERIAL_APPEARANCE_QUERY_DOMAIN")
        corners=xyz[0,tri].float()
        b=bary.float()
        point=(corners*b[...,None]).sum(1,keepdim=True)
        features=surface_h[0,tri]
        context=torch.cat((features,b[...,None].to(features.dtype),
                           (corners-point).to(features.dtype)),-1)
        pooled=self.appearance_corner(context).mean(1)
        return self.appearance_query(pooled)

    def topology_loss(self,out:MaterialDecodeV1,witness,*,negative_budget:int,seed:int,max_wedges:int):
        edges=witness.explicit_topology_targets_v1()["raw_edges"]
        el=balanced_sampled_explicit_edge_loss_v1(out.edge_embedding,edges,
            negative_budget=negative_budget,seed=seed,native_xyz=witness.vertices)
        tri,target=oriented_triangle_targets_v1(witness.faces,edges,len(witness.vertices),
            max_wedges=max_wedges)
        tri,target=augment_oriented_triangle_targets_v1(tri,target,edges,len(witness.vertices),
            negative_budget=min(negative_budget,262144),seed=seed)
        fl=directed_face_loss_v1(out.face_embedding,tri,target)
        losses=dict(position=F.mse_loss(out.xyz.float(),witness.vertices[None].float()),
                    edge=el["loss"],face=fl)
        if witness.incidence_vertex_representatives is not None:
            from .material_incidence_v1 import native_incidence_relation_loss_v1
            if out.incidence_embedding is None:
                raise ValueError("MATERIAL_INCIDENCE_EMBEDDING_REQUIRED")
            relation=native_incidence_relation_loss_v1(out.incidence_embedding,witness,
                negative_budget=negative_budget,seed=seed)
            losses["incidence_relation"]=relation["loss"]
        return losses

    @torch.no_grad()
    def assemble(self,out:MaterialDecodeV1,*,max_candidates:int,max_wedges:int):
        return assemble_material_surface_v1(out.xyz,out.edge_embedding,out.face_embedding,
            max_candidates=max_candidates,max_wedges=max_wedges)


MATERIAL_MESH_ABI_V1="EXPLICIT_MATERIAL_MESH_V1"
MATERIAL_MESH_AUTHORITY_V1="EXPLICIT_MATERIAL_DECODED_TOPOLOGY"


@torch.no_grad()
def assemble_material_surface_v1(xyz:Tensor,edge_embedding:Tensor,face_embedding:Tensor,
        *,max_candidates:int,max_wedges:int)->Tensor:
    """The sole deterministic material hard decoder, also used by Compiler.

    CPU FP64 scores remove device-dependent FP32 face decisions from the
    serialized discrete topology contract. No checkpoint inference occurs
    in Compiler; the exact model-produced edge and face embeddings are replayed.
    """
    n=xyz.shape[1] if xyz.ndim==3 else 0
    if (xyz.shape!=(1,n,3) or n<3 or edge_embedding.ndim!=2
        or edge_embedding.shape[0]!=n or face_embedding.shape!=(1,n,3,16)
        or any(not q.is_floating_point() or not bool(torch.isfinite(q).all())
               for q in (xyz,edge_embedding,face_embedding))
        or any(q.device!=xyz.device for q in (edge_embedding,face_embedding))
        or type(max_candidates) is not int or not 1<=max_candidates<=2_000_000
        or type(max_wedges) is not int or not 1<=max_wedges<=2_000_000):
        raise ValueError("MATERIAL_HARD_DECODER_DOMAIN")
    if bool((xyz.abs()>1.00001).any()):
        raise ValueError("MATERIAL_DECODED_FRAME_HOLD")
    cpu_edge=edge_embedding.detach().double().cpu()
    cpu_face=face_embedding.detach().double().cpu()
    edges=bounded_explicit_edge_inference_v1(cpu_edge,max_candidates=max_candidates,regional_fallback=True)
    tri=oriented_triangle_candidates_v1(edges,n,max_wedges=max_wedges)
    if not len(tri):
        raise ValueError("MATERIAL_NO_TRIANGLE_HOLD")
    labels=torch.cat([directed_face_logits_v1(cpu_face,x).argmax(-1) for x in tri.split(8192)])
    f=tri[labels>0].clone()
    if not len(f):
        raise ValueError("MATERIAL_EMPTY_FACE_HOLD")
    odd=labels[labels>0]==2
    f[odd]=f[odd][:,[0,2,1]]
    if torch.unique(f).numel()!=n:
        raise ValueError("MATERIAL_UNREFERENCED_VERTEX_HOLD")
    x=xyz.detach().double().cpu()[0,f]
    if bool((torch.cross(x[:,1]-x[:,0],x[:,2]-x[:,0],dim=-1).norm(dim=-1)<=1.e-10).any()):
        raise ValueError("MATERIAL_DEGENERATE_FACE_HOLD")
    validate_material_surface_fans_v1(f,n)
    return f.to(xyz.device)
