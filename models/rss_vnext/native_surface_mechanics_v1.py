from __future__ import annotations

"""Integration candidate: one reference carrier, explicit surface latents and
pre-mesh AXIS/MIRA. Legacy product dispatcher remains unchanged until evidence
and teacher admission close. This module does not create a compiler receipt.
"""
from dataclasses import dataclass
import copy
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, RigTokenKindV6, conditioned_axis_body_prefix_v1,
)
from .hierarchical_skin_field_v1 import axis_joint_group_ids_v1
from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from .reference_slrm_field_v1 import sample_reference_carrier_v1
from .native_fan_partition_v1 import partition_native_fans
from .latent_domain_readout_v1 import LatentBanks, LatentDomainReadout
from .native_bone_chain_domain_v1 import bone_chain_ids, chain_kl
from .native_surface_stage_policy_v1 import stage2_parameter_groups
from .native_surface_autoencoder_v1 import (
    NativeSurfaceAutoencoder, NativeSurfaceConfig, vae_loss, assemble_surface,
)
from .native_surface_flow_v1 import (
    OccupancyVoxelVAE, SurfaceLatentFlow, FlowConfig, grid_xyz, exact_slot_targets,
)
from .native_skin_query_v1 import (
    NativePointBoneSkin, SkinQueryConfig, native_surface_queries, soft_skin_loss,
    indexed_vertex_normals, indexed_triangle_pose_replay, native_geodesic_context,
)


@dataclass(frozen=True)
class SurfaceFrame:
    """Positive similarity mapping normalized explicit coordinates -> IRIS.
    No anisotropic normalization; normals and triangle quality preserved.
    """
    origin: tuple[float,float,float]=(0.,0.,0.)
    scale: float=1.05

    def __post_init__(self):
        import math
        if (len(self.origin)!=3 or not all(math.isfinite(v) for v in self.origin)
            or not math.isfinite(self.scale) or self.scale<=0):
            raise ValueError("SURFACE_FRAME")

    def to_iris(self,x):
        return x*self.scale+x.new_tensor(self.origin)

    def from_iris(self,x):
        return (x-x.new_tensor(self.origin))/self.scale


@dataclass
class IrisSurfaceContext:
    planes: Tensor
    frame: SurfaceFrame
    support_logits: Tensor
    occupancy: Tensor
    voxel_tokens: Tensor
    voxel_xyz: Tensor
    anchor_xyz: Tensor
    anchor_h: Tensor
    anchor_mass: Tensor


class IrisSurfaceConditioner(nn.Module):
    """Trainable *surface occupancy*, not inside/outside occupancy.
    Evaluates the actual reference H240/SDF/semantic field. Open sheets may
    occupy cells without enclosing a volume. Mesh extraction is unnecessary.
    The support head is a new hypothesis, requiring its own native targets.
    """
    def __init__(self,field,voxel_vae,*,chunk=8192):
        super().__init__()
        self.field=field
        self.voxel_vae=voxel_vae
        self.chunk=chunk
        self.support=nn.Sequential(nn.LayerNorm(245),nn.Linear(245,256),
                                   nn.GELU(),nn.Linear(256,1))

    def query(self,planes,frame,xyz):
        return sample_reference_carrier_v1(planes,frame.to_iris(xyz)[None])[0]

    def support_logits(self,planes,frame):
        if planes.ndim!=5 or tuple(planes.shape[:3])!=(1,3,80):
            raise ValueError("NATIVE_H240_CARRIER_REQUIRED")
        from torch.utils.checkpoint import checkpoint
        n=self.voxel_vae.resolution
        xyz=grid_xyz(n,planes.device,planes.dtype)
        def part(p,q):
            a=self.field(p,frame.to_iris(q)[None])
            return self.support(torch.cat((a["H"],a["field"][...,None],
                                           a["semantic_logits"]),-1)).reshape(-1)
        rows=[]
        for q in xyz.split(self.chunk):
            rows.append(checkpoint(part,planes,q,use_reentrant=False))
        return torch.cat(rows).reshape(1,1,n,n,n)

    def forward(self,planes,frame):
        logits=self.support_logits(planes,frame)
        occ=(logits>0).to(planes.dtype)
        if not bool(occ.any()):
            raise ValueError("IRIS_NO_SURFACE_SUPPORT")
        mean,_=self.voxel_vae.encode(occ)
        res=mean.shape[-1]
        pos=grid_xyz(res,planes.device,planes.dtype)
        h=self.query(planes,frame,pos)
        active=F.max_pool3d(occ,kernel_size=4,stride=4).reshape(-1)>0
        mass=F.avg_pool3d(logits.sigmoid(),kernel_size=4,stride=4).reshape(-1)
        vox=torch.cat((mean[0].permute(1,2,3,0).reshape(len(pos),-1),h,mass[:,None]),-1)
        return IrisSurfaceContext(planes,frame,logits,occ,vox,pos,
                                  pos[active],h[active],mass[active][None])

    def loss(self,planes,frame,native_occupancy):
        logits=self.support_logits(planes,frame)
        if native_occupancy.shape!=logits.shape or bool(((native_occupancy!=0)&(native_occupancy!=1)).any()):
            raise ValueError("NATIVE_SURFACE_OCCUPANCY_TARGET")
        return F.binary_cross_entropy_with_logits(logits,native_occupancy.to(logits))


@dataclass
class AxisContext:
    scene_memory: Tensor
    rig_latent: Tensor
    rig_pos: Tensor
    alignment: object
    category_logits: Tensor


@dataclass
class RigContext:
    sequence: AXISSequenceV6
    logits: dict
    rig_latent: Tensor
    rig_pos: Tensor
    bone_endpoints: Tensor
    group_ids: Tensor  # Mechanical PART ownership, not chain ownership.
    chain_ids: Tensor  # Disjoint incoming bone paths.


class NativeAxisBridge(nn.Module):
    """Reuse the actual existing body template, semantic label and AXIS
    causal program. No second skeleton generator. Pre-mesh support anchors
    replace legacy final-indexed mesh input; new projections are trainable.
    """
    def __init__(self,*,axis,body_aligner,semantic_aux,grounder,body_xyz_projection,
                 rig_dim,tokens_per_joint,generated_surface_readout=None):
        super().__init__()
        if any(v is None for v in (body_aligner,semantic_aux,grounder,body_xyz_projection)):
            raise ValueError("NATIVE_AXIS_TEMPLATE_AND_AUX_REQUIRED")
        self.axis=axis
        self.body=body_aligner
        self.semantic=semantic_aux
        self.ground=grounder
        self.body_xyz=body_xyz_projection
        self.tokens_per_joint=tokens_per_joint
        h=body_aligner.vertex_width
        if body_aligner.hidden_width!=h or semantic_aux.vertex_width!=h:
            raise ValueError("NATIVE_AXIS_WIDTH")
        self.carrier_projection=nn.Sequential(nn.LayerNorm(240),nn.Linear(240,h))
        self.scene_projection=nn.Linear(h,axis.config.scene_dim)
        self.rig_projection=nn.Linear(h,rig_dim)
        self.joint_projection=nn.Linear(axis.config.hidden_dim,rig_dim)
        # Opt-in qualification of the existing AXIS bridge. No second
        # articulation encoder; old checkpoint keys are unchanged by default.
        if generated_surface_readout is not None:
            if (not isinstance(generated_surface_readout,LatentDomainReadout)
                or generated_surface_readout.query.in_features!=h
                or generated_surface_readout.query.out_features!=h
                or generated_surface_readout.articulation.in_features!=rig_dim):
                raise ValueError("NATIVE_AXIS_SURFACE_READOUT_ABI")
        self.generated_surface_readout=generated_surface_readout

    @classmethod
    def from_existing(cls,model,*,rig_dim,generated_surface_readout=None):
        # Reuse architecture and any existing weights without sharing module
        # ownership with the deprecated legacy model's optimizer.
        return cls(axis=copy.deepcopy(model.axis),
                   body_aligner=copy.deepcopy(model.humanoid_body_aligner),
                   semantic_aux=copy.deepcopy(model.humanoid_semantic_auxiliary),
                   grounder=copy.deepcopy(model.humanoid_label_aware_grounding),
                   body_xyz_projection=copy.deepcopy(model.body_aligned_xyz_to_control),
                   rig_dim=rig_dim,tokens_per_joint=model.cfg.skin_tokens_per_joint,
                   generated_surface_readout=generated_surface_readout)

    def prepare(self,ctx,*,requested_auxiliary_labels=None):
        h=self.carrier_projection(ctx.anchor_h)[None]
        return self._prepare_features(ctx,h,requested_auxiliary_labels=requested_auxiliary_labels)

    def refine_generated_surface(self,ctx,prior,surface_latent,*,requested_auxiliary_labels=None):
        """One feed-forward refinement using the SAME body/category operators.
        prior is the image-conditioned prepare() output, not a teacher rig.
        No decoder, native skin weights, native slot assignment or Sobol xyz.
        """
        if self.generated_surface_readout is None:
            raise ValueError("NATIVE_AXIS_SURFACE_READOUT_DISABLED")
        h=self.carrier_projection(ctx.anchor_h)[None]
        if surface_latent.ndim!=2 or not len(surface_latent):
            raise ValueError("NATIVE_AXIS_GENERATED_SURFACE_DOMAIN")
        h=self.generated_surface_readout(h,LatentBanks(surface_latent[None],prior.rig_latent[None]))
        return self._prepare_features(ctx,h,requested_auxiliary_labels=requested_auxiliary_labels)

    def _prepare_features(self,ctx,h,*,requested_auxiliary_labels):
        xyz=ctx.anchor_xyz[None]
        mass=ctx.anchor_mass
        align=self.body(vertex_xyz=xyz,vertex_features=h,vertex_mass=mass)
        aux=self.semantic(h,requested_auxiliary_labels=requested_auxiliary_labels,
                          vertex_mass=mass)
        ground=self.ground(mesh_h=h,aligned_body_h=align.body_joint_tokens,
                 predicted_category_h=aux.category_context,category_mass=aux.category_mass,
                 category_control_mask=aux.category_control_mask,vertex_mass=mass,
                 body_parents=align.parents)
        body=ground.body_tokens+self.body_xyz(align.aligned_joint_xyz)
        active=aux.category_control_mask
        cat=ground.category_tokens[:,active]
        # Position of each semantic context is the predicted mass centroid,
        # not a GT region coordinate or inferred mechanical attachment.
        w=aux.vertex_logits.softmax(-1)[0,:,:-1]*mass[0,:,None]
        centers=(w.T@xyz[0])/w.sum(0)[:,None].clamp_min(1.e-12)
        memory=torch.cat((h,body,cat),1)
        latent=self.rig_projection(torch.cat((body,cat),1)[0])
        pos=torch.cat((align.aligned_joint_xyz[0],centers[active]),0)
        return AxisContext(self.scene_projection(memory),latent,pos,align,aux.vertex_logits)

    def _complete(self,ctx,sequence,logits):
        xyz,parents=axis_joint_rest_from_sequence_v1(sequence,self.axis.config)
        idx=torch.where(sequence.attention_mask[0].bool()&
                        (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
        # The program's joint-order is the explicit weight-column authority.
        # Parent -> joint segments; root uses its own point at both ends.
        # Teacher must independently qualify this convention before admission.
        parent=torch.tensor([i if p<0 else p for i,p in enumerate(parents)],device=xyz.device)
        endpoints=torch.stack((xyz[parent],xyz),1)
        # Match the existing RSSvNextSkinCoupler causal address: predict
        # the joint from the preceding state, not its own teacher embedding.
        if len(idx)!=len(xyz) or bool((idx==0).any()) or not bool(sequence.attention_mask[0,idx-1].all()):
            raise ValueError("NATIVE_AXIS_JOINT_PREDICTION_ADDRESS")
        rig=torch.cat((ctx.rig_latent,self.joint_projection(logits["hidden"][0,idx-1])),0)
        pos=torch.cat((ctx.rig_pos,xyz),0)
        groups=axis_joint_group_ids_v1(sequence)
        chains=bone_chain_ids(parents,device=xyz.device)
        return RigContext(sequence,logits,rig,pos,endpoints,groups,chains)

    def teacher_forced(self,ctx,teacher):
        conditioned=conditioned_axis_body_prefix_v1(teacher,
                    aligned_body_joint_xyz=ctx.alignment.aligned_joint_xyz,
                    template_parents=ctx.alignment.parents,config=self.axis.config)
        return self._complete(ctx,conditioned,self.axis(ctx.scene_memory,conditioned))

    @torch.no_grad()
    def generate(self,ctx,*,max_steps,allowed_constraint_operators,
                 allow_additional_joints=True,emit_mechanical_parts=True):
        events=self.axis.generate_events(ctx.scene_memory,tokens_per_joint=self.tokens_per_joint,
                  max_steps=max_steps,allowed_constraint_operators=allowed_constraint_operators,
                  emit_mechanical_parts=emit_mechanical_parts,
                  aligned_body_joint_xyz=ctx.alignment.aligned_joint_xyz,
                  body_template_parents=ctx.alignment.parents,
                  allow_additional_joints=allow_additional_joints)
        if not events or events[-1].kind!=RigTokenKindV6.EOS:
            raise ValueError("AXIS_INCOMPLETE_NATIVE_SURFACE_PROGRAM")
        seq=AXISSequenceV6.from_events(events,device=ctx.scene_memory.device)
        return self._complete(ctx,seq,self.axis(ctx.scene_memory,seq))


class NativeSurfaceMechanics(nn.Module):
    """Explicit candidate graph. This is not the old seeded mesh refinement.
    Stage AE: native indexed source only in encoder and native targets.
    Stage generation: image/IRIS -> fixed Sobol addresses -> explicit mesh.
    Both use the same TESSA decoder and native point-bone MIRA field.
    """
    def __init__(self,*,field,axis_bridge,surface_cfg,skin_cfg,flow_cfg,image_dim,
                 voxel_widths,voxel_resolution=64,reciprocal_skin=False,
                 surface_geodesic_policy="VERTEX_EDGE_V1"):
        super().__init__()
        if (surface_cfg.latent!=skin_cfg.surface_dim or surface_cfg.latent!=flow_cfg.latent
            or skin_cfg.carrier_dim!=240
            or axis_bridge.rig_projection.out_features!=skin_cfg.rig_dim):
            raise ValueError("NATIVE_GRAPH_LATENT_ABI")
        self.iris=IrisSurfaceConditioner(field,OccupancyVoxelVAE(voxel_widths,
                                  resolution=voxel_resolution))
        self.axis=axis_bridge
        self.tessa=NativeSurfaceAutoencoder(surface_cfg,rig_dim=skin_cfg.rig_dim)
        if surface_geodesic_policy not in ("VERTEX_EDGE_V1","TRIANGLE_STEINER_V2"):
            raise ValueError("RSS_VNEXT_SURFACE_GEODESIC_POLICY_INVALID")
        if surface_geodesic_policy!="VERTEX_EDGE_V1" and not reciprocal_skin:
            raise ValueError("NATIVE_GEODESIC_REQUIRES_RECIPROCAL_SKIN")
        self.surface_geodesic_policy=surface_geodesic_policy
        self.mira=NativePointBoneSkin(skin_cfg,reciprocal=reciprocal_skin)
        self.flow=SurfaceLatentFlow(flow_cfg,image_dim,249,rig_dim=skin_cfg.rig_dim)
        if (self.axis.generated_surface_readout is not None
            and self.axis.generated_surface_readout.surface.in_features!=flow_cfg.latent):
            raise ValueError("NATIVE_GRAPH_SURFACE_READOUT_ABI")

    def condition(self,planes,frame,*,requested_auxiliary_labels=None):
        context=self.iris(planes,frame)
        axis=self.axis.prepare(context,requested_auxiliary_labels=requested_auxiliary_labels)
        return context,axis

    def prepare_generated_axis(self,planes,frame,*,image,image_xyz,slot_count,flow_steps,guidance,
                               requested_auxiliary_labels=None,generator=None):
        """Qualification path: existing predicted prior -> pure-noise flow
        -> existing AXIS refinement. Not a new optimizer or admission policy.
        """
        if self.axis.generated_surface_readout is None:
            raise ValueError("NATIVE_AXIS_SURFACE_READOUT_DISABLED")
        ctx,prior=self.condition(planes,frame,requested_auxiliary_labels=requested_auxiliary_labels)
        g=self.flow.rollout(slot_count,image=image,image_xyz=image_xyz,voxel=ctx.voxel_tokens,
                            voxel_xyz=ctx.voxel_xyz,steps=flow_steps,guidance=guidance,
                            rig=prior.rig_latent,rig_xyz=prior.rig_pos,generator=generator)
        a=self.axis.refine_generated_surface(ctx,prior,g["latent"],
                                             requested_auxiliary_labels=requested_auxiliary_labels)
        return ctx,a,g

    def _skin(self,ctx,rig,xyz,normals,identity,z,zpos,*,bone_endpoints=None,group_ids=None,geodesic=None):
        ids=(rig.chain_ids if self.mira.reciprocal is not None else rig.group_ids) if group_ids is None else group_ids
        return self.mira(xyz=xyz,normals=normals,identity=identity,
             carrier=self.iris.query(ctx.planes,ctx.frame,xyz),
             surface_latent=z,surface_pos=zpos,
             rig_latent=rig.rig_latent,rig_pos=rig.rig_pos,
             bone_endpoints=rig.bone_endpoints if bone_endpoints is None else bone_endpoints,
             bone_group_ids=ids,
             **({} if geodesic is None else geodesic))

    def native_skin_objective(self,ctx,rig,*,xyz,faces,z,weights,query_faces,barycentric,
                              native_bone_endpoints,native_group_ids,
                              deformation_transforms=None,posed_queries=None,native_parents=None,
                              native_graph=None):
        # The only lookup is exact source face/corner addressing. No student
        # decoded positions, faces, BVH, nearest points or M* appear here.
        q=native_surface_queries(vertices=xyz,faces=faces,latent=z,vertex_weights=weights,
                                 face_indices=query_faces,barycentric=barycentric)
        geo=None
        skin_groups=native_group_ids
        if self.mira.reciprocal is not None:
            if native_parents is None:raise ValueError('NATIVE_BONE_PARENT_AUTHORITY_REQUIRED')
            if len(native_parents)!=len(native_bone_endpoints):raise ValueError('NATIVE_BONE_CHAIN_ADDRESS')
            skin_groups=bone_chain_ids(native_parents,device=xyz.device)
            # Fan partition is a representation transform, not a mechanical
            # detachment. Retain the original indexed source graph for the
            # native geodesic cue. Its physical qualification is separate.
            gx,gf,source_vertex=(xyz,faces,None) if native_graph is None else native_graph
            geo=native_geodesic_context(gx,gf,native_bone_endpoints[:,1],native_parents,
                                        policy=self.surface_geodesic_policy,
                                        query_faces=query_faces,barycentric=barycentric)
        pred=self._skin(ctx,rig,q.xyz,q.normals,q.identity,z,xyz,
                        bone_endpoints=native_bone_endpoints,group_ids=skin_groups,geodesic=geo)
        skin=soft_skin_loss(pred,q.weights)
        result=dict(skin=skin,weights=pred.weights)
        if self.mira.reciprocal is not None:
            result['chain_kl']=chain_kl(pred.weights,q.weights,skin_groups)
            result['chain_ids']=skin_groups
        if (deformation_transforms is None)!=(posed_queries is None):
            raise ValueError("PARTIAL_NATIVE_POSE_TEACHER")
        # Vertex-domain weights are the actual indexed puppet contract.
        # Surface-query weights supervise the continuous field, but LBS
        # of an interpolated weight and an interpolated point is NOT the
        # deformed triangle's barycentric point.
        vertex_geo=None
        if self.mira.reciprocal is not None:
            vertex_geo=native_geodesic_context(gx,gf,native_bone_endpoints[:,1],
                                              native_parents,policy=self.surface_geodesic_policy)
            if source_vertex is not None:
                # Distances and component IDs retain source graph
                # identity. Area mass is recomputed on the actual fan
                # domain (duplicated vertices must not duplicate mass).
                tri=xyz[faces]
                area=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).norm(dim=-1)/6
                mass=xyz.new_zeros(len(xyz))
                for k in range(3):mass.index_add_(0,faces[:,k],area)
                vertex_geo=dict(bone_geodesic=vertex_geo["bone_geodesic"][source_vertex],
                                component_ids=vertex_geo["component_ids"][source_vertex],
                                query_mass=mass)
        vertex_pred=self._skin(ctx,rig,xyz,indexed_vertex_normals(xyz,faces),z,z,xyz,
                    bone_endpoints=native_bone_endpoints,group_ids=skin_groups,
                    geodesic=vertex_geo)
        result["vertex_skin"]=soft_skin_loss(vertex_pred,weights)
        result["vertex_weights"]=vertex_pred.weights
        if self.mira.reciprocal is not None:
            result['vertex_chain_kl']=chain_kl(vertex_pred.weights,weights,skin_groups)
        if deformation_transforms is not None:
            if (deformation_transforms.ndim!=4 or posed_queries.shape!=
                (len(deformation_transforms),len(q.xyz),3)):
                raise ValueError("NATIVE_POSE_QUERY_DOMAIN")
            replay=indexed_triangle_pose_replay(xyz,vertex_pred.weights,deformation_transforms,
                                               faces[query_faces],barycentric)
            result["deformation"]=F.smooth_l1_loss(replay,posed_queries)
            result["posed_queries"]=replay
        return result

    def encode_mechanical_native(self,rig,*,xyz,faces,samples,weights):
        """Native AE only; columns must be qualified in the causal JOINT order.

        Weighted joint-token pooling encodes mechanical identity without a
        student mesh or a cross-surface lookup. Stage II learns these latent
        targets from image/IRIS conditions; inference never receives weights.
        """
        j=len(rig.bone_endpoints)
        if (weights.shape!=(len(xyz),j) or len(rig.rig_latent)<j
            or weights.device!=xyz.device or not bool(torch.isfinite(weights).all())
            or bool((weights<0).any())
            or not torch.allclose(weights.sum(-1),torch.ones_like(weights[:,0]),atol=1.e-5,rtol=0)):
            raise ValueError("NATIVE_MECHANICAL_VERTEX_JOINT_ADDRESS")
        joint_tokens=rig.rig_latent[-j:]
        mechanics=weights.to(joint_tokens.dtype)@joint_tokens
        return self.tessa.encode(xyz,faces,samples,vertex_mechanics=mechanics)

    def native_autoencoder(self,ctx,rig,*,xyz,faces,samples,weights,query_faces,barycentric,
                           native_bone_endpoints,native_group_ids,
                           deformation_transforms=None,posed_queries=None,native_parents=None):
        # Native face order and per-corner lineage remain exact. No
        # generated surface, nearest point or physical weld is inferred.
        lineage=partition_native_fans(faces.detach().cpu().numpy(),len(xyz))
        source=torch.as_tensor(lineage["source_vertex"],device=xyz.device,dtype=torch.long)
        nf=torch.as_tensor(lineage["faces"],device=faces.device,dtype=torch.long)
        if not torch.equal(source[nf],faces):
            raise RuntimeError("NATIVE_FAN_LINEAGE_DRIFT")
        original_graph=(xyz,faces,source)
        xyz,faces,weights=xyz[source],nf,weights[source]
        z=self.encode_mechanical_native(rig,xyz=xyz,faces=faces,samples=samples,weights=weights)
        # Independent objectives share the exact same latent tensor.
        geometry=self.tessa.decode(z,rig.rig_latent)
        result=vae_loss(self.tessa,geometry,xyz,faces)
        skin=self.native_skin_objective(ctx,rig,xyz=xyz,faces=faces,z=z,weights=weights,
                query_faces=query_faces,barycentric=barycentric,
                native_bone_endpoints=native_bone_endpoints,native_group_ids=native_group_ids,
                deformation_transforms=deformation_transforms,posed_queries=posed_queries,native_parents=native_parents,
                native_graph=original_graph)
        # Deliberately return separate loss domains until the teacher and
        # optimizer policy is signed. No hidden weighting/admission.
        return dict(topology=result,skin=skin,latent=z,decoded=geometry,
                    vertices=xyz,faces=faces,source_vertex=source,
                    split_count=lineage['split_count'],
                    unused_source_vertices=lineage['unused_source_vertices'],
                    mechanical_attachment_admission=False)

    def configure_flow_training(self,*,base_lr):
        """Explicit Stage-II optimizer ownership; upstream IRIS producer
        must separately be frozen by the training launcher."""
        return stage2_parameter_groups(self,base_lr=base_lr)

    def _require_flow_target_freeze(self):
        for module in (self.tessa,self.axis,self.mira,self.iris.field,self.iris.support):
            if module.training or any(p.requires_grad for p in module.parameters()):
                raise ValueError("FLOW_REQUIRES_FROZEN_TARGET_GRAPH")

    def native_flow_training_objective(self,planes,frame,*,teacher_sequence,
                       xyz,faces,samples,weights,slot_count,image,image_xyz,
                       max_cost_elements,requested_auxiliary_labels=None,generator=None):
        """Build targets under frozen native AE + AXIS, conditions from
        predicted IRIS context only. Teacher sequence is NOT a flow input.
        This is a model entry point, not a teacher-admission certificate.
        """
        self._require_flow_target_freeze()
        ctx=self.iris(planes.detach(),frame)
        with torch.no_grad():
            ac=self.axis.prepare(ctx,requested_auxiliary_labels=requested_auxiliary_labels)
            rig=self.axis.teacher_forced(ac,teacher_sequence)
            lineage=partition_native_fans(faces.detach().cpu().numpy(),len(xyz))
            source=torch.as_tensor(lineage["source_vertex"],device=xyz.device,dtype=torch.long)
            nf=torch.as_tensor(lineage["faces"],device=faces.device,dtype=torch.long)
            if not torch.equal(source[nf],faces):
                raise RuntimeError("NATIVE_FLOW_FAN_LINEAGE_DRIFT")
            vx=xyz[source]
            z=self.encode_mechanical_native(rig,xyz=vx,faces=nf,samples=samples,weights=weights[source])
        result=self.flow_objective(ctx,z=z,xyz=vx,slot_count=slot_count,image=image,
                     image_xyz=image_xyz,max_cost_elements=max_cost_elements,
                     requested_auxiliary_labels=requested_auxiliary_labels,generator=generator)
        result.update(source_vertex=source,vertices=vx,faces=nf,latent=z)
        return result

    def flow_objective(self,ctx,*,z,xyz,slot_count,image,image_xyz,max_cost_elements,
                       requested_auxiliary_labels=None,generator=None):
        # AE must be frozen for Stage-II latent targets, as in the reference.
        if any(p.requires_grad for p in self.tessa.parameters()):
            raise ValueError("FLOW_REQUIRES_FROZEN_AE")
        # AE latent targets depend on the upstream AXIS joint-token bank.
        # Freezing only TESSA is not enough; changing AXIS changes that
        # target coordinate system. Require a frozen eval-mode AXIS here.
        if self.axis.training or any(p.requires_grad for p in self.axis.parameters()):
            raise ValueError("FLOW_REQUIRES_FROZEN_EVAL_AXIS")
        self._require_flow_target_freeze()
        if ctx.planes.requires_grad or ctx.support_logits.requires_grad:
            raise ValueError("FLOW_REQUIRES_FROZEN_IRIS_CONDITION")
        if not len(z)<=slot_count<=int(len(z)*(1+self.flow.cfg.padding_ratio)):
            raise ValueError("FLOW_PADDING_DOMAIN")
        targets=exact_slot_targets(z.detach(),xyz,slot_count,max_cost_elements=max_cost_elements)
        # Same pre-mesh, predicted-only conditioning as propose(). No
        # teacher-forced sequence is accepted by the flow objective.
        with torch.no_grad():
            axis_context=self.axis.prepare(ctx,requested_auxiliary_labels=requested_auxiliary_labels)
        loss=self.flow.loss(targets,image=image.detach() if image is not None else None,image_xyz=image_xyz,voxel=ctx.voxel_tokens,
                         voxel_xyz=ctx.voxel_xyz,rig=axis_context.rig_latent,
                         rig_xyz=axis_context.rig_pos,generator=generator)
        return dict(loss=loss,targets=targets)

    @torch.no_grad()
    def propose(self,planes,frame,*,image,image_xyz,slot_count,flow_steps,guidance,
                axis_max_steps,allowed_constraint_operators,requested_auxiliary_labels=None,
                generator=None):
        if self.training or any(m.training for m in (self.flow,self.axis,self.tessa,self.mira,self.iris.voxel_vae.enc)):
            raise ValueError("NATIVE_PROPOSAL_REQUIRES_EVAL")
        if self.axis.generated_surface_readout is None:
            ctx,a=self.condition(planes,frame,requested_auxiliary_labels=requested_auxiliary_labels)
            rig=self.axis.generate(a,max_steps=axis_max_steps,
                                   allowed_constraint_operators=allowed_constraint_operators)
            g=self.flow.generate(slot_count,image=image,image_xyz=image_xyz,voxel=ctx.voxel_tokens,
                              voxel_xyz=ctx.voxel_xyz,steps=flow_steps,guidance=guidance,
                              rig=a.rig_latent,rig_xyz=a.rig_pos,generator=generator)
        else:
            ctx,a,g=self.prepare_generated_axis(planes,frame,image=image,image_xyz=image_xyz,
                           slot_count=slot_count,flow_steps=flow_steps,guidance=guidance,
                           requested_auxiliary_labels=requested_auxiliary_labels,generator=generator)
            rig=self.axis.generate(a,max_steps=axis_max_steps,
                                   allowed_constraint_operators=allowed_constraint_operators)
        z=g["latent"]
        if len(z)<3:raise ValueError("NATIVE_FLOW_INSUFFICIENT_VERTICES")
        decoded=self.tessa.decode(z,rig.rig_latent)
        surf=assemble_surface(self.tessa,decoded)
        if not len(surf["faces"]):raise ValueError("NATIVE_SURFACE_NO_FACES")
        # Refuse to fabricate skin normals or fill missing face incidence.
        xyz=surf["vertices"]
        if bool((xyz.abs()>1.00001).any()):raise ValueError("NATIVE_SURFACE_FRAME_ESCAPE")
        normals=indexed_vertex_normals(xyz,surf["faces"])
        geo=None
        if self.mira.reciprocal is not None:
            joint_xyz,parents=axis_joint_rest_from_sequence_v1(rig.sequence,self.axis.axis.config)
            geo=native_geodesic_context(xyz,surf['faces'],joint_xyz,parents,
                                        policy=self.surface_geodesic_policy)
        skin=self._skin(ctx,rig,xyz,normals,z,z,xyz,geodesic=geo)
        field=self.iris.field(planes,frame.to_iris(xyz)[None])
        return dict(surface=surf,slot_ids=g["slot_ids"],axis_sequence=rig.sequence,
                    skin_weights=skin.weights,bone_chain_ids=rig.chain_ids,mechanical_group_ids=rig.group_ids,
                    rgb=field["rgb"][0],semantic=field["semantic"][0],
                    frame=frame,compiler_admission=False,training_admission=False,
                    authority="NATIVE_SURFACE_MECHANICS_PROPOSAL")
