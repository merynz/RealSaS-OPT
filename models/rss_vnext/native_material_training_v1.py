from __future__ import annotations

"""Native material representation -> frozen coupled flow -> candidate replay.

The registry is external authority. Native AE permission is NOT inferred
from R3 loss-only qualification. The old M* graph is not invoked here.
This is an executable model-stage API, not a production release/admission.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6,RigTokenKindV6,qualified_axis_rig_skin_sequence_loss_v6,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
from .native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from .animation_ready_mesh import _normals_indexed
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from .native_indexed_chain_deformation_v1 import native_indexed_chain_deformation_v1
from .native_indexed_authored_pose_v1 import native_indexed_authored_pose_loss_v1
from .training_optimizer_ownership_v1 import qualify_rss_vnext_optimizer_ownership_v1

SCHEMA="RSSvNext.NativeMaterialRepresentationTeacher.v1"
NATIVE_STAGE="NATIVE_MATERIAL_RECONSTRUCTION_V1"
FLOW_STAGE="IMAGE_CONDITIONED_COUPLED_MATERIAL_FLOW_V1"


def material_teacher_fields_v1(model,teacher,sequence,manifest):
    from .training_engine import axis_teacher_sequence_sha256_v6,frozen_mira_codec_state_sha256_v6
    if not isinstance(teacher,SourceNativeR3SkinFieldTeacherV1) or not isinstance(sequence,AXISSequenceV6):
        raise ValueError("MATERIAL_TEACHER_TYPE")
    return dict(schema=SCHEMA,admission_status="QUALIFIED_NATIVE_MATERIAL_CODEC_TEACHER",
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(sequence),
        mira_codec_state_sha256=frozen_mira_codec_state_sha256_v6(model),
        full_native_topology_qualified=True,full_native_skin_qualified=True,
        native_geometry_rig_skin_ae_input_permitted=True,
        native_material_fsq_teacher_qualified=True,
        source_native_frame_basis_qualified=True,
        independent_material_component_partition_qualified=True,
        rights_source_qualified=True)


def _admit(model,teacher,sequence,manifest,registry):
    expected=material_teacher_fields_v1(model,teacher,sequence,manifest)
    from tools.truth_foundry.material_native_payload_v1 import prepare_native_material_payload_v1
    payload=prepare_native_material_payload_v1(teacher.source_face_witness,manifest=manifest,
        source_key=teacher.source_qualification_key,registry=registry)
    if payload["source_witness_sha256"]!=expected["source_face_witness_sha256"]:
        raise ValueError("MATERIAL_FACTORY_WITNESS_DRIFT")
    row=registry.get(teacher.source_qualification_key+":material_codec")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_NATIVE_CODEC_NOT_ADMITTED")
    if any(p.requires_grad for p in model.mira.codec.parameters()):
        raise ValueError("MATERIAL_NATIVE_FSQ_CODEC_NOT_FROZEN")
    seqhash=expected["axis_teacher_sequence_sha256"]
    # Validate independent existing source authority without allocating all
    # sampled target weights; full native rows are separately admitted above.
    ix=torch.where(teacher.sample_mask)[0][:1]
    teacher.replay(trusted_registry=registry,dataset_manifest_sha256=manifest,
                   expected_axis_sequence_sha256=seqhash,sample_indices=ix)
    sequence.validate(model.axis.config)
    if sequence.kind_ids.shape[0]!=1 or not bool(sequence.attention_mask.all()):
        raise ValueError("MATERIAL_NATIVE_AXIS_BATCH")
    xyz,parents=axis_joint_rest_from_sequence_v1(sequence,model.axis.config)
    j=len(xyz)
    from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    qualify_humanoid_skin_capacity_v1(vertex_count=len(teacher.source_face_witness.vertices),joint_count=j)
    if teacher.native_skin.shape[1]!=j:
        raise ValueError("MATERIAL_NATIVE_JOINT_ORDER")
    roles=sequence.pointer_b[0,sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)]
    roles_qualified=row.get("body_roles_qualified") is True
    if bool((roles>=0).any()) and not roles_qualified:
        raise ValueError("MATERIAL_NATIVE_ROLE_NOT_QUALIFIED")
    frame_idx=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
    frame_joint=sequence.pointer_a[0,frame_idx]
    if len(frame_idx)!=j or not torch.equal(frame_joint.sort().values,torch.arange(j,device=xyz.device)):
        raise ValueError("MATERIAL_NATIVE_FRAME_ADDRESS")
    frame_order=frame_joint.argsort()
    frames=sequence.frame_6d[0,frame_idx[frame_order]]
    dof=sequence.dof_masks[0,frame_idx[frame_order]]
    if row.get("frame_dof_qualified") is not True:
        # Do not teach missing physical DOF/limit truth. Source frame basis
        # itself must be admitted by the native codec permission.
        dof=torch.zeros_like(dof)
    return row,xyz,parents,roles,frames,dof


def _encode(model,teacher,sequence,manifest,registry):
    row,xyz,parents,roles,frames,dof=_admit(model,teacher,sequence,manifest,registry)
    z=model.tessa.material_domain.encode_native(witness=teacher.source_face_witness,
        skin=teacher.native_skin,joint_xyz=xyz,
        parents=torch.tensor(parents,device=xyz.device,dtype=torch.long),
        role_ids=roles,frames=frames,dof=dof)
    return z,row,xyz,parents


def _memory(model,out):
    # Preserve the exact surface bank count contract and actual articulation
    # projection; no separately trained AXIS clone or hidden source rig.
    return torch.cat((out.surface_memory,
        model.axis.project_articulation_v1(out.articulation_h)),dim=1)


def _component_ids(faces,n):
    # Raw indexed identity only. Independently qualified seam incidence
    # must be modeled separately before release, never inferred from XYZ.
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b,c in faces.detach().cpu().tolist():
        for x,y in ((a,b),(b,c)):
            u,v=root(x),root(y)
            if u!=v:
                parent[max(u,v)]=min(u,v)
    ids=torch.tensor([root(i) for i in range(n)],device=faces.device)
    return torch.unique(ids,sorted=True,return_inverse=True)[1]


def _skin(model,out,faces,sequence,control,*,emitted=False):
    xyz,h=out.xyz,out.surface_h
    normal=_normals_indexed(xyz.float(),faces).to(h.dtype)
    ids=_component_ids(faces,xyz.shape[1])
    context=model.surface_mechanics_context.forward_indexed(
        h=h,xyz=xyz,faces=faces,normals=normal,
        roles=model.presentation_role_head(h),regions=model.semantic(h),
        afford=model.affordance(h),vertex_component_ids=ids,face_component_ids=ids[faces[:,0]])
    skin,valid,_,dense=model.mira(context,xyz,control["hidden"],control["skin_code_logits"],sequence,
        vertex_normals=normal,faces=faces,return_dense_weights=True,use_emitted_skin_codes=emitted)
    if not bool(valid.all()) or not bool(torch.isfinite(skin).all()):
        raise ValueError("MATERIAL_SKIN_REPLAY_DOMAIN")
    return skin,dense,normal,ids


def _material_influence_loss(w,pred,target):
    """Independent source material-region x native joint influence at t=0.

    Piecewise-constant face membership, exact P1 skin integral. Compare
    equal component-weighted distributions. The region labels come from the
    separately admitted witness, never from MIRA's own predicted masks.
    """
    f=w.faces
    tri=w.vertices.detach().float()[f]
    area=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    _,idx=torch.unique(w.face_component_ids,sorted=True,return_inverse=True)
    n=int(idx.max())+1
    mass=area.new_zeros(n).index_add(0,idx,area)
    if not bool((mass>0).all()):
        raise ValueError("MATERIAL_INFLUENCE_ZERO_AREA")
    def aggregate(x):
        total=x.new_zeros(n,x.shape[-1],dtype=torch.float32)
        # Bound temporary face x joint activations.
        for start in range(0,len(f),2048):
            end=min(start+2048,len(f))
            q=sum(x[f[start:end,k]].float() for k in range(3))/3.
            total=total.index_add(0,idx[start:end],q*area[start:end,None])
        return total/mass[:,None]
    return (aggregate(pred)-aggregate(target.detach())).abs().sum(-1).mean()


@dataclass(frozen=True)
class NativeMaterialWeightsV1:
    position:float=100.
    edge:float=10.
    face:float=10.
    axis:float=1.
    skin:float=1.
    influence:float=1.
    chain:float=1.
    deformation:float=1.
    authored_pose:float=1.

    def validate(self):
        import math
        if any(type(v) not in (float,int) or not math.isfinite(v) or v<=0
               for v in vars(self).values()):
            raise ValueError("MATERIAL_OBJECTIVE_WEIGHTS")


def native_material_objective_v1(model,*,teacher,sequence,manifest,registry,
        weights=NativeMaterialWeightsV1(),seed:int=0,negative_budget:int=262144,
        max_wedges:int=2_000_000):
    weights.validate()
    if not model.tessa.material_domain.training or model.tessa.material_domain.flow.training:
        raise ValueError("MATERIAL_NATIVE_STAGE_NOT_CONFIGURED")
    z,row,pivots,parents=_encode(model,teacher,sequence,manifest,registry)
    codec=model.tessa.material_domain
    out=codec.decode(z)
    w=teacher.source_face_witness
    terms=codec.topology_loss(out,w,negative_budget=negative_budget,seed=seed,max_wedges=max_wedges)
    memory=_memory(model,out)
    # Existing source-qualified causal objective, no invented absence/DOF.
    roles=row.get("body_roles_qualified") is True
    axis,_=qualified_axis_rig_skin_sequence_loss_v6(
        model.axis,memory,sequence,tokens_per_joint=model.cfg.skin_tokens_per_joint,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        control_intervention_qualified=row.get("control_intervention_qualified") is True,
        structural_chains_qualified=row.get("structural_chains_qualified") is True,
        control_absence_qualified=row.get("control_absence_qualified") is True,
        chain_absence_qualified=row.get("chain_absence_qualified") is True,
        frame_dof_qualified=row.get("frame_dof_qualified") is True,
        mechanical_part_graph_qualified=row.get("mechanical_part_graph_qualified") is True,
        source_body_roles_qualified=roles,
        source_body_role_count=len(model.cfg.humanoid_body_template_joint_names) if roles else 0)
    control=model.axis(memory,sequence)
    # Native adjacency is teacher-forced in codec reconstruction, not a
    # separate candidate mesh mapped back to source. Hard assembly is tested
    # separately; never report teacher-forced skin as generated topology.
    skin,dense,_,_=_skin(model,out,w.faces,sequence,control)
    gt=teacher.native_skin.detach().float()
    area=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)[0]
    kl=(gt*(gt.clamp_min(1.e-8).log()-dense[0].float().clamp_min(1.e-8).log())).sum(-1)
    skin_loss=(area*(kl+(skin[0].float()-gt).abs().sum(-1))).sum()
    influence=_material_influence_loss(w,dense[0],gt)
    idx=torch.where(teacher.sample_mask)[0]
    # Cap sampled native addresses, deterministic round-robin selection.
    cap=min(teacher.max_samples_per_step,max(1,4_000_000//gt.shape[1]))
    if len(idx)>cap:
        idx=idx[(torch.arange(cap,device=idx.device)+seed*cap)%len(idx)]
    tri=w.faces[w.sample_face_ids[idx]]
    bary=w.sample_barycentric[idx].float()
    tx=w.vertices.detach().float()[w.faces]
    face_area=.5*torch.cross(tx[:,1]-tx[:,0],tx[:,2]-tx[:,0],dim=-1).norm(dim=-1)
    counts=torch.bincount(w.sample_face_ids[idx],minlength=len(w.faces))
    mass=face_area[w.sample_face_ids[idx]]/counts[w.sample_face_ids[idx]]
    mass=mass/mass.sum()
    chain,deform=native_indexed_chain_deformation_v1(
        xyz=w.vertices[None],faces=w.faces,tri=tri,bary=bary,mass=mass,
        dense=dense,skin=skin,native_skin=teacher.native_skin,
        pivots=pivots,parents=parents,seed=seed)
    terms.update(axis=axis,skin=skin_loss,influence=influence,chain=chain,deformation=deform)
    if teacher.native_authored_pose is not None:
        pose,_,_=native_indexed_authored_pose_loss_v1(
            pose=teacher.native_authored_pose,witness=w,native_skin=teacher.native_skin,
            student_skin=skin,tri=tri,bary=bary,mass=mass,registry=registry,manifest=manifest,
            source_key=teacher.source_qualification_key,
            axis_sequence_sha256=teacher.axis_teacher_sequence_sha256,
            native_joint_order_sha256=teacher.native_skin_joint_order_sha256,step=seed)
        terms["authored_pose"]=pose
    total=sum(getattr(weights,k)*v for k,v in terms.items())
    if not bool(torch.isfinite(total)):
        raise ValueError("MATERIAL_NATIVE_LOSS_NONFINITE")
    return dict(loss=total,terms=terms,latent=z,decoded=out,skin=skin,
                authority="NATIVE_TEACHER_FORCED_CODEC_NOT_GENERATED_MESH")


def frozen_material_stage_state_sha256_v1(model):
    """Exact frozen target encoder, decoder and carrier weights for Stage II.

    Flow weights are excluded. For production launcher cache the digest only
    under a verified immutable checkpoint; this baseline recomputes it.
    """
    from .training_engine import source_surface_tensor_sha256,content_fields_sha256
    names=("tessa.material_domain.","axis.","mira.","iris.",
           "surface_mechanics_context.","presentation_role_head.","semantic.",
           "affordance.","vision.","early_semantics.","normal_condition_proj.")
    return content_fields_sha256({
        n:source_surface_tensor_sha256(t) for n,t in model.state_dict().items()
        if n.startswith(names) and not n.startswith("tessa.material_domain.flow.")
    })


def material_flow_fields_v1(model,teacher,state,manifest):
    from .training_engine import source_surface_tensor_sha256,architecture_digest
    return dict(schema="RSSvNext.ImageConditionedMaterialFlowSource.v1",
        admission_status="QUALIFIED_SAME_ACTOR_NATIVE_AND_OBSERVATIONS",
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        observed_rgba_sha256=source_surface_tensor_sha256(state.observed_rgba),
        observed_camera_sha256=(None if state.camera_features is None else
                                 source_surface_tensor_sha256(state.camera_features)),
        scene_conditioning_authority=state.scene_conditioning_authority,
        generation_checkpoint_sha256=state.generating_checkpoint_sha256,
        architecture_sha256=architecture_digest(model.cfg),
        frozen_material_stage_state_sha256=frozen_material_stage_state_sha256_v1(model),
        same_actor_independently_qualified=True,
        native_latent_target_only_not_flow_condition=True)


def material_flow_objective_v1(model,*,state,teacher,sequence,manifest,registry,generator=None):
    from .contracts import RSSvNextSceneState
    domain=model.tessa.material_domain
    if (not isinstance(state,RSSvNextSceneState) or domain.training
        or not domain.flow.training
        or any(p.requires_grad for n,p in domain.named_parameters() if not n.startswith("flow."))
        or any(p.requires_grad for p in model.axis.parameters())
        or any(p.requires_grad for p in model.mira.parameters())):
        raise ValueError("MATERIAL_FLOW_FROZEN_CODEC_REQUIRED")
    expected=material_flow_fields_v1(model,teacher,state,manifest)
    row=registry.get(teacher.source_qualification_key+":material_flow")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_FLOW_SOURCE_BINDING")
    with torch.no_grad():
        z,_,_,_=_encode(model,teacher,sequence,manifest,registry)
    # H is the only condition; both native sets are target endpoints.
    return domain.flow.loss(z,state.local_features.detach(),generator=generator)


def configure_material_stage_v1(model,stage):
    """Freeze explicitly BEFORE optimizer creation; no old optimizer moments."""
    if stage not in (NATIVE_STAGE,FLOW_STAGE):
        raise ValueError("MATERIAL_TRAINING_STAGE")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False);p.grad=None
    domain=model.tessa.material_domain
    if stage==NATIVE_STAGE:
        for m in (domain,model.axis,model.mira,model.surface_mechanics_context):
            m.train();m.requires_grad_(True)
        domain.flow.eval();domain.flow.requires_grad_(False)
        model.mira.codec.eval();model.mira.codec.requires_grad_(False)
    else:
        domain.flow.train();domain.flow.requires_grad_(True)
    return tuple(n for n,p in model.named_parameters() if p.requires_grad)


class NativeMaterialTrainerV1:
    """Executable stage trainer, fresh optimizer scope and finite gradient gate."""
    def __init__(self,model,optimizer,stage):
        self.model,self.optimizer,self.stage=model,optimizer,stage
        if stage not in (NATIVE_STAGE,FLOW_STAGE) or optimizer.state:
            raise ValueError("MATERIAL_TRAINER_FRESH_STAGE_OPTIMIZER_REQUIRED")
        self.owners=tuple(n for n,p in model.named_parameters() if p.requires_grad)
        expected_prefixes=("tessa.material_domain.flow.",) if stage==FLOW_STAGE else (
            "tessa.material_domain.","axis.","mira.","surface_mechanics_context.")
        if (not self.owners or any(not n.startswith(expected_prefixes) for n in self.owners)
            or (stage==NATIVE_STAGE and any(n.startswith(("tessa.material_domain.flow.","mira.codec.")) for n in self.owners))):
            raise ValueError("MATERIAL_TRAINER_OWNER_DRIFT")
        self.binding=qualify_rss_vnext_optimizer_ownership_v1(model,optimizer)
        if self.binding.optimizer_registered_frozen_parameter_tensors:
            raise ValueError("MATERIAL_TRAINER_FROZEN_PARAMETER_REGISTERED")

    def train_step(self,**kwargs):
        if tuple(n for n,p in self.model.named_parameters() if p.requires_grad)!=self.owners:
            raise ValueError("MATERIAL_TRAINER_OWNER_DRIFT")
        self.optimizer.zero_grad(set_to_none=True)
        result=(self.model.native_material_objective_v1(**kwargs) if self.stage==NATIVE_STAGE
                else self.model.material_flow_objective_v1(**kwargs))
        result["loss"].backward()
        gradients={n:p.grad for n,p in self.model.named_parameters() if p.requires_grad and p.grad is not None}
        required=("tessa.material_domain.flow.",) if self.stage==FLOW_STAGE else (
            "tessa.material_domain.","axis.","mira.")
        if (any(not any(n.startswith(prefix) for n in gradients) for prefix in required)
            or any(not bool(torch.isfinite(g).all()) for g in gradients.values())):
            raise RuntimeError("MATERIAL_TRAINER_GRADIENT_GATE")
        self.optimizer.step()
        return result


@torch.no_grad()
def propose_material_candidate_v1(model,state,*,steps:int,vertex_count=None,joint_count=None,
        max_candidates:int=2_000_000,max_wedges:int=2_000_000,generator=None):
    if model.training or model.axis.training or model.tessa.material_domain.training:
        raise ValueError("MATERIAL_INFERENCE_REQUIRES_EVAL")
    from .contracts import RSSvNextSceneState
    if not isinstance(state,RSSvNextSceneState):
        raise ValueError("MATERIAL_INFERENCE_STATE")
    domain=model.tessa.material_domain
    z=domain.flow.generate(state.local_features,steps=steps,
        vertex_count=vertex_count,joint_count=joint_count,generator=generator)
    out=domain.decode(z)
    faces=domain.assemble(out,max_candidates=max_candidates,max_wedges=max_wedges)
    memory=_memory(model,out)
    roles=len(model.cfg.humanoid_body_template_joint_names)
    dynamic=model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    if roles and not dynamic:
        raise ValueError("MATERIAL_LOCKED_BODY_PREFIX_RETIRED_FOR_THIS_ROUTE")
    events=model.axis.generate_events(memory,tokens_per_joint=model.cfg.skin_tokens_per_joint,
        allowed_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        emit_mechanical_parts=model.cfg.axis_mechanical_part_policy=="EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1",
        body_role_count=roles if dynamic else 0,
        dynamic_body_role_parents=model.cfg.humanoid_body_template_parents if dynamic else None)
    seq=AXISSequenceV6.from_events(events,device=out.xyz.device)
    # A decoded skeleton cannot silently use a different set cardinality.
    # Count-constrained causal generation is a later hard-decoder gate.
    if int((seq.kind_ids==int(RigTokenKindV6.JOINT)).sum())!=z.articulation.shape[1]:
        raise ValueError("MATERIAL_ARTICULATION_COUNT_MISMATCH_HOLD")
    control=model.axis(memory,seq)
    skin,_,normals,components=_skin(model,out,faces,seq,control,emitted=True)
    return dict(vertices=out.xyz,faces=faces,vertex_component_ids=components,normals=normals,
        rig_sequence=seq,skin=skin,latent=z,
        authority="UNQUALIFIED_MATERIAL_DOMAIN_CANDIDATE",compiler_admission=False)
