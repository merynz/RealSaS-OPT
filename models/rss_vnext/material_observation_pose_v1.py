from __future__ import annotations

"""Reuse the existing pose bridge on original-image conditioned actor rows.

A generated source-pose hypothesis is distinct from canonical A-pose.
This readout is not a calibrated camera, independent source truth, or
executed control program. Training/qualification of this path is separate.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
from .material_record_pose_v1 import bind_to_canonical_v1


@dataclass(frozen=True)
class MaterialObservationPoseV1:
    matrices: Tensor
    xyz: Tensor
    face_sha256: str
    bind_xyz_sha256: str
    bind_joint_sha256: str
    axis_sequence_sha256: str
    conditioning_sha256: str
    authority: str="PREDICTED_OBSERVATION_POSE_HYPOTHESIS"


def predict_v8_observation_pose_v1(model,outcome,*,condition_memory):
    """Explicit opt-in, same pose bridge, current emitted articulation order.

    condition_memory must come from the same observation flow, not a native
    rig or target pose. Retains gradients for future observation objectives.
    """
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or outcome.get("authority") not in (
                "UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
                "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION")):
        raise ValueError("MATERIAL_OBSERVATION_POSE_DOMAIN")
    memory=outcome.get("condition_memory")
    if memory is None or not torch.equal(memory,condition_memory):
        raise ValueError("MATERIAL_OBSERVATION_POSE_CONDITION_PARENT_DRIFT")
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    return _indexed_observation_pose_v1(model.tessa.material_domain.record_pose_bridge,
        b,m["emitted_articulation"],condition_memory,tuple(m["parents"]),
        m["hard"][0],faces,m["seq"])


def _indexed_observation_pose_v1(bridge,bind,articulation,memory,parents,skin,faces,sequence):
    """Same matrix and LBS operator in native warmup and generated prediction."""
    matrices=bridge.matrices(articulation,memory,bind.joint_xyz,parents)
    xyz=bind_to_canonical_v1(bind.xyz,skin,matrices)
    return MaterialObservationPoseV1(matrices,xyz,tensor_sha256_v1(faces),
        tensor_sha256_v1(bind.xyz),tensor_sha256_v1(bind.joint_xyz),
        axis_sequence_digest_v1(sequence),tensor_sha256_v1(memory))


def replay_v8_observation_pose_v1(outcome,pose,skin):
    if type(pose) is not MaterialObservationPoseV1 or pose.authority!="PREDICTED_OBSERVATION_POSE_HYPOTHESIS":
        raise ValueError("MATERIAL_OBSERVATION_POSE_REQUIRED")
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    f=outcome.get("faces",outcome.get("bind_faces"))
    if (pose.face_sha256!=tensor_sha256_v1(f)
            or pose.bind_xyz_sha256!=tensor_sha256_v1(b.xyz)
            or pose.bind_joint_sha256!=tensor_sha256_v1(b.joint_xyz)
            or pose.axis_sequence_sha256!=axis_sequence_digest_v1(m["seq"])
            or pose.conditioning_sha256!=tensor_sha256_v1(outcome["condition_memory"])):
        raise ValueError("MATERIAL_OBSERVATION_POSE_PARENT_DRIFT")
    if (pose.matrices.shape!=(len(b.joint_xyz),4,4)
            or pose.matrices.device!=b.xyz.device or not pose.matrices.is_floating_point()
            or not bool(torch.isfinite(pose.matrices).all())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_MATRIX_DOMAIN")
    r=pose.matrices[:,:3,:3].double()
    eye=torch.eye(3,device=r.device,dtype=r.dtype).expand_as(r)
    if (not torch.allclose(r.transpose(-1,-2)@r,eye,atol=1e-5,rtol=0)
            or bool((torch.linalg.det(r)<=0).any())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_RIGID_HOLD")
    # The same rigid joint forest must preserve every nonroot pivot offset.
    p=b.joint_xyz.double()
    actual=(r@p[...,None]).squeeze(-1)+pose.matrices[:,:3,3].double()
    for i,parent in enumerate(m["parents"]):
        if parent>=0 and not torch.allclose(actual[i],
                r[parent]@p[i]+pose.matrices[parent,:3,3].double(),atol=1e-5,rtol=1e-6):
            raise ValueError("MATERIAL_OBSERVATION_POSE_FK_HOLD")
    claimed=bind_to_canonical_v1(b.xyz,m["hard"][0],pose.matrices)
    if not torch.equal(claimed,pose.xyz):
        raise ValueError("MATERIAL_OBSERVATION_POSE_REPLAY_DRIFT")
    return bind_to_canonical_v1(b.xyz,skin.to(b.xyz),pose.matrices)


@dataclass(frozen=True)
class NativeObservationPoseTargetsV1:
    """Measured source pose of the SINGLE original rendered observation.

    All indices refer to the independently admitted native actor. Masks are
    reviewed evidence, not model visibility or unlabelled negative targets.
    Source matrices are world-space skin actions, not local TRS.
    """
    source_skin_matrices: Tensor       # [J,4,4], original source units
    source_posed_xyz: Tensor           # [V,3], independent source evaluation
    vertex_mask: Tensor                # [V], comparable posed rows
    joint_rotation_mask: Tensor        # [J], independently observable/qualified local rotations
    root_translation_mask: Tensor      # [J], only independently qualified roots

    def binding_fields(self):
        return {name+"_sha256":tensor_sha256_v1(getattr(self,name)) for name in (
            "source_skin_matrices","source_posed_xyz","vertex_mask",
            "joint_rotation_mask","root_translation_mask")}


def _local_rotations(r,parents):
    return torch.stack([r[i] if p<0 else r[p].transpose(-1,-2)@r[i]
                        for i,p in enumerate(parents)])


def _require_rigid_pose(m,pivots,parents,*,tolerance=2e-5):
    from .material_record_pose_v1 import _parents
    _parents(parents,len(pivots))
    if (m.shape!=(len(pivots),4,4) or pivots.shape!=(len(pivots),3)
            or m.device!=pivots.device or not m.is_floating_point()
            or not bool(torch.isfinite(m).all() and torch.isfinite(pivots).all())
            or not torch.equal(m[:,3],m.new_tensor([0,0,0,1]).expand(len(m),4))):
        raise ValueError("MATERIAL_OBSERVATION_SOURCE_MATRIX_DOMAIN")
    r=m[:,:3,:3].double()
    if (not torch.allclose(r.transpose(-1,-2)@r,
            torch.eye(3,device=r.device,dtype=r.dtype).expand_as(r),atol=1e-5,rtol=0)
            or bool((torch.linalg.det(r)<=0).any())):
        raise ValueError("MATERIAL_OBSERVATION_SOURCE_NONRIGID_HOLD")
    x=pivots.double()
    posed=(r@x[...,None]).squeeze(-1)+m[:,:3,3].double()
    children=[i for i,p in enumerate(parents) if p>=0]
    if children:
        par=[parents[i] for i in children]
        expected=(r[par]@x[children,:,None]).squeeze(-1)+m[par,:3,3].double()
        if not bool(((posed[children]-expected).norm(dim=-1)<=tolerance).all()):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_FK_HOLD")
    return r,posed-x


def _native_observation_source_values_v1(*,targets,witness,native_skin,canonical,
        native_bind_joints,parents):
    """Shared source numeric replay; registry qualification belongs to caller."""
    from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
    if type(targets) is not NativeObservationPoseTargetsV1:
        raise ValueError("MATERIAL_OBSERVATION_TARGET_TYPE")
    n,j=len(witness.vertices),native_skin.shape[-1]
    t=targets
    for x,shape in ((t.source_skin_matrices,(j,4,4)),(t.source_posed_xyz,(n,3))):
        if (x.shape!=shape or x.device!=native_skin.device or not x.is_floating_point()
                or x.requires_grad or not bool(torch.isfinite(x).all())):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_TARGET_DOMAIN")
    for x,shape in ((t.vertex_mask,(n,)),(t.joint_rotation_mask,(j,)),(t.root_translation_mask,(j,))):
        if x.shape!=shape or x.device!=native_skin.device or x.dtype!=torch.bool:
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_MASK_DOMAIN")
    roots=torch.tensor([p<0 for p in parents],device=native_skin.device,dtype=torch.bool)
    if (not bool(t.vertex_mask.any() and t.joint_rotation_mask.any())
            or bool((t.root_translation_mask&~roots).any())):
        raise ValueError("MATERIAL_OBSERVATION_SOURCE_SUPPORT_HOLD")
    with torch.no_grad():
        frame=canonical.frame
        source_m=frame.source_skin_to_anatomical(t.source_skin_matrices)
        source_bind=frame.to_anatomical(witness.vertices)
        source_y=frame.to_anatomical(t.source_posed_xyz)
        source_r,source_delta=_require_rigid_pose(source_m,native_bind_joints,parents)
        replay=bind_to_canonical_v1(source_bind,native_skin.double(),source_m)
        if not bool(((replay-source_y).norm(dim=-1)[t.vertex_mask]<=2e-5).all()):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_INDEPENDENT_REPLAY_HOLD")
        mass=tessa_vertex_surface_mass_v1(source_bind[None],witness.faces)[0].double()
        mass=mass*t.vertex_mask
        if not bool(mass.sum()>0):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_AREA_HOLD")
        mass=mass/mass.sum()
        local_target=_local_rotations(source_r,parents)
    return source_y,mass,local_target,source_delta


def native_observation_pose_terms_v1(*,prediction,student_bind,targets,witness,
        native_skin,canonical,native_bind_joints,parents):
    """Same-actor native-address warmup; no generated-to-native matching."""
    if type(prediction) is not MaterialObservationPoseV1:
        raise ValueError("MATERIAL_OBSERVATION_TARGET_TYPE")
    source_y,mass,local_target,source_delta=_native_observation_source_values_v1(
        targets=targets,witness=witness,native_skin=native_skin,canonical=canonical,
        native_bind_joints=native_bind_joints,parents=parents)
    n,j=len(witness.vertices),native_skin.shape[-1]
    t=targets
    if prediction.xyz.shape!=(n,3) or student_bind.joint_xyz.shape!=(j,3):
        raise ValueError("MATERIAL_OBSERVATION_STUDENT_ADDRESS_DRIFT")
    pred_r,pred_delta=_require_rigid_pose(prediction.matrices,student_bind.joint_xyz,parents)
    # P1 vertex-lumped native surface measure, anatomical length units.
    terms=dict(observation_position=(mass*(prediction.xyz.double()-source_y).square().sum(-1)).sum(),
        observation_local_rotation=(_local_rotations(pred_r,parents)[t.joint_rotation_mask]
                                    -local_target[t.joint_rotation_mask]).square().mean())
    if bool(t.root_translation_mask.any()):
        terms["observation_root_translation"]=(pred_delta[t.root_translation_mask]-
            source_delta[t.root_translation_mask]).square().mean()
    if any(not bool(torch.isfinite(v)) for v in terms.values()):
        raise ValueError("MATERIAL_OBSERVATION_POSE_LOSS_NONFINITE")
    return terms


def frozen_observation_pose_parent_sha256_v1(model):
    """Frozen observation graph including flow; excludes matrix head and downstream edit policy."""
    from .native_material_training_v1 import OBSERVATION_POSE_OWNERS,EDIT_OWNERS
    from .training_engine import content_fields_sha256,source_surface_tensor_sha256
    # The edit policy is not consumed by the native or free-bootstrap
    # observation pose objective. Bind it independently in its own stage.
    return content_fields_sha256({n:source_surface_tensor_sha256(t)
        for n,t in model.state_dict().items() if not n.startswith(OBSERVATION_POSE_OWNERS+EDIT_OWNERS)})


def material_observation_pose_fields_v1(model,teacher,state,manifest,*,sequence,canonical,
        canonical_axis,observation_grid_target,proposal,targets,registry,live_condition=None,return_state=False):
    from .native_material_training_v1 import record_proposal_binding_fields_v1
    from .material_live_iris_v8 import downstream_material_flow_condition_v8,downstream_condition_evidence_v8
    from .contracts import RSSvNextSceneState
    from .training_engine import content_fields_sha256
    from collections.abc import Mapping
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or type(targets) is not NativeObservationPoseTargetsV1):
        raise ValueError("MATERIAL_OBSERVATION_SINGLE_SOURCE_REQUIRED")
    state,fields=downstream_material_flow_condition_v8(model,teacher,state,manifest,proposal=proposal,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,registry=registry,live_condition=live_condition)
    if (not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
            or state.observed_rgba.shape[:3]!=(1,1,4) or state.camera_features is not None):
        raise ValueError("MATERIAL_OBSERVATION_SINGLE_SOURCE_REQUIRED")
    key=teacher.source_qualification_key
    pf=record_proposal_binding_fields_v1(state,proposal)
    upstream=registry.get(key+":record_proposal")
    if (not isinstance(upstream,Mapping) or upstream.get("upstream_execution_qualified") is not True
            or upstream.get("dataset_manifest_sha256")!=manifest
            or upstream.get("source_qualification_key")!=key
            or any(upstream.get(k)!=v for k,v in pf.items())):
        raise ValueError("MATERIAL_OBSERVATION_PROPOSAL_PARENT_HOLD")
    result=dict(schema="RSSvNext.NativeObservationPoseTeacher.v3",
        **downstream_condition_evidence_v8(fields),
        dataset_manifest_sha256=manifest,source_qualification_key=key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        material_flow_receipt_sha256=content_fields_sha256(fields),
        frozen_observation_pose_parent_sha256=frozen_observation_pose_parent_sha256_v1(model),
        original_observed_rgba_sha256=fields["observed_rgba_sha256"],
        anatomical_frame_sha256=canonical.frame.sha256(),**targets.binding_fields(),
        original_render_pose_same_actor_independently_qualified=True,
        source_rigid_fk_and_independent_indexed_pose_qualified=True,
        rotation_and_translation_masks_independently_qualified=True,
        native_pose_target_loss_only=True,
        frozen_native_codec_stationary_fsq_and_flow_qualified=True,
        rights_source_qualified=True)
    return (result,state) if return_state else result


def material_observation_pose_objective_v1(model,*,teacher,state,sequence,manifest,registry,
        canonical,canonical_axis,observation_grid_target,proposal,targets,weights=None,
        generated_policy=None,live_condition=None):
    """Native-address warmup or explicitly qualified free-generated refinement.

    With no generated policy this is the native-address warmup.

    Does NOT establish free-generated pose quality. The exact same pose bridge
    is used in inference, with its emitted articulation instead of native rows.
    No optimizer is touched here; NativeMaterialTrainer owns the stage step.
    """
    from .native_factory_source_use_v8 import require_native_objective_source_v8
    require_native_objective_source_v8(teacher,registry)
    from collections.abc import Mapping
    from math import isfinite
    from .native_material_training_v1 import OBSERVATION_POSE_OWNERS,_stationary_material_replay_v1
    if (model.training or model.tessa.material_domain.training
            or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or any(p.requires_grad!=n.startswith(OBSERVATION_POSE_OWNERS)
                   for n,p in model.named_parameters())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_STAGE_NOT_CONFIGURED")
    expected,state=material_observation_pose_fields_v1(model,teacher,state,manifest,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,proposal=proposal,targets=targets,
        registry=registry,live_condition=live_condition,return_state=True)
    row=registry.get(teacher.source_qualification_key+":native_observation_pose")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_OBSERVATION_POSE_RECEIPT_HOLD")
    if generated_policy is not None:
        return _generated_observation_pose_objective_v1(model,teacher=teacher,state=state,
            sequence=sequence,manifest=manifest,registry=registry,canonical=canonical,
            proposal=proposal,targets=targets,native_fields=expected,
            policy=generated_policy,weights=weights)
    with torch.no_grad():
        replay=_stationary_material_replay_v1(model,teacher=teacher,sequence=sequence,
            manifest=manifest,registry=registry,canonical=canonical,canonical_axis=canonical_axis)
        memory=model.tessa.material_domain.record_flow_memory_v1(state,proposal)
        _,native_joints,_=canonical.bind_evaluation(teacher.source_face_witness,teacher.native_skin,
            manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    w=teacher.source_face_witness
    pred=_indexed_observation_pose_v1(model.tessa.material_domain.record_pose_bridge,
        replay["bind"],replay["out"].articulation_h,memory,replay["parents"],
        replay["hard"][0],w.faces,replay["sequence"])
    terms=native_observation_pose_terms_v1(prediction=pred,student_bind=replay["bind"],
        targets=targets,witness=w,native_skin=teacher.native_skin,canonical=canonical,
        native_bind_joints=native_joints,parents=replay["parents"])
    weighted=_observation_weighted_terms_v1(terms,weights)
    return dict(loss=sum(v*w for v,w in weighted.values()),terms=terms,weighted_terms=weighted,
        observation_pose=pred,native_free_record_topology_verified=True,
        authority="NATIVE_ADDRESSED_OBSERVATION_POSE_WARMUP_NOT_FREE_GENERATED_POSE",
        source_fsq_payload_teacher_forced=True,training_admission=False)


def _observation_weighted_terms_v1(terms,weights):
    from collections.abc import Mapping
    from math import isfinite
    if weights is None:
        weights={k:1. for k in terms}  # baseline only
    if (not isinstance(weights,Mapping) or set(weights)!=set(terms)
            or any(type(v) not in (int,float) or not isfinite(v) or v<=0 for v in weights.values())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_WEIGHTS")
    return {k:(v,float(weights[k])) for k,v in terms.items()}


@dataclass(frozen=True)
class GeneratedObservationPosePolicyV1:
    """Explicit bounded trial. No native counts, mesh, skin or joint inputs."""
    seed: int
    steps: int
    max_faces: int
    max_steps_per_owner: int
    max_candidate_slots: int
    max_samples: int
    bandwidths: tuple[float,...]
    reference_cycle_limit: float
    rigid_local_offset_limit: float
    generation_chunk: int = 512
    trace_chunk: int = 256
    executable_constraint_operators: tuple[str,...] = ()

    def binding_fields(self):
        from math import isfinite
        from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
        if (type(self.seed) is not int or not 0<=self.seed<2**63
                or type(self.steps) is not int or not 1<=self.steps<=256
                or any(type(x) is not int or x<1 for x in (
                    self.max_faces,self.max_steps_per_owner,self.max_candidate_slots))
                or type(self.max_samples) is not int or not 3<=self.max_samples<=8192
                or any(type(x) is not int or not 1<=x<=1024 for x in (
                    self.generation_chunk,self.trace_chunk))
                or type(self.bandwidths) is not tuple or not 1<=len(self.bandwidths)<=16
                or any(type(x) not in (int,float) or not isfinite(x) or x<=0 for x in self.bandwidths)
                or any(type(x) not in (int,float) or not isfinite(x) or x<0 for x in (
                    self.reference_cycle_limit,self.rigid_local_offset_limit))
                or type(self.executable_constraint_operators) is not tuple
                or len(set(self.executable_constraint_operators))!=len(self.executable_constraint_operators)
                or any(x not in RIG_CONSTRAINT_OPERATOR_IDS_V1 for x in self.executable_constraint_operators)):
            raise ValueError("MATERIAL_GENERATED_OBSERVATION_POLICY")
        return dict(seed=self.seed,steps=self.steps,max_faces=self.max_faces,
            max_steps_per_owner=self.max_steps_per_owner,max_candidate_slots=self.max_candidate_slots,
            max_samples=self.max_samples,bandwidths=list(self.bandwidths),
            reference_cycle_limit=self.reference_cycle_limit,
            rigid_local_offset_limit=self.rigid_local_offset_limit,
            generation_chunk=self.generation_chunk,trace_chunk=self.trace_chunk,
            executable_constraint_operators=list(self.executable_constraint_operators),
            surface_measure_policy="REFERENCE_TRACE_AND_POSED_AREA_QUADRATURE_MMD_V1")

    def bootstrap(self,model,state,proposal,*,allow_proposal_recovery=False):
        self.binding_fields()
        if type(allow_proposal_recovery) is not bool:
            raise ValueError("MATERIAL_BOOTSTRAP_RECOVERY_POLICY_DOMAIN")
        # Never permit external callers to inject an outcome or source counts.
        generator=torch.Generator(device=state.scene_triplanes.device).manual_seed(self.seed)
        return model.propose_record_bind_mechanics_v1(state,proposal,steps=self.steps,
            max_faces=self.max_faces,max_steps_per_owner=self.max_steps_per_owner,
            max_candidate_slots=self.max_candidate_slots,chunk=self.generation_chunk,
            generator=generator,executable_constraint_operators=self.executable_constraint_operators,
            **({"allow_proposal_recovery":True} if allow_proposal_recovery else {}),
            canonical_limits=dict(reference_cycle=self.reference_cycle_limit,
                rigid_local_offset=self.rigid_local_offset_limit))


def generated_observation_pose_fields_v1(native_fields,policy):
    """Distinct external qualification for global, unpaired surface comparison.

    Native position masks alone are insufficient to qualify this loss.
    The registry producer must establish full common-frame surface support.
    """
    from .training_engine import content_fields_sha256
    if (type(policy) is not GeneratedObservationPosePolicyV1
            or native_fields.get("schema")!="RSSvNext.NativeObservationPoseTeacher.v3"):
        raise ValueError("MATERIAL_GENERATED_OBSERVATION_RECEIPT_DOMAIN")
    return dict(schema="RSSvNext.GeneratedObservationPoseTeacher.v3",
        dataset_manifest_sha256=native_fields["dataset_manifest_sha256"],
        source_qualification_key=native_fields["source_qualification_key"],
        native_observation_receipt_sha256=content_fields_sha256(native_fields),
        generated_observation_policy_sha256=content_fields_sha256(policy.binding_fields()),
        full_reference_and_observation_surface_independently_qualified=True,
        absolute_anatomical_frame_surface_positions_qualified=True,
        no_native_to_generated_address_correspondence=True,
        source_pose_target_loss_only=True)


def generated_observation_surface_terms_v1(*,native_reference,native_posed,native_faces,
        generated_reference,generated_posed,generated_faces,max_samples,bandwidths,chunk):
    """Compare independently indexed surfaces, not matched vertices or joints.

    Trace joint distribution couples each actor's own reference location and
    observation displacement. Posed measure compares geometry after action.
    Detached area quadrature masses are sampling weights, not learned labels;
    separate differentiable total posed area residual measures collapse.
    """
    from .material_record_behavior_v1 import surface_trace_v1,trace_mmd_v1
    if any(t.requires_grad for t in (native_reference,native_posed,generated_reference)):
        raise ValueError("MATERIAL_GENERATED_OBSERVATION_FROZEN_REFERENCE_REQUIRED")
    with torch.no_grad():
        source_trace=surface_trace_v1(native_reference,native_faces,native_posed[None],
            max_samples=max_samples)
        source_posed=surface_trace_v1(native_posed,native_faces,native_posed[None],
            max_samples=max_samples)
    student_trace=surface_trace_v1(generated_reference,generated_faces,generated_posed[None],
        max_samples=max_samples)
    student_posed=surface_trace_v1(generated_posed,generated_faces,generated_posed[None],
        max_samples=max_samples)
    terms=dict(
        observation_surface_trace=trace_mmd_v1(student_trace,source_trace,
            bandwidths=bandwidths,chunk=chunk),
        observation_posed_surface=trace_mmd_v1(student_posed,source_posed,
            bandwidths=bandwidths,chunk=chunk,geometry_only=True),
        observation_posed_area=((student_posed.area-source_posed.area)/source_posed.area).square())
    if any(not bool(torch.isfinite(v)) for v in terms.values()):
        raise ValueError("MATERIAL_GENERATED_OBSERVATION_LOSS_NONFINITE")
    return terms


def _generated_observation_pose_objective_v1(model,*,teacher,state,sequence,manifest,registry,
        canonical,proposal,targets,native_fields,policy,weights):
    from collections.abc import Mapping
    from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
    expected=generated_observation_pose_fields_v1(native_fields,policy)
    row=registry.get(teacher.source_qualification_key+":generated_observation_pose")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_GENERATED_OBSERVATION_RECEIPT_HOLD")
    if targets.vertex_mask.dtype!=torch.bool or not bool(targets.vertex_mask.all()):
        raise ValueError("MATERIAL_GENERATED_OBSERVATION_PARTIAL_SURFACE_HOLD")
    w=teacher.source_face_witness
    auth=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    # Source truth is validated separately; never sent to bootstrap or bridge.
    with torch.no_grad():
        source_reference,_,_=canonical.admit(w,teacher.native_skin,**auth)
        _,native_joints,_=canonical.bind_evaluation(w,teacher.native_skin,**auth)
        _,source_parents=axis_joint_rest_from_sequence_v1(sequence,model.axis.config)
        source_posed,_,_,_=_native_observation_source_values_v1(targets=targets,
            witness=w,native_skin=teacher.native_skin,canonical=canonical,
            native_bind_joints=native_joints,parents=source_parents)
        candidate=policy.bootstrap(model,state,proposal)
    if (candidate.get("authority")!="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP"
            or candidate.get("compiler_admission") is not False):
        raise ValueError("MATERIAL_GENERATED_OBSERVATION_BOOTSTRAP_DOMAIN")
    prediction=predict_v8_observation_pose_v1(model,candidate,
        condition_memory=candidate["condition_memory"])
    # Same exact runtime FK/LBS and content-addressed material rows.
    posed=replay_v8_observation_pose_v1(candidate,prediction,candidate["mechanics"]["hard"][0])
    terms=generated_observation_surface_terms_v1(native_reference=source_reference,
        native_posed=source_posed,native_faces=w.faces,
        generated_reference=candidate["canonical_xyz"],generated_posed=posed,
        generated_faces=candidate["bind_faces"],max_samples=policy.max_samples,
        bandwidths=policy.bandwidths,chunk=policy.trace_chunk)
    weighted=_observation_weighted_terms_v1(terms,weights)
    return dict(loss=sum(v*a for v,a in weighted.values()),terms=terms,weighted_terms=weighted,
        observation_pose=prediction,
        authority="FREE_GENERATED_OBSERVATION_POSE_SURFACE_REFINEMENT_NOT_PRODUCT_PROOF",
        source_fsq_payload_teacher_forced=False,native_to_generated_correspondence=False,
        source_vertex_count=len(w.vertices),generated_vertex_count=len(posed),
        source_joint_count=teacher.native_skin.shape[-1],
        generated_joint_count=len(candidate["bind_relation"].joint_xyz),
        training_admission=False)
