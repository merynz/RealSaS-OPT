"""F04/F10/F12/F13/F15: join exact optional native targets to existing losses.

All registry rows are external inputs. Missing channels are omitted; a
provided but invalid channel fails closed. No physical absence, socket,
material or source pose is inferred from a model prediction.
"""
from collections.abc import Mapping
from dataclasses import replace
import numpy as np
import torch

from .native_pose_replay_v8 import replay_native_pose_bank_v8
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.native_indexed_authored_pose_v1 import NativeIndexedAuthoredPoseV1,SCHEMA as POSE_SCHEMA,ADMISSION as POSE_ADMISSION
from models.rss_vnext.native_material_appearance_v1 import NativeMaterialAppearanceV1,admit_native_material_appearance_v1
from models.rss_vnext.material_slr_v1 import NativeMaterialSLRTargetsV1
from models.rss_vnext.material_slr_subset_v1 import NativeSLRSubsetV1
from models.rss_vnext.material_control_relation_v1 import NativeControlRelationTargetsV1
from models.rss_vnext.material_indexed_socket_v1 import NativeIndexedSocketTargetsV1,NativeIndexedOpenPinTargetsV1
from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import NativeJointFunctionTargetsV1

CHANNELS=("native_authored_pose","native_material_appearance","slr_targets","slr_subset",
          "control_relation_targets","indexed_socket_targets","indexed_open_pin_targets","joint_function_targets","joint_morphology_targets")


def _sha(s):
    return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def _match(row,fields,reason):
    if not isinstance(row,Mapping) or any(
            (row.get(k) is not v if type(v) is bool else row.get(k)!=v) for k,v in fields.items()):
        raise ValueError(reason)


def _numpy(x):
    if not isinstance(x,torch.Tensor) or x.requires_grad:
        raise ValueError("FACTORY_CONDITIONAL_DETACHED_SOURCE_REQUIRED")
    return x.detach().cpu().numpy()


def prepare_authored_pose_candidate_v8(*,teacher,matrices,posed_xyz,vertex_mask,
        native_joint_order_sha256,source_pose_ids,independent_evaluator_sha256,
        max_work=128_000_000):
    """F10 candidate from actual independent source poses, not generated frames."""
    w=teacher.source_face_witness
    if (native_joint_order_sha256!=teacher.native_skin_joint_order_sha256
            or not _sha(independent_evaluator_sha256)
            or type(source_pose_ids) is not tuple or len(source_pose_ids)!=len(matrices)
            or any(not _sha(p) for p in source_pose_ids) or len(set(source_pose_ids))!=len(source_pose_ids)
            or any(t.device!=w.vertices.device for t in (matrices,posed_xyz,vertex_mask))):
        raise ValueError("FACTORY_AUTHORED_POSE_IDENTITY")
    report=replay_native_pose_bank_v8(_numpy(w.vertices),_numpy(teacher.native_skin),
        _numpy(matrices),_numpy(posed_xyz),_numpy(vertex_mask),max_work=max_work)
    pose=NativeIndexedAuthoredPoseV1(matrices.detach()[None],posed_xyz.detach()[None],vertex_mask.detach()[None])
    ident=dict(schema="BUSTED.NativeAuthoredPoseCandidate.v8",native_teacher_sha256=teacher.receipt_sha256(),
        native_joint_order_sha256=native_joint_order_sha256,source_pose_ids=list(source_pose_ids),
        independent_evaluator_sha256=independent_evaluator_sha256,
        matrices_sha256=tensor_sha256_v1(pose.matrices),posed_xyz_sha256=tensor_sha256_v1(pose.posed_vertices),
        vertex_mask_sha256=tensor_sha256_v1(pose.vertex_mask),numeric_replay=report)
    return dict(target=pose,identity=ident,candidate_sha256=digest_json(ident),teacher_admission=False)


def prepare_corner_appearance_candidate_v8(*,teacher,raw_candidate,face_ids,barycentric,
        sampled_uv,sampled_rgba,area_fractions,independent_sampler_sha256,appearance_measurement_sha256,
        allow_untextured_uvless=False,native_trs_record=None):
    """F12 native UV-addressed measured base colour, with replayed bind area.

    The source sampler supplies measured straight sRGB base colour/effective
    opacity, not lit pixels. This bridge verifies native corner interpolation
    and the quadrature mass, not the actual material shader evaluation.
    UV-less rows are allowed only by explicit policy for source materials\n    without a base-colour texture. Their zero UV is not a measured UV.
    """
    w=teacher.source_face_witness;a=raw_candidate["arrays"];ident=raw_candidate["identity"]
    if (raw_candidate.get("candidate_sha256")!=digest_json(ident)
            or ident["arrays"]!={k:array_digest_v1(v) for k,v in a.items()}
            or ident["source_asset_sha256"]!=w.source_asset_sha256
            or not np.array_equal(a["faces"],_numpy(w.faces))
            or not all(_sha(s) for s in (independent_sampler_sha256,appearance_measurement_sha256))):
        raise ValueError("FACTORY_APPEARANCE_NATIVE_SOURCE_DRIFT")
    # The original rigid-source path retains exact raw coordinates. The
    # native TRS path must prove its scaled bind chart with the shared F00
    # join; neither a caller-chosen scale nor nearest geometry is accepted.
    chart_fields={}
    if native_trs_record is None:
        if not np.array_equal(a["bind_vertices"],_numpy(w.vertices)):
            raise ValueError("FACTORY_APPEARANCE_NATIVE_SOURCE_DRIFT")
    else:
        from .native_trs_record_v1 import verify_native_trs_source_join_v1
        _,_,z,_=verify_native_trs_source_join_v1(raw_candidate,native_trs_record)
        vx=_numpy(w.vertices)
        if (vx.dtype!=np.float32 or not np.array_equal(vx,z["bind_vertices"].astype(np.float32))
                or not np.isfinite(vx).all()):
            raise ValueError("FACTORY_APPEARANCE_NATIVE_TRS_WITNESS_CHART_DRIFT")
        chart_fields=dict(native_trs_binder_sha256=native_trs_record.candidate_sha256,
            bind_chart_policy="EXACT_F00_TRS_BIND_CHART_FP32_WITNESS_V1",
            input_scale=float(z["input_scale"]),reference_state_id=native_trs_record.reference_state_id)
    ids,b,uv,rgba,q=map(_numpy,(face_ids,barycentric,sampled_uv,sampled_rgba,area_fractions))
    n=len(ids)
    if (ids.shape!=(n,) or ids.dtype.kind not in "iu" or not 1<=n<=2_000_000
            or np.any(ids<0) or np.any(ids>=len(w.faces))
            or b.shape!=(n,3) or uv.shape!=(n,2) or rgba.shape!=(n,4) or q.shape!=(n,)
            or any(x.dtype.kind!="f" or not np.isfinite(x).all() for x in (b,uv,rgba,q))
            or np.any(b<0) or not np.allclose(b.sum(1),1,atol=1e-6,rtol=0)
            or np.any((rgba<0)|(rgba>1)) or np.any(q<=0)
            or np.any(np.bincount(ids,weights=q,minlength=len(w.faces))>1+1e-6)
            or type(allow_untextured_uvless) is not bool
            or any(t.device!=w.vertices.device for t in (face_ids,barycentric,sampled_uv,sampled_rgba,area_fractions))):
        raise ValueError("FACTORY_APPEARANCE_SAMPLE_DOMAIN")
    known_uv=a["triangle_uv_valid"][ids]
    if not known_uv.all():
        if not allow_untextured_uvless:
            raise ValueError("FACTORY_APPEARANCE_UV_REQUIRED")
        for mid in np.unique(a["material_ids"][ids[~known_uv]]):
            if int(mid)!=-1 and "baseColorTexture" in ident["materials"][int(mid)].get("pbrMetallicRoughness",{}):
                raise ValueError("FACTORY_APPEARANCE_TEXTURE_UV_REQUIRED")
        if np.any(uv[~known_uv]!=0):
            raise ValueError("FACTORY_APPEARANCE_UNKNOWN_UV_SENTINEL")
    predicted_uv=np.einsum("na,nad->nd",b.astype(np.float64),a["triangle_uv_gltf"][ids].astype(np.float64))
    uv_error=float(np.max(abs(predicted_uv-uv)))
    if uv_error>2e-6:raise ValueError("FACTORY_APPEARANCE_CORNER_UV_DRIFT")
    x=_numpy(w.vertices).astype(np.float64)[a["faces"]]
    area=.5*np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=-1)
    mass=area[ids]*q.astype(np.float64)
    if np.any(mass<=0):raise ValueError("FACTORY_APPEARANCE_AREA_HOLD")
    provenance=dict(schema="BUSTED.NativeCornerAppearanceCandidate.v8",
        raw_source_candidate_sha256=raw_candidate["candidate_sha256"],
        source_witness_sha256=w.receipt_sha256(),independent_sampler_sha256=independent_sampler_sha256,
        appearance_measurement_sha256=appearance_measurement_sha256,face_ids_sha256=tensor_sha256_v1(face_ids),
        barycentric_sha256=tensor_sha256_v1(barycentric),sample_uv_sha256=tensor_sha256_v1(sampled_uv),
        rgba_sha256=tensor_sha256_v1(sampled_rgba),area_fraction_sha256=tensor_sha256_v1(area_fractions),
        mass_sha256=array_digest_v1(mass),max_uv_error=uv_error,
        color_scope="MEASURED_NATIVE_STRAIGHT_SRGB_BASE_COLOR_NOT_LIT_RENDER",
        mass_scope="NATIVE_BIND_AREA_TIMES_EXPLICIT_QUADRATURE_FRACTION")
    provenance.update(chart_fields)
    if allow_untextured_uvless:
        provenance.update(uv_valid_sha256=array_digest_v1(known_uv),
            uv_policy="EXPLICIT_UVLESS_UNTEXTURED_SOURCE_ALLOWED")
    appearance=NativeMaterialAppearanceV1(face_ids,barycentric,sampled_rgba,
        torch.from_numpy(mass).to(device=face_ids.device),digest_json(provenance))
    return dict(target=appearance,identity=provenance,candidate_sha256=digest_json(provenance),teacher_admission=False)


def _pose_fields(teacher,pose,manifest):
    w=teacher.source_face_witness
    return dict(schema=POSE_SCHEMA,admission_status=POSE_ADMISSION,
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=w.source_asset_sha256,native_face_witness_sha256=w.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        axis_teacher_sequence_sha256=teacher.axis_teacher_sequence_sha256,
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        source_matrices_sha256=tensor_sha256_v1(pose.matrices),
        source_posed_vertices_sha256=tensor_sha256_v1(pose.posed_vertices),
        source_pose_vertex_mask_sha256=tensor_sha256_v1(pose.vertex_mask),
        independently_observed_native_pose=True,canonical_source_joint_order_verified=True,
        masked_vertices_lbs_comparable=True,source_pose_loss_only=True,rights_source_qualified=True)


def bind_conditional_native_v8(*,model,base,channels,slr_subset_budgets=None):
    """Validate optional native inputs and return only existing objective kwargs.

    The native loss owners remain the final domain/gradient authority.
    The joined profile records actual receipt digests, including optional
    fields not covered by the historical teacher's receipt_sha256().
    """
    if not isinstance(channels,Mapping) or not set(channels)<=set(CHANNELS):
        raise ValueError("FACTORY_CONDITIONAL_CHANNEL_DOMAIN")
    out=dict(base);teacher=out["teacher"];w=teacher.source_face_witness
    sequence=out["sequence"];canonical=out["canonical"];axis=out["canonical_axis"]
    manifest=out["manifest"];key=teacher.source_qualification_key;registry=out["registry"]
    auth=dict(manifest=manifest,source_key=key,registry=registry)
    identity={k:None for k in CHANNELS};terms={};provenance={}
    def unwrap(channel,suffix,value):
        if not isinstance(value,Mapping):
            return value
        ident=value.get("identity")
        if (channel not in ("native_authored_pose","native_material_appearance")
                or not isinstance(ident,Mapping) or value.get("candidate_sha256")!=digest_json(ident)
                or value.get("teacher_admission") is not False):
            raise ValueError("FACTORY_CONDITIONAL_CANDIDATE_IDENTITY:"+channel)
        pin=value["candidate_sha256"];target=value["target"]
        if channel=="native_authored_pose":
            _match(ident,dict(schema="BUSTED.NativeAuthoredPoseCandidate.v8",
                native_teacher_sha256=teacher.receipt_sha256(),
                matrices_sha256=tensor_sha256_v1(target.matrices),
                posed_xyz_sha256=tensor_sha256_v1(target.posed_vertices),
                vertex_mask_sha256=tensor_sha256_v1(target.vertex_mask)),"FACTORY_CONDITIONAL_POSE_CANDIDATE_DRIFT")
        elif (ident.get("schema")!="BUSTED.NativeCornerAppearanceCandidate.v8"
                or ident.get("source_witness_sha256")!=w.receipt_sha256()
                or target.source_appearance_sha256!=pin):
            raise ValueError("FACTORY_CONDITIONAL_APPEARANCE_CANDIDATE_DRIFT")
        _match(registry.get(key+suffix),dict(factory_channel_candidate_sha256=pin),
            "FACTORY_CONDITIONAL_EXTERNAL_CANDIDATE_HOLD:"+channel)
        provenance[channel]=pin
        return target
    def record(channel,suffix,fields):
        row=registry.get(key+suffix)
        _match(row,fields,"FACTORY_CONDITIONAL_RECEIPT_HOLD:"+channel)
        identity[channel]=digest_json(fields)
    for name,cls,suffix in (("native_authored_pose",NativeIndexedAuthoredPoseV1,":native_authored_pose"),
                            ("native_material_appearance",NativeMaterialAppearanceV1,":native_material_appearance")):
        value=unwrap(name,suffix,channels.get(name,getattr(teacher,name)))
        if value is None:
            if getattr(teacher,name) is not None:
                raise ValueError("FACTORY_CONDITIONAL_EMBEDDED_CHANNEL_CANNOT_DISAPPEAR")
            continue
        if type(value) is not cls:raise ValueError("FACTORY_CONDITIONAL_TARGET_TYPE:"+name)
        if name=="native_authored_pose":
            if value.matrices.ndim!=5 or value.matrices.shape[0]!=1 or value.posed_vertices.ndim!=4 or value.posed_vertices.shape[0]!=1 or value.vertex_mask.ndim!=3 or value.vertex_mask.shape[0]!=1:
                raise ValueError("FACTORY_CONDITIONAL_POSE_BATCH")
            record(name,suffix,_pose_fields(teacher,value,manifest))
            # Recheck actual numeric source replay; a matching external hash
            # alone is not a finite/mechanically comparable pose.
            replay_native_pose_bank_v8(_numpy(w.vertices),_numpy(teacher.native_skin),
                _numpy(value.matrices[0]),_numpy(value.posed_vertices[0]),_numpy(value.vertex_mask[0]))
            terms[name]=("authored_pose",)
        else:
            record(name,suffix,value.receipt_fields(w,manifest=manifest,source_key=key))
            terms[name]=("native_material_appearance",)
        teacher=replace(teacher,**{name:value})
    out["teacher"]=teacher
    admit_native_material_appearance_v1(teacher,manifest,registry)
    functions=channels.get("joint_function_targets",out.get("joint_function_targets"))
    embedded=out.get("joint_function_targets")
    if embedded is not None and (functions is None or type(functions) is not NativeJointFunctionTargetsV1
        or functions.receipt_fields(teacher,sequence,manifest=manifest)!=embedded.receipt_fields(teacher,sequence,manifest=manifest)):
        raise ValueError("FACTORY_CONDITIONAL_JOINT_FUNCTION_EMBEDDED_DRIFT")
    if functions is not None:
        head=getattr(model,"humanoid_auxiliary_joint_owner",None)
        if (type(functions) is not NativeJointFunctionTargetsV1 or
            getattr(head,"function_head",None) is None):
            raise ValueError("FACTORY_CONDITIONAL_JOINT_FUNCTION_POLICY")
        functions.admit(teacher,sequence,manifest=manifest,registry=registry)
        record("joint_function_targets",":native_joint_functions",
               functions.receipt_fields(teacher,sequence,manifest=manifest))
        out["joint_function_targets"]=functions;terms["joint_function_targets"]=("joint_function",)
    morphology=channels.get("joint_morphology_targets",out.get("joint_morphology_targets"))
    embedded=out.get("joint_morphology_targets")
    if morphology is not None or embedded is not None:
        from models.rss_vnext.native_semantic_standardization_v8 import NativeJointMorphologyTargetsV8
        head=getattr(model,"humanoid_auxiliary_joint_owner",None)
        if (type(morphology) is not NativeJointMorphologyTargetsV8
                or head is None or head.function_head is None
                or (embedded is not None and morphology.receipt_fields(teacher,sequence,manifest=manifest)
                    !=embedded.receipt_fields(teacher,sequence,manifest=manifest))):
            raise ValueError("FACTORY_CONDITIONAL_JOINT_MORPHOLOGY_HOLD")
        morphology.admit(teacher,sequence,manifest=manifest,registry=registry)
        record("joint_morphology_targets",":native_joint_morphology",
            morphology.receipt_fields(teacher,sequence,manifest=manifest))
        out["joint_morphology_targets"]=morphology
        terms["joint_morphology_targets"]=("joint_morphology",)
    slr=channels.get("slr_targets",out.get("slr_targets"));subset=channels.get("slr_subset")
    embedded_slr=out.get("slr_targets")
    if embedded_slr is not None and (type(slr) is not NativeMaterialSLRTargetsV1
            or slr.receipt_fields(w,manifest=manifest,source_key=key)
               !=embedded_slr.receipt_fields(w,manifest=manifest,source_key=key)):
        raise ValueError("FACTORY_CONDITIONAL_SLR_EMBEDDED_DRIFT")
    if (slr is not None or subset is not None) and model.cfg.material_slr_policy=="E0_GEOMETRY":
        raise ValueError("FACTORY_CONDITIONAL_SLR_POLICY_HOLD")
    if slr is not None:
        if type(slr) is not NativeMaterialSLRTargetsV1:raise ValueError("FACTORY_CONDITIONAL_SLR_TYPE")
        if slr.role_names!=model.tessa.material_domain.record_slr.role_names:
            raise ValueError("FACTORY_CONDITIONAL_SLR_ROLE_SCHEMA_DRIFT")
        slr.admit(w,**auth);record("slr_targets",":native_material_slr",slr.receipt_fields(w,manifest=manifest,source_key=key))
        expected=[]
        if model.cfg.material_slr_policy!="E1_ANONYMOUS_SUBSET" and bool((slr.role_ids>=0).any()):expected.append("slr_role")
        if len(slr.reviewed_pairs):expected.append("slr_instance")
        if not expected:raise ValueError("FACTORY_CONDITIONAL_SLR_NO_REVIEWED_SUPPORT")
        out["slr_targets"]=slr;terms["slr_targets"]=tuple(expected)
    if subset is not None:
        if (type(subset) is not NativeSLRSubsetV1 or not isinstance(slr_subset_budgets,Mapping)
                or set(slr_subset_budgets)!={"subdivision","max_faces","max_queries","max_layers","samples"}
                or any(type(v) is not int or v<1 for v in slr_subset_budgets.values())):
            raise ValueError("FACTORY_CONDITIONAL_SUBSET_POLICY")
        subset.admit(w,canonical,**auth);record("slr_subset",":native_slr_subset",
            subset.receipt_fields(w,canonical,manifest=manifest,source_key=key))
        out.update(slr_subset=subset,slr_subset_budgets=dict(slr_subset_budgets));terms["slr_subset"]=("slr_subset",)
    elif slr_subset_budgets is not None:raise ValueError("FACTORY_CONDITIONAL_UNUSED_SUBSET_BUDGET")
    def mechanical_candidate(channel,suffix,value,schema,tensor_fields):
        if not isinstance(value,Mapping):
            return value
        from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
        ident=value.get("identity");target=value.get("target");pin=value.get("candidate_sha256")
        if (not isinstance(ident,Mapping) or pin!=digest_json(ident)
                or value.get("teacher_admission") is not False
                or ident.get("schema")!=schema
                or ident.get("witness_sha256")!=w.receipt_sha256()
                or ident.get("axis_sha256")!=axis_sequence_digest_v1(sequence)):
            raise ValueError("FACTORY_CONDITIONAL_MECHANICAL_CANDIDATE_DRIFT:"+channel)
        for field,attribute in tensor_fields.items():
            t=getattr(target,attribute,None)
            if not isinstance(t,torch.Tensor) or ident.get(field)!=tensor_sha256_v1(t):
                raise ValueError("FACTORY_CONDITIONAL_MECHANICAL_TARGET_DRIFT:"+channel)
        if channel=="control_relation_targets" and ident.get("frame_sha256")!=canonical.frame.sha256():
            raise ValueError("FACTORY_CONDITIONAL_CONTROL_FRAME_DRIFT")
        if channel=="indexed_open_pin_targets" and (
                getattr(target,"native_pin_witness_sha256",None)!=pin
                or getattr(target,"heldout_host_only_intervention_sha256",None)!=ident.get("source_host_only_intervention_sha256")):
            raise ValueError("FACTORY_CONDITIONAL_PIN_EVIDENCE_DRIFT")
        _match(registry.get(key+suffix),dict(factory_channel_candidate_sha256=pin),
            "FACTORY_CONDITIONAL_EXTERNAL_CANDIDATE_HOLD:"+channel)
        provenance[channel]=pin
        return target
    control=mechanical_candidate("control_relation_targets",":native_control_relation",
        channels.get("control_relation_targets"),"BUSTED.NativeControlEvidenceCandidate.v8",
        {"bind_xyz_sha256":"bind_xyz","rotation_sha256":"reference_rotation","known_sha256":"known"})
    socket=mechanical_candidate("indexed_socket_targets",":native_indexed_socket",
        channels.get("indexed_socket_targets"),"BUSTED.NativeSocketEvidenceCandidate.v8",
        {"face_targets_sha256":"face_targets","known_sha256":"known"})
    pin=mechanical_candidate("indexed_open_pin_targets",":native_indexed_open_pin",
        channels.get("indexed_open_pin_targets"),"BUSTED.NativePinEvidenceCandidate.v8",
        {"pin_targets_sha256":"pin_targets","known_sha256":"known"})
    if isinstance(channels.get("indexed_open_pin_targets"),Mapping):
        ident=channels["indexed_open_pin_targets"]["identity"]
        if (socket is None or ident.get("socket_faces_sha256")!=tensor_sha256_v1(socket.face_targets)
                or ident.get("socket_known_sha256")!=tensor_sha256_v1(socket.known)):
            raise ValueError("FACTORY_CONDITIONAL_PIN_SOCKET_CANDIDATE_DRIFT")
    if control is not None:
        from models.axis.rig_program_model_v6 import RigTokenKindV6
        n=int((sequence.attention_mask[0].bool()&(sequence.kind_ids[0]==int(RigTokenKindV6.CONTROL))).sum())
        if (type(control) is not NativeControlRelationTargetsV1 or control.bind_xyz.shape!=(n,3)
                or control.reference_rotation.shape!=(n,3,3) or control.known.shape!=(n,)
                or control.known.dtype!=torch.bool or not bool(control.known.any())
                or any(t.device!=w.vertices.device or t.requires_grad for t in (control.bind_xyz,control.reference_rotation,control.known))
                or not bool(torch.isfinite(control.bind_xyz[control.known]).all()
                    and torch.isfinite(control.reference_rotation[control.known]).all())):
            raise ValueError("FACTORY_CONDITIONAL_CONTROL_TYPE_OR_DOMAIN")
        rot=control.reference_rotation[control.known].double()
        if (not torch.allclose(rot.transpose(-1,-2)@rot,torch.eye(3,device=rot.device,dtype=rot.dtype).expand_as(rot),atol=1e-6,rtol=0)
                or bool((torch.linalg.det(rot)<=0).any())):
            raise ValueError("FACTORY_CONDITIONAL_CONTROL_RIGID_HOLD")
        record("control_relation_targets",":native_control_relation",control.receipt_fields(w,sequence,canonical,axis,manifest=manifest,source_key=key))
        out["control_relation_targets"]=control;terms["control_relation_targets"]=("control_bind_position","control_reference_rotation")
    if socket is not None:
        anchor_events,_,_=model.anchor_face_correspondence._socket_anchor_positions(sequence)
        n=len(anchor_events)
        if (type(socket) is not NativeIndexedSocketTargetsV1 or not n
                or socket.face_targets.shape!=(n,2) or socket.known.shape!=(n,2)
                or socket.face_targets.dtype!=torch.long or socket.known.dtype!=torch.bool
                or any(t.device!=w.vertices.device for t in (socket.face_targets,socket.known))
                or not bool(socket.known.any()) or bool(((socket.face_targets[socket.known]<0)|
                    (socket.face_targets[socket.known]>len(w.faces))).any())):
            raise ValueError("FACTORY_CONDITIONAL_SOCKET_TYPE_OR_DOMAIN")
        both=socket.known.all(-1)&(socket.face_targets<len(w.faces)).all(-1)
        if bool(both.any()) and bool((w.face_component_ids[socket.face_targets[both,0]]==
                w.face_component_ids[socket.face_targets[both,1]]).any()):
            raise ValueError("FACTORY_CONDITIONAL_SOCKET_SAME_COMPONENT")
        record("indexed_socket_targets",":native_indexed_socket",socket.receipt_fields(w,sequence,canonical,manifest=manifest,source_key=key))
        out["indexed_socket_targets"]=socket;terms["indexed_socket_targets"]=("indexed_socket_face",)
    if pin is not None:
        if type(pin) is not NativeIndexedOpenPinTargetsV1 or socket is None:raise ValueError("FACTORY_CONDITIONAL_PIN_SOCKET_REQUIRED")
        if (not _sha(pin.native_pin_witness_sha256) or not _sha(pin.heldout_host_only_intervention_sha256)
                or pin.pin_targets.shape!=(len(socket.known),len(w.vertices)) or pin.known.shape!=pin.pin_targets.shape
                or pin.pin_targets.dtype!=torch.bool or pin.known.dtype!=torch.bool
                or any(t.device!=w.vertices.device for t in (pin.pin_targets,pin.known))
                or not bool(pin.known.any()) or bool((pin.pin_targets&~pin.known).any())):
            raise ValueError("FACTORY_CONDITIONAL_PIN_DOMAIN")
        active=pin.known.any(-1)
        if not bool(socket.known[active].all()) or bool(((socket.face_targets[active]<0)|(socket.face_targets[active]>=len(w.faces))).any()):
            raise ValueError("FACTORY_CONDITIONAL_PIN_DIRECTED_SOCKET_REQUIRED")
        from models.rss_vnext.native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
        for faces in (w.faces,w.incidence_faces()):
            boundary=torch.zeros(len(w.vertices),dtype=torch.bool,device=w.vertices.device)
            boundary[exact_open_boundary_edges_v1(faces).flatten()]=True
            if bool((pin.known&~boundary[None]).any()):raise ValueError("FACTORY_CONDITIONAL_PIN_HEM_HOLD")
        # Match the indexed loss owner: known pins belong to the held
        # surface, not another open component or the host itself.
        vc=torch.full((len(w.vertices),),-1,dtype=torch.long,device=w.vertices.device)
        vc.scatter_(0,w.faces.flatten(),w.face_component_ids.repeat_interleave(3))
        held=w.face_component_ids[socket.face_targets[active,0]]
        if bool((pin.known[active]&(vc[None]!=held[:,None])).any()):
            raise ValueError("FACTORY_CONDITIONAL_PIN_HELD_COMPONENT_DRIFT")
        record("indexed_open_pin_targets",":native_indexed_open_pin",pin.receipt_fields(w,sequence,canonical,socket,manifest=manifest,source_key=key))
        out["indexed_open_pin_targets"]=pin;terms["indexed_open_pin_targets"]=("indexed_open_pin",)
    return out,dict(channel_receipts=identity,producer_candidate_sha256=provenance,expected_terms={k:list(v) for k,v in terms.items()},
        slr_subset_budgets=None if slr_subset_budgets is None else dict(slr_subset_budgets),
        missing_channels_are_not_negative=True)
