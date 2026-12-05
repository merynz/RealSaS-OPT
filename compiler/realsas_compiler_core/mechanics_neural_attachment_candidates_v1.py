from __future__ import annotations

"""Join model-addressed contact hypotheses with exact canonical skin support.

This court describes candidate mechanics only. No semantic name, attention
score, geometric proximity, or common joint weight constitutes source contact.
No independent evidence is manufactured and no attachment is activated.
"""
from collections.abc import Mapping
import numpy as np
from .hashing import content_sha256
from .types import QualificationError
from .canonical_skin_ir_v2 import validate_canonical_skin_domain_v2

SCHEMA="RealSaS.Mechanics.NeuralAttachmentCandidates.v1"


def _check_hash(row,key):
    if not isinstance(row,Mapping) or row.get(key)!=content_sha256(
            {k:v for k,v in row.items() if k!=key}):
        raise QualificationError("NEURAL_ATTACHMENT_RECEIPT_HASH_DRIFT:"+key)


def _point(mesh,vertices,side):
    if not isinstance(side,Mapping):
        raise QualificationError("NEURAL_ATTACHMENT_FACE_DOMAIN")
    index=side.get("canonical_face_index")
    if type(index) is not int or not 0<=index<len(mesh.faces):
        raise QualificationError("NEURAL_ATTACHMENT_FACE_ADDRESS")
    face=mesh.faces[index]
    if list(face)!=side.get("canonical_vertex_ids"):
        raise QualificationError("NEURAL_ATTACHMENT_FACE_VERTEX_DRIFT")
    if any(vertices[v].component_id!=side.get("component_id") for v in face):
        raise QualificationError("NEURAL_ATTACHMENT_FACE_OWNER_DRIFT")
    b=np.asarray(side.get("barycentric"),dtype=np.float64)
    claimed=np.asarray(side.get("rest_point"),dtype=np.float64)
    if (b.shape!=(3,) or claimed.shape!=(3,) or not np.isfinite(b).all()
        or not np.isfinite(claimed).all() or np.min(b)<-1.e-10 or abs(b.sum()-1)>1.e-10):
        raise QualificationError("NEURAL_ATTACHMENT_BARYCENTRIC_DOMAIN")
    actual=b@np.asarray([vertices[v].P for v in face])
    if not np.allclose(actual,claimed,atol=1.e-9,rtol=0):
        raise QualificationError("NEURAL_ATTACHMENT_REST_POINT_DRIFT")
    return face,actual


V8_RIG_SCHEMA="RealSaS.RSSvNext.V8CanonicalRigSocketReplayReceipt.v1"
V8_SKIN_SCHEMA="RealSaS.RSSvNext.V8CanonicalSkinSocketReplayReceipt.v1"


def _structural_candidate(mesh,rig,vertices,weights,joints,by_component,controls,anchor,event,s,f):
    blockers=["INDEPENDENT_DIRECTED_CONTACT_AND_MODE_EVIDENCE_REQUIRED"]
    result={"anchor_event_index":event,"canonical_anchor_id":anchor.canonical_anchor_id,
        "held":s.get("held"),"holder":s.get("holder"),
        "candidate_mode":"UNKNOWN","joint_host_candidate":None,
        "structural_support":[],"blockers":blockers,
        "attachment_qualified":False}
    if s.get("held") is None or s.get("holder") is None:
        blockers.append("NO_DIRECTED_SURFACE_PAIR")
        return result
    held,pa=_point(mesh,vertices,s["held"])
    holder,pb=_point(mesh,vertices,s["holder"])
    hc=s["held"]["component_id"];bc=s["holder"]["component_id"]
    if hc==bc:
        raise QualificationError("NEURAL_ATTACHMENT_SAME_COMPONENT")
    # The exact skin rows, not the semantic category, determine this.
    all_held=by_component[hc]
    def exact_joint(ids):
        first=None
        for vid in ids:
            positive=tuple((j,w) for j,w in weights[vid] if w>0)
            if len(positive)!=1 or positive[0][1]!=1.:
                return None
            j=positive[0][0]
            if first is None:first=j
            elif first!=j:return None
        return first
    host=exact_joint(holder)
    held_joint=exact_joint(all_held)
    result["joint_host_candidate"]=host
    if host is not None and host==held_joint:
        result["structural_support"].append("COMMON_EXACT_JOINT_LBS")
    if anchor.parent_canonical_control_id is not None:
        c=controls.get(anchor.parent_canonical_control_id)
        if c is None or f.get("canonical_control_id")!=c.canonical_control_id:
            raise QualificationError("NEURAL_ATTACHMENT_CONTROL_ADDRESS")
        blockers.append("CONTROL_PARENT_TO_JOINT_TRANSPORT_NOT_QUALIFIED")
        result["control_target_joint_ids"]=list(c.target_canonical_joint_ids)
    elif anchor.parent_canonical_joint_id!=host:
        blockers.append("HOST_JOINT_ADDRESS_MISMATCH")
    # A PART is only a candidate when exclusive auxiliary joint
    # ownership and a host-parent boundary are visible in actual skin.
    part_members={}
    for chain in rig.chains:
        part=chain.metadata.get("mechanical_part_ordinal")
        if type(part) is int and part>=0:
            part_members.setdefault(part,set()).update(chain.canonical_joint_ids)
    held_influence={j for v in all_held for j,w in weights[v] if w>0}
    external_influence={j for v in vertices if vertices[v].component_id!=hc
                        for j,w in weights[v] if w>0}
    part_options=[]
    for part,js in sorted(part_members.items()):
        aux=js-{host}
        if (host is not None and len(aux)>=2
            and aux.issubset(held_influence) and not aux&external_influence
            and held_influence.issubset(aux|{host})
            and sum(joints[j].parent_canonical_joint_id==host for j in aux)==1
            and all(joints[j].parent_canonical_joint_id in aux|{host} for j in aux)
            and not any(aux&other for p,other in part_members.items() if p!=part)):
            part_options.append(part)
    result["articulated_part_candidates"]=part_options
    if len(part_options)==1:
        result["structural_support"].append("EXCLUSIVE_AUXILIARY_PART_LBS")
    result["rest_point_gap"]=float(np.linalg.norm(pa-pb))
    if f.get("state")!="REPLAYED_PARENT_REST_FRAME_HYPOTHESIS":
        blockers.append("PARENT_REST_FRAME_UNRESOLVED")
    blockers.append("DEFORMABLE_PIN_REQUIRES_INDEPENDENT_HEM_AND_PIN_PROGRAM")
    return result


def _measure_v8_socket_candidates(*,mesh,rig,skin,rig_receipt):
    """Replay bind addresses/skin support from the V8 reference-pose receipt.

    This is a candidate-only court. Trusted receipt provenance is established
    by the caller; content hashes alone never establish independent evidence.
    """
    from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1
    from .canonical_rig_ir_v2 import canonical_rig_lineage_hash_v2,validate_canonical_rig_domain_v2
    from .canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from .mechanics_control_solver_v1 import solve_control_pose_v1
    from .mechanics_attachment_frames_v1 import evaluate_attachment_world_frames_v1
    validate_canonical_mesh_domain_v1(mesh)
    validate_canonical_rig_domain_v2(rig)
    validate_canonical_skin_domain_v2(skin)
    if (mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
            or rig.rig_lineage_hash!=canonical_rig_lineage_hash_v2(rig)
            or skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
            or rig_receipt.get("canonical_mesh_lineage_hash")!=mesh.mesh_lineage_hash
            or rig_receipt.get("canonical_rig_lineage_hash")!=rig.rig_lineage_hash
            or rig_receipt.get("source_contact_qualified") is not False
            or rig_receipt.get("attachment_qualified") is not False):
        raise QualificationError("V8_NEURAL_ATTACHMENT_CANONICAL_PARENT_DRIFT")
    for name in ("execution_evidence_sha256","socket_execution_sha256",
                 "unified_checkpoint_sha256","original_source_content_sha256"):
        pin=rig_receipt.get(name)
        if type(pin) is not str or len(pin)!=64 or any(c not in "0123456789abcdef" for c in pin):
            raise QualificationError("V8_NEURAL_ATTACHMENT_EXECUTION_PIN")
    measure=rig_receipt.get("socket_measurement")
    _check_hash(measure,"measurement_sha256")
    if (measure.get("schema")!="RealSaS.RSSvNext.V8BindReferenceSocketMeasurement.v1"
            or measure.get("mesh_lineage_hash")!=mesh.mesh_lineage_hash
            or measure.get("socket_execution_sha256")!=rig_receipt["socket_execution_sha256"]
            or any(measure.get(k) is not False for k in (
                "source_contact_qualified","attachment_qualified","compiler_admission"))):
        raise QualificationError("V8_NEURAL_ATTACHMENT_MEASUREMENT_PARENT")
    rows=measure.get("rows")
    anchor_replay=measure.get("anchor_frame_replay")
    if (type(rows) is not list or len(rows)>128 or not isinstance(anchor_replay,Mapping)
            or anchor_replay.get("axis_sequence_sha256")!=measure.get("axis_sequence_sha256")
            or type(anchor_replay.get("rows")) is not list):
        raise QualificationError("V8_NEURAL_ATTACHMENT_ROW_DOMAIN")
    frames={}
    for row in anchor_replay["rows"]:
        if (not isinstance(row,Mapping) or type(row.get("anchor_event_index")) is not int
                or row["anchor_event_index"] in frames or type(row.get("anchor_ordinal")) is not int
                or row["anchor_ordinal"]<0 or row.get("attachment_qualified") is not False):
            raise QualificationError("V8_NEURAL_ATTACHMENT_ANCHOR_FRAME_DOMAIN")
        frames[row["anchor_event_index"]]=row
    vertices={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    weights={r.canonical_mesh_vertex_id:r.influences for r in skin.rows}
    joints={j.canonical_joint_id:j for j in rig.joints}
    controls={c.canonical_control_id:c for c in rig.controls}
    anchors={a.source_proposal_anchor_id:a for a in rig.attachment_anchors}
    if (set(vertices)!=set(weights) or any(j not in joints for r in weights.values() for j,_ in r)
            or len(anchors)!=len(rig.attachment_anchors)):
        raise QualificationError("V8_NEURAL_ATTACHMENT_CANONICAL_ADDRESS")
    by_component={}
    for vid,v in vertices.items():
        by_component.setdefault(v.component_id,[]).append(vid)
    rest_frames={}
    if rows:
        try:
            rest=solve_control_pose_v1(rig,())
            court=evaluate_attachment_world_frames_v1(rig,rest,control_state=())
            rest_frames={x.canonical_anchor_id:x for x in court.frames}
        except QualificationError:
            pass
    seen=set(); seen_anchors=set(); out=[]
    for row in rows:
        if not isinstance(row,Mapping) or row.get("attachment_qualified") is not False:
            raise QualificationError("V8_NEURAL_ATTACHMENT_ROW_DOMAIN")
        event=row.get("anchor_event_index")
        if type(event) is not int or event in seen or event not in frames:
            raise QualificationError("V8_NEURAL_ATTACHMENT_EVENT_ADDRESS")
        seen.add(event)
        f=frames[event]
        anchor=anchors.get("P:A:%04d"%f["anchor_ordinal"])
        if anchor is None or anchor.canonical_anchor_id in seen_anchors:
            raise QualificationError("V8_NEURAL_ATTACHMENT_ANCHOR_ADDRESS")
        seen_anchors.add(anchor.canonical_anchor_id)
        control_id=anchor.parent_canonical_control_id
        if control_id is not None:
            c=controls.get(control_id)
            ordinal=f.get("parent_control")
            if (c is None or type(ordinal) is not int or ordinal<0
                    or f.get("parent_joint") is not None
                    or c.source_proposal_control_id!="P:C:%04d"%ordinal):
                raise QualificationError("V8_NEURAL_ATTACHMENT_CONTROL_ADDRESS")
        else:
            j=joints.get(anchor.parent_canonical_joint_id)
            ordinal=f.get("parent_joint")
            if (j is None or type(ordinal) is not int or ordinal<0
                    or f.get("parent_control") is not None
                    or j.source_proposal_joint_id!="P:J:%04d"%ordinal):
                raise QualificationError("V8_NEURAL_ATTACHMENT_JOINT_ADDRESS")
        s={"held":None,"holder":None}
        state=row.get("status")
        if state=="UNQUALIFIED_BARYCENTRIC_SOCKET_HYPOTHESIS":
            if row.get("source_contact_qualified") is not False:
                raise QualificationError("V8_NEURAL_ATTACHMENT_SOURCE_AUTHORITY")
            for side in ("held","holder"):
                q=row.get(side)
                if not isinstance(q,Mapping) or q.get("face_index")!=row.get(side+"_face_index"):
                    raise QualificationError("V8_NEURAL_ATTACHMENT_DIRECTED_ADDRESS")
                s[side]=dict(canonical_face_index=q["face_index"],
                    canonical_vertex_ids=q.get("canonical_vertex_ids"),
                    component_id=q.get("component_id"),barycentric=q.get("barycentric"),
                    rest_point=q.get("bind_point"))
                _point(mesh,vertices,s[side])
        elif state not in ("ABSTAIN_MODEL_NO_FACE","ABSTAIN_SAME_CANONICAL_COMPONENT_OWNERSHIP",
                           "HOLD_ANCHOR_FRAME_REQUIRED") or "held" in row or "holder" in row:
            raise QualificationError("V8_NEURAL_ATTACHMENT_STATE")
        observed=rest_frames.get(anchor.canonical_anchor_id)
        frame_state="ABSTAIN_PARENT_REST_FRAME_UNRESOLVED"
        if observed is not None and f.get("bind_world_point") is not None:
            p=np.asarray(f["bind_world_point"],dtype=np.float64)
            if p.shape!=(3,) or not np.isfinite(p).all():
                raise QualificationError("V8_NEURAL_ATTACHMENT_BIND_ANCHOR_DOMAIN")
            if np.allclose(p,observed.world_P,atol=1.e-6,rtol=1.e-7):
                frame_state="REPLAYED_PARENT_REST_FRAME_HYPOTHESIS"
        result=_structural_candidate(mesh,rig,vertices,weights,joints,by_component,
            controls,anchor,event,s,dict(state=frame_state,canonical_control_id=control_id))
        result["reference_measurement_state"]=state
        out.append(result)
    result=dict(schema=SCHEMA,mesh_lineage_hash=mesh.mesh_lineage_hash,
        rig_lineage_hash=rig.rig_lineage_hash,skin_lineage_hash=skin.skin_lineage_hash,
        rig_receipt_hash=rig_receipt["receipt_hash"],rows=out,
        reference_socket_measurement_sha256=measure["measurement_sha256"],
        attachment_qualified=False,product_release_admission=False)
    if "model_open_pin_replay" in rig_receipt:
        from .mechanics_open_pin_evidence_v1 import replay_canonical_open_pin_v1
        pins=replay_canonical_open_pin_v1(rig_receipt["model_open_pin_replay"],
            mesh=mesh,rig=rig,socket_rows=out)
        raw=pins["raw_candidate"]
        if (raw["checkpoint_sha256"]!=rig_receipt["unified_checkpoint_sha256"]
                or raw["scene_content_sha256"]!=rig_receipt["original_source_content_sha256"]
                or raw["axis_sequence_sha256"]!=measure["axis_sequence_sha256"]
                or raw["mesh_topology_sha256"]!=measure.get("reference_topology_sha256")):
            raise QualificationError("V8_OPEN_PIN_EXECUTION_PARENT_DRIFT")
        result["open_pin_candidates"]=pins
    result["candidate_hash"]=content_sha256(result)
    return result


def measure_neural_attachment_candidates_v1(*,mesh,rig,skin,rig_receipt):
    if (rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.deform_structure_hash!=rig.deform_structure_hash):
        raise QualificationError("NEURAL_ATTACHMENT_CANONICAL_PARENT_DRIFT")
    _check_hash(rig_receipt,"receipt_hash")
    if rig_receipt.get("schema")==V8_RIG_SCHEMA:
        return _measure_v8_socket_candidates(mesh=mesh,rig=rig,skin=skin,rig_receipt=rig_receipt)
    if (rig_receipt.get("schema")!="RealSaS.RSSvNext.RawCanonicalRigCompileReceipt.v1"
        or rig_receipt.get("canonical_mesh_lineage_hash")!=mesh.mesh_lineage_hash
        or rig_receipt.get("canonical_rig_lineage_hash")!=rig.rig_lineage_hash):
        raise QualificationError("NEURAL_ATTACHMENT_RIG_RECEIPT_PARENT_DRIFT")
    validate_canonical_skin_domain_v2(skin)
    vertices={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    weights={r.canonical_mesh_vertex_id:r.influences for r in skin.rows}
    joints={j.canonical_joint_id:j for j in rig.joints}
    if set(vertices)!=set(weights) or any(j not in joints for entries in weights.values() for j,_ in entries):
        raise QualificationError("NEURAL_ATTACHMENT_SKIN_ADDRESS")
    by_component={}
    for vid,v in vertices.items():
        by_component.setdefault(v.component_id,[]).append(vid)
    anchors={a.canonical_anchor_id:a for a in rig.attachment_anchors}
    controls={c.canonical_control_id:c for c in rig.controls}
    evidence=rig_receipt.get("model_socket_face_replay")
    if not isinstance(evidence,Mapping):
        raise QualificationError("NEURAL_ATTACHMENT_SOCKET_RECEIPT_REQUIRED")
    surfaces=evidence.get("canonical_surface_proposal")
    frames=evidence.get("canonical_rest_frame_replay")
    out=[]
    if surfaces is not None:
        from .mechanics_control_solver_v1 import solve_control_pose_v1
        from .mechanics_attachment_frames_v1 import evaluate_attachment_world_frames_v1
        _check_hash(surfaces,"proposal_hash")
        _check_hash(frames,"replay_hash")
        if (surfaces.get("schema")!="RealSaS.RSSvNext.CanonicalSocketSurfaceProposal.v1"
            or frames.get("schema")!="RealSaS.RSSvNext.SocketRestFrameReplay.v1"
            or surfaces.get("canonical_mesh_lineage_hash")!=mesh.mesh_lineage_hash
            or frames.get("mesh_lineage_hash")!=mesh.mesh_lineage_hash
            or frames.get("rig_lineage_hash")!=rig.rig_lineage_hash
            or frames.get("control_program_hash")!=rig.control_program_hash
            or frames.get("surface_proposal_hash")!=surfaces["proposal_hash"]
            or any(surfaces.get(k) is not False for k in (
                "source_contact_qualified","attachment_qualified","executable_attachment_authority"))
            or any(frames.get(k) is not False for k in (
                "source_contact_qualified","attachment_mode_qualified","executable_attachment_authority"))):
            raise QualificationError("NEURAL_ATTACHMENT_SURFACE_FRAME_PARENT_DRIFT")
        rows=surfaces.get("rows"); frame_rows=frames.get("rows")
        if (not isinstance(rows,list) or not isinstance(frame_rows,list)
            or len(rows)!=len(frame_rows) or len(rows)>128):
            raise QualificationError("NEURAL_ATTACHMENT_ROW_DOMAIN")
        rest_frames={}
        if rows:
            try:
                rest=solve_control_pose_v1(rig,())
                court=evaluate_attachment_world_frames_v1(rig,rest,control_state=())
                rest_frames={x.canonical_anchor_id:x for x in court.frames}
            except QualificationError:
                # Same fail-closed policy as Rig V4. An unresolved frame
                # remains unresolved, even if a producer rehashes a claim.
                rest_frames={}
        seen=set();seen_anchors=set()
        for s,f in zip(rows,frame_rows):
            if not isinstance(s,Mapping) or not isinstance(f,Mapping):
                raise QualificationError("NEURAL_ATTACHMENT_ROW_DOMAIN")
            event=s.get("anchor_event_index")
            if type(event) is not int or event in seen or f.get("anchor_event_index")!=event:
                raise QualificationError("NEURAL_ATTACHMENT_EVENT_ADDRESS")
            seen.add(event)
            anchor=anchors.get(f.get("canonical_anchor_id"))
            if anchor is None or anchor.canonical_anchor_id in seen_anchors:
                raise QualificationError("NEURAL_ATTACHMENT_ANCHOR_ADDRESS")
            seen_anchors.add(anchor.canonical_anchor_id)
            # Neural socket producer uses control-parent anchors only. Bind
            # the causal control ordinal even on NO_FACE/ABSTAIN rows.
            ci=s.get("socket_control_index")
            control=controls.get(anchor.parent_canonical_control_id)
            if (type(ci) is not int or ci<0 or control is None
                or f.get("canonical_control_id")!=control.canonical_control_id
                or control.source_proposal_control_id!=f"P:C:{ci:04d}"):
                raise QualificationError("NEURAL_ATTACHMENT_CONTROL_ADDRESS")
            if f.get("attachment_mode")!="UNKNOWN" or f.get("attachment_qualified") is not False:
                raise QualificationError("NEURAL_ATTACHMENT_FRAME_AUTHORITY_DRIFT")
            observed=rest_frames.get(anchor.canonical_anchor_id)
            expected={"world_P":None,"world_basis":None,"orientation_authority":None,
                      "held_socket_distance":None,"holder_socket_distance":None,
                      "state":"ABSTAIN_PARENT_REST_FRAME_UNRESOLVED"}
            if observed is not None:
                expected.update(world_P=list(observed.world_P),
                    world_basis=[list(r) for r in observed.world_basis],
                    orientation_authority=observed.orientation_authority,
                    state="REPLAYED_PARENT_REST_FRAME_HYPOTHESIS")
            for side in ("held","holder"):
                if s.get(side) is not None:
                    _,point=_point(mesh,vertices,s[side])
                    if observed is not None:
                        expected[side+"_socket_distance"]=float(
                            np.linalg.norm(point-np.asarray(observed.world_P)))
            for k,value in expected.items():
                actual=f.get(k)
                if isinstance(value,float):
                    equal=type(actual) in (int,float) and np.isclose(actual,value,atol=1.e-9,rtol=0)
                elif isinstance(value,list):
                    try:
                        av=np.asarray(actual,dtype=np.float64); ev=np.asarray(value,dtype=np.float64)
                        equal=av.shape==ev.shape and bool(np.allclose(av,ev,atol=1.e-9,rtol=0))
                    except (ValueError,TypeError):
                        equal=False
                else:
                    equal=actual==value
                if not equal:
                    raise QualificationError("NEURAL_ATTACHMENT_REST_FRAME_REPLAY_DRIFT:"+k)
            out.append(_structural_candidate(mesh,rig,vertices,weights,joints,by_component,
                controls,anchor,event,s,f))
    elif frames is not None or evidence.get("state")!="NO_MODEL_SOCKET_FACE_EVIDENCE":
        raise QualificationError("NEURAL_ATTACHMENT_FRAME_WITHOUT_SURFACE")
    result={"schema":SCHEMA,"mesh_lineage_hash":mesh.mesh_lineage_hash,
            "rig_lineage_hash":rig.rig_lineage_hash,"skin_lineage_hash":skin.skin_lineage_hash,
            "rig_receipt_hash":rig_receipt["receipt_hash"],"rows":out,
            "attachment_qualified":False,"product_release_admission":False}
    if "model_open_pin_replay" in rig_receipt:
        from .mechanics_open_pin_evidence_v1 import replay_canonical_open_pin_v1
        pins=replay_canonical_open_pin_v1(
            rig_receipt["model_open_pin_replay"],mesh=mesh,rig=rig,socket_rows=out)
        if pins["raw_candidate"]["checkpoint_sha256"]!=rig_receipt.get("unified_checkpoint_sha256"):
            raise QualificationError("OPEN_PIN_CANONICAL_CHECKPOINT_DRIFT")
        result["open_pin_candidates"]=pins
    result["candidate_hash"]=content_sha256(result)
    return result


def replay_neural_attachment_candidates_v1(*,mesh,rig,skin,rig_receipt,skin_receipt):
    _check_hash(rig_receipt,"receipt_hash")
    _check_hash(skin_receipt,"receipt_hash")
    is_v8=rig_receipt.get("schema")==V8_RIG_SCHEMA
    expected_schema=V8_SKIN_SCHEMA if is_v8 else "RealSaS.RSSvNext.RawCanonicalSkinReplayReceipt.v1"
    if is_v8 and (skin_receipt.get("rig_receipt_hash")!=rig_receipt["receipt_hash"]
            or skin_receipt.get("execution_evidence_sha256")!=rig_receipt.get("execution_evidence_sha256")
            or skin_receipt.get("source_contact_qualified") is not False
            or skin_receipt.get("attachment_qualified") is not False):
        raise QualificationError("V8_NEURAL_ATTACHMENT_SKIN_EXECUTION_PARENT")
    if (skin_receipt.get("schema")!=expected_schema
        or skin_receipt.get("canonical_skin_lineage_hash")!=skin.skin_lineage_hash
        or skin_receipt.get("canonical_mesh_lineage_hash")!=mesh.mesh_lineage_hash
        or skin_receipt.get("canonical_rig_lineage_hash")!=rig.rig_lineage_hash
        or skin_receipt.get("unified_checkpoint_sha256")!=rig_receipt.get("unified_checkpoint_sha256")
        or skin_receipt.get("original_source_content_sha256")!=rig_receipt.get("original_source_content_sha256")):
        raise QualificationError("NEURAL_ATTACHMENT_SKIN_RECEIPT_PARENT_DRIFT")
    replay=measure_neural_attachment_candidates_v1(mesh=mesh,rig=rig,skin=skin,rig_receipt=rig_receipt)
    if replay!=skin_receipt.get("neural_attachment_candidates"):
        raise QualificationError("NEURAL_ATTACHMENT_SKIN_CANDIDATE_REPLAY_DRIFT")
    return replay
