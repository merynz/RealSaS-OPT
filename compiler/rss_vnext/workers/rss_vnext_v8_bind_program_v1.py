from __future__ import annotations

"""V8 exact-address bridge to the existing Compiler IR and solver.

Requires an already independently admitted canonical bind mesh. Does not
mint mesh authority, repair topology, change event relations, or rebind skin.
"""
from dataclasses import replace
import numpy as np
import torch
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    CanonicalMeshIR,canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1,
)
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import mint_canonical_rig_v2
from compiler.realsas_compiler_core.rig_program_ir_v1 import (
    seal_rig_program_proposal_v1,qualify_rig_program_v1,
)
from compiler.realsas_compiler_core.skin_code_ir_v1 import (
    seal_skin_code_proposal_v1,validate_skin_code_proposal_v1,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import validate_rig_constraint_operator_v1
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import evaluate_rigid_reference_program_v1
from compiler.realsas_compiler_core.hashing import content_sha256
from models.axis.rig_program_decode_v6 import decode_axis_v6_events
from models.axis.rig_program_model_v6 import AXISSequenceV6
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.material_reference_anchor_v1 import replay_reference_anchors_v1


def _array(x):
    return x.detach().double().cpu().numpy()


def _vec(x):
    return tuple(map(float,x))


def _mat(x):
    return tuple(_vec(row) for row in x)


def exact_bind_mesh_rows_v1(mesh,xyz,faces):
    """Existing raw mesh ID ABI; no spatial correspondence or face reorder."""
    if (type(mesh) is not CanonicalMeshIR
            or mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
            or mesh.metadata.get("authority")!="COMPILER_CANONICAL_MESH"):
        raise QualificationError("V8_BIND_MESH_PARENT_REQUIRED")
    validate_canonical_mesh_domain_v1(mesh)
    x=np.asarray(xyz); f=np.asarray(faces)
    if (x.ndim!=2 or x.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3
            or not np.issubdtype(f.dtype,np.integer) or not np.isfinite(x).all()
            or np.any(f<0) or np.any(f>=len(x))):
        raise QualificationError("V8_BIND_INDEX_DOMAIN")
    by={v.source_candidate_vertex_id:v for v in mesh.vertices}
    ordered=tuple(by.get("RSSV:%08d"%i) for i in range(len(x)))
    if (len(by)!=len(x) or any(v is None for v in ordered)
            or not np.array_equal(np.asarray([v.P for v in ordered]),x)
            or len(f)!=len(mesh.faces)
            or any(tuple(ordered[int(i)].canonical_mesh_vertex_id for i in row)!=mesh.faces[k]
                   for k,row in enumerate(f))):
        raise QualificationError("V8_BIND_EXACT_MESH_ADDRESS_DRIFT")
    return ordered


@torch.no_grad()
def lower_v8_bind_program_v1(outcome,mesh,*,config,codec_binding,model_provenance,limits):
    """Reuse original AXIS decoder and Compiler rig mint, with bind coordinates.

    Source-free outcome must have been replayed against its actual model by
    caller. This function checks exact material addresses, not checkpoint
    provenance or static admission. Solver result remains diagnostic.
    """
    if outcome.get("authority") not in ("UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
            "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION"):
        raise QualificationError("V8_BIND_OUTCOME_REQUIRED")
    b=outcome["bind_relation"]; m=outcome["mechanics"]; cr=m["control_relation"]
    adapter=outcome["axis_grid_adapter"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    exact_bind_mesh_rows_v1(mesh,_array(b.xyz),faces.detach().cpu().numpy())
    if not torch.equal(outcome["bind_view"].xyz[0],b.xyz):
        raise QualificationError("V8_BIND_VIEW_DRIFT")
    seq=m["seq"]; events=m["events"]
    emitted=AXISSequenceV6.from_events(events,device=seq.kind_ids.device)
    if axis_sequence_digest_v1(emitted)!=axis_sequence_digest_v1(seq):
        raise QualificationError("V8_BIND_EVENT_REPLAY_DRIFT")
    p,codes=decode_axis_v6_events(events,config=config,
        normalization_center=tuple(adapter.center.tolist()),normalization_scale=1./adapter.factor,
        canonical_adapter=adapter,mesh_lineage_hash=mesh.mesh_lineage_hash,
        feature_evidence_binding_hash=mesh.source_evidence_binding_hash,
        carrier_evidence_hash=mesh.carrier_evidence_hash,carrier_topology_hash=mesh.carrier_topology_hash,
        carrier_geometry_hash=mesh.carrier_geometry_hash,model_provenance=model_provenance,
        codec_binding=codec_binding)
    a=_array(m["joint_xyz"]); r=_array(outcome["reference_basis"])
    bj,br=_array(b.joint_xyz),_array(b.joint_basis)
    if (len(p.joints)!=len(bj) or a.shape!=bj.shape or r.shape!=br.shape
            or len(p.controls)!=len(cr.bind_xyz)
            or not np.allclose([j.P for j in p.joints],a,atol=1e-6,rtol=1e-7)):
        raise QualificationError("V8_BIND_RIG_ADDRESS_DRIFT")
    ix={j.proposal_joint_id:i for i,j in enumerate(p.joints)}
    cx={c.proposal_control_id:i for i,c in enumerate(p.controls)}
    if tuple(-1 if j.parent_proposal_joint_id is None else ix[j.parent_proposal_joint_id]
             for j in p.joints)!=tuple(m["parents"]):
        raise QualificationError("V8_BIND_PARENT_DRIFT")
    if tuple(-1 if c.parent_proposal_control_id is None else cx[c.parent_proposal_control_id]
             for c in p.controls)!=cr.parent_indices:
        raise QualificationError("V8_BIND_CONTROL_PARENT_DRIFT")
    if len(p.controls) and not np.allclose([c.rest_P for c in p.controls],_array(cr.reference_xyz),
                                          atol=1e-6,rtol=1e-7):
        raise QualificationError("V8_BIND_CONTROL_REFERENCE_DRIFT")
    for frame in p.local_frames:
        if not np.allclose(np.asarray(frame.basis).T,r[ix[frame.proposal_joint_id]],atol=1e-6,rtol=0):
            raise QualificationError("V8_BIND_REFERENCE_BASIS_ABI_DRIFT")
    replay=replay_reference_anchors_v1(outcome,config)
    if len(replay["rows"])!=len(p.attachment_anchors):
        raise QualificationError("V8_BIND_ANCHOR_COVERAGE")
    anchors=[]
    for anchor,row in zip(p.attachment_anchors,replay["rows"]):
        if ("bind_rest_world_offset" not in row
                or not np.allclose(anchor.local_P,row["host_local_P"],atol=1e-7,rtol=1e-7)):
            raise QualificationError("V8_BIND_ANCHOR_FRAME_HOLD")
        anchors.append(replace(anchor,local_P=_vec(row["bind_rest_world_offset"]),
            metadata={**anchor.metadata,"offset_abi":"COMPILER_BIND_WORLD_OFFSET_V1"}))
    # Legacy FRAME basis stores axes as rows. Preserve that ABI for local DOF.
    p=seal_rig_program_proposal_v1(replace(p,
        joints=tuple(replace(j,P=_vec(bj[i])) for i,j in enumerate(p.joints)),
        local_frames=tuple(replace(f,basis=_mat(br[ix[f.proposal_joint_id]].T)) for f in p.local_frames),
        controls=tuple(replace(c,rest_P=_vec(_array(cr.bind_xyz)[i])) for i,c in enumerate(p.controls)),
        attachment_anchors=tuple(anchors),
        metadata={**p.metadata,"coordinate_space":"ANATOMICAL_BIND_V1",
                  "reference_event_coordinate_space":"ANATOMICAL_REFERENCE_V1",
                  "anchor_coordinate_policy":"COMPILER_BIND_WORLD_OFFSET_V1",
                  "reference_axis_sequence_sha256":axis_sequence_digest_v1(seq)}))
    # No new FSQ tokens: only the final rig program binding changes.
    codes=seal_skin_code_proposal_v1(replace(codes,rig_program_proposal_hash=p.proposal_lineage_hash))
    validate_skin_code_proposal_v1(codes,expected_proposal_joint_ids=tuple(ix),
        expected_rig_program_proposal_hash=p.proposal_lineage_hash)
    for q in p.constraints:
        validate_rig_constraint_operator_v1(operator_id=q.operator_id,
            input_control_count=len(q.input_proposal_control_ids),
            output_joint_count=len(q.output_proposal_joint_ids),
            has_chain=q.proposal_chain_id is not None,parameters=q.parameters)
    qualified=qualify_rig_program_v1(p)
    rig=mint_canonical_rig_v2(mesh,qualified_program=qualified)
    # Map by source proposal ID, not canonical enumeration.
    jt={j.canonical_joint_id:(a[ix[j.source_proposal_joint_id]],
        r[ix[j.source_proposal_joint_id]]@br[ix[j.source_proposal_joint_id]].T) for j in rig.joints}
    ct={c.canonical_control_id:(_array(cr.reference_xyz)[cx[c.source_proposal_control_id]],
        _array(cr.reference_rotation)[cx[c.source_proposal_control_id]]) for c in rig.controls}
    court=evaluate_rigid_reference_program_v1(rig,world_frames=ct,joint_targets=jt,limits=limits)
    return dict(rig=rig,program=p,codes=codes,reference_program=court,
        authority="EXACT_BIND_PROGRAM_STRUCTURAL_MINT_AND_REFERENCE_DIAGNOSTIC",
        compiler_admission=False,skin_admission=False,attachment_qualified=False)


def verify_v8_canonical_skin_rows_v1(outcome,mesh,rig,skin):
    """Compare an existing independently admitted skin to exact hard rows.
    Does not grant MIRA replay/skin qualification or prune small influences.
    """
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import (
        validate_canonical_skin_domain_v2,canonical_skin_lineage_hash_v2,
    )
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    ordered=exact_bind_mesh_rows_v1(mesh,_array(b.xyz),faces.detach().cpu().numpy())
    validate_canonical_skin_domain_v2(skin)
    if (skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
            or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or skin.deform_structure_hash!=rig.deform_structure_hash):
        raise QualificationError("V8_SKIN_PARENT_DRIFT")
    w=_array(m["hard"][0])
    joints={j.canonical_joint_id:int(j.source_proposal_joint_id.split(":")[-1]) for j in rig.joints}
    rows={row.canonical_mesh_vertex_id:row for row in skin.rows}
    if w.shape!=(len(ordered),len(joints)) or set(joints.values())!=set(range(w.shape[1])) or set(rows)!={v.canonical_mesh_vertex_id for v in ordered}:
        raise QualificationError("V8_SKIN_ADDRESS_DRIFT")
    for i,v in enumerate(ordered):
        actual=np.zeros(w.shape[1])
        for j,value in rows[v.canonical_mesh_vertex_id].influences:
            if j not in joints:
                raise QualificationError("V8_SKIN_JOINT_ADDRESS")
            actual[joints[j]]=value
        if not np.array_equal(actual,w[i]):
            raise QualificationError("V8_SKIN_HARD_ROW_DRIFT")
    return dict(mesh=mesh.mesh_lineage_hash,rig=rig.rig_lineage_hash,skin=skin.skin_lineage_hash,
        exact_hard_rows=True,skin_replay_qualification_minted=False)


def measure_v8_addressed_surface_pair_v1(bind_xyz,reference_xyz,faces,held,holder):
    """Barycentric hypothesis on selected posed faces, transported by address.

    Existing triangle-pair routine proposes points. Do not rerun nearest
    search in bind space: that changes the material point under deformation.
    No claim of source contact or globally optimal triangle-pair distance.
    """
    from compiler.realsas_compiler_core.rigid_attachment_surface_anchor_v1 import _triangle_pair_closest
    b,a,f=map(np.asarray,(bind_xyz,reference_xyz,faces))
    if (b.ndim!=2 or b.shape[-1]!=3 or a.shape!=b.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or f.ndim!=2 or f.shape[-1]!=3 or not np.issubdtype(f.dtype,np.integer)
            or np.any(f<0) or np.any(f>=len(b))
            or any(type(i) is not int or not 0<=i<len(f) for i in (held,holder))
            or held==holder):
        raise QualificationError("V8_SOCKET_SURFACE_PAIR_DOMAIN")
    rows=f[[held,holder]]
    for bank in (b,a):
        t=bank[rows].astype(np.float64)
        if np.any(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=-1)<=1e-12):
            raise QualificationError("V8_SOCKET_DEGENERATE_FACE_HOLD")
    _,_,ba,_,bb=_triangle_pair_closest(a[rows[0]],a[rows[1]])
    result=[]
    for fi,idx,w in zip((held,holder),rows,(ba,bb)):
        if (w.shape!=(3,) or not np.isfinite(w).all() or np.min(w)<-1e-10
                or np.max(w)>1+1e-10 or abs(w.sum()-1)>1e-10):
            raise QualificationError("V8_SOCKET_BARYCENTRIC_DOMAIN")
        result.append(dict(face_index=fi,raw_vertex_ids=idx.tolist(),
            barycentric=w.tolist(),bind_point=(w@b[idx]).tolist(),
            reference_point=(w@a[idx]).tolist()))
    return dict(held=result[0],holder=result[1],
        bind_gap=float(np.linalg.norm(np.subtract(result[0]["bind_point"],result[1]["bind_point"]))),
        reference_gap=float(np.linalg.norm(np.subtract(result[0]["reference_point"],result[1]["reference_point"]))),
        source_contact_qualified=False,attachment_qualified=False)


@torch.no_grad()
def v8_open_pin_wire_v1(outcome,*,scene_content_sha256,checkpoint_sha256):
    """Carry actual boundary logits, without threshold or source-pin authority.

    Reuses existing raw score wire. Reference topology digest is actor-local
    and is checked against the socket readout, not the legacy M* token bank.
    """
    import base64
    from models.rss_vnext.product_open_pin_vertex_head_v1 import OpenPinVertexNeuralOutputV1,AUTHORITY
    from models.rss_vnext.native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
    from models.rss_vnext.native_material_training_v1 import _component_ids
    from models.rss_vnext.attachment_face_correspondence_v1 import _digest_fields,_digest_tensor
    from compiler.realsas_compiler_core.mechanics_open_pin_evidence_v1 import RAW_SCHEMA,validate_raw_scores_v1
    m=outcome["mechanics"]
    pred=m.get("open_pin_prediction")
    if pred is None:
        return None
    if m.get("open_pin_status")!="UNQUALIFIED_INDEXED_OPEN_PIN_HYPOTHESES":
        raise QualificationError("V8_OPEN_PIN_STATUS")
    faces=outcome.get("faces",outcome.get("bind_faces"))
    x=outcome["reference_view"].xyz
    ids=_component_ids(faces,x.shape[1])
    expected=_digest_fields(dict(coordinate_space="ANATOMICAL_REFERENCE_V1",
        faces=_digest_tensor(faces),xyz=_digest_tensor(x),components=_digest_tensor(ids)))
    raw=m.get("socket_prediction")
    if raw is None:
        raise QualificationError("V8_OPEN_PIN_SOCKET_REQUIRED")
    read=raw["readout"]
    boundary=torch.zeros(x.shape[1],dtype=torch.bool,device=faces.device)
    boundary[exact_open_boundary_edges_v1(faces).flatten()]=True
    if (type(pred) is not OpenPinVertexNeuralOutputV1 or pred.authority!=AUTHORITY
            or pred.source_pin_truth_qualified is not False or pred.automatic_physics_activation is not False
            or pred.mesh_topology_digest!=expected or read.mesh_topology_digest!=expected
            or pred.axis_sequence_digest!=axis_sequence_digest_v1(m["seq"])
            or pred.axis_sequence_digest!=read.axis_sequence_digest
            or pred.anchor_event_indices!=read.anchor_event_indices
            or not torch.equal(pred.vertex_component_ids,ids)
            or not torch.equal(pred.face_component_ids,ids[faces[:,0]])
            or not torch.equal(pred.open_boundary_mask,boundary)
            or pred.pin_logits.shape!=(len(pred.anchor_event_indices),len(boundary))
            or not bool(torch.isfinite(pred.pin_logits).all())):
        raise QualificationError("V8_OPEN_PIN_MODEL_BINDING")
    indices=boundary.nonzero().flatten().cpu().tolist()
    scores=pred.pin_logits[:,indices].detach().float().cpu().numpy().astype("<f4",copy=False)
    result=dict(schema=RAW_SCHEMA,scene_content_sha256=scene_content_sha256,
        checkpoint_sha256=checkpoint_sha256,mesh_topology_sha256=expected,
        axis_sequence_sha256=pred.axis_sequence_digest,boundary_indices=indices,
        anchor_event_indices=list(pred.anchor_event_indices),
        scores_f32le_base64=base64.b64encode(scores.tobytes()).decode("ascii"),
        source_pin_truth_qualified=False,automatic_physics_activation=False)
    result["candidate_hash"]=content_sha256(result)
    validate_raw_scores_v1(result)
    return result


@torch.no_grad()
def v8_socket_execution_sha256_v1(outcome,config):
    """Bind exact learned readout AND pose/frame to independent execution review."""
    from dataclasses import asdict
    from models.rss_vnext.attachment_face_correspondence_v1 import (
        RSSvNextSocketFaceNeuralOutputV1,propose_socket_face_pairs_v1,_digest_tensor,
    )
    raw=outcome["mechanics"].get("socket_prediction")
    pin=outcome["mechanics"].get("open_pin_prediction")
    if raw is None:
        if pin is not None:
            raise QualificationError("V8_OPEN_PIN_SOCKET_REQUIRED")
        return None
    read=raw["readout"]
    if (type(read) is not RSSvNextSocketFaceNeuralOutputV1
            or read.source_correspondence_qualified is not False
            or read.executable_attachment_qualified is not False):
        raise QualificationError("V8_SOCKET_EXECUTION_READOUT")
    tensors={}
    for name in ("held_face_logits","holder_face_logits","face_component_ids",
                 "face_region_probabilities","region_relation_logits"):
        x=getattr(read,name)
        if x is not None and (not torch.is_tensor(x) or not bool(torch.isfinite(x).all())):
            raise QualificationError("V8_SOCKET_EXECUTION_READOUT_DOMAIN")
        tensors[name]=None if x is None else _digest_tensor(x)
    pairs=propose_socket_face_pairs_v1(read)
    if pairs!=raw["pairs"]:
        raise QualificationError("V8_SOCKET_PAIR_REPLAY_OR_BUDGET")
    # Placeholder scene/release pins are used solely for computing the
    # independent score digest, not emitted as actual CAS provenance.
    pin_wire=v8_open_pin_wire_v1(outcome,scene_content_sha256="0"*64,checkpoint_sha256="0"*64)
    return content_sha256(dict(tensors=tensors,anchor_event_indices=list(read.anchor_event_indices),
        open_pin_status=outcome["mechanics"].get("open_pin_status"),
        open_pin_score_wire_sha256=None if pin_wire is None else pin_wire["candidate_hash"],
        socket_control_indices=list(read.socket_control_indices),
        mesh_topology_digest=read.mesh_topology_digest,axis_sequence_digest=read.axis_sequence_digest,
        pairs=[asdict(p) for p in pairs],
        reference_anchor_replay=replay_reference_anchors_v1(outcome,config),
        reference_xyz_sha256=_digest_tensor(outcome["canonical_xyz"]),
        hard_skin_sha256=_digest_tensor(outcome["mechanics"]["hard"][0])))


@torch.no_grad()
def measure_v8_socket_surface_candidates_v1(outcome,mesh,*,config,max_pairs):
    """Replay selected current model faces against exact canonical bind mesh.

    Recompute actual indexed LBS before contact measurement. Never use a
    blended inverse or a native/generated correspondence. No source receipt,
    independent mode declaration or runtime attachment is created.
    """
    from models.rss_vnext.attachment_face_correspondence_v1 import (
        propose_socket_face_pairs_v1,_digest_fields,_digest_tensor,
    )
    from models.rss_vnext.native_material_training_v1 import _component_ids
    from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
    from models.rss_vnext.material_bind_relation_v1 import reference_skin_from_bind_relation_v1
    b=outcome["bind_relation"]; m=outcome["mechanics"]; seq=m["seq"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    ordered=exact_bind_mesh_rows_v1(mesh,_array(b.xyz),faces.detach().cpu().numpy())
    raw=m.get("socket_prediction")
    if type(max_pairs) is not int or max_pairs<1:
        raise QualificationError("V8_SOCKET_PAIR_BUDGET")
    if raw is None:
        return dict(rows=[],authority="NO_SOCKET_PROPOSAL",attachment_qualified=False)
    read=raw["readout"]
    x=outcome["reference_view"].xyz
    ids=_component_ids(faces,x.shape[1])
    expected=_digest_fields(dict(coordinate_space="ANATOMICAL_REFERENCE_V1",
        faces=_digest_tensor(faces),xyz=_digest_tensor(x),components=_digest_tensor(ids)))
    if (read.mesh_topology_digest!=expected or read.axis_sequence_digest!=axis_sequence_digest_v1(seq)
            or not torch.equal(read.face_component_ids,ids[faces[:,0]])):
        raise QualificationError("V8_SOCKET_READOUT_PARENT_DRIFT")
    pairs=propose_socket_face_pairs_v1(read)
    if pairs!=raw["pairs"] or len(pairs)>max_pairs:
        raise QualificationError("V8_SOCKET_PAIR_REPLAY_OR_BUDGET")
    mat=reference_skin_from_bind_relation_v1(b,m["joint_xyz"],outcome["reference_basis"])
    posed=bind_to_canonical_v1(b.xyz,m["hard"][0],mat)
    if not torch.equal(posed,outcome["canonical_xyz"]):
        raise QualificationError("V8_SOCKET_REFERENCE_LBS_DRIFT")
    anchors={r["anchor_event_index"]:r for r in replay_reference_anchors_v1(outcome,config)["rows"]}
    f=faces.detach().cpu().numpy()
    bx,ax=_array(b.xyz),_array(posed)
    rows=[]
    for pair in pairs:
        i,j=pair.held_face_index,pair.holder_face_index
        row=dict(anchor_event_index=pair.anchor_event_index,
            held_face_index=i,holder_face_index=j,attachment_qualified=False)
        if i is None or j is None:
            row.update(status="ABSTAIN_MODEL_NO_FACE")
        else:
            if not 0<=i<len(f) or not 0<=j<len(f):
                raise QualificationError("V8_SOCKET_FACE_ADDRESS")
            ci,cj=ordered[int(f[i,0])].component_id,ordered[int(f[j,0])].component_id
            if ci==cj:
                row.update(status="ABSTAIN_SAME_CANONICAL_COMPONENT_OWNERSHIP")
            elif pair.anchor_event_index not in anchors or "reference_world_point" not in anchors[pair.anchor_event_index]:
                row.update(status="HOLD_ANCHOR_FRAME_REQUIRED")
            else:
                q=measure_v8_addressed_surface_pair_v1(bx,ax,f,i,j)
                anchor=anchors[pair.anchor_event_index]
                for side,comp in (("held",ci),("holder",cj)):
                    pt=q[side]
                    pt["canonical_vertex_ids"]=list(mesh.faces[pt["face_index"]])
                    pt["component_id"]=comp
                    pt["reference_anchor_gap"]=float(np.linalg.norm(np.subtract(
                        pt["reference_point"],anchor["reference_world_point"])))
                    pt["bind_anchor_gap"]=float(np.linalg.norm(np.subtract(
                        pt["bind_point"],anchor["bind_world_point"])))
                row.update(status="UNQUALIFIED_BARYCENTRIC_SOCKET_HYPOTHESIS",**q)
        rows.append(row)
    result=dict(schema="RealSaS.RSSvNext.V8BindReferenceSocketMeasurement.v1",
        rows=rows,mesh_lineage_hash=mesh.mesh_lineage_hash,
        axis_sequence_sha256=axis_sequence_digest_v1(seq),reference_xyz_sha256=_digest_tensor(posed),
        hard_skin_sha256=_digest_tensor(m["hard"][0]),anchor_frame_replay=replay_reference_anchors_v1(outcome,config),
        socket_execution_sha256=v8_socket_execution_sha256_v1(outcome,config),
        reference_topology_sha256=expected,
        authority="INDEXED_BIND_REFERENCE_SOCKET_GEOMETRY_NOT_CONTACT_AUTHORITY",
        source_contact_qualified=False,attachment_qualified=False,compiler_admission=False)
    result["measurement_sha256"]=content_sha256(result)
    return result
