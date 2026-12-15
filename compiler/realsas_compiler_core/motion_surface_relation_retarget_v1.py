from __future__ import annotations

"""Sparse surface-relation retarget refinement in canonical animator controls.

Source traces are measured from actual canonical LBS, not from bone-center
proxies. Explicit correspondence is required. Joint-space temporal refinement
preserves the original clip and all protected joints. No automatic semantic
mapping, collision proof, physical contact force or artist quality claim.
"""
from collections.abc import Mapping
from dataclasses import replace
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import (ControlMotionKeyProposalIRV1,ControlMotionTrackProposalIRV1,
    qualify_control_motion_v1,seal_control_motion_proposal_v1)
from .control_motion_runtime_v2 import prepare_control_motion_v2,sample_control_transforms_v2
from .mechanics_control_solver_v1 import (ControlTransformIRV1,prepare_articulation_graph_v1,
    solve_control_pose_v1,deform_mesh_lbs_v1)
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_SURFACE_RELATION_TEMPORAL_RETARGET_V1"
TRACE="CANONICAL_LBS_SURFACE_RELATION_TRACE_V1"


def _fail(code):
    raise QualificationError("MOTION_SURFACE_RELATION_"+code)


def _number(value,lo,hi):
    if type(value) not in (float,int) or not math.isfinite(value) or not lo<=value<=hi:
        _fail("SCALAR_DOMAIN")
    return float(value)


def _grid(times,duration):
    if (not isinstance(times,(list,tuple)) or not 2<=len(times)<=33
        or any(type(t) not in (float,int) or not math.isfinite(t) for t in times)
        or times[0]!=0. or times[-1]!=duration
        or any(b-a<1e-6 for a,b in zip(times,times[1:]))):
        _fail("TIME_GRID_DOMAIN")
    return tuple(map(float,times))


def _domain(mesh,rig,skin,mechanics):
    if (mesh is None or skin is None or mesh.mesh_lineage_hash!=rig.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or mechanics.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.skin_lineage_hash!=mechanics.skin_lineage_hash
        or skin.deform_structure_hash!=rig.deform_structure_hash
        or mechanics.rig_lineage_hash!=rig.rig_lineage_hash
        or mechanics.control_program_hash!=rig.control_program_hash
        or mechanics.deform_structure_hash!=rig.deform_structure_hash):
        _fail("PARENT_DRIFT")
    if not 1<=len(mesh.vertices)<=65536 or len(mesh.vertices)!=len(skin.rows):
        _fail("MESH_RESOURCE_OR_SKIN_DOMAIN")
    vertices={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    weights={r.canonical_mesh_vertex_id:r for r in skin.rows}
    if len(vertices)!=len(mesh.vertices) or len(weights)!=len(skin.rows) or vertices.keys()!=weights.keys():
        _fail("SKIN_ADDRESS_DOMAIN")
    return vertices,weights


def _anchors(mesh,rig,skin,mechanics,relations):
    vertices,weights=_domain(mesh,rig,skin,mechanics)
    joints={j.canonical_joint_id for j in rig.joints}
    if not isinstance(relations,(tuple,list)) or not 1<=len(relations)<=12:
        _fail("RELATION_DOMAIN")
    ids=[];refs=[];names=set()
    for row in relations:
        if not isinstance(row,Mapping) or set(row)!={"relation_id","vertex_a","vertex_b","reference_joint_id"}:
            _fail("RELATION_DOMAIN")
        name,a,b,j=(row[k] for k in ("relation_id","vertex_a","vertex_b","reference_joint_id"))
        if (any(type(x) is not str or not x for x in (name,a,b,j))
            or name in names or a==b or a not in vertices or b not in vertices or j not in joints):
            _fail("RELATION_ADDRESS_DOMAIN")
        names.add(name);ids.extend((a,b));refs.append(j)
    ids=tuple(dict.fromkeys(ids));idx={v:i for i,v in enumerate(ids)}
    # Use the identical Mechanics LBS operator on just the addressed rows.
    # This is a computational slice, not a replacement canonical artifact.
    for vid in ids:
        inf=weights[vid].influences
        if (not inf or any(j not in joints or not math.isfinite(float(w)) or w<0 for j,w in inf)
            or abs(sum(float(w) for _,w in inf)-1.)>1e-6):
            _fail("ANCHOR_SKIN_DOMAIN")
    m=replace(mesh,vertices=tuple(vertices[v] for v in ids),faces=(),edges=())
    s=replace(skin,rows=tuple(weights[v] for v in ids))
    pairs=[(idx[r["vertex_a"]],idx[r["vertex_b"]],j) for r,j in zip(relations,refs)]
    def measure(pose,scale):
        d=deform_mesh_lbs_v1(m,rig,s,pose)
        if d.canonical_mesh_vertex_ids!=ids:_fail("ANCHOR_REPLAY_DRIFT")
        p=np.asarray(d.positions,dtype=float)
        by={j.canonical_joint_id:j for j in pose.joints}
        out=np.asarray([np.asarray(by[j].rotation_basis).T@(p[b]-p[a])/scale for a,b,j in pairs])
        if not np.isfinite(out).all():_fail("NONFINITE_RELATION")
        return out
    return measure,sum(len(weights[v].influences) for v in ids)


def measure_source_surface_relations_v1(motion,*,mesh,rig,skin,mechanics,times,relations,reference_scale):
    """Measure a finite source trace; caller must separately establish rights and mapping."""
    scale=_number(reference_scale,1e-6,1e4)
    times=_grid(times,motion.duration_seconds)
    measure,work=_anchors(mesh,rig,skin,mechanics,relations)
    if len(times)*(len(rig.joints)+work)>300000:_fail("SOURCE_RESOURCE_BOUND")
    prep=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    graph=prepare_articulation_graph_v1(rig)
    values=[]
    for t in times:
        states=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t,prepared=prep)
        values.append(measure(solve_control_pose_v1(rig,states,prepared_articulation=graph),scale).tolist())
    report={"schema":TRACE,"source_motion_lineage_hash":motion.motion_lineage_hash,
        "source_mesh_lineage_hash":mesh.mesh_lineage_hash,"source_skin_lineage_hash":skin.skin_lineage_hash,
        "source_rig_lineage_hash":rig.rig_lineage_hash,"source_mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
        "times_seconds":list(times),"relations":[dict(x) for x in relations],
        "reference_scale":scale,"normalized_reference_frame_vectors":values,
        "source_rights_or_semantics_qualified":False}
    report["trace_sha256"]=content_sha256(report)
    return report


def refine_surface_relation_motion_v1(proposal,*,mesh,rig,skin,mechanics,source_trace,request):
    required={"policy","relations","reference_scale","fk_control_ids","protected_joint_ids",
        "maximum_rotation_correction_rad","maximum_correction_step_rad",
        "maximum_relation_error","pose_weight","temporal_weight","relation_weights"}
    if not isinstance(request,Mapping) or set(request)!=required or request["policy"]!=POLICY:
        _fail("REQUEST_DOMAIN")
    if not isinstance(source_trace,Mapping) or source_trace.get("schema")!=TRACE:
        _fail("TRACE_DOMAIN")
    trace=dict(source_trace);digest=trace.pop("trace_sha256",None)
    if digest!=content_sha256(trace):_fail("TRACE_HASH_DRIFT")
    scale=_number(request["reference_scale"],1e-6,1e4)
    cap=_number(request["maximum_rotation_correction_rad"],1e-5,math.pi/2)
    step=_number(request["maximum_correction_step_rad"],1e-5,math.pi)
    tolerance=_number(request["maximum_relation_error"],1e-6,1.)
    pw=_number(request["pose_weight"],1e-6,100.)
    tw=_number(request["temporal_weight"],1e-6,100.)
    base=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    if base.loop or rig.constraints or rig.chains:_fail("FINITE_UNCONSTRAINED_CHART_REQUIRED")
    times=_grid(trace.get("times_seconds"),base.duration_seconds)
    tracks={tr.canonical_control_id:tr for tr in proposal.tracks}
    if not tracks or any(tuple(k.time_seconds for k in tr.keys)!=times for tr in tracks.values()):
        _fail("SHARED_KEY_GRID_REQUIRED")
    if any(not np.allclose(k.scale,(1.,1.,1.),rtol=0.,atol=1e-9) for tr in tracks.values() for k in tr.keys):
        _fail("ANIMATED_SCALE_UNSUPPORTED")
    measure,work=_anchors(mesh,rig,skin,mechanics,request["relations"])
    rels=request["relations"];nr=len(rels);n=len(times)
    if [r["relation_id"] for r in rels]!=[r["relation_id"] for r in trace.get("relations",[])]:
        _fail("TRACE_RELATION_ORDER_DRIFT")
    goals=np.asarray(trace.get("normalized_reference_frame_vectors"),dtype=float)
    if goals.shape!=(n,nr,3) or not np.isfinite(goals).all() or np.max(np.abs(goals))>100.:
        _fail("TRACE_VECTOR_DOMAIN")
    weights=request["relation_weights"]
    if not isinstance(weights,(list,tuple)) or len(weights)!=nr:_fail("RELATION_WEIGHT_DOMAIN")
    rw=np.sqrt([_number(w,1e-6,100.) for w in weights])[None,:,None]
    graph=prepare_articulation_graph_v1(rig)
    controls={c.canonical_control_id:c for c in rig.controls};joints={j.canonical_joint_id:j for j in rig.joints}
    frames={f.canonical_joint_id:f for f in rig.local_frames}
    owners={jid:cid for jid,cid,_ in graph.direct_rows}
    selected=request["fk_control_ids"];protected=request["protected_joint_ids"]
    if (not isinstance(selected,(list,tuple)) or not 1<=len(selected)<=4
        or any(type(c) is not str or c not in controls for c in selected)
        or len(set(selected))!=len(selected) or not isinstance(protected,(list,tuple))
        or any(type(j) is not str or j not in joints for j in protected) or len(set(protected))!=len(protected)):
        _fail("CONTROL_DOMAIN")
    selected=tuple(selected);nc=len(selected);dof=3*nc
    affected=set()
    for cid in selected:
        c=controls[cid]
        if c.control_kind!="FK" or len(c.target_canonical_joint_ids)!=1:_fail("EXACT_FK_REQUIRED")
        jid=c.target_canonical_joint_ids[0];j=joints[jid];f=frames[jid]
        if (owners.get(jid)!=cid or j.parent_canonical_joint_id is None
            or owners.get(j.parent_canonical_joint_id)!=c.parent_canonical_control_id
            or not np.allclose(c.rest_P,j.P,rtol=0.,atol=1e-9)
            or len(f.dof_labels)!=3 or set(f.dof_labels)!={"RX","RY","RZ"}
            or f.metadata.get("rotation_limits_rad")):_fail("EXACT_UNLIMITED_FK_REQUIRED")
        todo=[jid]
        while todo:
            x=todo.pop();affected.add(x);todo.extend(graph.children[x])
    if affected&set(protected):_fail("PROTECTED_SUBTREE_OVERLAP")
    protected=set(joints)-affected
    for jid,owner in owners.items():
        if jid not in protected:continue
        while owner is not None:
            if owner in selected:_fail("CONTROL_SUBTREE_ESCAPE")
            owner=controls[owner].parent_canonical_control_id
    if n*(len(joints)+work)*(2*dof+1)*100>6_000_000:_fail("OPTIMIZATION_RESOURCE_BOUND")
    prep=prepare_control_motion_v2(base,rig=rig,mechanics=mechanics)
    def sample(clip,t,p):
        return sample_control_transforms_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t,prepared=p)
    baseline=[{s.canonical_control_id:s for s in sample(base,t,prep)} for t in times]
    def rot(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]])
    def edited(i,x):
        states=dict(baseline[i])
        for k,cid in enumerate(selected):
            old=states.get(cid,ControlTransformIRV1(cid))
            q=(Rotation.from_rotvec(x[k*3:k*3+3])*rot(old.rotation_quat_wxyz)).as_quat()
            states[cid]=replace(old,rotation_quat_wxyz=tuple(map(float,(q[3],*q[:3]))))
        return tuple(states.values())
    def vectors(x):
        return np.asarray([measure(solve_control_pose_v1(rig,edited(i,row),prepared_articulation=graph),scale)
            for i,row in enumerate(x)])
    # The temporal term jointly couples neighboring control corrections.
    # A sparse Jacobian avoids finite-differencing every frame independently.
    dt=np.diff(times);dt_weight=np.sqrt(np.median(dt)/dt)[:,None]
    def residual(flat):
        x=flat.reshape(n,dof)
        return np.concatenate((((vectors(x)-goals)*rw).ravel(),
            (math.sqrt(pw)*x).ravel(),(math.sqrt(tw)*np.diff(x,axis=0)*dt_weight).ravel()))
    rows=n*nr*3+n*dof+(n-1)*dof
    sparsity=lil_matrix((rows,n*dof),dtype=int)
    for i in range(n):
        sparsity[i*nr*3:(i+1)*nr*3,i*dof:(i+1)*dof]=1
        start=n*nr*3+i*dof
        sparsity[start:start+dof,i*dof:(i+1)*dof]=1
        if i<n-1:
            start=n*nr*3+n*dof+i*dof
            sparsity[start:start+dof,i*dof:(i+2)*dof]=1
    zero=np.zeros((n,dof));before=vectors(zero)
    # Component box is conservative: every rotation vector has norm <= cap.
    bound=cap/math.sqrt(3.)
    result=least_squares(residual,zero.ravel(),bounds=(-bound,bound),
        jac_sparsity=sparsity.tocsr(),max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    if not result.success or not np.isfinite(result.x).all():_fail("OPTIMIZER_FAILED")
    x=result.x.reshape(n,dof)
    corrections=x.reshape(n,nc,3)
    peak_step=float(np.max(np.linalg.norm(np.diff(corrections,axis=0),axis=-1)))
    if peak_step>step+1e-9:_fail("TEMPORAL_CORRECTION_BOUND")
    generated={cid:[] for cid in selected}
    for i,t in enumerate(times):
        states={s.canonical_control_id:s for s in edited(i,x[i])}
        for cid in selected:
            q=np.asarray(states[cid].rotation_quat_wxyz)
            if generated[cid] and np.asarray(generated[cid][-1].rotation_quat_wxyz)@q<0:q=-q
            key=tracks[cid].keys[i] if cid in tracks else ControlMotionKeyProposalIRV1(t)
            generated[cid].append(replace(key,rotation_quat_wxyz=tuple(map(float,q))))
    updated=tuple(replace(tr,keys=tuple(generated[tr.canonical_control_id]))
        if tr.canonical_control_id in generated else tr for tr in proposal.tracks)
    updated+=tuple(ControlMotionTrackProposalIRV1("SURFACE_RELATION:"+cid,cid,tuple(generated[cid]))
        for cid in selected if cid not in tracks)
    candidate=seal_control_motion_proposal_v1(replace(proposal,tracks=updated))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(candidate,rig=rig,mechanics=mechanics))
    cp=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    peak=0.;protected_drift=0.;length_drift=0.;after=[]
    for t in probes:
        a=solve_control_pose_v1(rig,sample(base,t,prep),prepared_articulation=graph)
        b=solve_control_pose_v1(rig,sample(motion,t,cp),prepared_articulation=graph)
        av={j.canonical_joint_id:j for j in a.joints};bv={j.canonical_joint_id:j for j in b.joints}
        actual=measure(b,scale)
        desired=np.asarray([[np.interp(t,times,goals[:,i,k]) for k in range(3)] for i in range(nr)])
        peak=max(peak,float(np.max(np.linalg.norm(actual-desired,axis=-1))))
        if t in times:after.append(actual)
        for jid in protected:
            protected_drift=max(protected_drift,float(np.linalg.norm(np.asarray(av[jid].solved_P)-bv[jid].solved_P)),
                float(Rotation.from_matrix(np.asarray(av[jid].rotation_basis).T@np.asarray(bv[jid].rotation_basis)).magnitude()))
        for jid,j in joints.items():
            parent=j.parent_canonical_joint_id
            if parent is not None:
                length_drift=max(length_drift,float(abs(np.linalg.norm(np.asarray(av[jid].solved_P)-av[parent].solved_P)
                    -np.linalg.norm(np.asarray(bv[jid].solved_P)-bv[parent].solved_P))))
            if not np.allclose(av[jid].scale,bv[jid].scale,rtol=0.,atol=1e-8):_fail("SCALE_DRIFT")
    before_rms=float(np.sqrt(np.mean((before-goals)**2)))
    after_rms=float(np.sqrt(np.mean((np.asarray(after)-goals)**2)))
    if peak>tolerance or max(protected_drift,length_drift)>1e-6 or after_rms>before_rms+1e-9:
        _fail(f"SAMPLED_REPLAY_BOUND:relation={peak:.9g}:protected={protected_drift:.9g}:length={length_drift:.9g}")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),"source_trace_sha256":digest,
        "base_proposal_sha256":proposal.proposal_lineage_hash,"mesh_lineage_hash":mesh.mesh_lineage_hash,
        "skin_lineage_hash":skin.skin_lineage_hash,"sample_times_seconds":probes,
        "before_key_relation_rms":before_rms,"after_key_relation_rms":after_rms,
        "maximum_sampled_relation_error":peak,"maximum_protected_pose_drift":protected_drift,
        "maximum_segment_length_drift":length_drift,"maximum_correction_step_rad":peak_step,
        "maximum_key_correction_rad":float(np.max(np.linalg.norm(corrections,axis=-1))),
        "protected_joint_ids":sorted(protected),"optimizer_nfev":int(result.nfev),
        "source_anchor_correspondence_inferred":False,"continuous_collision_or_contact_proven":False,
        "artistic_quality_proven":False}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={**candidate.metadata,
        "surface_relation_retarget_report":report}))
