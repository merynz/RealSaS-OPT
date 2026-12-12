from __future__ import annotations

"""Bounded target-surface twist selection using the existing Mechanics LBS.

Research candidate producer, not a second retargeter or runtime solver.
Only one explicitly declared collinear helper chain is supported by this
experiment. No source/target mesh matching, automatic chain discovery,
collision claim, or skin/rig mutation.
"""
from dataclasses import replace
import numpy as np
from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import qualify_control_motion_v1, seal_control_motion_proposal_v1
from .control_motion_runtime_v2 import solve_motion_pose_v2
from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
from .canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2, validate_canonical_skin_domain_v2
from .mechanics_control_solver_v1 import deform_mesh_lbs_v1
from .motion_chain_twist_distribution_v1 import distribute_retarget_twist_v1
from .hashing import content_sha256
from .types import QualificationError

MAX_REPLAY_WORK = 4_000_000


def select_surface_aware_twist_v1(proposal, *, mesh, rig, skin, mechanics,
                                 twist_request, max_candidates):
    """Return existing or improved editable controls, with measured receipt.

    Search fixed helper weights over a bounded simplex neighborhood. Compare
    same-target edge strain across keys and midpoints. A strict mean reduction
    with no maximum-strain regression is needed to select an alternative.
    """
    def fail(code):
        raise QualificationError("MOTION_SURFACE_TWIST_"+code)
    if (type(max_candidates) is not int or not 2 <= max_candidates <= 32
        or not isinstance(twist_request,dict)
        or not isinstance(twist_request.get("chains"),(list,tuple))
        or len(twist_request["chains"])!=1):
        fail("REQUEST_DOMAIN")
    if (mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
        or skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
        or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.deform_structure_hash!=rig.deform_structure_hash
        or mechanics.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or mechanics.skin_lineage_hash!=skin.skin_lineage_hash
        or mechanics.rig_lineage_hash!=rig.rig_lineage_hash
        or mechanics.control_program_hash!=rig.control_program_hash):
        fail("LINEAGE_DRIFT")
    validate_canonical_skin_domain_v2(skin)
    qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    times=sorted({k.time_seconds for tr in proposal.tracks for k in tr.keys})
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    if (not 2<=len(times)<=64 or len(mesh.vertices)<3 or not mesh.faces
        or not mesh.vertices or len(mesh.vertices)!=len(skin.rows)
        or (max_candidates+1)*len(probes)*(len(mesh.vertices)+len(rig.joints)
            +sum(len(row.influences) for row in skin.rows)+3*len(mesh.faces))>MAX_REPLAY_WORK):
        fail("REPLAY_RESOURCE_BOUND")
    ids=tuple(str(v.canonical_mesh_vertex_id) for v in mesh.vertices)
    index={v:i for i,v in enumerate(ids)}
    if len(index)!=len(ids):fail("DUPLICATE_VERTEX")
    edges=set()
    for face in mesh.faces:
        if len(face)!=3 or len(set(face))!=3 or any(v not in index for v in face):
            fail("FACE_DOMAIN")
        for a,b in zip(face,(*face[1:],face[0])):
            edges.add(tuple(sorted((index[a],index[b]))))
    e=np.asarray(sorted(edges),dtype=np.int64)
    rest=np.asarray([v.P for v in mesh.vertices],dtype=float)
    length=np.linalg.norm(rest[e[:,0]]-rest[e[:,1]],axis=1)
    if (not np.isfinite(rest).all() or not np.isfinite(length).all()
        or np.any(length<=1.e-12*max(float(np.max(length)),1.e-12))):
        fail("DEGENERATE_REST_EDGE")
    def score(p):
        clip=replace(mint_canonical_motion_v2(qualify_control_motion_v1(
            p,rig=rig,mechanics=mechanics)),loop=False)
        total=0.; worst=0.
        for t in probes:
            pose=solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t)
            deformed=deform_mesh_lbs_v1(mesh,rig,skin,pose)
            if deformed.canonical_mesh_vertex_ids!=ids:fail("VERTEX_ORDER_DRIFT")
            x=np.asarray(deformed.positions,dtype=float)
            ratio=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)/length
            if not np.isfinite(ratio).all():fail("NONFINITE_EDGE_STRAIN")
            strain=np.abs(np.log(np.maximum(ratio,1.e-12)))
            total+=float(np.mean(strain**2))
            worst=max(worst,float(np.max(strain)))
        return total/len(probes),worst
    baseline=score(proposal)
    # The supplied chain must itself satisfy the existing operator's full
    # mechanics replay contract. Invalid requests are never silent no-ops.
    initial=distribute_retarget_twist_v1(proposal,rig=rig,mechanics=mechanics,
        request=twist_request)
    chain=twist_request["chains"][0]
    start=np.asarray(chain["helper_weights"],dtype=float)
    if len(start)>8:fail("HELPER_SEARCH_RESOURCE_BOUND")
    best=proposal; best_score=baseline; best_weights=None
    history=[]; seen=set()
    def evaluate(weights, candidate=None):
        nonlocal best,best_score,best_weights
        weights=np.asarray(weights,dtype=float)
        key=tuple(map(float,np.round(weights,12)))
        if len(history)>=max_candidates or key in seen:return
        seen.add(key)
        if np.any(weights<=0.) or np.sum(weights)>1.+1.e-12:return
        # Eliminate harmless floating sum overflow at the simplex boundary.
        if np.sum(weights)>1.:weights=weights/np.sum(weights)
        try:
            if candidate is None:
                candidate=distribute_retarget_twist_v1(proposal,rig=rig,mechanics=mechanics,
                    request={**twist_request,"chains":[{**chain,"helper_weights":weights.tolist()}]})
            value=score(candidate)
        except QualificationError as exc:
            history.append({"weights":weights.tolist(),"rejected":str(exc)})
            return
        history.append({"weights":weights.tolist(),"mean_squared_log_edge_strain":value[0],
            "maximum_log_edge_strain":value[1],"proposal_sha256":candidate.proposal_lineage_hash})
        if (value[0]<best_score[0]-1.e-12*max(1.,best_score[0])
            and value[1]<=baseline[1]+1.e-10*max(1.,baseline[1])):
            best,best_score,best_weights=candidate,value,weights.copy()
    evaluate(start,initial)
    evaluate(np.full(len(start),1./(len(start)+1)))
    # Transfer fixed increments between helper and remaining anchor shares.
    # This is bounded coordinate search, not a global optimum certificate.
    for step in (.25,.125,.0625):
        center=start.copy() if best_weights is None else best_weights.copy()
        shares=np.r_[center,max(0.,1.-float(np.sum(center)))]
        for i in range(len(shares)):
            for j in range(len(shares)):
                if i==j or shares[i]<step:continue
                trial=shares.copy();trial[i]-=step;trial[j]+=step
                evaluate(trial[:-1])
                if len(history)>=max_candidates:break
            if len(history)>=max_candidates:break
        if len(history)>=max_candidates:break
    report={"schema":"BUSTED.SurfaceAwareTwistResearch.v1",
        "authority":"RESEARCH_CANDIDATE_NOT_PRODUCT_PROOF",
        "baseline_proposal_sha256":proposal.proposal_lineage_hash,
        "selected_proposal_sha256_before_receipt":best.proposal_lineage_hash,
        "mesh_lineage_hash":mesh.mesh_lineage_hash,"rig_lineage_hash":rig.rig_lineage_hash,
        "skin_lineage_hash":skin.skin_lineage_hash,
        "mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
        "request_sha256":content_sha256(dict(twist_request)),
        "candidate_budget":max_candidates,
        "probe_times_seconds":probes,"edge_count":len(e),
        "baseline_mean_squared_log_edge_strain":baseline[0],
        "baseline_maximum_log_edge_strain":baseline[1],
        "selected_mean_squared_log_edge_strain":best_score[0],
        "selected_maximum_log_edge_strain":best_score[1],
        "selected_weights":None if best_weights is None else best_weights.tolist(),
        "status":"IMPROVED_MEASURED_STRAIN" if best_weights is not None else "NO_MEASURED_IMPROVEMENT",
        "candidates":history,"collision_proven":False,"visual_quality_proven":False,
        "source_motion_fidelity_proven":False,"continuous_time_proven":False,
        "rig_or_skin_mutated":False,"global_optimality_proven":False}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(best,metadata={
        **best.metadata,"surface_aware_twist_research_report":report}))
