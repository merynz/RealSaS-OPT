from __future__ import annotations

"""Sampled, explicitly addressed sole and ground-plane qualification.

This is a geometric admission court, not a force/contact solver. The plane
and heel/toe addresses are caller evidence; no anatomical inference is made.
"""
from collections.abc import Mapping
import math
import numpy as np

from .control_motion_runtime_v2 import prepare_control_motion_v2,sample_control_transforms_v2
from .mechanics_control_solver_v1 import prepare_articulation_graph_v1,solve_control_pose_v1,deform_mesh_lbs_v1
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_SAMPLED_SOLE_GROUND_PLANE_V1"


def evaluate_walk_ground_contact_v1(motion,*,mesh,rig,skin,mechanics,up,request,sole_roll_pivot=None,sole_roll_report=None):
    def fail(code):raise QualificationError("MOTION_WALK_GROUND_"+code)
    required={"policy","plane_offset","feet","maximum_penetration","maximum_stance_gap",
        "maximum_stance_slip","minimum_mid_swing_clearance"}
    if not isinstance(request,Mapping) or set(request)!=required or request["policy"]!=POLICY:
        fail("REQUEST_DOMAIN")
    for k in required-{"policy","feet"}:
        v=request[k]
        if type(v) not in (int,float) or not math.isfinite(v) or abs(v)>100. or (k!="plane_offset" and v<0.):
            fail("SCALAR_DOMAIN")
    if (mesh is None or skin is None or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash or mechanics.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or mechanics.skin_lineage_hash!=skin.skin_lineage_hash or rig.deform_structure_hash!=skin.deform_structure_hash
        or rig.deform_structure_hash!=mechanics.deform_structure_hash):
        fail("PARENT_DRIFT")
    up=np.asarray(up,dtype=float)
    if up.shape!=(3,) or not np.isfinite(up).all() or abs(np.linalg.norm(up)-1.)>1e-8:
        fail("PLANE_AXIS_DOMAIN")
    ids=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)
    if not 4<=len(ids)<=65536 or len(set(ids))!=len(ids):fail("VERTEX_DOMAIN")
    index={v:i for i,v in enumerate(ids)}
    rows=request["feet"]
    if not isinstance(rows,(tuple,list)) or len(rows)!=2:fail("SOLE_DOMAIN")
    soles=[];all_addresses=[]
    for row in rows:
        if not isinstance(row,Mapping) or set(row)!={"heel_vertex_id","toe_vertex_id"}:
            fail("SOLE_DOMAIN")
        addresses=[row["heel_vertex_id"],row["toe_vertex_id"]]
        if any(type(v) is not str or v not in index for v in addresses):
            fail("SOLE_ADDRESS_DOMAIN")
        all_addresses.extend(addresses)
        soles.append([index[v] for v in addresses])
    if len(set(all_addresses))!=4:fail("SOLE_ADDRESS_DOMAIN")
    if (sole_roll_pivot is None)!=(sole_roll_report is None):fail("SOLE_ROLL_DOMAIN")
    if sole_roll_report is not None:
        if (sole_roll_report["sole_vertex_ids"]!=[list(all_addresses[:2]),list(all_addresses[2:])]
            or sole_roll_report["mesh_lineage_hash"]!=mesh.mesh_lineage_hash
            or sole_roll_report["skin_lineage_hash"]!=skin.skin_lineage_hash):fail("SOLE_ROLL_DOMAIN")
    if motion.loop or motion.intent!="PROCEDURAL_WALK":fail("WALK_DOMAIN")
    prepared=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    duration=float(motion.duration_seconds)
    keys={0.,duration/4.,duration/2.,3.*duration/4.,duration}
    for track in prepared.track_times:
        keys.update(track)
        if len(keys)>257:fail("KEY_RESOURCE_BOUND")
    keys=sorted(keys)
    probes=sorted(set(keys)|{(a+b)*.5 for a,b in zip(keys,keys[1:])})
    if len(probes)*(len(ids)+len(rig.joints)+sum(len(row.influences) for row in skin.rows))>5_000_000:
        fail("REPLAY_RESOURCE_BOUND")
    graph=prepare_articulation_graph_v1(rig)
    anchors=[None,None];max_pen=0.;min_ground=float("inf");max_gap=[0.,0.];max_slip=[0.,0.]
    mid_clear=[None,None];min_swing=[float("inf"),float("inf")]
    pivot_peak=[0.,0.];pivot_samples=[0,0]
    plane=float(request["plane_offset"])
    for t in probes:
        states=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t,prepared=prepared)
        pose=solve_control_pose_v1(rig,states,prepared_articulation=graph)
        deformed=deform_mesh_lbs_v1(mesh,rig,skin,pose)
        p=np.asarray(deformed.positions,dtype=float)
        if deformed.canonical_mesh_vertex_ids!=ids or p.shape!=(len(ids),3) or not np.isfinite(p).all():
            fail("REPLAY_VERTEX_DOMAIN")
        heights=p@up-plane
        min_ground=min(min_ground,float(np.min(heights)))
        max_pen=max(max_pen,-min_ground)
        if max_pen>request["maximum_penetration"]:
            fail(f"SAMPLED_PENETRATION:t={t:.17g}:depth={max_pen:.9g}")
        for side,indices in enumerate(soles):
            if sole_roll_pivot is not None:
                active=sole_roll_pivot(side,t)
                if active is not None:
                    vid,target=active
                    if vid not in index or index[vid] not in indices:fail("SOLE_ROLL_DOMAIN")
                    error=float(np.linalg.norm(p[index[vid]]-target))
                    pivot_peak[side]=max(pivot_peak[side],error);pivot_samples[side]+=1
                    if error>sole_roll_report["maximum_pivot_error"]:
                        fail(f"SOLE_PIVOT_ERROR:foot={side}:t={t:.17g}:error={error:.9g}")
            h=heights[indices];xyz=p[indices]
            stance=(t>=duration/2.) if side==0 else (t<=duration/2.)
            if stance:
                if anchors[side] is None:anchors[side]=xyz.copy()
                delta=xyz-anchors[side]
                horizontal=delta-(delta@up)[:,None]*up
                max_gap[side]=max(max_gap[side],float(np.max(np.abs(h))))
                max_slip[side]=max(max_slip[side],float(np.max(np.linalg.norm(horizontal,axis=1))))
                if max_gap[side]>request["maximum_stance_gap"] or max_slip[side]>request["maximum_stance_slip"]:
                    fail(f"SAMPLED_STANCE_BOUND:foot={side}:t={t:.17g}:gap={max_gap[side]:.9g}:slip={max_slip[side]:.9g}")
            else:
                min_swing[side]=min(min_swing[side],float(np.min(h)))
            if t==(duration/4. if side==0 else 3.*duration/4.):
                mid_clear[side]=float(np.min(h))
                if mid_clear[side]<request["minimum_mid_swing_clearance"]:
                    fail(f"MID_SWING_CLEARANCE:foot={side}:height={mid_clear[side]:.9g}")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "motion_lineage_hash":motion.motion_lineage_hash,"mesh_lineage_hash":mesh.mesh_lineage_hash,
        "skin_lineage_hash":skin.skin_lineage_hash,"mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
        "sample_times_seconds":probes,"sole_vertex_ids":all_addresses,"plane_normal":up.tolist(),
        "plane_offset":plane,"minimum_mesh_height":min_ground,"maximum_mesh_penetration":max_pen,
        "maximum_stance_gap_by_foot":max_gap,"maximum_stance_slip_by_foot":max_slip,
        "minimum_sampled_swing_height_by_foot":min_swing,"mid_swing_clearance_by_foot":mid_clear,
        "heel_to_toe_roll_proven":False,"continuous_contact_proven":False,
        "physical_contact_forces_or_balance_proven":False,"sole_addresses_inferred":False}
    if sole_roll_report is not None:
        if min(pivot_samples)==0:fail("SOLE_ROLL_DOMAIN")
        report["sole_roll_plan_sha256"]=content_sha256(sole_roll_report)
        report["sampled_sole_pivot_pass"]=True
        report["maximum_sole_pivot_error_by_foot"]=pivot_peak
        report["sole_pivot_sample_count_by_foot"]=pivot_samples
    report["report_sha256"]=content_sha256(report)
    return report
