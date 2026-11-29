from __future__ import annotations

"""Finite, explicitly mapped two-step biped walk in canonical control space.

No learned gait, automatic anatomical mapping, balance or physical contact
authority. The generated stance and swing targets are authored hypotheses.
"""
from collections.abc import Mapping
from dataclasses import replace
import math
import numpy as np

from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,ControlMotionTrackProposalIRV1,ControlMotionKeyProposalIRV1,
    qualify_control_motion_v1,seal_control_motion_proposal_v1,
)
from .control_motion_runtime_v2 import sample_control_transforms_v2,prepare_control_motion_v2
from .mechanics_control_solver_v1 import solve_control_pose_v1,prepare_articulation_graph_v1
from .motion_contact_fk_ik_v1 import POLICY as IK_POLICY,correct_planted_anchor_fk_ik_v1
from .walk_reach_envelope_v1 import plan_uniform_root_drop_v1,plan_fixed_seed_knee_targets_v1
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_BIPED_TWO_STEP_WALK_V1"


def compile_procedural_walk_v1(seed,*,rig,mechanics,request,mesh=None,skin=None):
    def fail(code):raise QualificationError("MOTION_WALK_"+code)
    required={"policy","clip_id","display_name","root_control_id","legs","forward","up",
              "stride_distance","swing_height","duration_seconds","interval_count",
              "position_tolerance","maximum_rotation_correction_rad"}
    if not isinstance(request,Mapping) or not required<=set(request) or set(request)-required-{"root_height_plan","knee_plane_plan","deformation_gate"} or request["policy"]!=POLICY:
        fail("REQUEST_DOMAIN")
    if any(type(request[k]) is not str or not request[k].strip() for k in ("clip_id","display_name","root_control_id")):
        fail("REQUEST_DOMAIN")
    def scalar(k,lo,hi):
        v=request[k]
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<v<=hi:fail("SCALAR_DOMAIN")
        return float(v)
    stride=scalar("stride_distance",0.,100.)
    lift=scalar("swing_height",0.,stride)
    duration=scalar("duration_seconds",0.,60.)
    tol=scalar("position_tolerance",0.,.1)
    cap=scalar("maximum_rotation_correction_rad",0.,math.pi)
    n=request["interval_count"]
    if type(n) is not int or not 8<=n<=128 or n%4:fail("SAMPLE_GRID_DOMAIN")
    def axis(k):
        a=request[k]
        if (not isinstance(a,(list,tuple)) or len(a)!=3
            or any(type(x) not in (float,int) or not math.isfinite(x) for x in a)):
            fail("AXIS_DOMAIN")
        v=np.asarray(a,dtype=float)
        if abs(np.linalg.norm(v)-1.)>1e-8:fail("AXIS_DOMAIN")
        return v
    forward=axis("forward");up=axis("up")
    if abs(forward@up)>1e-8:fail("AXIS_DOMAIN")
    if rig.constraints:fail("CONSTRAINED_RIG_UNSUPPORTED")
    if "deformation_gate" in request and (mesh is None or skin is None):
        fail("DEFORMATION_GATE_CANONICAL_MESH_SKIN_REQUIRED")
    if "knee_plane_plan" in request and "root_height_plan" not in request:
        fail("KNEE_PLANE_ROOT_HEIGHT_PLAN_REQUIRED")
    prepare_control_motion_v2(seed,rig=rig,mechanics=mechanics)
    graph=prepare_articulation_graph_v1(rig)
    controls={c.canonical_control_id:c for c in rig.controls}
    joints={j.canonical_joint_id:j for j in rig.joints}
    owners={jid:cid for jid,cid,_ in graph.direct_rows}
    root_id=request["root_control_id"];root=controls.get(root_id)
    if (root is None or root.control_kind!="ROOT" or root.parent_canonical_control_id is not None
        or len(rig.deform_root_joint_ids)!=1 or root.target_canonical_joint_ids!=rig.deform_root_joint_ids
        or owners.get(rig.deform_root_joint_ids[0])!=root_id
        or not np.allclose(root.rest_P,joints[rig.deform_root_joint_ids[0]].P,rtol=0.,atol=1e-9)):
        fail("ROOT_DOMAIN")
    for cid in controls:
        cur=cid;seen=set()
        while cur!=root_id:
            if cur is None or cur in seen or cur not in controls:fail("DETACHED_CONTROL")
            seen.add(cur);cur=controls[cur].parent_canonical_control_id
    legs=request["legs"]
    if not isinstance(legs,(list,tuple)) or len(legs)!=2:fail("LEG_DOMAIN")
    feet=[];selected=[];leg_roots=[];two_link_chains=[]
    for row in legs:
        if not isinstance(row,Mapping) or set(row)!={"foot_joint_id","fk_control_ids"}:fail("LEG_DOMAIN")
        foot=row["foot_joint_id"];ids=row["fk_control_ids"]
        if (type(foot) is not str or foot not in joints or foot in feet
            or not isinstance(ids,(list,tuple)) or not 1<=len(ids)<=4
            or any(type(c) is not str or c not in controls or c in selected for c in ids)
            or len(set(ids))!=len(ids)):fail("LEG_DOMAIN")
        ancestors=[];j=joints[foot].parent_canonical_joint_id
        while j is not None:
            ancestors.append(j);j=joints[j].parent_canonical_joint_id
        mapped=[]
        for cid in ids:
            c=controls[cid]
            if (c.control_kind!="FK" or len(c.target_canonical_joint_ids)!=1
                or c.target_canonical_joint_ids[0] not in ancestors
                or owners.get(c.target_canonical_joint_ids[0])!=cid):
                fail("LEG_CONTROL_ANCESTRY")
            mapped.append(c.target_canonical_joint_ids[0])
        top=max(mapped,key=ancestors.index)
        leg_roots.append(top);feet.append(foot);selected.extend(ids)
        if "root_height_plan" in request:
            if len(mapped)!=2 or len(ancestors)<2 or set(mapped)!=set(ancestors[:2]):
                fail("ROOT_HEIGHT_TWO_LINK_CHAIN_REQUIRED")
            knee,hip=ancestors[:2]
            if (controls[owners[knee]].parent_canonical_control_id!=owners[hip]
                or not np.allclose(controls[owners[hip]].rest_P,joints[hip].P,rtol=0.,atol=1e-9)
                or not np.allclose(controls[owners[knee]].rest_P,joints[knee].P,rtol=0.,atol=1e-9)):
                fail("ROOT_HEIGHT_TWO_LINK_CHART_REQUIRED")
            two_link_chains.append((hip,knee,foot))
    for top,foreign in zip(leg_roots,reversed(feet)):
        j=foreign
        while j is not None:
            if j==top:fail("LEG_SUBTREE_OVERLAP")
            j=joints[j].parent_canonical_joint_id
    states={s.canonical_control_id:s for s in sample_control_transforms_v2(
        seed,rig=rig,mechanics=mechanics,time_seconds=0.)}
    if root_id not in states or any(not np.allclose(s.scale,(1.,1.,1.),rtol=0.,atol=1e-10) for s in states.values()):
        fail("SEED_ROOT_OR_SCALE_DOMAIN")
    pose=solve_control_pose_v1(rig,tuple(states.values()),prepared_articulation=graph)
    by={j.canonical_joint_id:j for j in pose.joints}
    starts=[np.asarray(by[f].solved_P) for f in feet]
    # One explicit alternating finite walk: first foot advances in first
    # half while second is planted, second advances in the second half.
    # Each foot ends one stride ahead; the root follows a linear path.
    times=tuple(duration*i/n for i in range(n))+(duration,)
    targets=[]
    for side,(foot,start) in enumerate(zip(feet,starts)):
        points=[]
        for i in range(n+1):
            u=min(1.,max(0.,2.*i/n-side))
            travel=u*u*(3.-2.*u)
            height=16.*u*u*(1.-u)*(1.-u)
            points.append(tuple(map(float,start+forward*stride*travel+up*lift*height)))
        targets.append({"joint_id":foot,"world_positions":points})
    root_height_report=None;root_drop=0.
    if "root_height_plan" in request:
        config=request["root_height_plan"]
        if (not isinstance(config,Mapping) or set(config)!={"policy","maximum_drop","reach_margin"}
            or config["policy"]!="UNIFORM_ROOT_DROP_V1"):
            fail("ROOT_HEIGHT_PLAN_DOMAIN")
        if rig.chains:
            fail("ROOT_HEIGHT_CHAIN_PROGRAM_UNSUPPORTED")
        # The geometric envelope is valid for a direct two-link chain with
        # fixed segment lengths. Reject translated non-root seed controls.
        if any(cid!=root_id and (not np.allclose(s.translation,(0.,0.,0.),rtol=0.,atol=1e-9))
               for cid,s in states.items()):
            fail("ROOT_HEIGHT_NONROOT_TRANSLATION_UNSUPPORTED")
        points=np.asarray([[by[j].solved_P for j in chain] for chain in two_link_chains])
        lengths=np.linalg.norm(np.diff(points,axis=1),axis=-1)
        hip_paths=points[:,0,None,:]+np.linspace(0.,1.,n+1)[None,:,None]*stride*forward
        try:
            root_height_report=plan_uniform_root_drop_v1(hip_paths,
                [row["world_positions"] for row in targets],lengths,up,
                maximum_drop=config["maximum_drop"],reach_margin=config["reach_margin"])
        except ValueError as exc:
            fail(str(exc))
        root_drop=root_height_report["uniform_root_drop"]
        root_height_report["policy"]=config["policy"]
        root_height_report["seed_to_walk_transition_compiled"]=False
    knee_plane_report=None
    if "knee_plane_plan" in request:
        config=request["knee_plane_plan"]
        if (not isinstance(config,Mapping) or set(config)!={"policy","maximum_key_rotation_step_rad"}
            or config["policy"]!="FIXED_SEED_KNEE_PLANE_V1"
            or type(config["maximum_key_rotation_step_rad"]) not in (int,float)
            or not math.isfinite(config["maximum_key_rotation_step_rad"])
            or not 0.<config["maximum_key_rotation_step_rad"]<=math.pi):
            fail("KNEE_PLANE_PLAN_DOMAIN")
        rows=[]
        for side,chain in enumerate(two_link_chains):
            try:
                knees,evidence=plan_fixed_seed_knee_targets_v1(points[side],
                    hip_paths[side]-up*root_drop,targets[side]["world_positions"],forward)
            except ValueError as exc:
                fail(str(exc))
            targets.append({"joint_id":chain[1],"world_positions":knees.tolist()})
            rows.append({"knee_joint_id":chain[1],**evidence})
        knee_plane_report={"policy":config["policy"],"legs":rows,
            "maximum_allowed_key_rotation_step_rad":float(config["maximum_key_rotation_step_rad"]),
            "continuous_twist_or_balance_proven":False}
    tracks=[]
    for cid,s in sorted(states.items()):
        keys=tuple(ControlMotionKeyProposalIRV1(t,
            translation=tuple(map(float,np.asarray(s.translation)+forward*stride*(i/n)-up*root_drop)) if cid==root_id else s.translation,
            rotation_quat_wxyz=s.rotation_quat_wxyz,scale=s.scale) for i,t in enumerate(times))
        tracks.append(ControlMotionTrackProposalIRV1("WALK:"+cid,cid,keys))
    base=seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
        proposal_clip_id=request["clip_id"],display_name=request["display_name"],
        intent="PROCEDURAL_WALK",duration_seconds=duration,loop=False,tracks=tuple(tracks),
        rig_lineage_hash=rig.rig_lineage_hash,control_program_hash=rig.control_program_hash,
        mechanics_lineage_hash=mechanics.mechanics_lineage_hash))
    corrected=correct_planted_anchor_fk_ik_v1(base,rig=rig,mechanics=mechanics,
        request={"policy":IK_POLICY,"fk_control_ids":selected,"contacts":[],
            "trajectory_targets":targets,"position_tolerance":tol,"maximum_rotation_correction_rad":cap})
    ik=corrected.metadata["contact_fk_ik_report"]
    if knee_plane_report is not None:
        candidate=mint_canonical_motion_v2(qualify_control_motion_v1(corrected,rig=rig,mechanics=mechanics))
        prepared=prepare_control_motion_v2(candidate,rig=rig,mechanics=mechanics)
        previous=None;max_step=0.
        for t in times:
            q={s.canonical_control_id:np.asarray(s.rotation_quat_wxyz) for s in sample_control_transforms_v2(
                candidate,rig=rig,mechanics=mechanics,time_seconds=t,prepared=prepared)}
            if any(cid not in q for cid in selected):
                fail("KNEE_PLANE_CONTROL_DOMAIN_DRIFT")
            if previous is not None:
                max_step=max(max_step,max(2.*math.acos(float(np.clip(abs(previous[cid]@q[cid]),0.,1.)))
                    for cid in selected))
            previous=q
        if max_step>knee_plane_report["maximum_allowed_key_rotation_step_rad"]+1e-8:
            fail(f"KNEE_PLANE_ROTATION_STEP_BOUND:{max_step:.9g}")
        knee_plane_report["maximum_sampled_control_key_rotation_step_rad"]=max_step
        knee_plane_report["maximum_sampled_combined_knee_and_foot_target_error"]=ik["maximum_sampled_goal_error_after"]

    report={"policy":POLICY,"seed_motion_lineage_hash":seed.motion_lineage_hash,
        "request_sha256":content_sha256(dict(request)),"ik_report_sha256":ik["report_sha256"],
        "foot_joint_ids":feet,"stride_distance":stride,"swing_height":lift,
        "stance_intervals_seconds":[[duration/2.,duration],[0.,duration/2.]],
        "maximum_sampled_foot_target_error":ik["maximum_sampled_goal_error_after"],
        "maximum_sampled_segment_length_drift":ik["maximum_baseline_segment_length_drift"],
        "root_motion_authored":True,"foot_joint_center_targets_not_sole_contacts":True,
        "dynamic_balance_proven":False,"continuous_contact_proven":False,
        "automatic_anatomical_mapping_performed":False,"loop_seam_proven":False}
    if root_height_report is not None:report["root_height_report"]=root_height_report
    if knee_plane_report is not None:
        report["knee_plane_report"]=knee_plane_report
        report["foot_error_bound_includes_knee_targets"]=True
    if "deformation_gate" in request:
        from .motion_sampled_deformation_gate_v1 import evaluate_motion_deformation_v1
        evaluated=mint_canonical_motion_v2(qualify_control_motion_v1(corrected,rig=rig,mechanics=mechanics))
        report["deformation_gate_report"]=evaluate_motion_deformation_v1(evaluated,mesh=mesh,rig=rig,
            skin=skin,mechanics=mechanics,request=request["deformation_gate"])
    report["report_sha256"]=content_sha256(report)
    corrected=seal_control_motion_proposal_v1(replace(corrected,metadata={
        **corrected.metadata,"procedural_walk_report":report}))
    return corrected,mint_canonical_motion_v2(qualify_control_motion_v1(corrected,rig=rig,mechanics=mechanics))
