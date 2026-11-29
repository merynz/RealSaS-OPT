from __future__ import annotations

"""Explicit sampled geometric admission for a canonical motion candidate.

Uses the existing Mechanics and MIRA LBS consumer, not a learned quality
score or a replacement skin. Rest-relative metrics are diagnostic and
caller-selected limits may reject artist-intended deformation.
"""
from collections.abc import Mapping
import math
import numpy as np
from .hashing import content_sha256
from .types import QualificationError
from .control_motion_runtime_v2 import prepare_control_motion_v2,sample_control_transforms_v2
from .mechanics_control_solver_v1 import prepare_articulation_graph_v1,solve_control_pose_v1,deform_mesh_lbs_v1

POLICY="EXPLICIT_SAMPLED_REST_DEFORMATION_LIMITS_V1"


def evaluate_motion_deformation_v1(motion,*,mesh,rig,skin,mechanics,request):
    def fail(code):raise QualificationError("MOTION_DEFORMATION_"+code)
    keys={"policy","maximum_edge_relative_change","maximum_frame_edge_p95",
        "minimum_area_ratio","maximum_area_ratio"}
    if not isinstance(request,Mapping) or set(request)!=keys or request["policy"]!=POLICY:
        fail("REQUEST_DOMAIN")
    for k in keys-{"policy"}:
        v=request[k]
        if type(v) not in (int,float) or not math.isfinite(v) or not 0.<v<=100.:
            fail("LIMIT_DOMAIN")
    if (request["minimum_area_ratio"]>1. or request["maximum_area_ratio"]<1.
        or request["maximum_frame_edge_p95"]>request["maximum_edge_relative_change"]):
        fail("LIMIT_DOMAIN")
    if (mesh is None or skin is None or mechanics.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or mechanics.skin_lineage_hash!=skin.skin_lineage_hash
        or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or rig.deform_structure_hash!=skin.deform_structure_hash
        or mechanics.deform_structure_hash!=rig.deform_structure_hash):
        fail("PARENT_DRIFT")
    if not 3<=len(mesh.vertices)<=65536 or not 1<=len(mesh.faces)<=65536:
        fail("MESH_RESOURCE_BOUND")
    prepared=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    times={0.,float(motion.duration_seconds)}
    for track_times in prepared.track_times:
        times.update(track_times)
        if len(times)>257:fail("KEY_RESOURCE_BOUND")
    keys_sorted=sorted(times)
    probes=sorted(times|{(a+b)*.5 for a,b in zip(keys_sorted,keys_sorted[1:])})
    influences=sum(len(row.influences) for row in skin.rows)
    if len(probes)*(len(mesh.vertices)+len(mesh.faces)+influences+len(rig.joints))>5_000_000:
        fail("REPLAY_RESOURCE_BOUND")
    ids=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)
    index={j:i for i,j in enumerate(ids)}
    if len(index)!=len(ids):fail("VERTEX_DOMAIN")
    try:
        if any(len(f)!=3 or len(set(f))!=3 for f in mesh.faces):fail("TRIANGLE_DOMAIN")
        faces=np.asarray([[index[j] for j in f] for f in mesh.faces],dtype=np.int64)
        rest=np.asarray([v.P for v in mesh.vertices],dtype=np.float64)
    except (ValueError,TypeError,KeyError) as exc:
        raise QualificationError("MOTION_DEFORMATION_MESH_DOMAIN") from exc
    if rest.shape!=(len(ids),3) or not np.isfinite(rest).all():fail("MESH_DOMAIN")
    edges=np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    def lengths(p):return np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1)
    def areas(p):
        t=p[faces]
        return .5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    rest_len=lengths(rest);rest_area=areas(rest)
    if (not np.isfinite(rest_len).all() or not np.isfinite(rest_area).all()
        or np.any(rest_len<=1e-10) or np.any(rest_area<=1e-12)):
        fail("REST_GEOMETRY_DEGENERATE")
    graph=prepare_articulation_graph_v1(rig)
    worst_edge=0.;worst_p95=0.;min_area=float("inf");max_area=0.;peak_time=0.;peak_edge=None
    for t in probes:
        controls=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t,prepared=prepared)
        pose=solve_control_pose_v1(rig,controls,prepared_articulation=graph)
        deformed=deform_mesh_lbs_v1(mesh,rig,skin,pose)
        if deformed.canonical_mesh_vertex_ids!=ids:fail("REPLAY_VERTEX_ADDRESS_DRIFT")
        p=np.asarray(deformed.positions,dtype=np.float64)
        if p.shape!=rest.shape or not np.isfinite(p).all():fail("REPLAY_NONFINITE")
        e=np.abs(lengths(p)/rest_len-1.);a=areas(p)/rest_area
        if not np.isfinite(e).all() or not np.isfinite(a).all():fail("REPLAY_NONFINITE")
        i=int(np.argmax(e));peak=float(e[i])
        if peak_edge is None or peak>worst_edge:
            worst_edge=peak;peak_time=t;peak_edge=[ids[k] for k in edges[i]]
        worst_p95=max(worst_p95,float(np.quantile(e,.95)))
        min_area=min(min_area,float(np.min(a)));max_area=max(max_area,float(np.max(a)))
        if (worst_edge>request["maximum_edge_relative_change"]
            or worst_p95>request["maximum_frame_edge_p95"]
            or min_area<request["minimum_area_ratio"] or max_area>request["maximum_area_ratio"]):
            fail(f"SAMPLED_LIMIT:t={t:.17g}:edge={worst_edge:.9g}:p95={worst_p95:.9g}:area_min={min_area:.9g}:area_max={max_area:.9g}")
    result={"policy":POLICY,"status":"PASS_EXPLICIT_SAMPLED_DEFORMATION_LIMITS",
        "motion_lineage_hash":motion.motion_lineage_hash,"mesh_lineage_hash":mesh.mesh_lineage_hash,
        "skin_lineage_hash":skin.skin_lineage_hash,"mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
        "request_sha256":content_sha256(dict(request)),"sample_times_seconds":probes,
        "maximum_edge_relative_change":worst_edge,"maximum_frame_edge_p95":worst_p95,
        "minimum_area_ratio":min_area,"maximum_area_ratio":max_area,"peak_edge_vertex_ids":peak_edge,
        "peak_edge_time_seconds":peak_time,"source_motion_or_visual_quality_proven":False,
        "continuous_deformation_or_collision_proven":False,"skin_repair_performed":False}
    result["report_sha256"]=content_sha256(result)
    return result
