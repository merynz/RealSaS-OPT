from __future__ import annotations

"""Sampled source joint-center contact hypotheses, never physical truth."""
from collections.abc import Mapping
import math
import numpy as np

from .types import QualificationError
from .hashing import content_sha256

POLICY="SOURCE_JOINT_CENTER_STATIONARY_PLANE_CANDIDATE_V1"
MAX_SOURCE_JOINT_SAMPLES=1_000_000


def validate_source_contact_request_v1(request, target_to_source, times, source_joint_count):
    def fail(code):
        raise QualificationError("MOTION_SOURCE_CONTACT_"+code)
    if (not isinstance(request,Mapping) or set(request)!={"policy","target_joint_ids",
        "source_plane_point","source_plane_normal","maximum_height","maximum_speed",
        "maximum_drift","minimum_duration_seconds","maximum_sample_gap_seconds"}
        or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    ids=request["target_joint_ids"]
    if (not isinstance(ids,(list,tuple)) or not 1<=len(ids)<=16
        or any(type(j) is not str or j not in target_to_source for j in ids)
        or len(set(ids))!=len(ids)):
        fail("JOINT_BINDING_DOMAIN")
    for key in ("source_plane_point","source_plane_normal"):
        row=request[key]
        if (not isinstance(row,(list,tuple)) or len(row)!=3
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in row)):
            fail("PLANE_DOMAIN")
    normal=np.asarray(request["source_plane_normal"],dtype=float)
    if abs(np.linalg.norm(normal)-1.)>1e-8:fail("PLANE_NORMAL_NOT_UNIT")
    for key in ("maximum_height","maximum_speed","maximum_drift",
                "minimum_duration_seconds","maximum_sample_gap_seconds"):
        v=request[key]
        if type(v) not in (int,float) or not math.isfinite(v) or not 0.<v<=1.e4:
            fail("THRESHOLD_DOMAIN")
    if len(times)<2 or len(times)*source_joint_count>MAX_SOURCE_JOINT_SAMPLES:
        fail("SAMPLE_RESOURCE_BOUND")
    return tuple(sorted(ids))


def analyze_source_contact_traces_v1(request, *, target_to_source, times, traces, source_sha256):
    """Intervals of consecutive sampled edges satisfying all explicit tests.

    Coordinates are in source object units, with original source root motion.
    Plane proximity is absolute signed distance; no inference of foot sole,
    ground identity, loads or contact semantics. No target contact activation.
    """
    ts=np.asarray(times,dtype=float)
    if not np.isfinite(ts).all() or np.any(np.diff(ts)<=0):
        raise QualificationError("MOTION_SOURCE_CONTACT_SAMPLE_TIME_INVALID")
    point=np.asarray(request["source_plane_point"],dtype=float)
    normal=np.asarray(request["source_plane_normal"],dtype=float)
    intervals=[];summary=[]
    for tid in sorted(traces):
        p=np.asarray(traces[tid],dtype=float)
        if p.shape!=(len(ts),3) or not np.isfinite(p).all():
            raise QualificationError("MOTION_SOURCE_CONTACT_TRACE_INVALID")
        heights=np.abs((p-point)@normal)
        speeds=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(ts)
        usable=(np.diff(ts)<=request["maximum_sample_gap_seconds"]) & (
            heights[:-1]<=request["maximum_height"]) & (
            heights[1:]<=request["maximum_height"]) & (speeds<=request["maximum_speed"])
        i=0;count=0
        while i<len(usable):
            if not usable[i]:
                i+=1;continue
            j=i+1
            if np.linalg.norm(p[j]-p[i])>request["maximum_drift"]:
                i+=1;continue
            while j<len(usable) and usable[j] and np.linalg.norm(p[j+1]-p[i])<=request["maximum_drift"]:
                j+=1
            if ts[j]-ts[i]>=request["minimum_duration_seconds"]:
                intervals.append({"target_joint_id":tid,"source_joint_id":target_to_source[tid],
                    "start_seconds":float(ts[i]),"end_seconds":float(ts[j]),
                    "source_anchor_position":p[i].tolist(),"sample_count":j-i+1,
                    "maximum_sampled_plane_distance":float(np.max(heights[i:j+1])),
                    "maximum_sampled_speed":float(np.max(speeds[i:j])),
                    "maximum_sampled_anchor_drift":float(np.max(np.linalg.norm(p[i:j+1]-p[i],axis=1)))})
                count+=1
            i=j
        summary.append({"target_joint_id":tid,"source_joint_id":target_to_source[tid],
            "candidate_interval_count":count,"sample_count":len(ts)})
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "source_clip_content_sha256":source_sha256,
        "coordinate_units":"SOURCE_OBJECT_UNITS","joint_center_not_sole":True,
        "source_root_motion_included":True,"candidate_intervals":intervals,"joint_summary":summary,
        "source_contact_truth_qualified":False,"continuous_contact_proven":False,
        "target_contact_activated":False}
    report["report_sha256"]=content_sha256(report)
    return report
