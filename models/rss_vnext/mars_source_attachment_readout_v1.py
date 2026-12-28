"""Pinned ordered directed source-response witnesses, not physical attachment.

This narrow readback supports the qualified historical source evidence
schema. It requires exact source face/corner and raw graph correspondence;
no nearest geometry, co-motion labels, removal policy or inferred controls.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np

from .mars_source_core_v1 import (
    MarsSourceCoreV1,SOURCE_PURPOSE,_manifest,_read,_hex,_immutable_array,
)
from .mars_source_frame_v1 import SourceCoordinateViewV1

PURPOSE="SOURCE_DIRECTED_RESPONSE_READBACK_ONLY"
MAX_WITNESS_BYTES=1<<20
MAX_PAIRS=4096
_AUTHORITY="reviewed directed material response witness only; not a physical constraint or positive patch/contact label"


def _need(ok,msg):
    if not ok:raise ValueError("MARS_ATTACHMENT_WITNESS_"+msg)


def _json(b):
    def pairs(items):
        out={}
        for k,v in items:
            _need(k not in out,"DUPLICATE_KEY");out[k]=v
        return out
    def f(s):
        v=float(s);_need(math.isfinite(v),"NONFINITE");return v
    def bad(_):
        raise ValueError("MARS_ATTACHMENT_WITNESS_NONFINITE")
    try:
        q=json.loads(b,object_pairs_hook=pairs,parse_float=f,parse_constant=bad)
    except (UnicodeDecodeError,json.JSONDecodeError) as e:
        raise ValueError("MARS_ATTACHMENT_WITNESS_JSON") from e
    return q


def _ints(x,n,low,high,name):
    _need(isinstance(x,list) and len(x)==n and
          all(type(v) is int and low<=v<=high for v in x),name)
    return np.array(x,np.int64)


def _text(v,*,nullable=False):
    return (nullable and v is None) or (isinstance(v,str) and 0<len(v)<=256)


@dataclass(frozen=True)
class SourceDirectedResponseWitnessV1:
    """Independent observed endpoint evidence; no legal/physical constraints."""
    face_rows: np.ndarray       # [P,2], named first/second source endpoints
    barycentric: np.ndarray     # [P,2,3]
    raw_face_ids: np.ndarray    # externally pinned provenance, not query address
    held_graph_rows: np.ndarray
    held_source_node_ids: np.ndarray
    source_occurrence_pins: tuple
    names: tuple
    endpoint_role_candidates: tuple
    observed_state_counts: np.ndarray
    evidence_status: str
    source_scope_sha256: str
    face_corner_scope_sha256: str
    pose_scope_sha256: str
    evidence_manifest_sha256: str
    witness_sha256: str
    purpose: str=PURPOSE
    physical_constraint_claim: bool=False
    training_admission: bool=False
    teacher_admission: bool=False
    production_admission: bool=False

    def endpoints(self,source,pose_index,*,source_scope_sha256,
                  face_corner_scope_sha256,pose_scope_sha256,
                  coordinate_view=None,frame_scope_sha256=None,moment_scope_sha256=None):
        """Replay the paired material occurrences at a retained source state.

        An observed-state count is provenance, not a new legal control or
        event-time label. This simply queries the exact current pose packet.
        """
        from .mars_source_bind_moment_v1 import SourceBindMomentV1, PURPOSE as MOMENT_PURPOSE
        corrected=isinstance(source,SourceBindMomentV1)
        _need((corrected and source.purpose==MOMENT_PURPOSE) or
              (isinstance(source,MarsSourceCoreV1) and source.purpose==SOURCE_PURPOSE and
               source.source_binding is not None),"SOURCE")
        b=source.source_binding
        _need(source_scope_sha256==self.source_scope_sha256==b.source_scope_sha256 and
              face_corner_scope_sha256==self.face_corner_scope_sha256==b.face_corner_scope_sha256 and
              pose_scope_sha256==self.pose_scope_sha256==b.pose_scope_sha256,"ADDRESS_SCOPE")
        if corrected:
            source.require_scope(moment_scope_sha256=moment_scope_sha256,
                                 pose_scope_sha256=pose_scope_sha256)
            pose_count=source.pose_count
        else:
            _need(moment_scope_sha256 is None,"UNEXPECTED_MOMENT_SCOPE")
            pose_count=len(source.pose_ids)
        _need(isinstance(pose_index,(int,np.integer)) and
              not isinstance(pose_index,(bool,np.bool_)) and 0<=pose_index<pose_count,"POSE_INDEX")
        if coordinate_view is not None:
            _need(isinstance(coordinate_view,SourceCoordinateViewV1) and
                  coordinate_view.source is source,"COORDINATE_VIEW_SOURCE")
            coordinate_view.require_frame_scope(frame_scope_sha256)
        else:
            _need(frame_scope_sha256 is None,"COORDINATE_VIEW_REQUIRED")
        if len(self.face_rows)==0:
            return _immutable_array(np.empty((0,2,3),np.float64))
        kw=dict(pose_index=pose_index,face_corner_scope_sha256=face_corner_scope_sha256,
                pose_scope_sha256=pose_scope_sha256)
        if corrected:
            kw["moment_scope_sha256"]=moment_scope_sha256
        face=self.face_rows.reshape(-1);bar=self.barycentric.reshape(-1,3)
        if coordinate_view is None:
            x=source.surface_points(face,bar,**kw)
        else:
            x=coordinate_view.surface_points(face,bar,frame_scope_sha256=frame_scope_sha256,**kw)
        return _immutable_array(x.reshape(-1,2,3))


def load_source_directed_response_v1(core_root,source,*,evidence_manifest_sha256,purpose):
    """Read only independently pinned historical directed response evidence.

    Scope currently requires raw corner IDs exactly equal source occurrence
    corner rows; unknown remaps require separate reviewed evidence, not a
    geometric join. Role/name fields remain candidate metadata.
    """
    _need(purpose==PURPOSE and isinstance(source,MarsSourceCoreV1) and
          source.purpose==SOURCE_PURPOSE and source.source_binding is not None and
          source.M_packet is not None and source.A_packet is not None,"SOURCE_DOMAIN")
    root=Path(core_root);eroot=root/"evidence";actor=source.source_actor_key
    _need(isinstance(actor,str) and actor not in ("",".","..") and
          Path(actor).name==actor and "/" not in actor and "\\" not in actor,"ACTOR_KEY")
    m=_manifest(eroot,evidence_manifest_sha256)
    _need(set(m)=={"scope","core_manifest_sha","semantic_role_names","actors"} and
          m["scope"]=="typed evidence ONLY; not training or physical authority" and
          m["core_manifest_sha"]==source.source_manifest_sha256 and
          isinstance(m["actors"],dict) and actor in m["actors"],"MANIFEST_BINDING")
    rec=m["actors"][actor]
    _need(isinstance(rec,dict) and isinstance(rec.get("files"),dict) and
          type(rec.get("attachment_witness_count")) is int and
          0<=rec["attachment_witness_count"]<=MAX_PAIRS,"RECORD")
    pin=rec["files"].get("ATTACHMENT_WITNESSES.json")
    raw=_read(eroot,actor+"/ATTACHMENT_WITNESSES.json",pin,limit=MAX_WITNESS_BYTES)
    q=_json(raw);cm=_manifest(root,source.source_manifest_sha256)
    _need(isinstance(q,dict) and set(q)=={"actor","status","source_npz_sha256","pairs"} and
          q["actor"]==actor and _hex(q["source_npz_sha256"]) and
          cm["actors"][actor].get("G_source_npz_sha256")==q["source_npz_sha256"] and
          isinstance(q["pairs"],list) and len(q["pairs"])==rec["attachment_witness_count"],"WITNESS_BINDING")
    n=len(q["pairs"])
    _need(q["status"]=="MEASURED" if n else q["status"] in
          ("NO_REVIEWED_PAIRS","NO_HISTORICAL_SOURCE_RECORD"),"STATUS")
    faces=[];bars=[];raw_faces=[];graph=[];node=[];names=[];roles=[];pins=[];counts=[]
    F=len(source.M_packet.faces);N=len(source.vertices);J=len(source.joints)
    fields={"name","scoped_faces","barycentric","raw_faces","raw_corners",
            "held_raw_node","held_palette_index","semantic_role_held",
            "semantic_role_other","observed_state_count","source_occurrence_pin","authority"}
    for p in q["pairs"]:
        _need(isinstance(p,dict) and set(p)==fields and p["authority"]==_AUTHORITY and
              _text(p["name"]) and _text(p["semantic_role_held"],nullable=True) and
              _text(p["semantic_role_other"],nullable=True) and _hex(p["source_occurrence_pin"]),"PAIR_DOMAIN")
        face=_ints(p["scoped_faces"],2,0,F-1,"FACE_ROW")
        raw_face=_ints(p["raw_faces"],2,0,np.iinfo(np.int64).max,"RAW_FACE_ID")
        co=p["raw_corners"]
        _need(isinstance(co,list) and len(co)==2,"CORNERS")
        corners=np.stack([_ints(a,3,0,N-1,"CORNERS")for a in co])
        _need(np.array_equal(corners,source.M_packet.faces[face]),"CORNER_SCOPE")
        bar=p["barycentric"]
        _need(isinstance(bar,list) and len(bar)==2 and
              all(isinstance(row,list) and len(row)==3 and
                  all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in row)
                  for row in bar),"BARYCENTRIC_DOMAIN")
        bar=np.array(bar,np.float64)
        _need(np.max(abs(bar.sum(1)-1))<=1e-8,"BARYCENTRIC_SIMPLEX")
        j=p["held_palette_index"];node_id=p["held_raw_node"]
        _need(type(j) is int and 0<=j<J and type(node_id) is int and
              int(source.source_node_ids[j])==node_id,"SOURCE_GRAPH_SCOPE")
        c=p["observed_state_count"]
        _need(type(c) is int and c==len(source.pose_ids),"POSE_EXTENT")
        faces.append(face);bars.append(bar);raw_faces.append(raw_face);graph.append(j);node.append(node_id)
        names.append(p["name"]);roles.append((p["semantic_role_held"],p["semantic_role_other"]));pins.append(p["source_occurrence_pin"]);counts.append(c)
    # Preserve distinct reviewed relation records; not a deduplication policy.
    b=source.source_binding
    arrays=(np.array(faces,np.int64).reshape(n,2),np.array(bars,np.float64).reshape(n,2,3),
            np.array(raw_faces,np.int64).reshape(n,2),np.array(graph,np.int64),np.array(node,np.int64))
    return SourceDirectedResponseWitnessV1(*map(_immutable_array,arrays),tuple(pins),
        tuple(names),tuple(roles),_immutable_array(np.array(counts,np.int64)),q["status"],
        b.source_scope_sha256,b.face_corner_scope_sha256,b.pose_scope_sha256,
        evidence_manifest_sha256,pin)
