from __future__ import annotations

"""Canonical OPEN pin scores are hypotheses, never material or pin authority."""
import base64
from collections import Counter
from collections.abc import Mapping
import numpy as np
from .hashing import content_sha256
from .types import QualificationError

RAW_SCHEMA="RealSaS.RSSvNext.RawOpenPinScores.v1"
SCHEMA="RealSaS.Mechanics.CanonicalOpenPinScores.v1"
MAX_PAIRS=2097152


def boundary_indices_v1(faces):
    counts=Counter(tuple(sorted((a,b))) for f in faces
                   for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])))
    if any(n>2 for n in counts.values()):
        raise QualificationError("OPEN_PIN_NONMANIFOLD")
    return sorted({v for edge,n in counts.items() if n==1 for v in edge})


def validate_raw_scores_v1(raw):
    if (not isinstance(raw,Mapping) or set(raw)!={
        "schema","scene_content_sha256","checkpoint_sha256","mesh_topology_sha256",
        "axis_sequence_sha256","boundary_indices","anchor_event_indices","scores_f32le_base64",
        "source_pin_truth_qualified","automatic_physics_activation","candidate_hash"}
        or any(type(raw.get(k)) is not str or len(raw[k])!=64
               or any(x not in "0123456789abcdef" for x in raw[k]) for k in (
                   "scene_content_sha256","checkpoint_sha256","mesh_topology_sha256","axis_sequence_sha256"))
        or raw.get("schema")!=RAW_SCHEMA
        or raw.get("source_pin_truth_qualified") is not False
        or raw.get("automatic_physics_activation") is not False
        or raw.get("candidate_hash")!=content_sha256(
            {k:v for k,v in raw.items() if k!="candidate_hash"})):
        raise QualificationError("OPEN_PIN_RAW_AUTHORITY_OR_HASH")
    ids=raw.get("boundary_indices"); events=raw.get("anchor_event_indices")
    if (type(ids) is not list or type(events) is not list
        or len(ids)>65536 or len(events)>64 or len(ids)*len(events)>MAX_PAIRS
        or any(type(v) is not int or v<0 for v in ids+events)
        or ids!=sorted(set(ids)) or events!=sorted(set(events))):
        raise QualificationError("OPEN_PIN_RAW_ADDRESS")
    encoded=raw.get("scores_f32le_base64")
    if type(encoded) is not str or len(encoded)>4*((4*MAX_PAIRS+2)//3):
        raise QualificationError("OPEN_PIN_RAW_SCORE_BUDGET")
    try:
        data=base64.b64decode(encoded,validate=True)
    except (ValueError,TypeError) as exc:
        raise QualificationError("OPEN_PIN_RAW_SCORE_ENCODING") from exc
    if len(data)!=4*len(ids)*len(events) or not np.isfinite(np.frombuffer(data,dtype="<f4")).all():
        raise QualificationError("OPEN_PIN_RAW_SCORE_DOMAIN")
    return ids,events


def replay_canonical_open_pin_v1(wire,*,mesh,rig,socket_rows):
    if (not isinstance(wire,Mapping) or set(wire)!={
        "schema","mesh_lineage_hash","rig_lineage_hash","raw_candidate",
        "canonical_boundary_vertex_ids","canonical_anchor_ids",
        "source_pin_truth_qualified","automatic_physics_activation","replay_hash"}
        or wire.get("schema")!=SCHEMA
        or wire.get("mesh_lineage_hash")!=mesh.mesh_lineage_hash
        or wire.get("rig_lineage_hash")!=rig.rig_lineage_hash
        or wire.get("source_pin_truth_qualified") is not False
        or wire.get("automatic_physics_activation") is not False
        or wire.get("replay_hash")!=content_sha256(
            {k:v for k,v in wire.items() if k!="replay_hash"})):
        raise QualificationError("OPEN_PIN_CANONICAL_LINEAGE")
    raw=wire.get("raw_candidate")
    ids,events=validate_raw_scores_v1(raw)
    by_source={v.source_candidate_vertex_id:v for v in mesh.vertices}
    mapped=[by_source.get("RSSV:%08d"%i) for i in ids]
    if (any(v is None for v in mapped)
        or wire.get("canonical_boundary_vertex_ids")!=[v.canonical_mesh_vertex_id for v in mapped]
        or set(wire["canonical_boundary_vertex_ids"])!=set(boundary_indices_v1(mesh.faces))):
        raise QualificationError("OPEN_PIN_CANONICAL_BOUNDARY_DRIFT")
    anchors={x["anchor_event_index"]:x["canonical_anchor_id"] for x in socket_rows}
    if set(events)!=set(anchors) or wire.get("canonical_anchor_ids")!=[anchors[i] for i in events]:
        raise QualificationError("OPEN_PIN_CANONICAL_ANCHOR_DRIFT")
    return dict(wire)
