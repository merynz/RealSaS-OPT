import base64
from types import SimpleNamespace
import numpy as np
import pytest
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.mechanics_open_pin_evidence_v1 import (
    RAW_SCHEMA,SCHEMA,validate_raw_scores_v1,replay_canonical_open_pin_v1,boundary_indices_v1,
)


def _seal(row,key):
    row[key]=content_sha256({k:v for k,v in row.items() if k!=key})
    return row


def _raw():
    return _seal(dict(schema=RAW_SCHEMA,scene_content_sha256="a"*64,
        checkpoint_sha256="b"*64,mesh_topology_sha256="c"*64,axis_sequence_sha256="d"*64,
        boundary_indices=[0,1,2],anchor_event_indices=[4],
        scores_f32le_base64=base64.b64encode(np.array([-.2,0.,.3],dtype="<f4").tobytes()).decode(),
        source_pin_truth_qualified=False,automatic_physics_activation=False),"candidate_hash")


def test_pin_score_transport_not_activation():
    raw=_raw()
    assert validate_raw_scores_v1(raw)==([0,1,2],[4])
    raw["automatic_physics_activation"]=True
    with pytest.raises(QualificationError,match="AUTHORITY"):
        validate_raw_scores_v1(_seal(raw,"candidate_hash"))
    raw=_raw()
    raw["scores_f32le_base64"]=base64.b64encode(np.array([0.,float("nan"),1.],dtype="<f4").tobytes()).decode()
    with pytest.raises(QualificationError,match="SCORE_DOMAIN"):
        validate_raw_scores_v1(_seal(raw,"candidate_hash"))


def test_pin_canonical_replay_rejects_rehashed_wrong_address():
    mesh=SimpleNamespace(mesh_lineage_hash="m",faces=(("a","b","c"),),
        vertices=tuple(SimpleNamespace(source_candidate_vertex_id=f"RSSV:{i:08d}",
            canonical_mesh_vertex_id=x) for i,x in enumerate(("a","b","c"))))
    rig=SimpleNamespace(rig_lineage_hash="r")
    rows=[dict(anchor_event_index=4,canonical_anchor_id="anchor")]
    wire=_seal(dict(schema=SCHEMA,mesh_lineage_hash="m",rig_lineage_hash="r",
        raw_candidate=_raw(),canonical_boundary_vertex_ids=["a","b","c"],
        canonical_anchor_ids=["anchor"],source_pin_truth_qualified=False,
        automatic_physics_activation=False),"replay_hash")
    assert replay_canonical_open_pin_v1(wire,mesh=mesh,rig=rig,socket_rows=rows)==wire
    wire["canonical_boundary_vertex_ids"]=["b","a","c"]
    with pytest.raises(QualificationError,match="BOUNDARY_DRIFT"):
        replay_canonical_open_pin_v1(_seal(wire,"replay_hash"),mesh=mesh,rig=rig,socket_rows=rows)
    wire["canonical_boundary_vertex_ids"]=["a","b","c"]
    wire["canonical_anchor_ids"]=["wrong"]
    with pytest.raises(QualificationError,match="ANCHOR_DRIFT"):
        replay_canonical_open_pin_v1(_seal(wire,"replay_hash"),mesh=mesh,rig=rig,socket_rows=rows)


def test_closed_and_nonmanifold_are_not_open_pin_domains():
    assert boundary_indices_v1([(0,1,2),(0,3,1),(0,2,3),(1,3,2)])==[]
    with pytest.raises(QualificationError,match="NONMANIFOLD"):
        boundary_indices_v1([(0,1,2),(0,1,3),(0,1,4)])
