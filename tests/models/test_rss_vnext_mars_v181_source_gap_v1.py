"""Synthetic tests for source composition, external evidence and ABI HOLD."""
from hashlib import sha256
import json
import numpy as np
import pytest

from test_rss_vnext_mars_source_core_v1 import packet, record, save_json
from models.rss_vnext.native_factory_source_use_v8 import read_mars_factory_source_v1
from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE
from models.rss_vnext.mars_semantic_source_v1 import SCHEMA as SEMANTIC_SCHEMA, PURPOSE as SEMANTIC_PURPOSE
from models.rss_vnext.mars_source_frame_v1 import FRAME_VIEW_SCHEMA,source_base_frame_scope_sha256_v1
from models.rss_vnext.mars_source_attachment_readout_v1 import PURPOSE as RESPONSE_PURPOSE,load_source_directed_response_v1
from models.rss_vnext.mars_v181_source_gap_v1 import PURPOSE,read_mars_v181_source_gap_v1

@pytest.fixture
def evidence(packet,tmp_path):
    c,w,a,cp,wp,_=packet
    cm=json.loads((c/"MANIFEST.json").read_bytes());cm["actors"][a]["G_source_npz_sha256"]="a"*64
    cp=save_json(c/"MANIFEST.json",cm)
    wm=json.loads((w/"MANIFEST.json").read_bytes());wm["core_manifest_sha256"]=cp
    wp=save_json(w/"MANIFEST.json",wm)
    src=read_mars_factory_source_v1(c,w,a,source_manifest_sha256=cp,weight_manifest_sha256=wp,source_purpose=SOURCE_PURPOSE)
    sr=tmp_path/"semantic_evidence";(sr/a).mkdir(parents=True)
    b=src.source_binding
    sm=dict(schema=SEMANTIC_SCHEMA,purpose=SEMANTIC_PURPOSE,source_only=True,
            source_manifest_sha256=cp,weight_manifest_sha256=wp,
            admission=dict(training=False,production=False,teacher=False,image_inference=False),
            actors={a:dict(binding={k:getattr(b,k) for k in ("source_scope_sha256","face_corner_scope_sha256",
                "articulation_packet_sha256","material_packet_sha256")},frame_evidence_sha256=None,fields={})})
    f=sr/a/"anchors.npz"
    np.savez(f,role=np.array([0,1]),graph_row=np.array([2,0]),source_node_id=np.array([22,9]),state=np.array([1,0]))
    sm["actors"][a]["fields"]["anchors"]=dict(file=record(f),evidence_pins=["b"*64])
    sp=save_json(sr/"MANIFEST.json",sm)
    A=dict(actor=a,status="MEASURED",source_npz_sha256="a"*64,pairs=[
        dict(name="sample",scoped_faces=[0,1],raw_faces=[19,25],barycentric=[[.25,.25,.5],[.4,.1,.5]],
             raw_corners=src.faces.tolist(),held_raw_node=22,held_palette_index=2,semantic_role_held="surface",
             semantic_role_other=None,observed_state_count=2,source_occurrence_pin="c"*64,
             authority="reviewed directed material response witness only; not a physical constraint or positive patch/contact label")])
    ap=save_json(c/"evidence"/a/"ATTACHMENT_WITNESSES.json",A)
    M=dict(scope="typed evidence ONLY; not training or physical authority",core_manifest_sha=cp,
           semantic_role_names=["anatomy","garment","hair","accessory"],
           actors={a:dict(attachment_witness_count=1,files={"ATTACHMENT_WITNESSES.json":ap})})
    ep=save_json(c/"evidence/MANIFEST.json",M)
    return dict(c=c,w=w,a=a,cp=cp,wp=wp,src=src,sr=sr,sp=sp,ep=ep,A=A,M=M)

def read(e,**kw):
    return read_mars_v181_source_gap_v1(e["c"],e["w"],e["a"],
            source_manifest_sha256=e["cp"],weight_manifest_sha256=e["wp"],purpose=PURPOSE,**kw)

def repin(e):
    pin=save_json(e["c"]/"evidence"/e["a"]/"ATTACHMENT_WITNESSES.json",e["A"])
    e["M"]["actors"][e["a"]]["files"]["ATTACHMENT_WITNESSES.json"]=pin
    e["M"]["actors"][e["a"]]["attachment_witness_count"]=len(e["A"]["pairs"])
    e["ep"]=save_json(e["c"]/"evidence/MANIFEST.json",e["M"])

def witness(src):
    H=np.eye(4);H[:3,:3]*=2.;H[:3,3]=[.1,.2,.3]
    b=json.dumps(dict(schema=FRAME_VIEW_SCHEMA,status="COORDINATE_VIEW_ONLY",
        source_scope_sha256=src.source_binding.source_scope_sha256,base_frame="source",
        base_frame_scope_sha256=source_base_frame_scope_sha256_v1(src),frame_name="synthetic",
        matrix=H.tolist(),source_purpose=SOURCE_PURPOSE,canonical_frame_admission=False,
        teacher_admission=False,training_admission=False,production_admission=False)).encode()
    return b,sha256(b).hexdigest()

def test_no_optional_evidence_is_not_a_default_or_fake_payload(evidence):
    d=read(evidence)
    assert d.semantics is None and d.graph_partition is None and d.directed_response is None
    assert d.compact_relation is None and d.coordinate_view is None
    np.testing.assert_array_equal(d.source_support_count,[5,1,1,1])
    assert not d.old_k4_shape_compatible_source_only and not d.decoder_payload_ready and not d.image_inference_allowed
    assert len(d.base_lanes)==5 and len(d.extension_lanes)==8
    with pytest.raises(ValueError,match="HOLD_MISSING_COMPATIBLE"):d.require_decoder_payload()
    with pytest.raises(ValueError,match="COMPACT_RELATION_HOLD"):read(evidence,include_compact_relation=True)
    with pytest.raises(ValueError,match="SEMANTIC_BINDING"):read(evidence,semantic_root=evidence["sr"])
    with pytest.raises(ValueError,match="FRAME_BINDING"):read(evidence,coordinate_witness_bytes=b"broken")
    with pytest.raises(ValueError,match="PURPOSE"):
        read_mars_v181_source_gap_v1(evidence["c"],evidence["w"],evidence["a"],source_manifest_sha256=evidence["cp"],
           weight_manifest_sha256=evidence["wp"],purpose=SOURCE_PURPOSE)

def test_optional_composition_has_one_source_binding_and_explicit_frame(evidence):
    b,p=witness(evidence["src"])
    d=read(evidence,semantic_root=evidence["sr"],semantic_manifest_sha256=evidence["sp"],
           coordinate_witness_bytes=b,coordinate_witness_sha256=p,
           directed_response_manifest_sha256=evidence["ep"])
    assert d.coordinate_view.source is d.source
    scope=d.source.source_binding
    assert d.semantics.source_scope_sha256==d.graph_partition.source_scope_sha256==d.directed_response.source_scope_sha256==scope.source_scope_sha256
    assert d.graph_partition.verified_role_mask.sum()==1
    np.testing.assert_array_equal(d.graph_partition.restore_parent(),d.source.parent)
    assert d.directed_response.evidence_status=="MEASURED" and not d.directed_response.physical_constraint_claim
    assert d.directed_response.raw_face_ids.tolist()==[[19,25]]
    assert d.directed_response.face_rows.tolist()==[[0,1]]
    kw=dict(source_scope_sha256=scope.source_scope_sha256,face_corner_scope_sha256=scope.face_corner_scope_sha256,
            pose_scope_sha256=scope.pose_scope_sha256)
    raw=d.directed_response.endpoints(d.source,1,**kw)
    y=d.directed_response.endpoints(d.source,1,coordinate_view=d.coordinate_view,
              frame_scope_sha256=d.coordinate_view.frame_scope_sha256,**kw)
    np.testing.assert_allclose(y,2*raw+[.1,.2,.3],atol=1e-15)
    assert not d.directed_response.face_rows.flags.writeable
    with pytest.raises(ValueError):d.directed_response.face_rows.setflags(write=True)
    with pytest.raises(ValueError,match="VIEW_FRAME_SCOPE"):
        d.directed_response.endpoints(d.source,1,coordinate_view=d.coordinate_view,
            frame_scope_sha256="0"*64,**kw)
    with pytest.raises(ValueError,match="ADDRESS_SCOPE"):
        d.directed_response.endpoints(d.source,1,**{**kw,"pose_scope_sha256":"0"*64})
    with pytest.raises(ValueError,match="POSE_INDEX"):
        d.directed_response.endpoints(d.source,True,**kw)
    assert not d.decoder_payload_ready

@pytest.mark.parametrize("change",["wrong_corner","wrong_node","wrong_row","wrong_source","bad_bary",
                                    "wrong_state_count","physical_claim","unknown_status","wrong_pin",
                                    "negative_face","bool_face"])
def test_attachment_invalid_scope_even_if_repinned(evidence,change):
    a=evidence["A"];p=a["pairs"][0]
    if change=="wrong_corner":p["raw_corners"][0][1]=1
    elif change=="wrong_node":p["held_raw_node"]=9
    elif change=="wrong_row":p["held_palette_index"]=0
    elif change=="wrong_source":a["source_npz_sha256"]="d"*64
    elif change=="bad_bary":p["barycentric"][0]=[.6,.6,0]
    elif change=="wrong_state_count":p["observed_state_count"]=3
    elif change=="physical_claim":p["authority"]="verified rigid joint/contact"
    elif change=="unknown_status":a["status"]="POSITIVE_CONTACT"
    elif change=="wrong_pin":p["source_occurrence_pin"]="x"
    elif change=="negative_face":p["scoped_faces"][0]=-1
    elif change=="bool_face":p["scoped_faces"][0]=False
    repin(evidence)
    with pytest.raises(ValueError,match="MARS_ATTACHMENT_WITNESS"):
        read(evidence,directed_response_manifest_sha256=evidence["ep"])

def test_response_unavailable_is_not_verified_negative(evidence):
    evidence["A"]["pairs"]=[];evidence["A"]["status"]="NO_HISTORICAL_SOURCE_RECORD";repin(evidence)
    d=read(evidence,directed_response_manifest_sha256=evidence["ep"])
    r=d.directed_response;s=d.source.source_binding
    assert r.evidence_status=="NO_HISTORICAL_SOURCE_RECORD" and not r.physical_constraint_claim
    assert r.endpoints(d.source,0,source_scope_sha256=s.source_scope_sha256,
            face_corner_scope_sha256=s.face_corner_scope_sha256,pose_scope_sha256=s.pose_scope_sha256).shape==(0,2,3)

def test_response_pin_and_foreign_purpose(evidence):
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):
        read(evidence,directed_response_manifest_sha256="0"*64)
    with pytest.raises(ValueError,match="SOURCE_DOMAIN"):
        load_source_directed_response_v1(evidence["c"],evidence["src"],evidence_manifest_sha256=evidence["ep"],purpose="TRAIN")
