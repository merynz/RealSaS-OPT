"""Explicit terminal view; actual F00 original source remains immutable."""
from hashlib import sha256
import json
import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from tests.models.test_rss_vnext_native_source_scene_v8 import fixture
from tools.truth_foundry.native_source_scene_v8 import read_native_source_scene_v8
from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_supervision_candidate_v1
from tools.truth_foundry.native_trs_record_v1 import (
    read_native_trs_record_v1,verify_native_trs_source_join_v1,
    prepare_native_trs_geometry_payload_v1,prepare_native_trs_encoder_payload_v1)
from tools.truth_foundry.native_actor_trs_payload_candidate_v1 import prepare_native_actor_trs_payload_candidate_v1
from tools.truth_foundry.native_trs_structural_binding_candidate_v1 import (
    prepare_native_trs_structural_binding_candidate_v1,verify_native_trs_structural_binding_candidate_v1)
from tools.truth_foundry.native_terminal_deformation_projection_candidate_v1 import (
    build_native_terminal_deformation_projection_candidate_v1)


def test_reflected_unused_leaf_is_separate_source_view_not_legacy_join(tmp_path):
    path,doc,xyz,kw=fixture(tmp_path)
    base=read_native_source_scene_v8(path,**kw)
    w=base["arrays"]["default_world_raw"]
    candidate=bind_native_trs_supervision_candidate_v1(base,source_worlds=w[None],
        independent_xyz=(xyz.astype(np.float64)+[0,0,.75])[None],state_ids=("default",),
        frame_origin=[0.,0.,0.],frame_rotation=np.eye(3),frame_scale=1.,
        frame_review_sha256="c"*64,independent_evaluator_sha256="d"*64)
    blob=(tmp_path/"data.bin").read_bytes()
    mats=np.eye(4,dtype=np.float32)[None].repeat(3,axis=0).reshape(3,16)
    doc["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=mats.nbytes))
    doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1,
                               componentType=5126,count=3,type="MAT4"))
    blob+=mats.tobytes()
    doc["buffers"][0]["byteLength"]=len(blob)
    (tmp_path/"data.bin").write_bytes(blob)
    doc["nodes"][1]["children"]=[3]
    doc["nodes"].append(dict(name="reflected_terminal",scale=[-1,1,1]))
    doc["skins"][0]["joints"].append(3)
    doc["skins"][0]["inverseBindMatrices"]=len(doc["accessors"])-1
    path.write_text(json.dumps(doc))
    kw.update(source_sha256=sha256(path.read_bytes()).hexdigest(),
              dependencies={"data.bin":sha256(blob).hexdigest()})
    raw=read_native_source_scene_v8(path,**kw)
    proj=build_native_terminal_deformation_projection_candidate_v1(raw,
        source_gltf_bytes=path.read_bytes(),excluded_native_nodes=(3,))
    pp=(proj,proj["projection_sha256"])
    assert proj["identity"]["source_graph"]["source_palette"]==[1,0,3]
    assert proj["identity"]["deformation_palette"]==[1,0]
    assert proj["identity"]["terminal_source_evidence"][0]["source_parent"]==1
    identity={**candidate["identity"],"source_candidate_sha256":raw["candidate_sha256"],
        "source_asset_sha256":raw["identity"]["source_asset_sha256"],
        "candidate_kind":"EXPLICIT_TERMINAL_DEFORMATION_VIEW_CANDIDATE",
        "terminal_projection_sha256":pp[1]}
    record=read_native_trs_record_v1(identity,candidate["arrays"],expected_candidate_sha256=digest_json(identity))
    with pytest.raises(ValueError,match="EXPLICIT_TERMINAL_PROJECTION_REQUIRED"):
        verify_native_trs_source_join_v1(raw,record)
    with pytest.raises(ValueError,match="TERMINAL_RECORD_PROJECTION_PIN"):
        verify_native_trs_source_join_v1(raw,record,terminal_projection=(proj,"0"*64))
    _,_,_,g=verify_native_trs_source_join_v1(raw,record,terminal_projection=pp)
    assert g["structural_only_native_nodes"]==[3]
    assert g["original_source_graph"]["source_palette"]==[1,0,3]
    samples=dict(sample_face_ids=np.array([0],np.int64),
        sample_barycentric=np.array([[.25,.25,.5]],np.float32),sample_mask=np.array([True]))
    with pytest.raises(ValueError,match="EXPLICIT_TERMINAL_PROJECTION_REQUIRED"):
        prepare_native_trs_encoder_payload_v1(raw,record,carrier_layer_ids=np.array([0]),
            carrier_component_ids=np.array([0]),carrier_layer_namespace_sha256="f"*64,**samples)
    full=prepare_native_trs_geometry_payload_v1(raw,record,terminal_projection=pp,**samples)
    scope=dict(schema="BUSTED.NativeActorScopeReviewCandidate.v1",source_candidate_sha256=raw["candidate_sha256"],
        ordered_faces_sha256=digest_json([[0,1,2]]),atlas_sha256="e"*64,
        ranges=[dict(start=0,end=1,scope="ACTOR",reason="fixture",evidence_sha256="f"*64)],teacher_admission=False)
    sp=digest_json(scope)
    payload=prepare_native_actor_trs_payload_candidate_v1(raw,record,full,review=scope,
        expected_review_sha256=sp,terminal_projection=pp)
    policy=MaterialRecordPolicyV1((-1.,-1.,-1.),.25,32,"ANATOMICAL_REFERENCE_V1")
    b=prepare_native_trs_structural_binding_candidate_v1(raw,record,payload,policy=policy,
        expected_scope_review_sha256=sp,terminal_projection=pp)
    assert b["identity"]["terminal_source_projection"]["structural_only_native_nodes"]==[3]
    assert b["identity"]["terminal_source_projection"]["action_graph_scope"]=="DEFORMATION_VIEW_ONLY"
    assert b["identity"]["training_admission"] is False
    verify_native_trs_structural_binding_candidate_v1(raw,record,payload,policy=policy,
        identity=b["identity"],expected_binding_sha256=b["binding_sha256"],terminal_projection=pp)
    with pytest.raises(ValueError,match="STRUCTURAL_LEAF_REQUIRED"):
        build_native_terminal_deformation_projection_candidate_v1(raw,
            source_gltf_bytes=path.read_bytes(),excluded_native_nodes=(1,))
    with pytest.raises(ValueError,match="SOURCE_BYTES"):
        build_native_terminal_deformation_projection_candidate_v1(raw,
            source_gltf_bytes=path.read_bytes()+b" ",excluded_native_nodes=(3,))
