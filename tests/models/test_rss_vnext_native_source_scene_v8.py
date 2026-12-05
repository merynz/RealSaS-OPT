"""Raw-file source replay against a temporary glTF fixture, not corpus data."""
from hashlib import sha256
import json
import numpy as np
import pytest
from tools.truth_foundry.native_source_scene_v8 import (
    read_native_source_scene_v8,bind_native_source_scene_v8,verify_native_source_review_v8,
)


def fixture(tmp_path):
    chunks=[];views=[];accessors=[]
    def add(x,kind,component):
        x=np.ascontiguousarray(x)
        offset=sum(map(len,chunks))
        assert offset%4==0
        raw=x.tobytes();chunks.append(raw+b"\x00"*((-len(raw))%4))
        views.append(dict(buffer=0,byteOffset=offset,byteLength=len(raw)))
        accessors.append(dict(bufferView=len(views)-1,componentType=component,count=len(x),type=kind))
        return len(accessors)-1
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],np.float32)
    pos=add(x,"VEC3",5126);tri=add(np.array([0,1,2],np.uint16),"SCALAR",5123)
    uv=add(x[:,:2].copy(),"VEC2",5126)
    ix=add(np.tile(np.array([0,1,0,1],np.uint8),(3,1)),"VEC4",5121)
    w0=add(np.tile(np.array([.25,.25,0,0],np.float32),(3,1)),"VEC4",5126)
    w1=add(np.tile(np.array([.125,.375,0,0],np.float32),(3,1)),"VEC4",5126)
    ib=add(np.eye(4,dtype=np.float32)[None].repeat(2,axis=0).reshape(2,16),"MAT4",5126)
    blob=b"".join(chunks);(tmp_path/"data.bin").write_bytes(blob)
    d=dict(asset={"version":"2.0"},scenes=[{"nodes":[0,2]}],scene=0,
        nodes=[{"children":[1]},{"translation":[0.,0.,2.]},{"mesh":0,"skin":0}],
        skins=[{"joints":[1,0],"inverseBindMatrices":ib}],
        meshes=[{"primitives":[{"indices":tri,"attributes":{
            "POSITION":pos,"TEXCOORD_0":uv,"JOINTS_0":ix,"WEIGHTS_0":w0,"JOINTS_1":ix,"WEIGHTS_1":w1}}]}],
        buffers=[{"uri":"data.bin","byteLength":len(blob)}],bufferViews=views,accessors=accessors)
    p=tmp_path/"source.gltf";p.write_text(json.dumps(d))
    kw=dict(source_sha256=sha256(p.read_bytes()).hexdigest(),dependencies={"data.bin":sha256(blob).hexdigest()},
        manifest_sha256="a"*64,actor_key="temporary",family_key="family",split="TRAIN",
        rights_review_sha256="b"*64,scene_index=0)
    return p,d,x,kw


def test_raw_source_exact_faces_full_skin_sets_and_default_lbs(tmp_path):
    p,d,x,kw=fixture(tmp_path)
    c=read_native_source_scene_v8(p,**kw);a=c["arrays"]
    assert np.array_equal(a["bind_vertices"],x)
    assert np.array_equal(a["faces"],[[0,1,2]])
    assert np.array_equal(a["palette_node_ids"],[1,0])
    assert np.array_equal(a["weights"],[.375,.625]*3)
    assert np.array_equal(a["triangle_uv_gltf"],x[None,:,:2])
    world=np.eye(4)[None].repeat(3,axis=0);world[1,2,3]=2.
    posed=x.astype(np.float64)+[0,0,.75]
    r=bind_native_source_scene_v8(c,independent_default_world=world,
        independent_default_xyz=posed,independent_evaluator_sha256="c"*64)
    assert r["default_lbs_max_l2"]==0 and r["teacher_admission"] is False
    assert np.array_equal(r["independent_default_xyz"],posed)
    assert r["comparison_tolerance"]==2e-5
    with pytest.raises(ValueError,match="INDEPENDENT_DEFAULT_LBS_HOLD"):
        bind_native_source_scene_v8(c,independent_default_world=world,
            independent_default_xyz=x,independent_evaluator_sha256="c"*64)
    assert not c["source_rights_qualified"] and not c["family_split_approved"]


def test_external_dependency_and_unskinned_mesh_cannot_silently_disappear(tmp_path):
    p,d,x,kw=fixture(tmp_path)
    with pytest.raises(ValueError,match="DEPENDENCY_SET_DRIFT"):
        read_native_source_scene_v8(p,**{**kw,"dependencies":{}})
    d["nodes"][2].pop("skin")
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match="UNSKINNED_OR_EMPTY_GEOMETRY_HOLD"):
        read_native_source_scene_v8(p,**{**kw,"source_sha256":sha256(p.read_bytes()).hexdigest()})


def test_external_review_is_required_and_family_split_leak_is_rejected(tmp_path):
    p,d,x,kw=fixture(tmp_path);c=read_native_source_scene_v8(p,**kw)
    with pytest.raises(ValueError,match="EXTERNAL_F00_REVIEW_REQUIRED"):
        verify_native_source_review_v8(c,registry={})
    row={k:c["identity"][k] for k in ("source_asset_sha256","dependencies","manifest_sha256","actor_key",
        "family_key","split","rights_review_sha256")}
    row.update(source_rights_independently_verified=True,noai_exclusion_independently_verified=True,
        family_split_independently_reviewed=True)
    assert not verify_native_source_review_v8(c,registry={"temporary":row})["teacher_admission"]
    other=dict(row,actor_key="foreign",split="VAL",source_asset_sha256="d"*64)
    with pytest.raises(ValueError,match="F00_FAMILY_SPLIT_LEAK"):
        verify_native_source_review_v8(c,registry={"temporary":row,"foreign":other})
