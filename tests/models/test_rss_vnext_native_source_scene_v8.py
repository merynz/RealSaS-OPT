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


def test_f10_source_animation_to_existing_pose_candidate(tmp_path):
    import torch
    from types import SimpleNamespace
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from tools.truth_foundry.native_source_animation_v8 import (
        evaluate_native_gltf_animation_v8, prepare_gltf_authored_pose_candidate_v8,
    )
    p,d,x,kw=fixture(tmp_path)
    blob=(tmp_path/"data.bin").read_bytes()
    def add(a,kind):
        nonlocal blob
        a=np.asarray(a,np.float32)
        d["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=a.nbytes))
        d["accessors"].append(dict(bufferView=len(d["bufferViews"])-1,componentType=5126,
                                   count=len(a),type=kind))
        blob+=a.tobytes()
        return len(d["accessors"])-1
    keys=add([0,2],"SCALAR")
    translations=add([[0,0,2],[0,0,6]],"VEC3")
    d["animations"]=[dict(samplers=[dict(input=keys,output=translations,interpolation="LINEAR")],
                          channels=[dict(sampler=0,target=dict(node=1,path="translation"))])]
    d["buffers"][0]["byteLength"]=len(blob)
    (tmp_path/"data.bin").write_bytes(blob);p.write_text(json.dumps(d))
    kw.update(source_sha256=sha256(p.read_bytes()).hexdigest(),
              dependencies={"data.bin":sha256(blob).hexdigest()})
    raw=read_native_source_scene_v8(p,**kw)
    times=[0.,1.,2.]
    measured=evaluate_native_gltf_animation_v8(p,raw_candidate=raw,clip_index=0,times=times)
    world=np.tile(np.eye(4),(3,3,1,1));world[:,1,2,3]=[2.,4.,6.]
    assert np.array_equal(measured["world"],world)
    # AXIS order differs from source palette [1,0].
    axis=[0,1]
    teacher=SimpleNamespace(source_face_witness=SimpleNamespace(
        vertices=torch.from_numpy(x.copy()),faces=torch.tensor([[0,1,2]]),
        source_asset_sha256=kw["source_sha256"]),
        native_skin=torch.tensor([[.625,.375]]*3),
        native_skin_joint_order_sha256=digest_json(axis),receipt_sha256=lambda:"c"*64)
    observed=x[None].astype(np.float64)+np.array([0.,0.,1.])[None,None,:]*np.array([.75,1.5,2.25])[:,None,None]
    args=dict(raw_candidate=raw,teacher=teacher,axis_nodes=axis,clip_index=0,times=times,
              independent_world=world,independent_xyz=observed,known=np.ones((3,3),bool),
              independent_evaluator_sha256="d"*64)
    out=prepare_gltf_authored_pose_candidate_v8(p,**args)
    assert out["teacher_admission"] is False
    assert out["target"].matrices.shape==(1,3,2,4,4)
    assert torch.equal(out["target"].matrices[0,:,1,2,3],torch.tensor([2.,4.,6.],dtype=torch.float64))
    assert out["identity"]["times_seconds"]==times
    with pytest.raises(ValueError,match="INDEPENDENT_LBS_HOLD"):
        prepare_gltf_authored_pose_candidate_v8(p,**{**args,"independent_xyz":observed+.1})
    with pytest.raises(ValueError,match="INDEPENDENT_WORLD_OR_ADDRESS_HOLD"):
        prepare_gltf_authored_pose_candidate_v8(p,**{**args,"independent_world":world+.1})
    with pytest.raises(ValueError,match="CLIP_TIME_HOLD"):
        evaluate_native_gltf_animation_v8(p,raw_candidate=raw,clip_index=0,times=[3.])


def test_f10_interpolation_step_slerp_and_cubic():
    from tools.truth_foundry.native_source_animation_v8 import _sample
    keys=np.array([0.,2.])
    values=np.array([[0.,0.,0.],[2.,0.,0.]])
    assert np.array_equal(_sample(keys,values,1.,"STEP",False),values[0])
    assert np.array_equal(_sample(keys,values,3.,"STEP",False),values[1])
    q=np.array([[0.,0.,0.,1.],[0.,0.,1.,0.]])
    assert np.allclose(_sample(keys,q,1.,"LINEAR",True),[0.,0.,2**-.5,2**-.5])
    hermite=np.zeros((2,3,3));hermite[1,1,0]=2.;hermite[0,2,0]=1.
    assert np.allclose(_sample(keys,hermite,1.,"CUBICSPLINE",False),[1.25,0.,0.])


def test_f12_texture_linear_factor_alpha_and_native_teacher(tmp_path):
    from PIL import Image
    import torch
    from types import SimpleNamespace
    from tools.truth_foundry.native_source_appearance_v8 import (
        evaluate_native_gltf_appearance_v8, prepare_gltf_corner_appearance_candidate_v8,
    )
    p,d,x,kw=fixture(tmp_path)
    tex=np.array([[[255,0,0,0],[0,255,0,255]]],np.uint8)
    Image.fromarray(tex).save(tmp_path/"tex.png")
    d["images"]=[{"uri":"tex.png"}]
    d["textures"]=[{"source":0,"sampler":0}]
    d["samplers"]=[{"magFilter":9729,"wrapS":33071,"wrapT":33071}]
    d["materials"]=[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},
        "baseColorFactor":[.5,1.,1.,.8]},"alphaMode":"BLEND"}]
    d["meshes"][0]["primitives"][0]["material"]=0
    p.write_text(json.dumps(d))
    kw["source_sha256"]=sha256(p.read_bytes()).hexdigest()
    kw["dependencies"]["tex.png"]=sha256((tmp_path/"tex.png").read_bytes()).hexdigest()
    raw=read_native_source_scene_v8(p,**kw)
    ids=np.array([0],np.int64); bary=np.array([[.5,.5,0.]],np.float64)
    expected=np.array([[1.055*.25**(1/2.4)-.055,1.055*.5**(1/2.4)-.055,0.,.4]])
    measured=evaluate_native_gltf_appearance_v8(p,raw_candidate=raw,face_ids=ids,barycentric=bary)
    assert np.allclose(measured["rgba"],expected,atol=1e-12)
    w=SimpleNamespace(vertices=torch.from_numpy(x.copy()),faces=torch.tensor([[0,1,2]]),
        source_asset_sha256=kw["source_sha256"],receipt_sha256=lambda:"c"*64)
    teacher=SimpleNamespace(source_face_witness=w)
    args=dict(raw_candidate=raw,teacher=teacher,face_ids=torch.from_numpy(ids),
        barycentric=torch.from_numpy(bary),area_fractions=torch.ones(1,dtype=torch.float64),
        independent_rgba=torch.from_numpy(expected),independent_sampler_sha256="d"*64)
    candidate=prepare_gltf_corner_appearance_candidate_v8(p,**args)
    assert candidate["teacher_admission"] is False
    assert candidate["target"].mass.item()==.5
    assert candidate["target"].source_appearance_sha256==candidate["candidate_sha256"]
    with pytest.raises(ValueError,match="INDEPENDENT_RGBA_HOLD"):
        prepare_gltf_corner_appearance_candidate_v8(p,**{**args,"independent_rgba":torch.zeros(1,4)})
    (tmp_path/"tex.png").write_bytes(b"changed")
    with pytest.raises(ValueError,match="BYTE_DRIFT"):
        evaluate_native_gltf_appearance_v8(p,raw_candidate=raw,face_ids=ids,barycentric=bary)


def test_f12_untextured_without_uv_and_alpha_modes(tmp_path):
    from tools.truth_foundry.native_source_appearance_v8 import evaluate_native_gltf_appearance_v8
    p,d,x,kw=fixture(tmp_path)
    prim=d["meshes"][0]["primitives"][0];prim["attributes"].pop("TEXCOORD_0");prim["material"]=0
    d["materials"]=[{"pbrMetallicRoughness":{"baseColorFactor":[1.,0.,0.,.25]},
        "alphaMode":"MASK","alphaCutoff":.5}]
    def measure():
        p.write_text(json.dumps(d));kw["source_sha256"]=sha256(p.read_bytes()).hexdigest()
        raw=read_native_source_scene_v8(p,**kw)
        return evaluate_native_gltf_appearance_v8(p,raw_candidate=raw,face_ids=np.array([0]),
            barycentric=np.array([[1.,0.,0.]]))["rgba"]
    assert np.allclose(measure(),[[1.,0.,0.,0.]])
    d["materials"][0]["alphaMode"]="OPAQUE"
    assert np.allclose(measure(),[[1.,0.,0.,1.]])
    d["materials"][0]["alphaMode"]="BLEND"
    assert np.allclose(measure(),[[1.,0.,0.,.25]])


def test_f12_repeat_mirror_and_nearest_texture_sampling():
    from tools.truth_foundry.native_source_appearance_v8 import _texture_sample
    im=np.array([[[255,0,0,255],[0,255,0,255]]],np.uint8)
    uv=np.array([[-.25,.5],[1.25,.5]])
    repeat=_texture_sample(im,uv,wrap_s=10497,wrap_t=33071,mag=9728)
    mirror=_texture_sample(im,uv,wrap_s=33648,wrap_t=33071,mag=9728)
    assert np.array_equal(repeat,[[0,1,0,1],[1,0,0,1]])
    assert np.array_equal(mirror,[[1,0,0,1],[0,1,0,1]])
