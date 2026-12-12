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
        "baseColorFactor":[.5,1.,1.,.8]},"alphaMode":"BLEND",
        "extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":2.}}}]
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
    # Actual native TRS chart, not an arbitrary witness scale. Base color
    # stays attached to original corners while physical area scales by C^2.
    from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_supervision_candidate_v1
    from tools.truth_foundry.native_trs_record_v1 import read_native_trs_record_v1
    chart=bind_native_trs_supervision_candidate_v1(raw,
        source_worlds=raw["arrays"]["default_world_raw"][None],
        independent_xyz=(x.astype(np.float64)+[0,0,.75])[None],
        state_ids=("default",),frame_origin=[0,0,0],frame_rotation=np.eye(3),
        frame_scale=2.,frame_review_sha256="e"*64,independent_evaluator_sha256="f"*64)
    record=read_native_trs_record_v1(chart["identity"],chart["arrays"],
        expected_candidate_sha256=chart["candidate_sha256"])
    scaled=record.arrays["bind_vertices"].astype(np.float32)
    assert float(record.arrays["input_scale"])==.5
    wc=SimpleNamespace(vertices=torch.from_numpy(scaled.copy()),faces=w.faces,
        source_asset_sha256=w.source_asset_sha256,receipt_sha256=lambda:"9"*64)
    chart_args={**args,"teacher":SimpleNamespace(source_face_witness=wc)}
    with pytest.raises(ValueError,match="APPEARANCE_NATIVE_SOURCE_DRIFT"):
        prepare_gltf_corner_appearance_candidate_v8(p,**chart_args)
    cc=prepare_gltf_corner_appearance_candidate_v8(p,**chart_args,native_trs_record=record)
    assert cc["target"].mass.item()==.125
    assert torch.equal(cc["target"].rgba,candidate["target"].rgba)
    assert cc["identity"]["native_trs_binder_sha256"]==record.candidate_sha256
    assert cc["identity"]["source_witness_sha256"]=="9"*64
    assert not cc["teacher_admission"]
    wc.vertices=wc.vertices.clone();wc.vertices[0,0]+=.01
    with pytest.raises(ValueError,match="NATIVE_TRS_WITNESS_CHART_DRIFT"):
        prepare_gltf_corner_appearance_candidate_v8(p,**chart_args,native_trs_record=record)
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


def test_connected_palettes_and_rigid_host_exact_under_changed_pose(tmp_path):
    from copy import deepcopy
    p,d,x,kw=fixture(tmp_path)
    blob=(tmp_path/"data.bin").read_bytes()
    c=np.eye(4,dtype=np.float32);c[:3,3]=[3.,-1.,.5]
    raw=np.tile(c.T.reshape(1,16),(2,1))
    d["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=raw.nbytes))
    d["accessors"].append(dict(bufferView=len(d["bufferViews"])-1,componentType=5126,count=2,type="MAT4"))
    blob+=raw.tobytes()
    d["skins"].append(dict(joints=[0,1],inverseBindMatrices=len(d["accessors"])-1))
    d["nodes"].append(dict(mesh=0,skin=1))
    rigid=deepcopy(d["meshes"][0])
    rigid["primitives"][0]["attributes"]={k:v for k,v in rigid["primitives"][0]["attributes"].items()
                                           if not k.startswith(("JOINTS_","WEIGHTS_"))}
    d["meshes"].append(rigid)
    d["nodes"].append(dict(mesh=1,translation=[1.,2.,3.]))
    d["nodes"][1]["children"]=[4]
    d["scenes"][0]["nodes"].append(3)
    d["buffers"][0]["byteLength"]=len(blob)
    (tmp_path/"data.bin").write_bytes(blob);p.write_text(json.dumps(d))
    kw.update(source_sha256=sha256(p.read_bytes()).hexdigest(),dependencies={"data.bin":sha256(blob).hexdigest()})
    out=read_native_source_scene_v8(p,**kw);a=out["arrays"]
    assert np.array_equal(a["raw_primitive_vertices"],np.tile(x,(3,1)))
    assert np.allclose(a["bind_vertices"][3:6],x+c[:3,3])
    assert np.allclose(a["bind_vertices"][6:],x+[1.,2.,3.])
    assert out["identity"]["primitive_records"][2]["rigid_host_node"]==1
    world=np.tile(np.eye(4),(5,1,1));world[1,2,3]=2.;world[4,:3,3]=[1.,2.,5.]
    expected=np.concatenate((x+[0,0,.75],x+c[:3,3]+[0,0,1.25],x+[1,2,5]))
    assert bind_native_source_scene_v8(out,independent_default_world=world,
        independent_default_xyz=expected,independent_evaluator_sha256="c"*64)["default_lbs_max_l2"]<1e-7
    # Exact operator identity for a non-default pose; source and joined gauges
    # are compared without relying on the default-pose coincidence.
    from scipy.sparse import csr_matrix
    from scipy.spatial.transform import Rotation
    world[1,:3,:3]=Rotation.from_euler("x",37,degrees=True).as_matrix()
    world[0,:3,:3]=Rotation.from_euler("z",-29,degrees=True).as_matrix()
    world[0,:3,3]=[.3,.2,-.1]
    def act(m,v):return v@m[:3,:3].T+m[:3,3]
    expected=np.concatenate((.375*act(world[1],x)+.625*act(world[0],x),
        .375*act(world[0]@c,x)+.625*act(world[1]@c,x),
        act(world[1],x+[1,2,3])))
    w=csr_matrix((a["weights"],a["columns"],a["indptr"]),shape=(9,2)).toarray()
    got=sum(w[:,k,None]*act(world[node]@a["inverse_bind"][k],a["bind_vertices"])
            for k,node in enumerate(a["palette_node_ids"]))
    np.testing.assert_allclose(got,expected,atol=1e-7,rtol=0)
    # A disagreement on another shared joint cannot be absorbed into a gauge.
    bad=raw.copy();bad[1,12]+=1.
    badblob=blob[:-raw.nbytes]+bad.tobytes()
    (tmp_path/"data.bin").write_bytes(badblob)
    with pytest.raises(ValueError,match="INCONSISTENT_SHARED_INVERSE_BIND_HOLD"):
        read_native_source_scene_v8(p,**{**kw,"dependencies":{"data.bin":sha256(badblob).hexdigest()}})


def test_disconnected_palettes_need_common_bind_review_and_preserve_pose_actions(tmp_path):
    p,d,x,kw=fixture(tmp_path)
    # Two disjoint two-joint palettes, identical inverse binds but distinct
    # independently supplied bind-world frames. They have no shared node
    # from which to determine the relative gauge.
    d["nodes"] += [{"children":[4],"translation":[4.,0.,0.]},
                   {"translation":[0.,0.,3.]},{"mesh":0,"skin":1}]
    d["skins"].append(dict(joints=[4,3],inverseBindMatrices=d["skins"][0]["inverseBindMatrices"]))
    d["scenes"][0]["nodes"] += [3,5]
    p.write_text(json.dumps(d));kw["source_sha256"]=sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="DISCONNECTED_SKIN_GAUGES_HOLD"):
        read_native_source_scene_v8(p,**kw)
    b=np.tile(np.eye(4),(4,1,1));b[2:,:3,3]=[6.,-2.,1.]
    review=dict(node_ids=[0,1,3,4],bind_world=b,evidence_sha256="f"*64)
    c=read_native_source_scene_v8(p,bind_world_review=review,**kw);a=c["arrays"]
    np.testing.assert_allclose(a["bind_vertices"],np.concatenate((x,x+[6,-2,1])))
    np.testing.assert_allclose(np.linalg.inv(a["inverse_bind"]),b[[1,0,3,2]])
    world=np.tile(np.eye(4),(6,1,1));world[1,2,3]=2.;world[3,:3,3]=[4,0,0];world[4,:3,3]=[4,0,3]
    expected=np.concatenate((x+[0,0,.75],x+[4,0,1.125]))
    assert bind_native_source_scene_v8(c,independent_default_world=world,
        independent_default_xyz=expected,independent_evaluator_sha256="c"*64)["default_lbs_max_l2"]<1e-7
    # Independent changes of both roots, not only the original default pose.
    from scipy.spatial.transform import Rotation
    from scipy.sparse import csr_matrix
    world[0,:3,:3]=Rotation.from_euler("y",31,degrees=True).as_matrix()
    world[3,:3,:3]=Rotation.from_euler("x",-37,degrees=True).as_matrix()
    world[4,:3,3]=[-2,7,1]
    def act(m,v):return v@m[:3,:3].T+m[:3,3]
    expected=np.concatenate((.375*act(world[1],x)+.625*act(world[0],x),
        .375*act(world[4],x)+.625*act(world[3],x)))
    weights=csr_matrix((a["weights"],a["columns"],a["indptr"]),shape=(6,4)).toarray()
    got=sum(weights[:,k,None]*act(world[node]@a["inverse_bind"][k],a["bind_vertices"])
        for k,node in enumerate(a["palette_node_ids"]))
    np.testing.assert_allclose(got,expected,atol=1e-7,rtol=0)
    row={k:c["identity"][k] for k in ("source_asset_sha256","dependencies","manifest_sha256","actor_key",
        "family_key","split","rights_review_sha256")}
    row.update(source_rights_independently_verified=True,noai_exclusion_independently_verified=True,
        family_split_independently_reviewed=True)
    with pytest.raises(ValueError,match="EXTERNAL_F00_REVIEW_REQUIRED"):
        verify_native_source_review_v8(c,registry={"temporary":row})
    row.update(common_bind_world_review=c["identity"]["common_bind_world_review"],
        common_bind_world_independently_verified=True,common_bind_world_source_candidate_sha256=c["candidate_sha256"])
    assert not verify_native_source_review_v8(c,registry={"temporary":row})["teacher_admission"]
    bad=b.copy();bad[3,0,3]+=1
    with pytest.raises(ValueError,match="GAUGE_INCONSISTENT_HOLD"):
        read_native_source_scene_v8(p,bind_world_review=dict(review,bind_world=bad),**kw)


def test_reviewed_scope_and_zero_morph_base_preserve_source_identity(tmp_path):
    from copy import deepcopy
    p,d,x,kw=fixture(tmp_path)
    blob=(tmp_path/"data.bin").read_bytes()
    delta=np.ones_like(x);d["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=delta.nbytes))
    d["accessors"].append(dict(bufferView=len(d["bufferViews"])-1,componentType=5126,count=len(x),type="VEC3"))
    blob+=delta.tobytes();d["buffers"][0]["byteLength"]=len(blob)
    d["meshes"][0]["primitives"][0]["targets"]=[{"POSITION":len(d["accessors"])-1}]
    d["meshes"][0]["weights"]=[0.]
    other=deepcopy(d["meshes"][0]);other["primitives"][0].pop("targets")
    other.pop("weights");other["primitives"][0]["attributes"]={k:v for k,v in other["primitives"][0]["attributes"].items() if not k.startswith(("JOINTS_","WEIGHTS_"))}
    d["meshes"].append(other);d["nodes"].append(dict(mesh=1));d["scenes"][0]["nodes"].append(3)
    def read(**args):
        p.write_text(json.dumps(d));(tmp_path/"data.bin").write_bytes(blob)
        kw.update(source_sha256=sha256(p.read_bytes()).hexdigest(),dependencies={"data.bin":sha256(blob).hexdigest()})
        return read_native_source_scene_v8(p,**kw,**args)
    review=dict(included_mesh_nodes=[2],excluded_scene_mesh_nodes=[3],evidence_sha256="d"*64)
    with pytest.raises(ValueError,match="PRIMITIVE_OR_MORPH_HOLD"):read(actor_scope_review=review)
    c=read(actor_scope_review=review,allow_zero_default_morphs=True)
    assert np.array_equal(c["arrays"]["bind_vertices"],x)
    assert c["identity"]["actor_scope_review"]["excluded_source_records"][0]["node"]==3
    assert c["identity"]["primitive_records"][0]["morph_base_profile"]["targets"][0]["POSITION"]["accessor"]==len(d["accessors"])-1
    row={k:c["identity"][k] for k in ("source_asset_sha256","dependencies","manifest_sha256","actor_key","family_key","split","rights_review_sha256")}
    row.update(source_rights_independently_verified=True,noai_exclusion_independently_verified=True,family_split_independently_reviewed=True)
    with pytest.raises(ValueError,match="EXTERNAL_F00_REVIEW_REQUIRED"):verify_native_source_review_v8(c,registry={"temporary":row})
    row.update(actor_scope_review=c["identity"]["actor_scope_review"],actor_scope_independently_verified=True,actor_scope_source_candidate_sha256=c["candidate_sha256"],morph_base_policy="ZERO_DEFAULT_BASE_ONLY_V8",morph_base_independently_verified=True,morph_base_source_candidate_sha256=c["candidate_sha256"])
    assert not verify_native_source_review_v8(c,registry={"temporary":row})["teacher_admission"]
    d["meshes"][0]["weights"]=[.1]
    with pytest.raises(ValueError,match="ACTIVE_MORPH_HOLD"):read(actor_scope_review=review,allow_zero_default_morphs=True)
    d["meshes"][0]["weights"]=[0.]
    d["scenes"][0]["nodes"].remove(3);d["nodes"][1]["children"]=[3]
    with pytest.raises(ValueError,match="ACTOR_SCOPE_EXCLUDED_HOSTED"):read(actor_scope_review=review,allow_zero_default_morphs=True)


def test_constant_source_gauge_preserves_indexed_lbs_and_original_bytes(tmp_path):
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from tools.truth_foundry.native_source_gauge_v8 import transport_original_world_v8
    p,d,x,kw=fixture(tmp_path)
    # Entire source forest scales by 0.01, but inverse bind and mesh input
    # still use original unscaled units. Add authored translation track.
    d["nodes"][0]["scale"]=[.01]*3
    d["nodes"][2]["scale"]=[.01]*3
    blob=(tmp_path/"data.bin").read_bytes()
    def add(v,kind):
        nonlocal blob
        a=np.asarray(v,np.float32)
        d["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=a.nbytes))
        d["accessors"].append(dict(bufferView=len(d["bufferViews"])-1,componentType=5126,count=len(a),type=kind))
        blob+=a.tobytes();return len(d["accessors"])-1
    keys=add([0,1],"SCALAR");values=add([[0,0,2],[0,0,4]],"VEC3")
    d["animations"]=[dict(samplers=[dict(input=keys,output=values)],channels=[dict(sampler=0,target=dict(node=1,path="translation"))])]
    d["buffers"][0]["byteLength"]=len(blob);(tmp_path/"data.bin").write_bytes(blob);p.write_text(json.dumps(d))
    kw.update(source_sha256=sha256(p.read_bytes()).hexdigest(),dependencies={"data.bin":sha256(blob).hexdigest()})
    raw=read_native_source_scene_v8(p,**kw);c=read_native_source_scene_v8(p,**kw,normalize_reference_gauge=True);a=c["arrays"]
    assert c["identity"]["reference_coordinate_gauge"]["original_source_candidate_sha256"]==raw["candidate_sha256"]
    assert np.array_equal(a["original_bind_vertices"],x)
    assert np.allclose(a["bind_vertices"],.01*x)
    assert np.allclose(a["default_world_raw"][a["palette_node_ids"],:3,:3],np.eye(3))
    assert np.allclose(np.linalg.inv(a["inverse_bind"])[:,:3,:3],np.eye(3))
    assert np.array_equal(a["faces"],raw["arrays"]["faces"])
    assert a["original_inverse_bind"].shape==a["inverse_bind"].shape
    assert c["identity"]["source_asset_sha256"]==raw["identity"]["source_asset_sha256"]
    w=transport_original_world_v8(c,raw["arrays"]["default_world_raw"])
    y=.01*x.astype(np.float64)+[0,0,.0075]
    assert bind_native_source_scene_v8(c,independent_default_world=w,independent_default_xyz=y,
        independent_evaluator_sha256="c"*64)["default_lbs_max_l2"]<1e-8
    from tools.truth_foundry.native_source_animation_v8 import evaluate_native_gltf_animation_v8
    old=evaluate_native_gltf_animation_v8(p,raw_candidate=raw,clip_index=0,times=[0.,1.])
    new=evaluate_native_gltf_animation_v8(p,raw_candidate=c,clip_index=0,times=[0.,1.])
    C=np.diag([.01,.01,.01,1.])
    assert np.allclose(new["actions"]@C,old["actions"],atol=1e-12)
    d["nodes"][0]["scale"]=[.01,.01,.02];p.write_text(json.dumps(d));kw["source_sha256"]=sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="NON_SIMILARITY_HOLD"):
        read_native_source_scene_v8(p,**kw,normalize_reference_gauge=True)


def test_sequence_independent_source_payload_keeps_original_teacher_abi(tmp_path):
    import torch
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6, AXISRigProgramConfigV6, RigProgramEventV6 as E, RigTokenKindV6 as K)
    from tools.truth_foundry.native_source_scene_v8 import (
        _prepare_native_source_payload_v8,_finish_native_source_teacher_v8,
        prepare_native_source_teacher_v8,replay_raw_actor_parents_v8)
    p,d,x,kw=fixture(tmp_path)
    raw=read_native_source_scene_v8(p,**kw)
    args=dict(axis_nodes=[0,1],carrier_layer_ids=np.array([0]),
        carrier_component_ids=np.array([0]),carrier_layer_namespace_sha256="c"*64,
        sample_face_ids=np.array([0]),sample_barycentric=np.array([[.25,.25,.5]],np.float32),
        sample_mask=np.array([True]))
    payload=_prepare_native_source_payload_v8(raw,**args)
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,pointer_a=-1),
        E(K.JOINT,pointer_a=0),E(K.EOS)],device=torch.device("cpu"))
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    teacher=_finish_native_source_teacher_v8(payload,sequence=seq,axis_config=cfg,source_key="fixture")
    original=prepare_native_source_teacher_v8(raw,sequence=seq,axis_config=cfg,source_key="fixture",**args)
    assert teacher["receipt"]==original["receipt"]
    assert torch.equal(teacher["teacher"].native_skin,torch.tensor([[.625,.375]]*3))
    assert teacher["teacher"].source_face_witness is payload["witness"]
    assert not teacher["teacher_admission"]
    world=np.eye(4)[None].repeat(3,axis=0);world[1,2,3]=2.
    scene=bind_native_source_scene_v8(raw,independent_default_world=world,
        independent_default_xyz=x.astype(np.float64)+[0,0,.75],independent_evaluator_sha256="d"*64)
    assert replay_raw_actor_parents_v8(raw,teacher,scene)["default_xyz_sha256"]==scene["default_xyz_sha256"]
    seq.pointer_a[0,2]=-1
    with pytest.raises(ValueError,match="TEACHER_NATIVE_PARENT_REPLAY_HOLD"):
        _finish_native_source_teacher_v8(payload,sequence=seq,axis_config=cfg,source_key="fixture")


def test_native_reference_structural_source_bootstrap_uses_same_teacher_and_geometry():
    import torch
    from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,RigTokenKindV6 as K
    from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1,CanonicalGridAdapterV1,SCALE_EDGES
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
    from tools.truth_foundry.native_factory_actor_v1 import prepare_factory_structural_source_teacher_v8
    profile=CanonicalProfileV1.provisional_a()
    parents=np.array(profile.parents,dtype=np.int64);nodes=list(range(19));pal=np.array(nodes[::-1])
    world=np.broadcast_to(np.eye(4),(19,4,4)).copy();world[:,:3,3]=profile.xyz.numpy()
    local=np.stack([world[i] if p==-1 else np.linalg.inv(world[p])@world[i] for i,p in enumerate(parents)])
    x=np.array([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]],np.float32)
    arrays=dict(bind_vertices=x,faces=np.array([[0,1,2]],np.int64),parent_ids=parents,
        palette_node_ids=pal,default_world_raw=world,source_local=local,
        inverse_bind=np.linalg.inv(world[pal]),support=np.ones(3,bool),
        indptr=np.arange(4,dtype=np.int64),columns=np.full(3,18,np.int64),weights=np.ones(3,np.float64))
    ident=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",source_asset_sha256="a"*64,
        dependencies={},manifest_sha256="d"*64,actor_key="fixture",family_key="fixture-family",
        split="TRAIN",rights_review_sha256="e"*64,
        arrays={k:array_digest_v1(v) for k,v in arrays.items()})
    raw=dict(identity=ident,arrays=arrays,candidate_sha256=digest_json(ident),teacher_admission=False)
    role=dict(role_nodes=nodes,role_evidence=["synthetic fixture"]*19,
        scale_edge_valid=[True]*len(SCALE_EDGES),
        body_edges=[dict(mode="NATIVE",evidence="synthetic fixture") for _ in range(18)],
        auxiliary_decisions=[],native_reference_selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",
            state_kind="SOURCE_BIND_REST",source_state_evidence_sha256="b"*64))
    adapter=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.float64),10.,.95)
    kw=dict(raw_candidate=raw,axis_nodes=nodes,axis_config=AXISRigProgramConfigV6(scene_dim=8),
        tokens_per_joint=4,source_key="fixture",carrier_layer_ids=np.array([0]),
        carrier_component_ids=np.array([0]),carrier_layer_namespace_sha256="c"*64,
        sample_face_ids=np.array([0]),sample_barycentric=np.array([[.25,.25,.5]],np.float32),
        sample_mask=np.array([True]),independent_default_world=world,
        independent_default_xyz=x.astype(np.float64),independent_evaluator_sha256="d"*64,
        role_review=role,adapter=adapter)
    out=prepare_factory_structural_source_teacher_v8(**kw)
    t=out["teacher_candidate"]["teacher"];s=out["structural_axis"]["sequence"]
    assert t.native_skin[:,0].tolist()==[1.,1.,1.]
    assert t.axis_teacher_sequence_sha256==out["structural_axis"]["identity"]["axis_sequence_sha256"]
    assert s.pointer_a[s.kind_ids==int(K.JOINT)].tolist()==parents.tolist()
    assert out["reference_world_node_ids"]==nodes and not out["teacher_admission"]
    assert out["identity"]["native_reference_selection"]["reference_program_sha256"]==out["canonical"].reference_program_sha256
    from tools.truth_foundry.native_factory_actor_v1 import prepare_factory_actor_from_structural_source_v8
    args=dict(raw_candidate=raw,bootstrap=out,axis_config=kw["axis_config"],role_review=role)
    with pytest.raises(ValueError,match="EXTERNAL_F00_REVIEW_REQUIRED"):
        prepare_factory_actor_from_structural_source_v8(**args,source_review_registry={})
    # This synthetic fixture authority must never be used for real actors.
    row={k:ident[k] for k in ("source_asset_sha256","dependencies","manifest_sha256","actor_key",
        "family_key","split","rights_review_sha256")}
    row.update(source_rights_independently_verified=True,noai_exclusion_independently_verified=True,
        family_split_independently_reviewed=True)
    candidate=prepare_factory_actor_from_structural_source_v8(**args,source_review_registry={"fixture":row})
    assert candidate["identity"]["raw_source_candidate_sha256"]==raw["candidate_sha256"]
    assert candidate["identity"]["raw_teacher_candidate_sha256"]==out["teacher_candidate"]["candidate_sha256"]
    assert candidate["identity"]["canonical_axis_sequence_sha256"]==t.axis_teacher_sequence_sha256
    assert candidate["identity"]["canonical_axis_fields"]["source_mechanics_scope"]=="STRUCTURAL_JOINT_FRAME_ONLY_V8"
    assert candidate["semantic_receipt_candidate_fields"] is None
    assert candidate["auxiliary_receipt_candidate_fields"] is None
    assert not candidate["teacher_admission"]
    with pytest.raises(ValueError,match="BOOTSTRAP_DRIFT"):
        prepare_factory_actor_from_structural_source_v8(**dict(args,bootstrap=dict(out,candidate_sha256="0"*64)),
            source_review_registry={"fixture":row})
    with pytest.raises(ValueError,match="EVALUATOR_DRIFT"):
        prepare_factory_actor_from_structural_source_v8(**dict(args,bootstrap=dict(out,
            independent_reference_xyz=out["independent_reference_xyz"]+.01)),
            source_review_registry={"fixture":row})
    bad=dict(role);bad.pop("native_reference_selection")
    with pytest.raises(ValueError,match="NATIVE_SELECTION_REQUIRED"):
        prepare_factory_structural_source_teacher_v8(**dict(kw,role_review=bad))
    with pytest.raises(ValueError,match="INDEPENDENT_DEFAULT_LBS_HOLD"):
        prepare_factory_structural_source_teacher_v8(**dict(kw,independent_default_xyz=x+.1))


def test_dynamic_native_object_action_candidate_replays_and_cannot_enter_teacher(tmp_path):
    from copy import deepcopy
    from tools.truth_foundry.native_source_scene_v8 import _prepare_native_source_payload_v8
    from tools.truth_foundry.native_source_gauge_v8 import normalize_native_reference_gauge_v8
    p,d,x,kw=fixture(tmp_path)
    rigid=deepcopy(d["meshes"][0])
    rigid["primitives"][0]["attributes"]={k:v for k,v in rigid["primitives"][0]["attributes"].items()
                                           if not k.startswith(("JOINTS_","WEIGHTS_"))}
    d["meshes"].append(rigid)
    d["nodes"][1]["children"]=[3]
    d["nodes"].append(dict(mesh=1,translation=[3.,0.,0.]))
    blob=(tmp_path/"data.bin").read_bytes()
    def append(v,kind):
        nonlocal blob
        raw=np.asarray(v,dtype=np.float32).tobytes();offset=len(blob);blob+=raw
        d["bufferViews"].append(dict(buffer=0,byteOffset=offset,byteLength=len(raw)))
        d["accessors"].append(dict(bufferView=len(d["bufferViews"])-1,
            componentType=5126,count=len(v),type=kind))
        return len(d["accessors"])-1
    keys=append([0.,1.],"SCALAR");values=append([[3.,0.,0.],[4.,2.,1.]],"VEC3")
    d["animations"]=[dict(samplers=[dict(input=keys,output=values,interpolation="LINEAR")],
                          channels=[dict(sampler=0,target=dict(node=3,path="translation"))])]
    d["buffers"][0]["byteLength"]=len(blob);(tmp_path/"data.bin").write_bytes(blob)
    p.write_text(json.dumps(d));kw.update(source_sha256=sha256(p.read_bytes()).hexdigest(),
        dependencies={"data.bin":sha256(blob).hexdigest()})
    with pytest.raises(ValueError,match="RIGID_HOST_LOCAL_ANIMATION"):
        read_native_source_scene_v8(p,**kw)
    c=read_native_source_scene_v8(p,**kw,dynamic_rigid_node_candidate=True);a=c["arrays"]
    assert a["bind_vertices"].dtype==np.float64
    assert a["palette_node_ids"].tolist()==[1,0,3]
    np.testing.assert_array_equal(a["faces"],[[0,1,2],[3,4,5]])
    assert not c["teacher_admission"]
    rec=c["identity"]["primitive_records"][1]
    # mesh nodes are sorted [2,3]; new object row is not a fabricated source joint.
    assert rec["rigid_action_node"]==3 and rec["rigid_host_node"]==1
    world=np.eye(4)[None].repeat(4,axis=0);world[1,2,3]=2.;world[3,:3,3]=[3.,0.,2.]
    expected=np.concatenate([x+[0.,0.,.75],x+[3.,0.,2.]])
    b=bind_native_source_scene_v8(c,independent_default_world=world,
        independent_default_xyz=expected,independent_evaluator_sha256="c"*64)
    assert b["default_lbs_max_l2"]<1e-12
    # Independent later object motion must not be silently attached to its bone.
    world[3,:3,3]=[4.,2.,3.]
    m=world[a["palette_node_ids"]]@a["inverse_bind"]
    got=a["bind_vertices"][3:]@m[2,:3,:3].T+m[2,:3,3]
    np.testing.assert_allclose(got,x+[4.,2.,3.],atol=1e-12)
    with pytest.raises(ValueError,match="DYNAMIC_RIGID_NODE_CANDIDATE_HOLD"):
        normalize_native_reference_gauge_v8(c)
    with pytest.raises(ValueError,match="DYNAMIC_RIGID_NODE_TEACHER_HOLD"):
        _prepare_native_source_payload_v8(c,axis_nodes=[],carrier_layer_ids=None,
            carrier_component_ids=None,carrier_layer_namespace_sha256=None,
            sample_face_ids=None,sample_barycentric=None,sample_mask=None)


def test_required_spec_gloss_raw_geometry_is_explicit_and_not_base_color_teacher(tmp_path):
    from tools.truth_foundry.native_source_scene_v8 import _prepare_native_source_payload_v8
    p,d,x,kw=fixture(tmp_path)
    ext="KHR_materials_pbrSpecularGlossiness"
    d["extensionsUsed"]=[ext];d["extensionsRequired"]=[ext]
    d["materials"]=[{"pbrMetallicRoughness":{"baseColorFactor":[1.,0.,0.,1.]},
                     "extensions":{ext:{"diffuseFactor":[.2,.4,.6,.8],
                         "specularFactor":[.3,.2,.1],"glossinessFactor":.7}}}]
    d["meshes"][0]["primitives"][0]["material"]=0
    p.write_text(json.dumps(d));kw["source_sha256"]=sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="REQUIRED_EXTENSION_HOLD"):
        read_native_source_scene_v8(p,**kw)
    c=read_native_source_scene_v8(p,**kw,material_workflow_candidate=True)
    m=c["identity"]["material_workflow_candidate"]["material_parameters"][0]
    assert m["parameter"]=="DIFFUSE_RGBA" and m["factor"]==[.2,.4,.6,.8]
    assert m["specular_factor"]==[.3,.2,.1] and m["glossiness_factor"]==.7
    np.testing.assert_array_equal(c["arrays"]["bind_vertices"],x)
    np.testing.assert_array_equal(c["arrays"]["faces"],[[0,1,2]])
    assert not c["teacher_admission"] and not m["full_shader_qualified"]
    with pytest.raises(ValueError,match="MATERIAL_WORKFLOW_TEACHER_HOLD"):
        _prepare_native_source_payload_v8(c,axis_nodes=[],carrier_layer_ids=None,
            carrier_component_ids=None,carrier_layer_namespace_sha256=None,
            sample_face_ids=None,sample_barycentric=None,sample_mask=None)
    from tools.truth_foundry.native_source_appearance_v8 import (
        evaluate_native_gltf_appearance_v8,evaluate_native_gltf_typed_appearance_candidate_v8)
    args=dict(raw_candidate=c,face_ids=np.array([0]),barycentric=np.array([[.5,.25,.25]]))
    with pytest.raises(ValueError,match="APPEARANCE_SOURCE_MATERIAL_DRIFT"):
        evaluate_native_gltf_appearance_v8(p,**args)
    typed=evaluate_native_gltf_typed_appearance_candidate_v8(p,**args)
    assert typed["parameter_ids"].tolist()==[1]
    np.testing.assert_allclose(typed["rgba"][0,:3],
        1.055*np.power([.2,.4,.6],1/2.4)-.055,atol=1e-12)
    assert typed["rgba"][0,3]==1. and not typed["teacher_admission"]
    assert typed["identity"]["parameter_namespace"]==["BASE_COLOR_RGBA","DIFFUSE_RGBA"]
    d["nodes"][2]["extensions"]={ext:{}}
    p.write_text(json.dumps(d));kw["source_sha256"]=sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="NON_MATERIAL_EXTENSION_HOLD"):
        read_native_source_scene_v8(p,**kw,material_workflow_candidate=True)


def test_native_trs_candidate_binds_real_raw_owner_without_registry_admission(tmp_path):
    from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_supervision_candidate_v1
    from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
    p,d,x,kw=fixture(tmp_path)
    c=read_native_source_scene_v8(p,**kw);a=c["arrays"]
    world=a["default_world_raw"].copy()
    second=world.copy();second[1,2,3]=3.;second[1,0,0]=1.2
    # The fixture's first source palette row has weight .375.
    expected=np.stack([x+[0,0,.75],x*np.array([1.075,1.,1.])+[0,0,1.125]])
    args=dict(source_worlds=np.stack([world,second]),independent_xyz=expected,
        state_ids=("default","scale_translation"),frame_origin=[.2,-.1,.7],
        frame_rotation=np.eye(3),frame_scale=2.,frame_review_sha256="c"*64,
        independent_evaluator_sha256="d"*64)
    r=bind_native_trs_supervision_candidate_v1(c,**args);z=r["arrays"];i=r["identity"]
    assert i["sampled_replay_within_existing_reference_tolerance"]
    assert i["source_candidate_sha256"]==c["candidate_sha256"]
    assert not r["teacher_admission"] and not i["reference_frame_qualified"]
    assert i["arrays"]=={k:array_digest_v1(v) for k,v in z.items()}
    np.testing.assert_array_equal(z["faces"],a["faces"])
    np.testing.assert_array_equal(z["weights"],a["weights"])
    np.testing.assert_array_equal(z["node_ids"],[0,1])
    wrong=expected.copy();wrong[1,0,0]+=1
    bad=bind_native_trs_supervision_candidate_v1(c,**dict(args,independent_xyz=wrong))
    assert not bad["identity"]["sampled_replay_within_existing_reference_tolerance"]
    assert not bad["teacher_admission"]

    # The serialized record is loss-side data only; its externally pinned
    # digest and raw F00 addresses must agree before encoding.
    import torch
    from tools.truth_foundry.native_trs_record_v1 import (
        read_native_trs_record_v1,prepare_native_trs_encoder_payload_v1)
    rec=read_native_trs_record_v1(i,z,expected_candidate_sha256=r["candidate_sha256"])
    target=rec.reference_targets()
    assert target["parents"]==tuple(z["parents"].tolist())
    np.testing.assert_array_equal(target["faces"].numpy(),a["faces"])
    assert not target["teacher_admission"]
    review=dict(carrier_layer_ids=np.zeros(len(z["faces"]),np.int64),
        carrier_component_ids=np.zeros(len(z["faces"]),np.int64),
        carrier_layer_namespace_sha256="a"*64,sample_face_ids=np.array([0],np.int64),
        sample_barycentric=np.array([[.25,.25,.5]],np.float32),sample_mask=np.array([True]))
    payload=prepare_native_trs_encoder_payload_v1(c,rec,**review)
    assert not payload["teacher_admission"]
    assert torch.equal(payload["witness"].vertices,target["bind_xyz"].float())
    assert torch.equal(payload["skin"],target["skin"].float())
    corrupt={**z,"weights":z["weights"].copy()}
    corrupt["weights"][0]+=.1
    with pytest.raises(ValueError,match="ARRAY_PIN"):
        read_native_trs_record_v1(i,corrupt,expected_candidate_sha256=r["candidate_sha256"])
    with pytest.raises(ValueError,match="IDENTITY"):
        read_native_trs_record_v1(i,z,expected_candidate_sha256="0"*64)
    with pytest.raises(ValueError,match="IDENTITY"):
        read_native_trs_record_v1(bad["identity"],bad["arrays"],
                                  expected_candidate_sha256=bad["candidate_sha256"])
