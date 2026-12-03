from __future__ import annotations

import io
import json
import hashlib
import struct
import zipfile
from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
import torch

from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from tools.truth_foundry.material_native_appearance_factory_v1 import (
    materialize_native_appearance_v1,replay_native_appearance_candidate_v1,
    _barycentric_grid,_sample,
)
from tools.truth_foundry.material_native_payload_v1 import (
    native_material_source_fields_v1,prepare_native_material_appearance_candidate_v1,
)


def _fixture(tmp_path,*,mode="BLEND",glb=False,uv_set=0):
    xyz=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype="<f4")
    faces=np.array([[0,1,2]],dtype="<u2")
    uv=np.array([[.25,.5]]*3,dtype="<f4")
    colors=np.array([[1.,.5,1.,.5]]*3,dtype="<f4")
    arrays=[xyz,faces,uv,colors]
    raw=bytearray();views=[];access=[]
    for a,kind,ct in zip(arrays,("VEC3","SCALAR","VEC2","VEC4"),(5126,5123,5126,5126)):
        while len(raw)%4:raw.append(0)
        views.append(dict(buffer=0,byteOffset=len(raw),byteLength=a.nbytes))
        raw.extend(a.tobytes())
        access.append(dict(bufferView=len(views)-1,componentType=ct,count=a.size if kind=="SCALAR" else len(a),type=kind))
    png=io.BytesIO()
    Image.new("RGBA",(2,1),(128,255,0,128)).save(png,format="PNG")
    image=png.getvalue()
    doc=dict(asset={"version":"2.0"},nodes=[{"mesh":0}],
        meshes=[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":2,"COLOR_0":3},
            "indices":1,"material":0}]}],accessors=access,bufferViews=views,
        materials=[{"alphaMode":mode,"alphaCutoff":.2,"pbrMetallicRoughness":{
            "baseColorFactor":[.5,.5,1.,.8],"baseColorTexture":{"index":0,"texCoord":uv_set}}}],
        samplers=[{"magFilter":9728,"wrapS":33071,"wrapT":33071}],
        textures=[{"source":0,"sampler":0}])
    if glb:
        while len(raw)%4:raw.append(0)
        views.append(dict(buffer=0,byteOffset=len(raw),byteLength=len(image)))
        raw.extend(image)
        doc["images"]=[{"bufferView":len(views)-1,"mimeType":"image/png"}]
        doc["buffers"]=[{"byteLength":len(raw)}]
        while len(raw)%4:raw.append(0)
        js=json.dumps(doc).encode()
        js+=b" "*((-len(js))%4)
        payload=struct.pack("<II",len(js),0x4e4f534a)+js+struct.pack("<II",len(raw),0x004e4942)+raw
        archive=tmp_path/"actor.glb"
        archive.write_bytes(struct.pack("<III",0x46546c67,2,12+len(payload))+payload)
    else:
        doc["images"]=[{"uri":"texture.png"}]
        doc["buffers"]=[{"byteLength":len(raw),"uri":"mesh.bin"}]
        archive=tmp_path/"actor.zip"
        with zipfile.ZipFile(archive,"w") as z:
            z.writestr("asset/mesh.gltf",json.dumps(doc))
            z.writestr("asset/mesh.bin",raw)
            z.writestr("asset/texture.png",image)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    part=tmp_path/"n00000_p000.npz"
    np.savez(part,positions_local=xyz,rest_world_canonical_zup=xyz,faces=faces.astype(np.int32),uv_0=uv)
    w=NativeFaceLayerSamplesV1(torch.tensor(xyz),torch.tensor(faces.astype(np.int64)),
        torch.zeros(1,dtype=torch.long),torch.zeros(1,dtype=torch.long),
        torch.zeros(1,dtype=torch.long),torch.full((1,3),1/3),digest,"b"*64)
    return dict(archive=archive,expected_archive_sha256=digest,
        indexed_parts=[({"node":0,"mesh":0,"primitive":0},part)],witness=w)


@pytest.mark.parametrize("mode,alpha",[("OPAQUE",1.),("MASK",1.),("BLEND",.8*.5*128/255.)])
@pytest.mark.parametrize("glb",[False,True])
def test_native_source_color_alpha_and_exact_replay(tmp_path,mode,alpha,glb):
    args=_fixture(tmp_path,mode=mode,glb=glb)
    a,r=materialize_native_appearance_v1(**args,subdivision=4)
    srgb=lambda x:12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055
    linear=((128/255.+.055)/1.055)**2.4
    expected=torch.tensor([srgb(linear*.5),srgb(.25),0.,alpha])
    torch.testing.assert_close(a.rgba,expected.expand(16,4))
    assert a.mass.sum().item()==pytest.approx(.5)
    assert len(a.face_ids)==16 and not r["teacher_admitted"]
    assert replay_native_appearance_candidate_v1(candidate=a,report=r,**args)==r
    with pytest.raises(ValueError,match="CANDIDATE_REPLAY_DRIFT"):
        replay_native_appearance_candidate_v1(candidate=replace(a,rgba=torch.zeros_like(a.rgba)),report=r,**args)
    fields=a.receipt_fields(args["witness"],manifest="e"*64,source_key="actor")
    assert fields["source_appearance_sha256"]==a.source_appearance_sha256


def test_factory_wrapper_requires_geometry_admission(tmp_path):
    args=_fixture(tmp_path)
    kw=dict(manifest="e"*64,source_key="actor",**args)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        prepare_native_material_appearance_candidate_v1(**kw,registry={})
    row=native_material_source_fields_v1(args["witness"],manifest="e"*64,source_key="actor")
    _,report=prepare_native_material_appearance_candidate_v1(**kw,registry={"actor:native_material_source":row})
    assert report["teacher_admitted"] is False


def test_source_address_and_uv_drift_hold(tmp_path):
    args=_fixture(tmp_path)
    with pytest.raises(ValueError,match="SOURCE_IDENTITY_DRIFT"):
        materialize_native_appearance_v1(**{**args,"expected_archive_sha256":"0"*64})
    address,p=args["indexed_parts"][0]
    with pytest.raises(ValueError,match="GLTF_INDEX_DOMAIN"):
        materialize_native_appearance_v1(**{**args,"indexed_parts":[({**address,"primitive":4},p)]})
    with np.load(p) as z:
        arrays={k:z[k] for k in z.files}
    arrays["uv_0"]=arrays["uv_0"]+.01
    np.savez(p,**arrays)
    with pytest.raises(ValueError,match="UV_CROSSWALK_DRIFT"):
        materialize_native_appearance_v1(**args)


def test_unsupported_uv_set_holds(tmp_path):
    with pytest.raises(ValueError,match="TEXCOORD_SET_UNSUPPORTED"):
        materialize_native_appearance_v1(**_fixture(tmp_path,uv_set=1))


def test_equal_area_grid_and_linear_level_zero_sampling():
    for n in (1,2,4,16):
        b=_barycentric_grid(n)
        assert b.shape==(n*n,3)
        np.testing.assert_allclose(b.mean(0),np.full(3,1/3))
        assert np.all(b>0)
    image=np.array([[[0.,0.,0.,0.],[1.,1.,1.,1.]]])
    uv=np.array([[.5,.5],[-.25,.5],[1.25,.5]])
    out=_sample(image,uv,{"wrapS":10497,"magFilter":9729})
    np.testing.assert_allclose(out[:,0],[.5,1.,0.])
    out=_sample(image,uv,{"wrapS":33648,"magFilter":9729})
    np.testing.assert_allclose(out[:,0],[.5,0.,1.])


def test_first328_candidate_artifact_roundtrip_and_corruption(tmp_path):
    from tools.truth_foundry.material_native_appearance_factory_v1 import (
        materialize_first328_appearance_candidate_v1,read_native_appearance_candidate_v1,
        first328_indexed_parts_v1)
    args=_fixture(tmp_path)
    address,part=args.pop("indexed_parts")[0]
    source=tmp_path/"source"
    indexed=source/"geometry"/"indexed"
    indexed.mkdir(parents=True)
    dst=indexed/part.name
    dst.write_bytes(part.read_bytes())
    index=source/"geometry"/"PART_INDEX.json"
    index.write_text(json.dumps({"parts":[{"source_part":part.stem,"part_index":0,
        "source_address":address,"indexed_truth_sha256":hashlib.sha256(dst.read_bytes()).hexdigest()}]}))
    digest=hashlib.sha256(index.read_bytes()).hexdigest()
    registry={"actor:native_material_source":native_material_source_fields_v1(
        args["witness"],manifest="e"*64,source_key="actor")}
    output=tmp_path/"candidate"
    m=materialize_first328_appearance_candidate_v1(**args,source_dir=source,
        expected_part_index_sha256=digest,destination=output,manifest="e"*64,
        source_key="actor",registry=registry)
    a,r=read_native_appearance_candidate_v1(output)
    assert not m["teacher_admitted"] and not r["teacher_admitted"]
    assert a.source_appearance_sha256==m["source_appearance_sha256"]
    replay_native_appearance_candidate_v1(candidate=a,report=r,**args,
        indexed_parts=[(address,dst)])
    payload=output/m["payload"]
    payload.write_bytes(payload.read_bytes()+b"bad")
    with pytest.raises(ValueError,match="CANDIDATE_FILE_SHA_DRIFT"):
        read_native_appearance_candidate_v1(output)
    dst.write_bytes(dst.read_bytes()+b"bad")
    with pytest.raises(ValueError,match="INDEXED_PART_SHA_DRIFT"):
        first328_indexed_parts_v1(source,expected_part_index_sha256=digest)
