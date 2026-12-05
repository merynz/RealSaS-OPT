import io
from hashlib import sha256
from zipfile import ZipFile
from PIL import Image
import numpy as np
import pytest

from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
    SINGLE_ARTIFACT_TYPE,RSSvNextUncalibratedSingleImageSourceV1,
    encode_uncalibrated_single_image_source_v1,decode_uncalibrated_single_image_source_v1,
    derive_uncalibrated_single_conditioning_v1,
)
from compiler.rss_vnext.workers.rss_vnext_input_executor_v3 import (
    EXECUTOR_CONTRACT as INPUT,execute_rss_vnext_input_capability_v3,
)
from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
    EXECUTOR_CONTRACT as SHAPE,execute_rss_vnext_shape_capability_v4,
)
from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import (
    EXECUTOR_CONTRACT as MESH,execute_rss_vnext_mesh_capability_v3,
)


def fixture():
    b=io.BytesIO();Image.new("RGBA",(16,32),(10,20,30,255)).save(b,format="PNG")
    src=RSSvNextUncalibratedSingleImageSourceV1(b.getvalue(),"a"*64)
    packed=encode_uncalibrated_single_image_source_v1(src)
    objects={}
    def put(raw):
        pin=sha256(raw).hexdigest();objects[pin]=raw
        return dict(content_sha256=pin,size_bytes=len(raw),storage_key=pin)
    def read(ref): return objects[ref["storage_key"]]
    ref=dict(put(packed),artifact_type=SINGLE_ARTIFACT_TYPE,schema_version="v1")
    return src,packed,ref,put,read


def request(role,contract,refs):
    return dict(capability_id=role,kind="MODULE",execution_id="single-test",
        capability_metadata=dict(executor_contract=contract),input_artifacts=refs,
        model_releases=[])


def test_single_source_exact_bytes_and_derived_footprint():
    src,packed,ref,put,read=fixture()
    assert decode_uncalibrated_single_image_source_v1(packed)==src
    with ZipFile(io.BytesIO(packed)) as z:
        assert set(z.namelist())=={"manifest.json","source_0"}
    d=derive_uncalibrated_single_conditioning_v1(src,target_square_size=64)
    assert d.rgba_uint8.shape==(1,4,64,64)
    assert d.original_footprint.shape==(1,64,64)
    assert d.original_footprint.sum()==2048
    assert len(d.pixel_transform_rows)==1
    assert d.pixel_transform_rows[0]["foreground_extracted"] is False
    assert not d.rgba_uint8.flags.writeable
    out=execute_rss_vnext_input_capability_v3(request("product.input",INPUT,[ref]),
        read_object=read,put_bytes=put)
    assert out["status"]=="PASS" and out["diagnostics"]["original_observed_view_count"]==1
    assert out["diagnostics"]["source_rights_verified"] is False
    assert read(out["outputs"][0])==packed


def test_single_source_never_falls_through_to_paired_or_calibrated_executor():
    _,_,ref,put,read=fixture()
    with pytest.raises(RuntimeError,match="SINGLE_REFERENCE_RUNTIME_NOT_BOUND"):
        execute_rss_vnext_shape_capability_v4(request("product.shape",SHAPE,[ref]),
            read_object=read,put_bytes=put)
    with pytest.raises(RuntimeError,match="MESH_CONSUMER_NOT_BOUND"):
        execute_rss_vnext_mesh_capability_v3(request("product.mesh",MESH,[ref]),
            read_object=read,put_bytes=put)


def test_shape_and_mesh_dispatch_same_existing_capability_owners(monkeypatch):
    from compiler.rss_vnext.workers import rss_vnext_final_record_transport_v1 as transport
    _,_,ref,put,read=fixture()
    seen=[]
    def shape(r,**kw):
        seen.append(("shape",kw["runtime"]))
        return {"capability_id":"product.shape","status":"PASS","outputs":[]}
    def mesh(r,**kw):
        seen.append(("mesh",kw["consumer"]))
        return {"capability_id":"product.mesh","status":"FAIL","outputs":[]}
    monkeypatch.setattr(transport,"execute_single_reference_shape_v1",shape)
    monkeypatch.setattr(transport,"execute_single_reference_mesh_v1",mesh)
    a=object();b=object()
    execute_rss_vnext_shape_capability_v4(request("product.shape",SHAPE,[ref]),
        read_object=read,put_bytes=put,single_reference_runtime=a)
    execute_rss_vnext_mesh_capability_v3(request("product.mesh",MESH,[ref]),
        read_object=read,put_bytes=put,final_record_consumer=b)
    assert seen==[("shape",a),("mesh",b)]


def test_go_byte_identical_source_copy_is_one_observation():
    from compiler.rss_vnext.workers.rss_vnext_final_record_transport_v1 import _single_source_refs,SCENE,RECEIPT
    _,_,ref,put,read=fixture()
    duplicate=dict(ref,id="semantic-copy")
    assert _single_source_refs([ref,duplicate])[0] is ref
    scene=dict(artifact_type=SCENE,schema_version="v1")
    receipt=dict(artifact_type=RECEIPT,schema_version="v1")
    src,outputs=_single_source_refs([ref,duplicate,scene,receipt],other_types=(SCENE,RECEIPT))
    assert src is ref and outputs[SCENE] is scene
    for bad in (dict(duplicate,content_sha256="f"*64),dict(duplicate,storage_key="other"),
                dict(duplicate,schema_version="v2")):
        with pytest.raises(ValueError,match="EXACT_SINGLE_SOURCE"):
            _single_source_refs([ref,bad])
    with pytest.raises(ValueError,match="EXACT_SINGLE_SOURCE"):
        _single_source_refs([ref,duplicate,duplicate])


def test_single_mesh_release_reaches_v8_dispatch_not_legacy_rejection(monkeypatch):
    from compiler.rss_vnext.workers import rss_vnext_final_record_transport_v1 as transport
    _,_,ref,put,read=fixture()
    seen=[]
    def dispatch(r,**kw):
        seen.append((r["model_releases"],kw["consumer"],kw["put_bytes"]))
        return {"capability_id":"product.mesh","status":"FAIL","outputs":[]}
    monkeypatch.setattr(transport,"execute_single_reference_mesh_v1",dispatch)
    r=request("product.mesh",MESH,[ref]);r["model_releases"]=[{"family":"RSSVNEXT"}]
    consumer=object()
    execute_rss_vnext_mesh_capability_v3(r,read_object=read,put_bytes=put,final_record_consumer=consumer)
    assert seen==[(r["model_releases"],consumer,put)]
