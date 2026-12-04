"""Static observation/mesh mint contract, separate from real GPU replay."""
import io
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image,ImageDraw
from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import RSSvNextUncalibratedSingleImageSourceV1
from compiler.rss_vnext.workers import rss_vnext_raw_mesh_admission_v1 as owner
from compiler.rss_vnext.workers import rss_vnext_final_record_archive_v1 as archive
from models.rss_vnext.material_corner_fans_v1 import material_corner_fans_v1
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1


def source(*,opaque=False,claim="FRONT"):
    image=Image.new("RGB" if opaque else "RGBA",(64,64),(255,255,255) if opaque else (0,0,0,0))
    ImageDraw.Draw(image).rectangle((16,16,47,47),fill=(30,60,100) if opaque else (30,60,100,255))
    stream=io.BytesIO();image.save(stream,format="PNG")
    return RSSvNextUncalibratedSingleImageSourceV1(stream.getvalue(),"a"*64,claim)


def surface():
    x=torch.tensor([[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]])
    f=torch.tensor([[0,1,2],[0,2,3]],dtype=torch.long)
    return x,f


def policy():
    return owner.SingleObservationStaticPolicyV1((0,90,180,270),64,100000)


def test_single_alpha_uses_observation_not_canonical_generated_mask():
    x,f=surface()
    r=owner.measure_single_observation_alpha_v1(source=source(),observation_xyz=x.numpy(),faces=f.numpy(),policy=policy())
    assert r["accepted"] and r["selected_hypothesis"]["yaw_degrees"]==0
    assert r["selected_hypothesis"]["measured"]["recall"]==1.
    assert r["selected_hypothesis"]["measured"]["precision"]==1.
    assert not r["source_camera_calibrated"] and not r["hidden_geometry_qualified"]
    flat=x.clone();flat[:,1]*=.1
    r=owner.measure_single_observation_alpha_v1(source=source(),observation_xyz=flat.numpy(),faces=f.numpy(),policy=policy())
    assert not r["accepted"] and r["blocker"]=="SINGLE_OBSERVATION_ALPHA_FIT_HOLD"
    r=owner.measure_single_observation_alpha_v1(source=source(opaque=True),observation_xyz=x.numpy(),faces=f.numpy(),policy=policy())
    assert not r["accepted"] and r["blocker"]=="SOURCE_HAS_NO_OBSERVED_ALPHA"


def test_static_mint_preserves_bind_and_coincident_material_identity(monkeypatch):
    src=source();x,f=surface()
    # Separate raw components at coincident positions must NEVER be welded.
    x=torch.cat((x,x));f=torch.cat((f,f+4))
    b=x*2+torch.tensor([0.,0.,3.])
    t=dict(bind_xyz=b,observation_xyz=x,faces=f)
    report=dict(fsq_independently_redecoded=True,corner_fans=material_corner_fans_v1(f,len(b)).summary())
    monkeypatch.setattr(archive,"replay_final_record_archive_v1",lambda *a,**kw:(report,t))
    receipt=dict(source_binding_sha256=src.source_binding_sha256,scene_content_sha256="b"*64,
        checkpoint_sha256="c"*64,original_rgba_sha256="d"*64,archive_sha256="e"*64,
        archive={"tensors":{k:{"sha256":tensor_pin_v1(v)} for k,v in t.items()}})
    kw=dict(source=src,arrays={},receipt=receipt,scene_digest="b"*64,
        binding=SimpleNamespace(checkpoint_sha256="c"*64),budget=object(),axis_config=object(),
        source_rgba_sha256="d"*64,mira_decoder=object())
    mesh,static,w=owner.admit_final_record_single_observation_mesh_v1(**kw,policy=None)
    assert mesh is None and static is None and w["blocker"]=="SINGLE_OBSERVATION_STATIC_POLICY_NOT_AUTHORIZED"
    mesh,static,w=owner.admit_final_record_single_observation_mesh_v1(**kw,policy=policy())
    assert mesh is not None and static is not None and w["static_mesh_admission"]
    assert len(mesh.vertices)==8 and len(mesh.faces)==4
    assert len({v.canonical_mesh_vertex_id for v in mesh.vertices})==8
    assert len({v.component_id for v in mesh.vertices})==2
    assert all(tuple(v.P)==tuple(float(a) for a in b[int(v.source_candidate_vertex_id.split(":")[-1])])
               for v in mesh.vertices)
    assert not w["hidden_geometry_qualified"]
    report["fsq_independently_redecoded"]=False
    with pytest.raises(ValueError,match="INDEPENDENT_MIRA_REPLAY_REQUIRED"):
        owner.admit_final_record_single_observation_mesh_v1(**kw,policy=policy())


def test_camera_hypotheses_share_total_raster_budget():
    x,f=surface()
    p=owner.SingleObservationStaticPolicyV1((0,180),64,1)
    r=owner.measure_single_observation_alpha_v1(source=source(claim="UNKNOWN"),
        observation_xyz=x.numpy(),faces=f.numpy(),policy=p)
    assert not r["accepted"] and r["blocker"]=="SINGLE_OBSERVATION_RASTER_RESOURCE_LIMIT"
