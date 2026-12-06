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


def test_multifan_raw_carrier_keeps_one_vertex_and_distinct_corner_fans(monkeypatch):
    from compiler.realsas_compiler_core.canonical_component_surface_topology_v1 import (
        qualify_canonical_component_surface_topology_v1,qualify_canonical_indexed_carrier_topology_v1,
    )
    from compiler.realsas_compiler_core.types import QualificationError
    src=source()
    # Two identical square sheets except for independent raw addresses;
    # they deliberately share just the first deformation vertex.
    x,f=surface()
    x=torch.cat((x,x[1:]))
    f=torch.cat((f,torch.tensor([[0,4,5],[0,5,6]])))
    b=x*2+torch.tensor([0.,0.,3.])
    t=dict(bind_xyz=b,observation_xyz=x,faces=f)
    report=dict(fsq_independently_redecoded=True,corner_fans=material_corner_fans_v1(f,len(b)).summary())
    assert report["corner_fans"]["multi_fan_vertex_count"]==1
    monkeypatch.setattr(archive,"replay_final_record_archive_v1",lambda *a,**kw:(report,t))
    receipt=dict(source_binding_sha256=src.source_binding_sha256,scene_content_sha256="b"*64,
        checkpoint_sha256="c"*64,original_rgba_sha256="d"*64,archive_sha256="e"*64,
        archive={"tensors":{k:{"sha256":tensor_pin_v1(v)} for k,v in t.items()}})
    kw=dict(source=src,arrays={},receipt=receipt,scene_digest="b"*64,
        binding=SimpleNamespace(checkpoint_sha256="c"*64),budget=object(),axis_config=object(),
        source_rgba_sha256="d"*64,mira_decoder=object(),policy=policy())
    mesh,static,w=owner.admit_final_record_single_observation_mesh_v1(**kw)
    assert mesh is not None and len(mesh.vertices)==7 and len(mesh.faces)==4
    index={v.canonical_mesh_vertex_id:int(v.source_candidate_vertex_id.split(":")[-1]) for v in mesh.vertices}
    assert tuple(tuple(index[v] for v in row) for row in mesh.faces)==tuple(map(tuple,f.tolist()))
    assert qualify_canonical_indexed_carrier_topology_v1(mesh)==w["indexed_carrier_corner_topology"]
    assert w["indexed_carrier_corner_topology"]["summary"]["corner_fan_count"]==8
    assert not w["indexed_carrier_corner_topology"]["physical_hem_qualified"]
    # Strict physical-component policy is unchanged.
    with pytest.raises(QualificationError,match="DISCONNECTED_INSTANCE_ALIAS"):
        qualify_canonical_component_surface_topology_v1(mesh)
    report["corner_fans"]["multi_fan_vertex_count"]=0
    with pytest.raises(ValueError,match="INDEPENDENT_CORNER_FAN_DRIFT"):
        owner.admit_final_record_single_observation_mesh_v1(**kw)


@pytest.mark.parametrize("faces,vertices,field",[
    ([[0,1,2],[0,1,3]],4,"ambiguous_edge_count"),
    ([[0,1,2],[2,1,0]],3,"duplicate_unordered_face_count"),
    ([[0,1,2]],4,"isolated_vertex_count"),
])
def test_independent_indexed_corner_court_preserves_invalid_incidence_holds(faces,vertices,field):
    from compiler.realsas_compiler_core.canonical_component_surface_topology_v1 import measure_indexed_carrier_corner_topology_v1
    result=measure_indexed_carrier_corner_topology_v1(faces,vertices)
    assert result["summary"]==material_corner_fans_v1(torch.tensor(faces),vertices).summary()
    assert result["summary"][field]>0


def test_skinny_bind_triangles_remain_addresses_without_shape_quality_claim(monkeypatch):
    # Same observation and exact indexed source addresses. Bind positions
    # have a skinny but finite, nondegenerate triangle. No repair or remesh.
    src=source();x,f=surface()
    b=x.clone();b[1]=torch.tensor([-.99,-1.,0.])
    q=owner.measure_v8_indexed_bind_quality_v1(b.double().numpy(),f.numpy())
    assert q["passed"] and not q["shape_quality"]["passed"]
    assert q["shape_quality_repair_advisory"]
    assert not q["physical_mesh_quality_qualified"]
    assert not owner._quality_metrics(b.double().numpy(),f.numpy())["passed"]
    t=dict(bind_xyz=b,observation_xyz=x,faces=f)
    report=dict(fsq_independently_redecoded=True,corner_fans=material_corner_fans_v1(f,len(b)).summary())
    monkeypatch.setattr(archive,"replay_final_record_archive_v1",lambda *a,**kw:(report,t))
    receipt=dict(source_binding_sha256=src.source_binding_sha256,scene_content_sha256="b"*64,
        checkpoint_sha256="c"*64,original_rgba_sha256="d"*64,archive_sha256="e"*64,
        archive={"tensors":{k:{"sha256":tensor_pin_v1(v)} for k,v in t.items()}})
    kw=dict(source=src,arrays={},receipt=receipt,scene_digest="b"*64,
        binding=SimpleNamespace(checkpoint_sha256="c"*64),budget=object(),axis_config=object(),
        source_rgba_sha256="d"*64,mira_decoder=object(),policy=policy())
    mesh,static,w=owner.admit_final_record_single_observation_mesh_v1(**kw)
    assert mesh is not None and len(mesh.vertices)==4 and len(mesh.faces)==2
    assert not static.qualification_report["bind_shape_quality_policy_passed"]
    assert static.qualification_report["indexed_bind_carrier_validated"]
    assert not static.qualification_report["physical_mesh_quality_qualified"]
    assert all(tuple(v.P)==tuple(float(a) for a in b[int(v.source_candidate_vertex_id.split(":")[-1])])
               for v in mesh.vertices)
    b[1]=b[0]
    assert not owner.measure_v8_indexed_bind_quality_v1(b.double().numpy(),f.numpy())["passed"]
    mesh,static,w=owner.admit_final_record_single_observation_mesh_v1(**kw)
    assert mesh is None and w["blocker"]=="FINAL_RECORD_BIND_STATIC_QUALITY_HOLD"


def test_preflight_uses_original_alpha_not_letterbox_or_background_color():
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import derive_uncalibrated_single_conditioning_v1
    for mode,alpha,reason in (("RGB",None,"SOURCE_HAS_NO_OBSERVED_ALPHA"),
        ("RGBA",255,"SOURCE_ALPHA_IS_EMPTY_OR_FULL_FRAME"),("RGBA",0,"SOURCE_ALPHA_IS_EMPTY_OR_FULL_FRAME")):
        image=Image.new(mode,(64,32),(20,30,40) if mode=="RGB" else (20,30,40,alpha))
        stream=io.BytesIO();image.save(stream,format="PNG")
        src=RSSvNextUncalibratedSingleImageSourceV1(stream.getvalue(),"a"*64,"FRONT")
        derived=derive_uncalibrated_single_conditioning_v1(src,target_square_size=64)
        assert not derived.original_footprint.all()
        p=owner.single_observation_input_preflight_v1(source=src,policy=policy())
        assert not p["original_alpha_eligible"] and p["blocker"]==reason
        assert not p["mesh_admission"] and not p["generated_alpha_used"]
    src=source();p=owner.single_observation_input_preflight_v1(source=src,policy=policy())
    x,f=surface()
    court=owner.measure_single_observation_alpha_v1(source=src,observation_xyz=x.numpy(),faces=f.numpy(),policy=policy())
    assert p["original_alpha_eligible"] and p["original_mask_sha256"]==court["raster_source_alpha_sha256"]
