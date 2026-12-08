"""Synthetic contract regression; not independent renderer qualification."""
import copy
import hashlib
import json
import numpy as np
import pytest
from PIL import Image
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_observation_v8 import (
    GEOMETRIC, native_reference_observation_identity_v8, observation_policy_sha256_v8,
    observation_view_faces_v8, _array_pin,
)
from tools.truth_foundry.native_reference_render_plan_v1 import VIEWS, build_reference_render_plan_v1
from tools.truth_foundry.native_reference_measurement_v8 import measure_source_observation_rays_v8


def test_source_observation_ray_diagnostic_preserves_geometric_and_culled_stacks(tmp_path):
    # Coincident projections, opposing winding, different depths. The front
    # geometric hit must not be treated as the render hit after backface cull.
    x=np.array([[-.1,-.1,0.],[.1,-.1,0.],[0.,.1,0.],
                [-.1,-.1,1.],[0.,.1,1.],[.1,-.1,1.]])
    a=dict(reference_vertices_source_world=x,faces=np.array([[0,1,2],[3,4,5]]),
        face_owner_privileged=np.zeros(2,dtype=np.int64),
        face_material_privileged=np.zeros(2,dtype=np.int64),
        triangle_uv=np.zeros((2,3,2)),triangle_uv_valid=np.ones(2,dtype=bool))
    source=tmp_path/"scene.gltf"
    source.write_text(json.dumps({"asset":{"version":"2.0"},"materials":[{"doubleSided":False}]}))
    asset=hashlib.sha256(source.read_bytes()).hexdigest()
    ident=native_reference_observation_identity_v8(arrays=a,source_asset_sha256=asset,
        dependencies={},vertex_color=np.ones((6,4)),normal_kind=GEOMETRIC,
        source_address_evidence_sha256="a"*64)
    policy=observation_policy_sha256_v8(ident)
    cams=[dict(view=v,origin=[0.,0.,10.],right=[1.,0.,0.],up=[0.,1.,0.],
        forward=[0.,0.,-1.],ortho_width=1.125,ortho_height=2.,clip_start=.1,clip_end=20.)
        for v in VIEWS]
    plan=build_reference_render_plan_v1(arrays=a,max_level=[2,2],level_reviewed=[True]*3,
        cameras=cams,resolution=512,source_asset_sha256=asset,reference_program_sha256="b"*64,
        appearance_policy_sha256=policy,renderer_sha256="c"*64,observation_identity=ident)
    job=plan["jobs"][0];render=tmp_path/"render";render.mkdir()
    rows=[];normals=[]
    image=Image.new("RGBA",(288,512),(10,20,30,255))
    for i,c in enumerate(cams):
        ids,_=observation_view_faces_v8(a,[0,1],c,np.array([False]))
        assert ids.tolist()==[0]
        fields=dict(view=c["view"],render_face_count=1,native_selected_face_count=2,
            render_face_ids_sha256=_array_pin(ids),pixel_filter_type="BOX",filter_width=1.,samples=256)
        for prefix,target in (("V",rows),("N",normals)):
            path=render/f"{prefix}{i}.png";image.save(path)
            target.append(dict(fields,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    receipt=dict(schema="BUSTED.NativeReferenceRGBACandidate.v1",teacher_admission=False,
        observation_policy_sha256=policy,normal_policy=ident["normal_policy"],rgb_policy=ident["rgb_policy"],
        **{k:job[k] for k in ("base_sha256","recipe_sha256","selected_faces_sha256")},
        views=rows,normal_views=normals)
    args=dict(plan=plan,arrays=a,level=0,render_root=render,render_receipt=receipt,
        expected_render_receipt_sha256=digest_json(receipt),source=source,
        max_pairs=1000000,max_hits=1000000,tie_epsilon=1e-7)
    out=tmp_path/"out";r=measure_source_observation_rays_v8(**args,output=out)
    assert r["teacher_admission"] is False and r["stage_b_validity_qualified"] is False
    assert not (out/"PASSES.npz").exists()
    with np.load(out/"GEOMETRIC_0.npz",allow_pickle=False) as g, np.load(out/"RENDER_0.npz",allow_pickle=False) as v:
        p=256*288+144
        assert g["face_ids"][g["indptr"][p]:g["indptr"][p+1]].tolist()==[1,0]
        assert v["face_ids"][v["indptr"][p]:v["indptr"][p+1]].tolist()==[0]
    assert r["views"][0]["rgba_normal_alpha_mismatch_pixels"]==0
    assert r["views"][0]["foreground_without_render_centre_hit"]>0
    bad=copy.deepcopy(receipt);bad["views"][0]["render_face_ids_sha256"]="d"*64
    with pytest.raises(ValueError,match="RENDER_SUPPORT_DRIFT"):
        measure_source_observation_rays_v8(**dict(args,render_receipt=bad,
            expected_render_receipt_sha256=digest_json(bad)),output=tmp_path/"bad")
