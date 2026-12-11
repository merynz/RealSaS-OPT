import copy
import numpy as np
import pytest
from tools.truth_foundry.native_reference_observation_v8 import (
    GEOMETRIC, SOURCE_VERTEX, native_reference_observation_identity_v8,
    observation_policy_sha256_v8, observation_view_faces_v8, material_specs_v8,
    verify_observation_plan_binding_v8,
)
from tools.truth_foundry.native_reference_render_plan_v1 import (
    VIEWS, build_reference_render_plan_v1, verify_reference_render_plan_v1,
)


def fixture():
    x = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                  [0.,0.,1.],[0.,1.,1.],[1.,0.,1.]])
    a = dict(reference_vertices_source_world=x, faces=np.array([[0,1,2],[3,4,5]]),
        face_owner_privileged=np.array([0,1]), face_material_privileged=np.array([0,1]),
        triangle_uv=np.zeros((2,3,2)), triangle_uv_valid=np.ones(2,dtype=bool))
    cameras = [dict(view=v,origin=[0.,0.,10.],right=[1.,0.,0.],up=[0.,1.,0.],
                    forward=[0.,0.,-1.],ortho_width=1.125,ortho_height=2.,
                    clip_start=.1,clip_end=20.) for v in VIEWS]
    kw = dict(arrays=a, source_asset_sha256="a"*64, dependencies={"texture.png":"b"*64},
        vertex_color=np.ones((len(x),4)),normal_kind=GEOMETRIC,source_address_evidence_sha256="c"*64)
    return a,cameras,kw


def test_observation_plan_is_bound_and_legacy_unchanged():
    a,cameras,kw=fixture()
    ident=native_reference_observation_identity_v8(**kw)
    pin=observation_policy_sha256_v8(ident)
    args=dict(arrays=a,max_level=[2,0],level_reviewed=[True]*3,cameras=cameras,
        resolution=512,source_asset_sha256=kw["source_asset_sha256"],
        reference_program_sha256="d"*64,appearance_policy_sha256=pin,renderer_sha256="e"*64)
    legacy=build_reference_render_plan_v1(**args)
    new=build_reference_render_plan_v1(**args,observation_identity=ident)
    assert verify_reference_render_plan_v1(legacy,a)==legacy
    assert verify_reference_render_plan_v1(new,a)==new
    assert new["base_sha256"]!=legacy["base_sha256"]
    assert [j["selected_faces"] for j in new["jobs"]]==[j["selected_faces"] for j in legacy["jobs"]]
    assert not new["teacher_admission"]
    bad=copy.deepcopy(new);bad["base"]["observation_identity"]["normal_kind"]=SOURCE_VERTEX
    with pytest.raises(ValueError,match="PLAN_BINDING"):
        verify_reference_render_plan_v1(bad,a)
    bad=copy.deepcopy(a);bad["triangle_uv"][0,0,0]=.2
    with pytest.raises(ValueError,match="PLAN_ARRAY_DRIFT"):
        verify_observation_plan_binding_v8(ident,bad,kw["source_asset_sha256"],pin)


def test_observation_view_cull_preserves_native_rows():
    a,cameras,kw=fixture();saved=a["faces"].copy()
    ids,n=observation_view_faces_v8(a,[0,1],cameras[0],np.array([False,False]))
    np.testing.assert_array_equal(ids,[0]);np.testing.assert_allclose(n,[[0,0,1]])
    ids,n=observation_view_faces_v8(a,[0,1],cameras[0],np.array([False,True]))
    np.testing.assert_array_equal(ids,[0,1]);np.testing.assert_allclose(n,[[0,0,1],[0,0,-1]])
    np.testing.assert_array_equal(saved,a["faces"])
    with pytest.raises(ValueError,match="FACE_ADDRESS"):
        observation_view_faces_v8(a,[1,0],cameras[0],np.array([True,True]))


def test_normal_policy_requires_explicit_transport():
    a,cameras,kw=fixture();kw["normal_kind"]=SOURCE_VERTEX
    with pytest.raises(ValueError,match="NORMAL_TRANSPORT_HOLD"):
        native_reference_observation_identity_v8(**kw)
    n=np.tile([0.,0.,1.],(len(a["reference_vertices_source_world"]),1))
    identity=native_reference_observation_identity_v8(**kw,reference_vertex_normals=n,
        normal_transport_evidence_sha256="f"*64)
    assert identity["normal_kind"]==SOURCE_VERTEX and not identity["teacher_admission"]
    with pytest.raises(ValueError,match="NORMAL_TRANSPORT_HOLD"):
        native_reference_observation_identity_v8(**kw,reference_vertex_normals=n*2,
            normal_transport_evidence_sha256="f"*64)


def test_raw_material_domain_holds_unsupported_inputs():
    doc={"asset":{"version":"2.0"},"materials":[{"alphaMode":"MASK","alphaCutoff":.4,
         "pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
         "textures":[{"source":0,"sampler":0}],"images":[{"uri":"texture.png"}],
         "samplers":[{"magFilter":9729,"wrapS":10497,"wrapT":10497}]}
    assert material_specs_v8(doc)[0]["alpha_mode"]=="MASK"
    bad=copy.deepcopy(doc);bad["samplers"][0]["wrapS"]=33071
    with pytest.raises(ValueError,match="SAMPLER_CAPABILITY_HOLD"):material_specs_v8(bad)
    bad=copy.deepcopy(doc);bad["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"]=1
    with pytest.raises(ValueError,match="TEXTURE_CAPABILITY_HOLD"):material_specs_v8(bad)


def test_typed_required_specular_glossiness_observation_keeps_diffuse_separate():
    from tools.truth_foundry.native_reference_observation_v8 import (
        BASE_COLOR_RGB_POLICY,TYPED_RGB_POLICY,
    )
    from tools.truth_foundry.native_material_workflow_candidate_v1 import (
        SPEC_GLOSS,validate_required_material_candidate_v1,
    )
    doc={"asset":{"version":"2.0"},"extensionsRequired":[SPEC_GLOSS],
        "extensionsUsed":[SPEC_GLOSS],"materials":[{"alphaMode":"BLEND",
        "pbrMetallicRoughness":{"baseColorFactor":[1.,0.,0.,1.]},
        "extensions":{SPEC_GLOSS:{"diffuseFactor":[.2,.4,.6,.7],
            "diffuseTexture":{"index":0},"specularGlossinessTexture":{"index":1}}}}],
        "textures":[{"source":0},{"source":1}],"images":[{"uri":"diffuse.png"},{"uri":"spec.png"}]}
    pin=observation_policy_sha256_v8(validate_required_material_candidate_v1(doc))
    with pytest.raises(ValueError,match="GLTF_CAPABILITY_HOLD"):
        material_specs_v8(doc)
    kw=dict(rgb_policy=TYPED_RGB_POLICY,material_workflow_sha256=pin)
    s=material_specs_v8(doc,**kw)[0]
    assert s["factor"]==[.2,.4,.6,.7] and s["uri"]=="diffuse.png"
    assert s["parameter"]=="DIFFUSE_RGBA" and s["workflow"]=="SPECULAR_GLOSSINESS"
    assert s["alpha_mode"]=="BLEND"
    with pytest.raises(ValueError,match="MATERIAL_WORKFLOW_DRIFT"):
        material_specs_v8(doc,**{**kw,"material_workflow_sha256":"a"*64})
    a,cameras,ident_kw=fixture()
    legacy=native_reference_observation_identity_v8(**ident_kw)
    assert legacy["rgb_policy"]==BASE_COLOR_RGB_POLICY and "material_workflow_sha256" not in legacy
    typed=native_reference_observation_identity_v8(**ident_kw,**kw)
    assert typed["material_workflow_sha256"]==pin
    assert observation_policy_sha256_v8(typed)!=observation_policy_sha256_v8(legacy)
    assert verify_observation_plan_binding_v8(typed,a,ident_kw["source_asset_sha256"],
        observation_policy_sha256_v8(typed))==typed
    assert not typed["teacher_admission"]
    with pytest.raises(ValueError,match="RGB_POLICY_HOLD"):
        native_reference_observation_identity_v8(**ident_kw,rgb_policy=TYPED_RGB_POLICY)
    bad=copy.deepcopy(doc);bad["nodes"]=[{"extensions":{SPEC_GLOSS:{}}}]
    with pytest.raises(ValueError,match="NON_MATERIAL_EXTENSION_HOLD"):
        material_specs_v8(bad,**kw)
