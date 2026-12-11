import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_source_appearance_v8 import POLICY,TYPED_POLICY
from tools.truth_foundry.native_trs_appearance_binding_candidate_v1 import (
    measurement_evidence_sha256_v1,replay_appearance_measurement_candidate_v1,
    scope_appearance_samples_candidate_v1,
)


def fixture(typed=False):
    a=dict(faces=np.array([[0,1,2],[3,4,5]],np.int64),
        triangle_uv_gltf=np.array([[[0,0],[1,0],[0,1]]]*2,np.float32),
        triangle_uv_valid=np.ones(2,bool),material_ids=np.array([0,0],np.int64))
    sg="KHR_materials_pbrSpecularGlossiness"
    i=dict(materials=[{"extensions":{sg:{"diffuseFactor":[1,1,1,1]}}}] if typed else [{}])
    if typed:
        i["material_workflow_candidate"]={"material_parameters":[{"parameter":"DIFFUSE_RGBA"}]}
    raw=dict(identity=i,arrays=a,candidate_sha256="a"*64)
    ids=np.repeat(np.arange(2,dtype=np.int64),3)
    b=np.tile(np.array([[.5,.25,.25],[.25,.5,.25],[.25,.25,.5]]),(2,1))
    uv=np.einsum("na,nad->nd",b,a["triangle_uv_gltf"][ids])
    rgba=np.tile(np.array([.2,.3,.4,1.]),(6,1))
    s=dict(face_ids=ids,barycentric=b,uv=uv)
    m=dict(schema="BUSTED.NativeTypedSourceAppearanceMeasurementCandidate.v8" if typed else
        "BUSTED.NativeSourceAppearanceMeasurement.v8",
        policy=TYPED_POLICY if typed else POLICY,
        raw_source_candidate_sha256=raw["candidate_sha256"],
        **{k+"_sha256":array_digest_v1(v) for k,v in s.items()},
        rgba_sha256=array_digest_v1(rgba))
    if typed:
        s.update(rgba=rgba,parameter_ids=np.ones(6,np.int8))
        m.update(parameter_namespace=["BASE_COLOR_RGBA","DIFFUSE_RGBA"],
            parameter_ids_sha256=array_digest_v1(s["parameter_ids"]),
            material_workflow_sha256=digest_json(i["material_workflow_candidate"]),
            full_shader_qualified=False,teacher_admission=False)
        r=dict(identity=m,faces=2,base_color_claim=False,
               independent_rgba_max_abs=0.,independent_uv_max_abs=0.)
    else:
        s.update(independent_rgba=rgba,area_fractions=np.full(6,1/3),mass=np.ones(6))
        r=dict(measurement=m,covered_faces=2,max_rgba_abs=0.,max_uv_abs=0.,witness_bound=False)
    r.update(samples=6,measurement_sha256=digest_json(m),teacher_admission=False)
    return raw,r,s


def replay(raw,r,s):
    return replay_appearance_measurement_candidate_v1(raw,r,s,
        expected_evidence_sha256=measurement_evidence_sha256_v1(r,s))


def test_scene_samples_removed_and_bind_mass_recomputed():
    a,r,s=fixture()
    m=replay(a,r,s)
    x=np.array([[0.,0,0],[2,0,0],[0,2,0]])
    out=scope_appearance_samples_candidate_v1(m,np.array([-1,0],np.int64),
        np.array([[0,1,2]],np.int64),x)
    assert out["excluded_scene_samples"]==3
    assert out["excluded_zero_area_samples"]==0
    assert out["source_face_ids"].tolist()==[1,1,1]
    assert out["face_ids"].tolist()==[0,0,0]
    assert np.isclose(out["mass"].sum(),2.)
    assert np.array_equal(out["rgba"],s["independent_rgba"][3:])


def test_diffuse_is_not_base_color_even_if_all_alpha_one():
    a,r,s=fixture(typed=True)
    out=replay(a,r,s)
    assert not (out["parameter_ids"]==0).any()
    s["parameter_ids"][:]=0
    r["identity"]["parameter_ids_sha256"]=array_digest_v1(s["parameter_ids"])
    r["measurement_sha256"]=digest_json(r["identity"])
    with pytest.raises(ValueError,match="TYPED_MEASUREMENT"):
        replay(a,r,s)


def test_untrusted_uv_and_overweight_hold():
    a,r,s=fixture()
    s["uv"][0,0]+=.1
    r["measurement"]["uv_sha256"]=array_digest_v1(s["uv"])
    r["measurement_sha256"]=digest_json(r["measurement"])
    with pytest.raises(ValueError,match="UV_REPLAY"):
        replay(a,r,s)
    a,r,s=fixture()
    s["area_fractions"][:]=.5
    with pytest.raises(ValueError,match="QUADRATURE_OVERWEIGHT"):
        replay(a,r,s)


def test_mutated_samples_rejected_by_existing_evidence_pin():
    a,r,s=fixture()
    pin=measurement_evidence_sha256_v1(r,s)
    s["independent_rgba"][0,0]=.9
    with pytest.raises(ValueError,match="EVIDENCE_PIN"):
        replay_appearance_measurement_candidate_v1(a,r,s,expected_evidence_sha256=pin)


def test_ambiguous_actor_face_map_rejected():
    a,r,s=fixture()
    with pytest.raises(ValueError,match="ACTOR_DOMAIN"):
        scope_appearance_samples_candidate_v1(replay(a,r,s),np.array([0,0],np.int64),
            np.array([[0,1,2]],np.int64),np.array([[0.,0,0],[2,0,0],[0,2,0]]))
