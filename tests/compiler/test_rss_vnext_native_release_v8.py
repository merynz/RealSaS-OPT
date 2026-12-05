"""Metadata/authorization tests; no claim of native GPU execution."""
import copy
from hashlib import sha256
from uuid import UUID
import pytest
from compiler.rss_vnext.workers import rss_vnext_native_release_v8 as v8
from compiler.realsas_compiler_services.platform_worker.model_inputs import behavior_identity_sha256


def request():
    row=dict(family=v8.MODEL_FAMILY,architecture_id=v8.MODEL_ARCHITECTURE,
        model_release_id=str(UUID(int=1)),model_engine_release_id=str(UUID(int=2)),
        source_code_sha="a"*40,checkpoint=dict(id=str(UUID(int=3)),
            artifact_type=v8.CHECKPOINT_ARTIFACT_TYPE,schema_version="v3",
            content_sha256="b"*64,size_bytes=1024))
    return dict(execution_id="test",model_releases=[row])


def authorization(r):
    return dict(schema=v8.DEPLOY_SCHEMA,releases={"b"*64:dict(
        behavior_identity_sha256=behavior_identity_sha256(r["model_releases"][0]),
        max_bytes=2048,policy_sha256="c"*64,local_paths={},
        stage_b_trusted_rights={},device="cuda")})


def test_authorization_before_materialization():
    r=request();a=authorization(r)
    assert v8._authorization(r,authorization=a)[1]=="b"*64
    for change in ("identity","schema","size"):
        bad=copy.deepcopy(r)
        if change=="identity": bad["model_releases"][0]["source_code_sha"]="d"*40
        if change=="schema": bad["model_releases"][0]["checkpoint"]["schema_version"]="v2"
        if change=="size": bad["model_releases"][0]["checkpoint"]["size_bytes"]=2049
        with pytest.raises(ValueError,match="NOT_AUTHORIZED"):
            v8.resolve_native_v8_consumer_v1(bad,authorization=a,
                read_object=lambda _:pytest.fail("untrusted release read CAS"))


def test_envelope_rejects_paired_or_resealed_component(monkeypatch):
    monkeypatch.setattr(v8,"_pin_policy",lambda p:None)
    components={k:k.encode() for k in v8.COMPONENTS}
    payload=dict(schema=v8.SCHEMA,authority=v8.AUTHORITY,architecture_id=v8.MODEL_ARCHITECTURE,
        source_observations=1,generated_views=6,policy={},component_bytes=components,
        component_sha256={k:sha256(v).hexdigest() for k,v in components.items()})
    assert v8.inspect_native_v8_release_v1(payload,max_bytes=1000) is payload
    with pytest.raises(ValueError,match="ENVELOPE"):
        v8.inspect_native_v8_release_v1(dict(payload,source_observations=2),max_bytes=1000)
    bad=copy.deepcopy(payload);bad["component_bytes"]["stage_a"]=b"replacement"
    with pytest.raises(ValueError,match="COMPONENT_DRIFT"):
        v8.inspect_native_v8_release_v1(bad,max_bytes=1000)
