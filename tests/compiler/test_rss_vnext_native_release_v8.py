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


def test_native_reference_release_requires_matching_ab_and_external_reconstruction_ancestry():
    from models.rss_vnext.reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY,LEGACY_REFERENCE_POLICY
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    review=dict(schema="BUSTED.NativeReconstructionReferenceReleaseReview.v8",
        reconstruction_checkpoint_sha256="a"*64,dataset_manifest_sha256="b"*64,
        reference_pose_policy=NATIVE_REFERENCE_POLICY,
        reconstruction_training_ancestry_independently_reviewed=True,
        reviewed_training_checkpoint_sha256="c"*64,training_lineage_evidence_sha256="d"*64)
    policy=dict(reference_pose_policy=NATIVE_REFERENCE_POLICY,corpus_sha256="b"*64,
        reconstruction_reference_review_sha256=digest_json(review))
    package=dict(policy=policy,component_sha256={"reconstruction":"a"*64})
    a={"reference_pose_policy":NATIVE_REFERENCE_POLICY}
    b={"identity":{"reference_pose_policy":NATIVE_REFERENCE_POLICY}}
    assert v8._require_reference_component_policy(policy,a,b)==NATIVE_REFERENCE_POLICY
    for x,y in (({},b),(a,{"identity":{}})):
        with pytest.raises(ValueError,match="CHECKPOINT_POLICY_DRIFT"):
            v8._require_reference_component_policy(policy,x,y)
    assert v8._require_reference_component_policy({}, {},{"identity":{}})==LEGACY_REFERENCE_POLICY
    with pytest.raises(ValueError,match="REFERENCE_REVIEW_REQUIRED"):
        v8._reference_policy({"reference_pose_policy":NATIVE_REFERENCE_POLICY})
    with pytest.raises(ValueError,match="REFERENCE_REVIEW_HOLD"):
        v8._require_reconstruction_reference_review(package,{})
    allowed={"reconstruction_reference_review":review}
    assert v8._require_reconstruction_reference_review(package,allowed)==NATIVE_REFERENCE_POLICY
    for key,value in (("reconstruction_checkpoint_sha256","e"*64),
                      ("dataset_manifest_sha256","e"*64),
                      ("reference_pose_policy",LEGACY_REFERENCE_POLICY),
                      ("reconstruction_training_ancestry_independently_reviewed",False),
                      ("training_lineage_evidence_sha256","e"*64)):
        bad=dict(review,**{key:value})
        with pytest.raises(ValueError,match="REFERENCE_REVIEW_HOLD"):
            v8._require_reconstruction_reference_review(package,{"reconstruction_reference_review":bad})
    with pytest.raises(ValueError,match="REFERENCE_REVIEW_HOLD"):
        v8._require_reconstruction_reference_review(dict(package,component_sha256={"reconstruction":"f"*64}),allowed)
    with pytest.raises(ValueError,match="FOREIGN_REFERENCE_REVIEW"):
        v8._require_reconstruction_reference_review(dict(package,policy={}),allowed)
    assert v8._require_reconstruction_reference_review(dict(package,policy={}),{})==LEGACY_REFERENCE_POLICY
