import json
import numpy as np
import pytest
from tools.truth_foundry.native_scope_review_materialization_v1 import (
    apply_review_masks_v1,materialize_reviewed_scope_v1,digest,SCHEMA,REPORT_SCHEMA,
)
from tools.truth_foundry.native_surface_scope_v4 import sha


def fixture():
    a=dict(query_xyz=np.array([[0,0,0],[.3,0,0]],np.float32),
        scope_ids=np.array([3,8],np.int64),scope_kind=np.array([0,-1],np.int64),
        query_rows=np.array([0,1,0,1],np.int64),scope_rows=np.array([0,0,1,1],np.int64),
        udf=np.array([.1,.2,.3,.4],np.float32),sdf=np.array([-.1,.2,0,0],np.float32),
        sdf_mask=np.array([True,True,False,False]),inventory_complete=np.asarray(False))
    review=dict(native_face_ids=[10,11],face_scope_ids=[3,8],scope_ids=[3,8],scope_kind=[0,-1],
                inventory_complete=False,canonical_from_reference_yup=np.eye(4).tolist())
    row=dict(scope_partition_independently_verified=True,independently_complete_inventory=False,
        native_component_inventory_sha256=digest({k:review[k] for k in ("native_face_ids","face_scope_ids","scope_ids")}),
        scope_decisions=[dict(scope_id=3,kind=0,signed_accepted=False,domain_evidence_sha256="a"*64),
                         dict(scope_id=8,kind=-1,signed_accepted=False)])
    u=dict(schema="BUSTED.NativeScopeUnsignedReplay.v1",all_unsigned_pairs_replayed=True,
        scope_count=2,verified_scopes=2,expected_query_pairs=4,verified_query_pairs=4,teacher_admission=False,
        rows=[dict(scope_id=i,state="NUMERIC_REPLAY_PASS",query_pairs=2) for i in (3,8)])
    s=dict(rows=[dict(scope_id=3,state="NUMERIC_SIGN_REPLAY_PASS",pairs=2,verified_pairs=2)])
    return a,review,row,u,s


def test_review_masks_keep_unsigned_and_never_invent_sign():
    a,r,d,u,s=fixture()
    out,review=apply_review_masks_v1(a,r,d,u,None)
    np.testing.assert_array_equal(out["udf"],a["udf"])
    assert not out["sdf_mask"].any() and a["sdf_mask"].any()
    assert review["scope_kind"]==[0,-1] and not review["inventory_complete"]
    d["scope_decisions"][0].update(signed_accepted=True,embedding_evidence_sha256="b"*64)
    with pytest.raises(ValueError,match="SIGN_AUTHORITY"):
        apply_review_masks_v1(a,r,d,u,None)
    out,_=apply_review_masks_v1(a,r,d,u,s)
    np.testing.assert_array_equal(out["sdf_mask"],a["sdf_mask"])
    d["scope_decisions"][1].update(kind=1,domain_evidence_sha256="c"*64)
    with pytest.raises(ValueError,match="PROMOTION_FORBIDDEN"):
        apply_review_masks_v1(a,r,d,u,s)


def test_reviewed_archive_requires_separate_authority_and_replay_lineage(tmp_path):
    from hashlib import sha256
    a,r,d,u,s=fixture()
    root=tmp_path/"candidate";root.mkdir()
    target=root/"SCOPED_FIELD_TARGETS.npz";np.savez_compressed(target,**a)
    report=dict(schema=REPORT_SCHEMA,teacher_admission=False,model_batch_bound=False,
        native_receipt_sha256="a"*64,source_asset_sha256="b"*64,scene_sha256="c"*64,
        decision_sha256="d"*64,targets_sha256=sha(target),review=r,rows=[])
    rp=root/"REPORT.json";rp.write_text(json.dumps(report))
    u.update(native_receipt_sha256="a"*64,archive_sha256=sha(target),materialization_report_sha256=sha(rp))
    up=tmp_path/"unsigned.json";up.write_text(json.dumps(u))
    d.update(schema=SCHEMA,admission_status="INDEPENDENT_SCOPE_REVIEW_ACCEPTED",
        dataset_manifest_sha256="e"*64,source_asset_sha256="b"*64,scene_sha256="c"*64,
        decision_sha256="d"*64,native_receipt_sha256="a"*64,
        canonical_frame_sha256=sha256(json.dumps(r["canonical_from_reference_yup"],separators=(",",":")).encode()).hexdigest(),
        source_rights_evidence_sha256="1"*64,canonical_frame_evidence_sha256="2"*64,
        scope_partition_evidence_sha256="3"*64,source_qualification_key="source",
        candidate_report_sha256=sha(rp),candidate_archive_sha256=sha(target),
        unsigned_replay_receipt_sha256=sha(up),source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,source_geometry_as_encoder_input=False)
    out=tmp_path/"reviewed"
    def run(registry):
        return materialize_reviewed_scope_v1(root,out,review_key="r",review_registry=registry,unsigned_receipt=up)
    with pytest.raises(ValueError,match="EXTERNAL_AUTHORITY_REQUIRED"):
        run({})
    with pytest.raises(ValueError,match="EXTERNAL_AUTHORITY_REQUIRED"):
        run({"r":dict(d,source_rights_independently_verified=False)})
    old=sha(target)
    receipt=run({"r":d})
    assert receipt["exact_udf_independently_verified"] and not receipt["signed_distance_independently_verified"]
    assert receipt["targets_archive_sha256"]==sha(out/"SCOPED_FIELD_TARGETS.npz") and sha(target)==old
    assert not json.loads((out/"REPORT.json").read_text())["teacher_admission"]


def test_diagnostic_only_scope_is_never_a_loss_or_stop_target():
    a,r,d,u,s=fixture()
    with pytest.raises(ValueError,match="DIAGNOSTIC_EXCLUSION_AUTHORITY"):
        apply_review_masks_v1(a,r,d,u,s,diagnostic_only_scope_ids=[8])
    d["diagnostic_only_scope_ids"]=[8]
    out,revised=apply_review_masks_v1(a,r,d,u,s,diagnostic_only_scope_ids=[8])
    assert out["scope_ids"].tolist()==[3,8]
    assert revised["native_face_ids"]==[10,11]
    assert out["scope_rows"].tolist()==[0,0]
    assert out["udf"].tolist()==a["udf"][:2].tolist()
    assert not out["inventory_complete"]
    assert a["scope_rows"].tolist()==[0,0,1,1]
    d["independently_complete_inventory"]=True
    with pytest.raises(ValueError,match="DIAGNOSTIC_STOP_FORBIDDEN"):
        apply_review_masks_v1(a,r,d,u,s,diagnostic_only_scope_ids=[8])
