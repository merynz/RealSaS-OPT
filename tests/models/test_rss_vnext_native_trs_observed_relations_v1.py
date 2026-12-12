"""Do not confuse sampled motion, shared action or default state with authority."""
import numpy as np
import pytest
from types import MappingProxyType
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_trs_record_v1 import NativeTRSRecordV1
from tools.truth_foundry.native_trs_observed_relations_v1 import (
    SCHEMA,measure_native_trs_observed_relations_v1)


def _case():
    # Selected authored state at index 1. Default is intentionally far away.
    t=np.zeros((3,2,3),np.float64)
    t[:,1,0]=[9.,1.,2.]
    r=np.broadcast_to([1.,0.,0.,0.,1.,0.],(3,2,6)).copy()
    s=np.zeros_like(t)
    a=dict(translation=t,rotation6d=r,logscale=s)
    rec=NativeTRSRecordV1("a"*64,"b"*64,"c"*64,
        MappingProxyType({k:array_digest_v1(v) for k,v in a.items()}),
        ("default","reference","motion"),(-1,0),(10,20),MappingProxyType(a),1)
    review=dict(schema=SCHEMA,binder_sha256=rec.candidate_sha256,
        source_candidate_sha256=rec.source_candidate_sha256,teacher_admission=False,
        pairs=[dict(group="object",anchor="parent",object_node=20,anchor_node=10),
               dict(group="object",anchor="shared",object_node=20,anchor_node=20)])
    return rec,review


def test_observed_relation_excludes_unselected_default():
    rec,r=_case()
    out=measure_native_trs_observed_relations_v1(rec,review=r,expected_review_sha256=digest_json(r))
    p,q=out["relations"]
    assert out["authored_evidence_state_ids"]==["reference","motion"]
    assert p["authored_max_local_translation_l2"]==1.
    assert p["default_local_translation_l2"]==8.
    assert p["all_states_max_local_translation_l2"]==8.
    assert out["observed_nodes"][1]["sampled_translation_absmax"]==[1.,0.,0.]
    assert q["same_action"] and q["authored_max_local_translation_l2"]==0.
    assert not q["attachment_qualified"] and not out["legal_dof_qualified"]
    assert not out["teacher_admission"]


def test_observed_relation_pin_and_pair_rejected():
    rec,r=_case()
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        measure_native_trs_observed_relations_v1(rec,review=r,expected_review_sha256="0"*64)
    r["pairs"][0]["object_node"]=99
    with pytest.raises(ValueError,match="PAIR_DOMAIN"):
        measure_native_trs_observed_relations_v1(rec,review=r,expected_review_sha256=digest_json(r))
