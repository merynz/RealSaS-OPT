from hashlib import sha256
import pytest
from tools.truth_foundry.first97_component_census_v1 import census_first97_v1
from tools.truth_foundry.component_domain_v2 import Leaf,Domain,validate_inventory,field_batches


def test_census_preserves_missing_scope_and_separates_shells_from_candidates(tmp_path):
    (tmp_path/"scope_a").mkdir()
    data=b'{}'
    (tmp_path/"scope_a"/"RECEIPT.json").write_bytes(data)
    digest=sha256(data).hexdigest()
    manifest=[dict(source_id="source_a",scope=s,native_receipt_sha256=digest)
              for s in ("scope_a","scope_b")]
    def measured(path):
        return {},dict(native_receipt_sha256=digest,teacher_admission=False,
            signed_field_admission=False,scope_join_authority=False,model_batch_bound=False,
            selected_faces=1000,native_shells=500,raw_edge_charts=480,
            exact_position_edge_charts=10,scope_candidates=80)
    with pytest.raises(ValueError,match="EXACT_POPULATION"):
        census_first97_v1(manifest,tmp_path,scope_builder=measured)
    report=census_first97_v1(manifest,tmp_path,require_first97=False,scope_builder=measured)
    assert report["measured_scopes"]==1 and report["measured_sources"]==0
    assert not report["population_complete"] and not report["teacher_admission"]
    assert report["indexed_shells"]["maximum"]==500
    assert report["geometric_scope_candidates"]["maximum"]==80
    assert report["rows"][1]["reason"]=="NATIVE_RECEIPT_MISSING"
    assert not report["candidate_counts_are_slot_targets"]


def test_variable_native_inventory_no_truncation_or_signed_promotion():
    leaves=[Leaf(i,(i,),(i,),"UNKNOWN") for i in range(100)]
    domains=[Domain(i,(i,),"a"*64) for i in range(100)]
    report=validate_inventory(list(range(100)),leaves,domains)
    assert report["leaves"]==100 and not report["teacher_admission"]
    chunks=list(field_batches(leaves,query_count=11,pair_budget=3))
    assert len(chunks)==400
    assert sum(s.stop-s.start for _,s in chunks)==1100
    with pytest.raises(ValueError,match="FACE_PARTITION"):
        validate_inventory(list(range(100)),leaves[:-1],domains[:-1])


def test_plan_addresses_colon_dot_and_variants_preserve_pending_identity(tmp_path):
    import json
    from tools.truth_foundry.first97_component_census_v1 import plan_manifest_v1
    plan=dict(expected_sources=97,expected_scopes=98,protected_receipts={"legacy__gol_d._roger":"a"*64},
        pending=[{"scope":"legacy__airi__variant_A"},{"scope":"legacy__airi__variant_B"}],
        source_locators={"legacy__airi":{"source_sha256":"b"*64,"scene_sha256":"c"*64}},blocked={})
    rows=plan_manifest_v1(plan)
    assert [r["source_id"] for r in rows]==["legacy:gol_d._roger","legacy:airi","legacy:airi"]
    assert [r["expected_variant"] for r in rows]==[None,"A","B"]
    folder=tmp_path/rows[1]["scope"];folder.mkdir()
    r=dict(record_id="legacy:airi",variant="A",manual_complete=True,teacher_admission=False,
           source_sha256="x"*64,scene_sha256="c"*64)
    (folder/"RECEIPT.json").write_text(json.dumps(r))
    report=census_first97_v1(rows,tmp_path,require_first97=False)
    assert report["measured_scopes"]==0
    assert report["rows"][1]["reason"]=="NATIVE_PENDING_IDENTITY_HOLD"


def test_sparse_candidate_exact_unsigned_no_signed_or_stop_authority():
    import numpy as np
    from tools.truth_foundry.first97_sparse_field_candidates_v1 import measure_v1
    from tools.truth_foundry.component_distance_measure_v2 import triangle_union_udf
    v=np.array([[0,0,0],[.5,0,0],[0,.5,0],[0,0,.5]],np.float32)
    f=np.array([[0,1,2],[0,1,3]])
    scope=dict(triangles=f,scope_indptr=np.array([0,1,2]),scope_face_rows=np.array([0,1]))
    a,rows=measure_v1(v,scope,local_faces=1,global_probes=8,pair_budget=3)
    assert not a["inventory_complete"] and not a["sdf_mask"].any()
    assert np.all(a["scope_kind"]==-1) and len(rows)==2
    for i in range(2):
        mask=a["scope_rows"]==i
        expected=triangle_union_udf(a["query_xyz"][a["query_rows"][mask]],v[f[i:i+1]])
        np.testing.assert_allclose(a["udf"][mask],expected,rtol=1e-6,atol=1e-7)
    with pytest.raises(ValueError,match="OUTPUT_BUDGET_HOLD"):
        measure_v1(v,scope,max_output_pairs=1)


def test_scope_sign_candidates_require_both_sides_and_remain_unadmitted():
    import numpy as np
    from tools.truth_foundry.native_field_audit_v3 import signed_probe_candidate
    v=np.array([[0.,0.,.4],[-.3,-.2,-.2],[.3,-.2,-.2],[0.,.3,-.2]])
    f=np.array([[0,2,1],[0,3,2],[0,1,3],[1,2,3]])
    out=signed_probe_candidate(v,f,max_faces=4,pair_budget=3)
    valid=out["sdf_numeric_candidate"]
    assert valid.any() and not out["trainer_mask"].any()
    assert (out["sdf"][valid]<0).any() and (out["sdf"][valid]>0).any()
    np.testing.assert_allclose(np.abs(out["sdf"][valid]),out["udf"][valid])
    with pytest.raises(ValueError,match="CLOSED_VOLUME_REQUIRED"):
        signed_probe_candidate(v,f[:1],max_faces=4)
