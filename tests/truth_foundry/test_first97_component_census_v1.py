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
