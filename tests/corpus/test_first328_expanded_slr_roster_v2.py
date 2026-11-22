"""The KayKit source expansion never mutates or inflates First328."""
from tools.corpus.validate_first328_expanded_slr_roster_v2 import validate


def test_first328_kaykit_expansion_identity_and_provenance():
    summary = validate()
    assert summary["status"] == "PASS"
    assert summary["base_sources"] == 328
    assert summary["expanded_sources"] == 337
    assert summary["kaykit_source_assets"] == 9
    assert summary["kaykit_unique_subject_families"] == 8
    assert summary["excluded_fbx_transports"] == 5
    assert summary["auxiliary_props_not_counted"] == 27
    assert summary["training_admission"] is False
