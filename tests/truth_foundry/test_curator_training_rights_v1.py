import pytest
from tools.truth_foundry.curator_training_rights_v1 import digest,issue_training_rights_v1,POLICY

def test_curator_training_approval_is_exact_and_not_distribution():
    approved={"legacy:one":"a"*64,"two":"b"*64}
    decision=dict(policy=POLICY,approved_sources_sha256=digest(approved),
        commercial_training_approved=True,explicit_noai_excluded=True,
        reviewer="corpus curator",reviewed_at="2026-11-30",decision_id="fixture")
    def issue(**changes):
        return issue_training_rights_v1(**{**dict(source_id="legacy:one",source_asset_sha256="a"*64,
            approved_sources=approved,curator_decision=decision),**changes})
    r=issue()
    assert r["decision"]=="APPROVED_SOURCE_VERIFICATION"
    assert r["license_decision"]=="COMMERCIAL_TRAINING_APPROVED"
    assert not r["motion_library_distribution_authorized"]
    assert not r["source_redistribution_authorized"]
    assert not r["third_party_legal_certification"] and not r["technical_teacher_admission"]
    with pytest.raises(ValueError,match="SOURCE_NOT_APPROVED"):
        issue(source_id="raw-download")
    with pytest.raises(ValueError,match="SOURCE_NOT_APPROVED"):
        issue(source_asset_sha256="c"*64)
    with pytest.raises(ValueError,match="ATTESTATION_REQUIRED"):
        issue(approved_sources={**approved,"unreviewed":"c"*64})
    with pytest.raises(ValueError,match="ATTESTATION_REQUIRED"):
        issue(curator_decision={**decision,"explicit_noai_excluded":False})
    with pytest.raises(ValueError,match="KNOWN_RIGHTS_CONFLICT"):
        issue(known_conflicts=["NOAI"])
