"""Curator-approved TRAINING rights, independent of technical truth and motion distribution.

Trust boundary: caller supplies a user-approved, source-hash-bound selection,
not the raw acquisition inventory. No network or automatic rights inference.
A receipt records curator attestation, not a third-party legal certification.
"""
from __future__ import annotations
from hashlib import sha256
from collections.abc import Mapping
import json

SCHEMA="BUSTED.CuratorTrainingRights.v1"
POLICY="CURATOR_REVIEWED_TRAINING_ONLY_V1"

def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def _sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def issue_training_rights_v1(*,source_id,source_asset_sha256,approved_sources,
        curator_decision,known_conflicts=()):
    """Issue existing pilot LICENSE evidence only for explicitly approved bytes.

    approved_sources is a separately trusted mapping of source ID to source
    SHA-256; the curator decision must bind this exact selection. Known
    conflicts veto approval (including NoAI, NC/ND, missing permissions or
    disputed rights); absent historical metadata alone does not require
    a new URL visit when the curator has already reviewed the asset.
    """
    if not isinstance(approved_sources,Mapping) or not approved_sources:
        raise ValueError("CURATOR_SELECTION_REQUIRED")
    if (not isinstance(source_id,str) or not source_id or not _sha(source_asset_sha256)
        or approved_sources.get(source_id)!=source_asset_sha256):
        raise ValueError("CURATOR_SOURCE_NOT_APPROVED")
    if (not isinstance(curator_decision,Mapping)
        or curator_decision.get("policy")!=POLICY
        or curator_decision.get("approved_sources_sha256")!=digest(dict(approved_sources))
        or curator_decision.get("commercial_training_approved") is not True
        or curator_decision.get("explicit_noai_excluded") is not True
        or any(not isinstance(curator_decision.get(k),str) or not curator_decision[k].strip()
               for k in ("reviewer","reviewed_at","decision_id"))):
        raise ValueError("CURATOR_ATTESTATION_REQUIRED")
    if not isinstance(known_conflicts,(list,tuple)) or any(not isinstance(x,str) or not x.strip() for x in known_conflicts):
        raise ValueError("CURATOR_CONFLICT_DOMAIN")
    if known_conflicts:
        raise ValueError("CURATOR_KNOWN_RIGHTS_CONFLICT:"+",".join(known_conflicts))
    return dict(schema="RealSaS.RSSvNext.SourcePilotEvidence.v1",kind="LICENSE",
        source_id=source_id,source_asset_sha256=source_asset_sha256,
        decision="APPROVED_SOURCE_VERIFICATION",reviewer=curator_decision["reviewer"],
        reviewed_at=curator_decision["reviewed_at"],review_basis=POLICY,
        policy_schema=SCHEMA,curator_decision_id=curator_decision["decision_id"],
        curator_decision_sha256=digest(dict(curator_decision)),
        approved_sources_sha256=curator_decision["approved_sources_sha256"],
        license_decision="COMMERCIAL_TRAINING_APPROVED",
        noai_review="NO_EXPLICIT_NOAI_CONFIRMED",
        rights_review_independent_of_numeric_factory=True,
        third_party_legal_certification=False,license_terms_modified=False,
        attribution_required_where_applicable=True,
        source_redistribution_authorized=False,motion_library_distribution_authorized=False,
        technical_teacher_admission=False)
