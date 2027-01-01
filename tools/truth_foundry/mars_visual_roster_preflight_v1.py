"""Opt-in research roster preflight. This is not image interpretation or admission.

A separately reviewed morphology ledger remains authoritative. The helper consumes
pinned original bytes, validates evidence locators, and refuses unreviewed or
quarantined actors. Native F00/F16 and optical/geometry/mechanics gates are separate.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Sequence

SCHEMA = "BUSTED.MARS.VisualRosterPreflight.v1"
PASS = "HUMANOID_VISUAL_SCOPE_PASS_ONLY"
HOLD = "HOLD_MORPHOLOGY_OR_NONHUMANOID"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ACTOR = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}\Z")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(x):
    return isinstance(x, str) and _HEX.fullmatch(x) is not None


def _read_unique(pairs):
    result = {}
    for key, val in pairs:
        _need(key not in result, "VISUAL_LEDGER_DUPLICATE_JSON_KEY")
        result[key] = val
    return result


def _reject_constant(_):
    raise ValueError("VISUAL_LEDGER_NONFINITE_JSON")


def _id(x):
    return isinstance(x, str) and _ACTOR.fullmatch(x) is not None


def _routes(routes):
    _need(isinstance(routes, list) and routes, "VISUAL_EVIDENCE_ABSENT")
    seen = set()
    qualified = []
    for route in routes:
        _need(isinstance(route, dict) and {"id", "member", "sha"} <= route.keys(),
              "VISUAL_EVIDENCE_ROUTE_INVALID")
        key = route["id"]
        member = route["member"]
        pin = route["sha"]
        panel = route.get("panel")
        _need(_id(key) and _sha(pin), "VISUAL_EVIDENCE_PIN_INVALID")
        _need(isinstance(member, str) and member and "\\" not in member and
              not member.startswith("/") and
              all(x not in ("", ".", "..") for x in member.split("/")) and
              PurePosixPath(member).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"),
              "VISUAL_EVIDENCE_MEMBER_INVALID")
        _need(panel is None or (type(panel) is int and panel >= 0),
              "VISUAL_EVIDENCE_PANEL_INVALID")
        locator = key, member, panel
        _need(locator not in seen, "VISUAL_EVIDENCE_DUPLICATE_LOCATOR")
        seen.add(locator)
        qualified.append(dict(id=key, member=member, sha=pin, panel=panel))
    return qualified


def require_humanoid_visual_roster_v1(actor_ids: Sequence[str], *,
                                     ledger_bytes: bytes,
                                     expected_ledger_sha256: str) -> dict:
    """Require a pinned, reviewed humanoid roster; no automatic F00/F16 admission.

    The ledger's rows/quarantine fields follow the existing reviewed morphology
    evidence format. Source IDs and locator digests are checked structurally, not
    fetched or interpreted here. A caller still has to validate source-byte and
    task-specific qualification and independently review the visual evidence.
    """
    _need(type(ledger_bytes) is bytes and 0 < len(ledger_bytes) <= 16 * 1024 * 1024,
          "VISUAL_LEDGER_BYTES_REQUIRED")
    _need(_sha(expected_ledger_sha256) and
          hashlib.sha256(ledger_bytes).hexdigest() == expected_ledger_sha256,
          "VISUAL_LEDGER_DRIFT")
    _need(isinstance(actor_ids, (list, tuple)) and actor_ids and
          all(_id(a) for a in actor_ids), "VISUAL_ROSTER_INVALID")
    _need(len(actor_ids) == len(set(actor_ids)), "VISUAL_ROSTER_DUPLICATE_ACTOR")
    try:
        d = json.loads(ledger_bytes, object_pairs_hook=_read_unique, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("VISUAL_LEDGER_INVALID_JSON") from exc
    _need(isinstance(d, dict) and isinstance(d.get("rows"), dict) and
          isinstance(d.get("quarantine"), dict), "VISUAL_LEDGER_INVALID_SCHEMA")
    rows, quarantine = d["rows"], d["quarantine"]
    _need(all(_id(k) and isinstance(v, str) and v for k, v in quarantine.items()),
          "VISUAL_QUARANTINE_INVALID")
    qualified = {}
    for actor in actor_ids:
        _need(actor not in quarantine, f"VISUAL_ROSTER_QUARANTINED:{actor}")
        _need(actor in rows, f"VISUAL_ROSTER_UNREVIEWED:{actor}")
        row = rows[actor]
        _need(isinstance(row, dict) and row.get("humanoid_scope_status") == PASS,
              f"VISUAL_ROSTER_SCOPE_HOLD:{actor}")
        qualified[actor] = _routes(row.get("visual_routes"))
    return dict(
        schema=SCHEMA, status="PASS_REVIEWED_VISUAL_SCOPE_MEMBERSHIP_ONLY",
        ledger_sha256=expected_ledger_sha256, actor_ids=list(actor_ids),
        visual_evidence_routes=qualified, visual_pixels_reinspected=False,
        source_binding_verified=False, training_admission=False,
        production_admission=False,
    )
