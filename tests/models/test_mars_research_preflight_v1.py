import hashlib
import json
import unittest

from tools.truth_foundry.mars_visual_roster_preflight_v1 import (
    require_humanoid_visual_roster_v1, PASS, HOLD,
)
from tools.truth_foundry.mars_research_validation_v1 import (
    ValidationSelectorV1, freeze_fit_receipts_v1,
)


def raw(x):
    b = json.dumps(x).encode()
    return b, hashlib.sha256(b).hexdigest()


def ledger():
    return {"rows": {
        "actorA": {"humanoid_scope_status": PASS, "visual_routes": [
            {"id": "source_proof", "member": "rgb/front.jpg", "sha": "a"*64, "panel": 0}
        ]},
        "actorB": {"humanoid_scope_status": HOLD, "visual_routes": []},
        "actorC": {"humanoid_scope_status": PASS, "visual_routes": [
            {"id": "source_proof", "member": "rgb/front.jpg", "sha": "a"*64, "panel": 1}
        ]},
    }, "quarantine": {"actorB": "nonhumanoid"}}


def check(ids, data):
    b, p = raw(data)
    return require_humanoid_visual_roster_v1(ids, ledger_bytes=b, expected_ledger_sha256=p)


class VisualRosterTests(unittest.TestCase):
    def test_membership_only(self):
        r = check(["actorC", "actorA"], ledger())
        self.assertEqual(r["actor_ids"], ["actorC", "actorA"])
        self.assertFalse(r["training_admission"])
        self.assertFalse(r["visual_pixels_reinspected"])
        self.assertFalse(r["source_binding_verified"])

    def test_reject_duplicate_and_unknown(self):
        for ids, message in [
            (["actorA", "actorA"], "DUPLICATE_ACTOR"),
            (["actorA", "actorZ"], "UNREVIEWED"), (["actorB"], "QUARANTINED"),
            ([], "ROSTER_INVALID"),
        ]:
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, message):
                check(ids, ledger())

    def test_route_absent_or_invalid(self):
        for routes, message in [
            ([], "EVIDENCE_ABSENT"),
            ([{"id": "proof", "member": "bad.jpg", "sha": "x"}], "PIN_INVALID"),
            ([{"id": "proof", "member": "../bad.jpg", "sha": "a"*64}], "MEMBER_INVALID"),
            ([{"id": "proof", "member": "bad.jpg", "sha": "a"*64, "panel": -1}], "PANEL_INVALID"),
        ]:
            d = ledger()
            d["rows"]["actorA"]["visual_routes"] = routes
            with self.subTest(routes=routes), self.assertRaisesRegex(ValueError, message):
                check(["actorA"], d)

    def test_raw_pin_and_duplicate_json(self):
        b, p = raw(ledger())
        with self.assertRaisesRegex(ValueError, "LEDGER_DRIFT"):
            require_humanoid_visual_roster_v1(["actorA"], ledger_bytes=b+b" ",
                                             expected_ledger_sha256=p)
        dup = b'{"rows":{},"rows":{},"quarantine":{}}'
        with self.assertRaisesRegex(ValueError, "DUPLICATE_JSON_KEY"):
            require_humanoid_visual_roster_v1(["actorA"], ledger_bytes=dup,
                                             expected_ledger_sha256=hashlib.sha256(dup).hexdigest())

    def test_quarantine_overrides_pass(self):
        d = ledger()
        d["quarantine"]["actorA"] = "scope hold"
        with self.assertRaisesRegex(ValueError, "QUARANTINED"):
            check(["actorA"], d)


class ValidationTests(unittest.TestCase):
    def test_split_leakage_and_duplicates(self):
        with self.assertRaisesRegex(ValueError, "GROUP_LEAK"):
            ValidationSelectorV1(("same",), ("same",), ("held",))
        with self.assertRaisesRegex(ValueError, "DUPLICATE"):
            ValidationSelectorV1(("train", "train"), ("v",), ("held",))

    def test_equal_group_macro_exact_best_freezes_after_patience(self):
        s = ValidationSelectorV1(("t",), ("v1","v2"), ("h",), patience=2)
        s.observe(1, {"v1": .4, "v2": .6})
        s.observe(2, {"v1": .601, "v2": .401})
        r = s.observe(3, {"v1": .4, "v2": .6})
        self.assertEqual(r["early_stop_step"], 3)
        self.assertEqual(r["best_step"], 2)
        r = s.observe(4, {"v1": .9, "v2": .9})
        self.assertEqual(r["best_step"], 2)
        self.assertEqual(r["early_stop_step"], 3)

    def test_legacy_delta_selection_explicit(self):
        s = ValidationSelectorV1(("t",), ("v",), ("h",), patience=2,
                                 selection_policy="material_delta_best")
        for i, q in enumerate([.4,.401,.399,.9], 1):
            s.observe(i, {"v": q})
        self.assertEqual(s.receipt()["best_step"], 1)
        self.assertEqual(s.stop_step, 3)

    def test_min_mode(self):
        s = ValidationSelectorV1(("t",), ("v",), ("h",), mode="min")
        s.observe(1, {"v": .5})
        s.observe(2, {"v": .4})
        self.assertEqual(s.best_step, 2)

    def test_held_or_nonfinite_or_step_rejected(self):
        s = ValidationSelectorV1(("t",), ("v",), ("h",))
        for bad in ({"h": .9}, {"v": float("nan")}, {"v": True}):
            with self.assertRaises(ValueError):
                s.observe(1, bad)
        s.observe(1, {"v": .8})
        with self.assertRaisesRegex(ValueError, "STEP_INVALID"):
            s.observe(1, {"v": .8})

    def test_all_fit_barrier(self):
        def fr(run, **kw):
            item = dict(schema="BUSTED.MARS.ResearchFrozenFit.v1", run_id=run,
                        test_opened=False, split_sha256="b"*64, optimizer_steps=1500,
                        best_step=300,best_checkpoint_sha256="c"*64,final_checkpoint_sha256="d"*64)
            item.update(kw)
            return raw(item)
        policy = dict(expected_split_sha256="b"*64, expected_optimizer_steps=1500)
        r = freeze_fit_receipts_v1(["a","b"], {"a": fr("a"),"b":fr("b")}, **policy)
        self.assertEqual(r["status"], "ALL_PREREGISTERED_FITS_FROZEN")
        self.assertFalse(r["test_opened"])
        self.assertFalse(r["checkpoint_bytes_reverified"])
        for bad in [
            {"a":fr("a")}, {"a":fr("a"),"b":fr("b", test_opened=True)},
            {"a":fr("a"),"b":fr("b", optimizer_steps=1499)},
            {"a":fr("a"),"b":fr("b", best_checkpoint_sha256="x")},
            {"a":fr("a"),"b":fr("b", split_sha256="e"*64)},
        ]:
            with self.assertRaises(ValueError):
                freeze_fit_receipts_v1(["a","b"],bad,**policy)

if __name__ == "__main__":
    unittest.main()
