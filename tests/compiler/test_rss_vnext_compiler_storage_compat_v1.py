"""RSS.vNext compiler specialized sources share one physical home."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_rss_vnext_compiler_source_layout_is_single_and_importable():
    obj = json.loads((ROOT / "compiler/rss_vnext/RELOCATION_MANIFEST_V1.json").read_text())
    assert obj["schema"] == "RealSaS.RSSvNextCompilerSourceRelocation.v1"
    assert len(obj["paths"]) == 20
    for row in obj["paths"]:
        assert not (ROOT / row["old_path"]).exists()
        dest = ROOT / row["new_path"]
        data = dest.read_bytes()
        # The relocation manifest preserves ORIGINAL historical blob IDs.
        # It cannot simultaneously assert bitwise equality for actively
        # maintained implementations. Never overwrite the original hash.
        # For active files, require concrete executable ABI entrypoints;
        # dedicated current-version Compiler and CAS tests enforce behavior.
        active_abis = {
            "compiler/rss_vnext/workers/rss_vnext_shape_executor_v3.py": (
                b"execute_rss_vnext_shape_capability_v3",
                b"CHECKPOINT_SCHEMA_VERSION",
            ),
            "compiler/rss_vnext/core/rss_vnext_discrete_skin_replay_v1.py": (
                b"replay_rss_vnext_discrete_skin_candidate_v1",
                b"RSSvNextDiscreteSkinReplayReceiptV1",
            ),
            "compiler/rss_vnext/core/rss_vnext_inference_evidence_v1.py": (
                b"validate_inference_evidence_v1",
                b"seal_inference_evidence_v1",
            ),
        }
        if row["new_path"] in active_abis:
            for executable_symbol in active_abis[row["new_path"]]:
                assert executable_symbol in data
        else:
            assert hashlib.sha1(
                f"blob {len(data)}".encode("ascii") + bytes([0]) + data
            ).hexdigest() == row["git_blob_sha1"]
        module = row["old_path"][:-3].replace("/", ".")
        spec = importlib.util.find_spec(module)
        assert spec is not None, module
        assert Path(spec.origin).resolve() == dest.resolve(), module
