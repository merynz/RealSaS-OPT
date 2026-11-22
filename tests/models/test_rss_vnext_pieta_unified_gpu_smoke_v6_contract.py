from __future__ import annotations

"""CPU admission courts for the *actual* Pieta V6 GPU smoke entry point.

The CPU court cannot claim CUDA success. It ensures no dummy training path,
source-view substitution, or accidental PYTHONPATH-dependent CLI invocation.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import pytest
import torch
from PIL import Image

from tools.training import busted_pieta_unified_gpu_preflight_v6 as court


def _observations(tmp_path: Path, *, duplicate_view: bool = False,
                  extra_teacher_member: bool = False,
                  corrupt_image_sha: bool = False) -> Path:
    payloads = {}
    for label in ("front", "back"):
        image=Image.new("RGBA", (384, 384),
                        (15, 33, 120, 255) if label == "front" else (200, 44, 9, 255))
        f=BytesIO()
        image.save(f, format="PNG")
        payloads[label + ".png"]=f.getvalue()
    camera={
        "eye":[0.0,0.0,3.0], "right":[1.0,0.0,0.0],
        "up":[0.0,1.0,0.0], "forward":[0.0,0.0,-1.0],
        "ortho_scale":2.0,
    }
    views=[
        {"name":label,"filename":label+".png","camera":camera}
        for label in (("front","front") if duplicate_view else ("front","back"))
    ]
    obs={
        "source_id":"SK190",
        "observed_views":["front","back"],
        "teacher_fields_allowed_in_model_forward":[],
        "views":views,
    }
    payloads["observations.json"]=json.dumps(obs).encode()
    hashes={name:sha256(value).hexdigest() for name,value in payloads.items()}
    if corrupt_image_sha:
        hashes["front.png"]="0"*64
    payloads["sha256.json"]=json.dumps(hashes).encode()
    if extra_teacher_member:
        payloads["source_skin_weights.npy"]=b"forbidden"
    file=tmp_path/"pieta.zip"
    with zipfile.ZipFile(file,"w") as z:
        for name,content in payloads.items():
            z.writestr(name,content)
    return file


def test_real_gpu_runner_has_no_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError,match="REQUIRES_ACTUAL_CUDA"):
        court.run(None)


def test_a100_40gb_exploratory_guard_never_requires_80gb(monkeypatch):
    # This checks admission of a hardware trial, NOT 40GB runtime success.
    assert court.MIN_GPU_TOTAL_GIB == 38.0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    class Props:
        total_memory = int(37 * (2**30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: Props())
    with pytest.raises(RuntimeError,match="REQUIRES_38_GIB"):
        court.run(None)


def test_observed_front_back_only_is_tensorized_without_teacher(tmp_path):
    observed,cameras=court._inputs(_observations(tmp_path),torch.device("cpu"))
    assert observed.shape==(1,2,4,384,384)
    assert cameras.shape==(1,2,13)
    assert float(observed[0,0,0,0,0])==pytest.approx(15/255)
    assert float(observed[0,1,0,0,0])==pytest.approx(200/255)
    assert torch.isfinite(cameras).all()


@pytest.mark.parametrize("kind,pattern",[
    ("duplicate_view","EXACT_TWO_OBSERVED_VIEW_ROWS_REQUIRED"),
    ("extra_teacher_member","2VIEW_FORWARD_ALLOWLIST_DRIFT"),
    ("corrupt_image_sha","OBSERVED_IMAGE_SHA256_DRIFT"),
])
def test_untrusted_observation_bundle_never_reaches_model(tmp_path,kind,pattern):
    params={kind:True}
    with pytest.raises(RuntimeError,match=pattern):
        court._inputs(_observations(tmp_path,**params),torch.device("cpu"))


def test_colab_uses_hash_sealed_private_drive_snapshot_without_github_token():
    nb=Path(__file__).resolve().parents[2]/"notebooks/BUSTED_PIETA_UNIFIED_ARCH_GPU_SMOKE_V6.ipynb"
    doc=json.loads(nb.read_text(encoding="utf-8"))
    cells=[str("".join(c.get("source",[]))) for c in doc["cells"]]
    assert len(cells)>=5
    runner="\n".join(cells)
    assert "'-m', 'tools.training.busted_pieta_unified_gpu_preflight_v6'" in runner
    assert "ONE-STEP_REAL_GPU_ARCHITECTURE_SMOKE_RUNNING" in runner
    assert "userdata.get('GITHUB_TOKEN')" not in runner
    assert "getpass.getpass" not in runner
    assert "GIT_ASKPASS" not in runner
    assert "BUSTED_PIETA_V6_SOURCE_HANDOFF_648aa1bb275d_MIRA_FIX.zip" in runner
    assert "compiler/vendor/realsas_v05_current_execution_closure.b64/" in runner
    assert "historical/model_sources/" in runner
    assert "GIT_ASKPASS" not in runner
    assert "git','clone" not in runner
    assert "BUSTED_PRIVATE_RUNTIME_SNAPSHOTS" in runner
    assert "EXPECTED_OUTER_SHA256" in runner
    assert "EXPECTED_INNER_SHA256" in runner
    assert "__BUSTED_PRIVATE_SOURCE_MANIFEST.json" in runner
    assert "PRIVATE_GITHUB_TOKENLESS_SOURCE_READY" in runner
    assert "'--teacher-npz'" in runner and "'--truth-zip'" in runner
    assert "'--inference-zip'" in runner and "'--v3-joint-npz'" in runner
    assert "torch.cuda.is_available()" in runner
    assert "if available_gib < 38:" in runner
    assert "if available_gib < 60:" not in runner
