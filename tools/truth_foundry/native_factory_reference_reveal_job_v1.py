"""Retained reference geometry/reveal caller. No render or training authority.

Different L0/L2 and L1 plan receipts remain distinct. Only exact source,
geometry, camera and retained address equality allows a geometry-only join.
Existing membership, ray bank and reveal classifier owners are unchanged.
"""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def _need(ok, why):
    if not ok:
        raise ValueError("FACTORY_RETAINED_REVEAL_" + why)


def measure_retained_reference_reveal_v1(*, original_plan, reviewed_plan, arrays,
                                         expected_original_plan_sha256,
                                         expected_reviewed_plan_sha256,
                                         output, max_pairs=96_000_000,
                                         max_hits=16_000_000):
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_reference_render_plan_v1 import verify_reference_render_plan_v1, array_digest_v1
    from .native_reference_ray_bank_v8 import measure_rectangular_ray_bank_v8, replay_ray_bank_v8
    from .native_trs_reveal_support_candidate_v1 import classify_reveal_centres_v1

    for plan, pin in ((original_plan, expected_original_plan_sha256),
                      (reviewed_plan, expected_reviewed_plan_sha256)):
        verify_reference_render_plan_v1(plan, arrays)
        _need(plan["base_sha256"] == pin and plan["teacher_admission"] is False,
              "PLAN_PIN")
    a, b = original_plan["base"], reviewed_plan["base"]
    fields = ("source_asset_sha256", "reference_xyz_sha256", "geometry_sha256",
              "cameras", "height", "width", "actor_scope_review_sha256")
    _need(all(a[k] == b[k] for k in fields), "GEOMETRY_JOIN")
    for level in (0, 2):
        _need(original_plan["jobs"][level]["status"] == "RENDER_CANDIDATE"
              and original_plan["jobs"][level]["selected_faces"] ==
                  reviewed_plan["jobs"][level]["selected_faces"], "RETAINED_SELECTION_DRIFT")
    selected = np.asarray(reviewed_plan["jobs"][0]["selected_faces"], np.int64)
    bounds = np.asarray(b["membership_bounds"], np.int64)
    f = arrays["faces"]; x = arrays["reference_vertices_source_world"]
    _need(bounds.shape == (len(f), 2), "BOUNDS_DOMAIN")
    for level in (1, 2):
        j = reviewed_plan["jobs"][level]
        bb = bounds[selected]
        keep = bb[:, 0] >= level
        remove = bb[:, 1] < level
        _need(j["status"] == "RENDER_CANDIDATE" and np.all(keep | remove)
              and np.array_equal(selected[keep], j["selected_faces"]),
              "REVIEWED_LEVEL_DOMAIN")
    p = Path(output); p.mkdir(parents=True, exist_ok=False)
    rows = {str(i): [] for i in (1, 2)}
    revealed = {str(i): set() for i in (1, 2)}
    files = {}
    for j, camera in enumerate(b["cameras"]):
        ray = measure_rectangular_ray_bank_v8(
            x, f, selected, camera, height=b["height"], width=b["width"],
            max_pairs=max_pairs, max_hits=max_hits, tie_epsilon=1e-8)
        residual = replay_ray_bank_v8(ray, x, f, camera)
        maps = {}
        for level in (1, 2):
            q = classify_reveal_centres_v1(ray, bounds, level=level)
            k = str(level)
            face_ids = q["revealed_face_id"]
            revealed[k].update(face_ids[face_ids >= 0].tolist())
            rows[k].append(dict(view=camera["view"], counts=q["counts"],
                                ray_replay_max_abs=residual))
            for field in ("state", "full_face_id", "revealed_face_id"):
                maps[f"L{level}_{field}"] = q[field]
        name = f"V{j}_GEOMETRIC_REVEAL.npz"
        np.savez_compressed(p / name, **maps)
        files[name] = sha256((p / name).read_bytes()).hexdigest()
    report = dict(schema="BUSTED.FactoryRetainedReferenceRevealCandidate.v1",
        source_asset_sha256=b["source_asset_sha256"],
        original_plan_sha256=expected_original_plan_sha256,
        reviewed_plan_sha256=expected_reviewed_plan_sha256,
        camera_bank_sha256=digest_json(b["cameras"]),
        membership_bounds_sha256=array_digest_v1(bounds),
        levels={k:dict(views=v, distinct_revealed_native_faces=len(revealed[k]))
                for k, v in rows.items()}, files=files,
        geometry_only=True, pixel_footprint_qualified=False,
        source_anatomy_complete_qualified=False,
        render_receipts_rebound=False, stage_b_qualified=False,
        visual_review_status="REQUIRED_NOT_ISSUED_BY_PRODUCER",
        teacher_admission=False, training_admission=False)
    (p / "REVEAL_CANDIDATE.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return report
