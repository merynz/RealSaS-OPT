"""Candidate-only Blender entry recovered from the actual V65.5 fresh observation court.

Historical worker SHA256 3570d3e044fff46a22b05f1f9b73259fd94e49366b9cba9b6a9a841152d797b7.
Run with the pinned checkout and an existing reviewed native render plan.
No geometry, pose, frame, camera, material, membership or admission policy is defined here.
"""
import argparse
import json
from pathlib import Path
import sys
import types


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--output", type=Path, required=True,
                   help="New output directory for this exact level; never overwrite.")
    return p.parse_args(argv)


def run(args):
    import bpy
    import numpy as np

    repo, root, source = (p.resolve(strict=True) for p in
                          (args.repo, args.root, args.source))
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(repo))
    # Same NumPy-only Blender import route as the executed fresh court.
    import models
    pkg = types.ModuleType("models.rss_vnext")
    pkg.__path__ = [str(repo / "models/rss_vnext")]
    pkg.__package__ = "models.rss_vnext"
    sys.modules["models.rss_vnext"] = pkg
    models.rss_vnext = pkg
    from tools.truth_foundry.blender_native_reference_render_v1 import (
        render_native_reference_rgba_candidate_v1,
    )
    from tools.truth_foundry.blender_native_reference_observation_v8 import (
        source_observation_renderer_pin_v8,
    )
    from tools.truth_foundry.native_reference_render_plan_v1 import (
        verify_reference_render_plan_v1, reference_soup_inputs_v1,
    )

    plan = json.loads((root / "RENDER_PLAN.json").read_text())
    with np.load(root / "RENDER_ARRAYS.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    color = np.load(root / "VERTEX_COLOR.npy", allow_pickle=False)
    plan = verify_reference_render_plan_v1(plan, arrays)
    # Existing owner rejects unsupported/withheld levels, before starting Blender.
    reference_soup_inputs_v1(plan, arrays, args.level)
    if ("observation_identity" not in plan["base"]
            or plan["base"]["renderer_sha256"] != source_observation_renderer_pin_v8()):
        raise ValueError("FACTORY_REFERENCE_OBSERVATION_RENDERER_DRIFT")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    receipt = render_native_reference_rgba_candidate_v1(
        plan=plan, arrays=arrays, level=args.level, owners=(), output=output,
        source_observation=dict(source=str(source), vertex_color=color,
                                reference_vertex_normals=None))
    job = plan["jobs"][args.level]
    if (receipt["teacher_admission"] is not False
            or any(receipt[k] != job[k] for k in
                   ("base_sha256", "recipe_sha256", "selected_faces_sha256"))):
        raise ValueError("FACTORY_REFERENCE_RENDER_RECEIPT_DRIFT")
    (output / "RENDER_RECEIPT.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False))
    (output / "BLENDER_RUNTIME.json").write_text(json.dumps(
        dict(version=bpy.app.version_string, python=sys.version,
             binary_path=bpy.app.binary_path,
             renderer_sha256=source_observation_renderer_pin_v8()),
        sort_keys=True, indent=2))
    return receipt


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    run(parse_args(argv))
