"""File entry for the existing reference image candidate producer.
No new rendering or geometry rules. No review or registry is issued.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import os
import shutil

import numpy as np


def _pinned_bytes(path, pin):
    path = Path(path)
    if not isinstance(pin, str) or len(pin) != 64:
        raise ValueError("FACTORY_REFERENCE_FILE_PIN_DOMAIN")
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("FACTORY_REFERENCE_FILE_PIN_DRIFT:" + path.name)
    return data


def run_reference_job(spec, *, output):
    from .audit_factory_preparation_packets_v1 import prepare_reference_candidates
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

    if (spec.get("schema") != "BUSTED.FactoryReferenceFileJob.v1"
            or set(spec) != {"schema", "plan", "arrays", "levels"}):
        raise ValueError("FACTORY_REFERENCE_FILE_JOB_DOMAIN")
    plan = json.loads(_pinned_bytes(**spec["plan"]))
    with np.load(io.BytesIO(_pinned_bytes(**spec["arrays"])),
                 allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    levels = {}
    for key, row in spec["levels"].items():
        if key not in {"0", "1", "2"} or set(row) != {"root", "receipt", "receipt_sha256"}:
            raise ValueError("FACTORY_REFERENCE_FILE_LEVEL_DOMAIN")
        receipt = json.loads(_pinned_bytes(**row["receipt"]))
        if digest_json(receipt) != row["receipt_sha256"]:
            raise ValueError("FACTORY_REFERENCE_FILE_RECEIPT_DRIFT")
        levels[int(key)] = dict(root=Path(row["root"]), receipt=receipt,
                                receipt_sha256=row["receipt_sha256"])
    # A file job measures each explicitly requested level against its own immutable
    # plan. The profile/registry owner, not this producer, requires an admitted L0.
    result = prepare_reference_candidates(plan=plan, arrays=arrays, levels=levels,
                                          require_full_reference=False)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".reference_candidate_", dir=output.parent))
    try:
        report = dict(schema="BUSTED.FactoryReferenceFileJobResult.v1",
                      job_sha256=digest_json(spec),
                      plan_sha256=plan["base_sha256"], levels={},
                      measured_levels=sorted(levels),
                      visual_review_status="REQUIRED_NOT_ISSUED_BY_PRODUCER",
                      mathematical_review_status="OWNER_MEASUREMENT_CANDIDATE_ONLY",
                      stage_b_qualified=False,
                      teacher_admission=False, training_admission=False)
        for level, row in sorted(result.items()):
            info = dict(status=row["status"], plan_status=plan["jobs"][level]["status"],
                        teacher_admission=False)
            if row["status"] == "MEASURED_CANDIDATE_ONLY":
                data = dict(rgba=row["rgba"].detach().cpu().numpy(), **row["payload"])
                path = work / f"L{level}_IMAGE_CANDIDATE.npz"
                np.savez_compressed(path, **data)
                receipt_path = work / f"L{level}_IMAGE_MEASUREMENT.json"
                receipt_path.write_text(json.dumps(row["receipt"], sort_keys=True,
                                                  indent=2, allow_nan=False))
                info.update(measurement_sha256=digest_json(row["receipt"]),
                            files={p.name: sha256(p.read_bytes()).hexdigest()
                                   for p in (path, receipt_path)})
            report["levels"][str(level)] = info
        (work / "DELIVERY.json").write_text(json.dumps(report, sort_keys=True,
                                                       indent=2, allow_nan=False))
        if output.exists():
            raise FileExistsError(output)
        os.rename(work, output)
    finally:
        if work.exists():
            shutil.rmtree(work)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--job-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run_reference_job(json.loads(_pinned_bytes(args.job, args.job_sha256)),
                      output=args.output)


if __name__ == "__main__":
    main()
