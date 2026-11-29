"""Import the completed Component Evidence v1 reports without promoting candidates."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .component_domain_v2 import Leaf, Domain, validate_inventory

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def import_candidates(summary_path, actor_directory, actor):
    summary_path, root = Path(summary_path), Path(actor_directory)
    summary=json.loads(summary_path.read_text())
    rows=[r for r in summary["rows"] if r["actor"]==actor]
    if len(rows)!=1 or summary.get("teacher_admission") is not False:
        raise ValueError("COMPONENT_V1_SOURCE_SCOPE")
    r=rows[0]
    if r.get("teacher_admission") is not False or r.get("signed_field_admission") is not False:
        raise ValueError("COMPONENT_V1_SOURCE_SCOPE")
    for name in ("FACE_DOMAINS.npz","DOMAINS.json"):
        if sha(root/name)!=r["files"][name]:
            raise ValueError("COMPONENT_V1_BYTES_DRIFT")
    with np.load(root/"FACE_DOMAINS.npz",allow_pickle=False) as a:
        faces=a["native_face_ids"].copy()
        shells=a["selected_indexed_shell"].copy()
        labels=a["geometric_domain_candidate_id"].copy()
        mask=a["trainer_mask"]
        if mask.dtype!=np.bool_ or mask.any() or faces.shape!=shells.shape or labels.shape!=faces.shape:
            raise ValueError("COMPONENT_V1_MASK_OR_SHAPE")
    report=json.loads((root/"DOMAINS.json").read_text())
    by_id={x["domain"]:x for x in report}
    if len(by_id)!=len(report) or set(by_id)!=set(labels.tolist()):
        raise ValueError("COMPONENT_V1_CANDIDATE_COVERAGE")
    leaves=[]
    domains=[]
    evidence=r["files"]["DOMAINS.json"]
    for i in sorted(by_id):
        row=by_id[i]
        sel=labels==i
        fs=tuple(faces[sel].tolist())
        sh=tuple(np.unique(shells[sel]).tolist())
        if len(fs)!=row["faces"] or len(sh)!=row["native_shells"] or row["signed_teacher_admission"] is not False:
            raise ValueError("COMPONENT_V1_CANDIDATE_LINEAGE")
        status="CLOSED_CANDIDATE" if row["field_status"]=="CLOSED_TOPOLOGY_CANDIDATE_NEEDS_EMBEDDING_VALIDATION" else "UNKNOWN"
        leaves.append(Leaf(i,fs,sh,status))
        # Identity grouping only; higher-level aggregation must have new evidence.
        domains.append(Domain(i,(i,),evidence))
    if len(np.unique(shells))!=r["indexed_shells"]:
        raise ValueError("COMPONENT_V1_SHELL_COUNT_DRIFT")
    result=validate_inventory(shells,leaves,domains,native_face_ids=faces)
    if result["faces"]!=r["selected_faces"] or result["leaves"]!=r["conservative_domain_candidates"] or result["signed_candidates"]!=r["closed_topology_candidates"]:
        raise ValueError("COMPONENT_V1_SUMMARY_DRIFT")
    return leaves,domains,dict(result,summary_sha256=sha(summary_path),source_sha256=r["source_sha256"],scene_sha256=r["scene_sha256"],candidate_only=True)
