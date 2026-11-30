"""First97 native face-addressed surface evidence adapter (candidate only).

Preserve every source face, indexed shell, manual geometric candidate, SLR,
presentation and sparse skin support independently. Never infer ownership,
attachment, sign authority or admission. Inputs are immutable.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

SCHEMA = "BUSTED.NativeSurfaceEvidence.v3"
INPUTS = ("NATIVE_GEOMETRY.npz", "MANUAL_FACE_POLICY.npz",
          "NATIVE_SKIN.npz", "ADDRESS_TABLE.json")

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def hash_ok(h):
    return isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)

def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

def native_inputs(root):
    root = Path(root).resolve()
    receipt = root / "RECEIPT.json"
    r = json.loads(receipt.read_text())
    require(r["schema"] in {"BUSTED.First97NativeFoundryReceipt.v1",
                             "BUSTED.First97NativeFoundryReceipt.v2"}, "SURFACE_RECEIPT_SCHEMA")
    require(all(hash_ok(r[k]) for k in ("source_sha256", "scene_sha256", "decision_sha256")),
            "SURFACE_IDENTITY")
    require(r["teacher_admission"] is False and r["model_batch_bound"] is False,
            "SURFACE_EXPECTED_NATIVE_CANDIDATE")
    hashes = {}
    for name in INPUTS:
        p = root / name
        require(p.resolve().is_relative_to(root) and p.is_file(), "SURFACE_INPUT_MISSING")
        hashes[name] = sha(p)
        require(hashes[name] == r["files"].get(name), "SURFACE_INPUT_DRIFT")
    # This binds bytes to the existing native receipt, not to independent rights/field authority.
    return r, hashes

def build(root):
    root = Path(root).resolve()
    r, hashes = native_inputs(root)
    g, p, s = (load_npz(root / n) for n in INPUTS[:3])
    addresses = json.loads((root / INPUTS[3]).read_text())
    face = g["native_face_ids"]
    tri = g["triangles"]
    vertex = g["vertices_reference_yup"]
    n, v = len(face), len(vertex)
    require(face.ndim == 1 and face.dtype.kind in "iu" and len(np.unique(face)) == n
            and (face >= 0).all() and n == r["faces"], "SURFACE_FACE_ADDRESS")
    require(vertex.shape == (v, 3) and v == r["vertices"] and np.isfinite(vertex).all(),
            "SURFACE_VERTEX_ADDRESS")
    require(tri.shape == (n, 3) and tri.dtype.kind in "iu" and
            (tri >= 0).all() and (tri < v).all(), "SURFACE_TRIANGLE_ADDRESS")
    require(np.array_equal(face, p["native_face_ids"]) and np.array_equal(tri, p["triangles"]),
            "SURFACE_POLICY_ADDRESS_DRIFT")
    selected = g["selected_face_ids"]
    require(selected.ndim == 1 and len(np.unique(selected)) == len(selected)
            and np.isin(selected, face).all() and len(selected) == r["selected_faces"],
            "SURFACE_SELECTED_SCOPE")
    require(np.array_equal(g["component_candidate"], p["component_id"])
            and np.array_equal(g["slr_candidate"], p["slr_candidate"]),
            "SURFACE_POLICY_VALUE_DRIFT")
    for k, x in p.items():
        if k.endswith("_teacher_mask"):
            require(x.shape == (n,) and x.dtype == np.bool_ and not x.any(),
                    "SURFACE_LEGACY_MASK_NOT_CANDIDATE")
    out = {"native_face_ids": face.copy(), "triangles": tri.copy(),
           "selected": np.isin(face, selected)}
    for k in ("indexed_component", "component_candidate", "slr_candidate",
              "scope_candidate", "domain_candidate", "seam_component_hold", "ownership_hold"):
        x = g[k]
        require(x.shape == (n,), "SURFACE_FACE_FIELD_SHAPE")
        out[k] = x.copy()
    # Native primitive/material addresses remain independent from component IDs.
    face_seen = np.zeros(n, dtype=bool)
    vertex_seen = np.zeros(v, dtype=bool)
    face_node = np.full(n, -1, np.int64)
    face_primitive = np.full(n, -1, np.int64)
    face_material = np.full(n, -1, np.int64)
    known_vertex = np.zeros(v, dtype=bool)
    weights = [None] * v
    valid_nodes = set(g["native_node_ids"].tolist())
    prefixes = set()
    for a in addresses:
        prefix = a["prefix"]
        require(prefix not in prefixes, "SURFACE_DUPLICATE_PRIMITIVE")
        prefixes.add(prefix)
        fs, fc, vs, vc = (a[k] for k in ("face_start", "face_count", "vertex_start", "vertex_count"))
        require(all(type(x) is int and x >= 0 for x in (fs, fc, vs, vc))
                and fs+fc <= n and vs+vc <= v, "SURFACE_PRIMITIVE_RANGE")
        fsl, vsl = slice(fs, fs+fc), slice(vs, vs+vc)
        require(not face_seen[fsl].any() and not vertex_seen[vsl].any()
                and (tri[fsl] >= vs).all() and (tri[fsl] < vs+vc).all(),
                "SURFACE_PRIMITIVE_OVERLAP_OR_ESCAPE")
        require(a["node"] in valid_nodes, "SURFACE_PRIMITIVE_NODE")
        face_seen[fsl] = True
        vertex_seen[vsl] = True
        face_node[fsl] = a["node"]
        face_primitive[fsl] = a["primitive"]
        face_material[fsl] = -1 if a.get("material") is None else a["material"]
        # Rigid/unresolved primitives remain unknown here; no fake unit influence.
        if a.get("skin") is None or a.get("skin") == -1:
            continue
        j = s[prefix+"_joint_native_nodes"]
        w = s[prefix+"_weight_normalized"]
        require(j.shape == w.shape and j.ndim == 2 and j.shape[0] == vc
                and j.dtype.kind in "iu" and np.isfinite(w).all() and (w >= 0).all(),
                "SURFACE_SKIN_SHAPE_OR_VALUE")
        positive = w > 0
        require(set(j[positive].tolist()) <= valid_nodes, "SURFACE_SKIN_NODE")
        local = s[prefix+"_joint_skin_local"]
        palette = s[prefix+"_palette_native_nodes"]
        require(local.shape == j.shape and local.dtype.kind in "iu"
                and palette.ndim == 1 and palette.dtype.kind in "iu"
                and len(palette) > 0 and len(np.unique(palette)) == len(palette)
                and set(palette.tolist()) <= valid_nodes
                and (local[positive] >= 0).all() and (local[positive] < len(palette)).all(),
                "SURFACE_SKIN_PALETTE_ADDRESS")
        require(np.array_equal(palette[local[positive]], j[positive]),
                "SURFACE_SKIN_PALETTE_DRIFT")
        sums = w.sum(axis=1)
        require(np.all(np.isclose(sums, 1., atol=1e-6, rtol=0) | (sums == 0)),
                "SURFACE_SKIN_SIMPLEX")
        for i in range(vc):
            if sums[i] == 0:
                continue
            d = {}
            for node, weight in zip(j[i], w[i]):
                if weight > 0:
                    d[int(node)] = d.get(int(node), 0.) + float(weight)
            weights[vs+i] = d
            known_vertex[vs+i] = True
    require(face_seen.all() and vertex_seen.all(), "SURFACE_PRIMITIVE_COVERAGE")
    # Linear skin field integrated over a triangle: mean of corner weights.
    # No dense VxJ or FxJ allocation; exact native node IDs, no top-K truncation.
    indptr, nodes, mass = [0], [], []
    known_face = known_vertex[tri].all(axis=1)
    for i, corners in enumerate(tri):
        if known_face[i]:
            d = {}
            for corner in corners:
                for j, w in weights[corner].items():
                    d[j] = d.get(j, 0.) + w/3.
            for j in sorted(d):
                nodes.append(j)
                mass.append(d[j])
        indptr.append(len(nodes))
    out.update(face_node=face_node, face_primitive=face_primitive,
               face_material=face_material, skin_support_known=known_face,
               skin_support_indptr=np.array(indptr, np.int64),
               skin_support_node=np.array(nodes, np.int64),
               skin_support_mass=np.array(mass, np.float64),
               teacher_mask=np.zeros(n, dtype=bool))
    # Preserve all existing per-face candidate/hold masks rather than interpreting them.
    for k, x in p.items():
        if k not in ("native_face_ids", "triangles"):
            require(x.shape == (n,), "SURFACE_POLICY_FIELD_SHAPE")
            out["policy_"+k] = x.copy()
    report = {"schema": SCHEMA, "source_sha256": r["source_sha256"],
              "scene_sha256": r["scene_sha256"], "decision_sha256": r["decision_sha256"],
              "native_receipt_sha256": sha(root/"RECEIPT.json"), "input_sha256": hashes,
              "faces": n, "selected_faces": int(out["selected"].sum()),
              "indexed_shells": int(len(np.unique(out["indexed_component"][out["selected"]]))),
              "geometric_candidates": int(len(np.unique(out["component_candidate"][out["selected"]]))),
              "unknown_slr_selected": int(((out["slr_candidate"] < 0) & out["selected"]).sum()),
              "skin_support_known_faces": int(known_face.sum()), "skin_support_nnz": len(nodes),
              "sign_authority": False, "attachment_authority": False,
              "teacher_admission": False, "model_batch_bound": False}
    return out, report

def materialize(root, output_root):
    """Per-stage immutable receipt; rerun reuses verified output or fails closed.
    Concurrent workers can compute independently; final rename is atomic on POSIX
    local filesystems. No promise of atomic rename on cloud FUSE.
    """
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    require(not output_root.is_relative_to(root), "SURFACE_OUTPUT_INSIDE_NATIVE")
    require(os.environ.get("GITHUB_ACTIONS") != "true", "SURFACE_PRIVATE_WORKER_ONLY")
    r, hashes = native_inputs(root)
    key = hashlib.sha256(json.dumps({"schema":SCHEMA, "receipt":sha(root/"RECEIPT.json"),
             "inputs":hashes, "operator":sha(__file__)}, sort_keys=True).encode()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / key
    def verify():
        saved = json.loads((final/"REPORT.json").read_text())
        require(saved["cache_key"] == key and saved["input_sha256"] == hashes
                and saved["native_receipt_sha256"] == sha(root/"RECEIPT.json")
                and saved["output_sha256"] == sha(final/"SURFACE_EVIDENCE.npz")
                and saved["teacher_admission"] is False, "SURFACE_CACHE_DRIFT")
        return saved
    if final.exists():
        return verify(), True
    arrays, report = build(root)
    with tempfile.TemporaryDirectory(prefix=".surface-", dir=output_root) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        np.savez_compressed(stage/"SURFACE_EVIDENCE.npz", **arrays)
        report.update(cache_key=key, output_sha256=sha(stage/"SURFACE_EVIDENCE.npz"))
        (stage/"REPORT.json").write_text(json.dumps(report, sort_keys=True, indent=2))
        try:
            stage.rename(final)
        except OSError:
            if not final.is_dir():
                raise
            return verify(), True
    return verify(), False

def batch_from_gate(native_root, gate_path, output_root):
    """Process only previously receipt-verified scopes, independently per actor.
    Gate is an inventory snapshot, not an authority for truth promotion.
    A corrupt/missing actor cannot stop subsequent actors.
    """
    native_root, output_root = Path(native_root).resolve(), Path(output_root).resolve()
    require(not output_root.is_relative_to(native_root), "SURFACE_OUTPUT_INSIDE_NATIVE")
    require(os.environ.get("GITHUB_ACTIONS") != "true", "SURFACE_PRIVATE_WORKER_ONLY")
    gate_path = Path(gate_path)
    gate = json.loads(gate_path.read_text())
    rows = gate["rows"]
    scopes = [x["scope"] for x in rows]
    require(len(scopes) == len(set(scopes)), "SURFACE_GATE_DUPLICATE_SCOPE")
    results = []
    for row in rows:
        if row.get("receipt_valid") is not True:
            continue
        scope = row["scope"]
        try:
            require(isinstance(scope, str) and Path(scope).name == scope and
                    scope not in ("", ".", "..") and not scope.endswith(".partial"),
                    "SURFACE_GATE_SCOPE")
            actor = native_root/"actors"/scope
            require(actor.resolve().is_relative_to(native_root/"actors"), "SURFACE_GATE_ESCAPE")
            receipt = json.loads((actor/"RECEIPT.json").read_text())
            require(receipt["record_id"] == row["record_id"] and
                    receipt.get("variant") == row.get("variant"), "SURFACE_GATE_IDENTITY")
            report, reused = materialize(actor, output_root)
            results.append({"scope":scope, "state":"CANDIDATE_READY", "cache_key":report["cache_key"],
                            "output_sha256":report["output_sha256"], "reused":reused})
        except Exception as e:
            results.append({"scope":scope, "state":"HOLD", "reason":type(e).__name__+": "+str(e)})
    return {"schema":"BUSTED.NativeSurfaceBatch.v3", "gate_sha256":sha(gate_path),
            "attempted":len(results), "ready":sum(x["state"]=="CANDIDATE_READY" for x in results),
            "teacher_admission":0, "training_started":False, "rows":results}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("actor_dir", type=Path, help="Actor dir, or native run root with --gate")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--gate", type=Path, help="Existing native TRAINER_GATE.json snapshot")
    args = parser.parse_args()
    if args.gate:
        report = batch_from_gate(args.actor_dir, args.gate, args.output_root)
        print(json.dumps(report, indent=2))
    else:
        report, reused = materialize(args.actor_dir, args.output_root)
        print(json.dumps({"report":report, "reused":reused}, indent=2))

if __name__ == "__main__":
    main()
