"""Source-only role-connected support candidates; not AXIS PART authority.

The native hierarchy and sparse joint mass are independent of surface shells.
Same-role connected nodes are grouped only as a diagnostic proposal; explicit
manual PART review may split/merge them later. No role or attachment is invented.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .source_surface_v3 import load_npz, materialize as surface_materialize, require, sha

SCHEMA = "BUSTED.NativeMechanicalSupport.v3"


def role_groups(recipe, node_ids, parent_ids):
    require(node_ids.ndim == 1 and node_ids.shape == parent_ids.shape
            and node_ids.dtype.kind in "iu" and parent_ids.dtype.kind in "iu"
            and len(set(node_ids.tolist())) == len(node_ids), "MECH_NATIVE_GRAPH")
    parent = dict(zip(node_ids.tolist(), parent_ids.tolist()))
    for node in parent:
        seen = set()
        p = node
        while p != -1:
            require(p in parent and p not in seen, "MECH_NATIVE_PARENT_GRAPH")
            seen.add(p)
            p = parent[p]
    by_node = {}
    for row in recipe["joint_decisions"]:
        j = row["node"]
        require(type(j) is int and j in parent and j not in by_node
                and row["parent"] == parent[j] and row["teacher_mask"] is False,
                "MECH_JOINT_DECISION_ADDRESS")
        by_node[j] = row
    labels = {}
    for j, row in by_node.items():
        state, role = row["state"], row["role_candidate"]
        if state in ("BODY_CANDIDATE", "AUX_CANDIDATE") and isinstance(role, str) and role.strip():
            labels[j] = (state, role)
    root_by_node = {}
    for j, label in labels.items():
        p = j
        while labels.get(parent[p]) == label:
            p = parent[p]
        root_by_node[j] = p
    groups = {}
    for j, p in sorted(root_by_node.items()):
        groups.setdefault(p, []).append(j)
    return root_by_node, [{"root_node":p,"native_joint_nodes":js,
                           "state":labels[p][0],"role_candidate":labels[p][1]}
                          for p, js in sorted(groups.items())]


def project_support(surface, root_by_node, groups):
    face = surface["native_face_ids"]
    n = len(face)
    known = surface["skin_support_known"]
    ptr = surface["skin_support_indptr"]
    nodes = surface["skin_support_node"]
    mass = surface["skin_support_mass"]
    require(face.ndim == 1 and face.dtype.kind in "iu" and len(np.unique(face)) == n
            and known.shape == (n,) and known.dtype == np.bool_
            and ptr.shape == (n+1,) and ptr.dtype.kind in "iu" and ptr[0] == 0
            and (ptr[1:] >= ptr[:-1]).all() and ptr[-1] == len(nodes) == len(mass)
            and nodes.ndim == mass.ndim == 1 and nodes.dtype.kind in "iu"
            and np.isfinite(mass).all() and (mass > 0).all(), "MECH_SUPPORT_CSR")
    require(set(root_by_node.values()) == {g["root_node"] for g in groups}, "MECH_GROUP_ROOTS")
    out_ptr, out_root, out_mass = [0], [], []
    residual = np.zeros(n, np.float64)
    for f in range(n):
        start, end = int(ptr[f]), int(ptr[f+1])
        require((end > start) == bool(known[f]), "MECH_UNKNOWN_SUPPORT")
        require(len(np.unique(nodes[start:end])) == end-start, "MECH_DUPLICATE_JOINT")
        if known[f]:
            require(np.isclose(mass[start:end].sum(),1.,atol=1e-6,rtol=0), "MECH_INPUT_SIMPLEX")
            d = {}
            for j,w in zip(nodes[start:end],mass[start:end]):
                root = root_by_node.get(int(j))
                if root is None:
                    residual[f] += float(w)
                else:
                    d[root] = d.get(root,0.)+float(w)
            for root in sorted(d):
                out_root.append(root)
                out_mass.append(d[root])
        out_ptr.append(len(out_root))
    return {"native_face_ids":face.copy(),"support_known":known.copy(),
            "group_indptr":np.array(out_ptr,np.int64),"group_root_node":np.array(out_root,np.int64),
            "group_mass":np.array(out_mass,np.float64),"unclassified_mass":residual,
            "teacher_mask":np.zeros(n,bool)}


def materialize(root, surface_cache, output_root):
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    require(os.environ.get("GITHUB_ACTIONS") != "true", "MECH_PRIVATE_WORKER_ONLY")
    require(not output_root.is_relative_to(root), "MECH_OUTPUT_INSIDE_NATIVE")
    sr, _ = surface_materialize(root, surface_cache)
    source = root/"MECHANICAL_RECIPE.json"
    receipt = json.loads((root/"RECEIPT.json").read_text())
    require(source.resolve().is_relative_to(root) and sha(source) == receipt["files"].get(source.name),
            "MECH_RECIPE_HASH")
    surface_path = Path(surface_cache)/sr["cache_key"]/"SURFACE_EVIDENCE.npz"
    deps = {"surface_sha256":sr["output_sha256"],"geometry_sha256":sr["input_sha256"]["NATIVE_GEOMETRY.npz"],
            "recipe_sha256":sha(source),"native_receipt_sha256":sr["native_receipt_sha256"],
            "operator_sha256":sha(__file__)}
    key = hashlib.sha256(json.dumps({"schema":SCHEMA,"dependencies":deps},sort_keys=True).encode()).hexdigest()
    final = output_root/key
    def verify():
        saved = json.loads((final/"REPORT.json").read_text())
        require(saved["schema"] == SCHEMA and saved["key"] == key and saved["dependencies"] == deps
                and saved["output_sha256"] == sha(final/"MECHANICAL_SUPPORT.npz")
                and saved["groups_sha256"] == sha(final/"GROUPS.json")
                and saved["teacher_admission"] is False and saved["part_authority"] is False,
                "MECH_CACHE_DRIFT")
        return saved
    if final.exists():
        return verify(), True
    g = load_npz(root/"NATIVE_GEOMETRY.npz")
    roots, groups = role_groups(json.loads(source.read_text()),g["native_node_ids"],g["native_parent_ids"])
    arrays = project_support(load_npz(surface_path),roots,groups)
    output_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mechanics-",dir=output_root) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        np.savez_compressed(stage/"MECHANICAL_SUPPORT.npz",**arrays)
        (stage/"GROUPS.json").write_text(json.dumps(groups,sort_keys=True,indent=2))
        report = {"schema":SCHEMA,"key":key,"dependencies":deps,
                  "output_sha256":sha(stage/"MECHANICAL_SUPPORT.npz"),"groups_sha256":sha(stage/"GROUPS.json"),
                  "groups":len(groups),"aux_groups":sum(g["state"]=="AUX_CANDIDATE" for g in groups),
                  "faces":len(arrays["native_face_ids"]),"known_faces":int(arrays["support_known"].sum()),
                  "group_relations":len(arrays["group_mass"]),"residual_faces":int((arrays["unclassified_mass"]>0).sum()),
                  "teacher_admission":False,"part_authority":False,"attachment_authority":False}
        (stage/"REPORT.json").write_text(json.dumps(report,sort_keys=True,indent=2))
        try:
            stage.rename(final)
        except OSError:
            if not final.is_dir():
                raise
            return verify(), True
    return verify(), False


def batch_from_gate(native_root, gate, surface_cache, output_root):
    from .source_surface_v3 import batch_from_gate as surface_batch
    native_root, output_root = Path(native_root).resolve(), Path(output_root).resolve()
    require(not output_root.is_relative_to(native_root), "MECH_OUTPUT_INSIDE_NATIVE")
    inventory = surface_batch(native_root, gate, surface_cache)
    rows = []
    for row in inventory["rows"]:
        if row["state"] != "CANDIDATE_READY":
            rows.append({"scope":row["scope"],"state":"SURFACE_HOLD","reason":row["reason"]})
            continue
        try:
            actor = native_root/"actors"/row["scope"]
            report, reused = materialize(actor,surface_cache,output_root)
            require(report["dependencies"]["surface_sha256"] == row["output_sha256"],
                    "MECH_SURFACE_BATCH_DRIFT")
            rows.append({"scope":row["scope"],"state":"MECHANICAL_CANDIDATE_READY",
                         "key":report["key"],"output_sha256":report["output_sha256"],
                         "reused":reused,"groups":report["groups"],"aux_groups":report["aux_groups"]})
        except Exception as e:
            rows.append({"scope":row["scope"],"state":"MECHANICAL_HOLD",
                         "reason":type(e).__name__+": "+str(e)})
    return {"schema":"BUSTED.NativeMechanicalBatch.v3","gate_sha256":inventory["gate_sha256"],
            "attempted":len(rows),"surface_ready":inventory["ready"],
            "mechanical_ready":sum(r["state"]=="MECHANICAL_CANDIDATE_READY" for r in rows),
            "teacher_admission":0,"training_started":False,"rows":rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("actor_dir",type=Path,help="Actor directory, or native run root with --gate")
    p.add_argument("surface_cache",type=Path)
    p.add_argument("output_root",type=Path)
    p.add_argument("--gate",type=Path)
    a=p.parse_args()
    if a.gate:
        print(json.dumps(batch_from_gate(a.actor_dir,a.gate,a.surface_cache,a.output_root),indent=2))
    else:
        report,reused=materialize(a.actor_dir,a.surface_cache,a.output_root)
        print(json.dumps({"report":report,"reused":reused},indent=2))

if __name__ == "__main__":
    main()
