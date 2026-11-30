"""Private First97 frame, native rig and native surface numeric candidates.

Run alongside scope factory with separate output root. Independent families;
no source teacher, rights, canonical semantic frame or model admission.
"""
from __future__ import annotations
import argparse
import ast
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .first97_component_census_v1 import plan_manifest_v1
from .first97_scope_factory_v1 import _native_identity, _atomic_json, _json_digest
from .native_rig_teacher_materialization_v1 import (
    materialize_native_rig_targets_v1, display_frame_candidate_v1,
)
from .native_surface_teacher_materialization_v1 import materialize_native_surface_targets_v1
from .native_surface_scope_v4 import sha, need, load

SCHEMA="BUSTED.First97NativeTeacherFactory.v1"
FAMILIES=("frame","rig","surface")
OPERATORS=("first97_native_teacher_factory_v1.py","first97_scope_factory_v1.py",
           "first97_component_census_v1.py","native_rig_teacher_materialization_v1.py",
           "native_surface_teacher_materialization_v1.py","native_teacher_replay_v3.py",
           "native_surface_scope_v4.py")

def taxonomy_v1():
    # Read only literal constants from the pinned model taxonomy; no torch
    # import, no copied or independently invented role namespace.
    p=Path(__file__).resolve().parents[2]/"models/rss_vnext/busted_humanoid_taxonomy_v2.py"
    tree=ast.parse(p.read_text())
    values={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            name=n.targets[0].id
            if name in ("ROLE_NAMES_V2","ROLE_PARENTS_V2","SLR_ROLES_V2"):
                values[name]=ast.literal_eval(n.value)
    need(set(values)=={"ROLE_NAMES_V2","ROLE_PARENTS_V2","SLR_ROLES_V2"},
         "NATIVE_TEACHER_TAXONOMY")
    return values,sha(p)

def _verify_inputs(folder,receipt,names):
    for name in names:
        p=folder/name
        need(p.is_file() and not p.is_symlink() and sha(p)==receipt["files"].get(name),
             "NATIVE_TEACHER_INPUT_DRIFT:"+name)

def _frame(folder,receipt):
    g=load(folder/"NATIVE_GEOMETRY.npz")
    f=g["triangles"][np.isin(g["native_face_ids"],g["selected_face_ids"])]
    v=g["vertices_reference_yup"]
    t=g["source_to_reference"]; inv=g["reference_to_source"]
    need(t.shape==inv.shape==(4,4) and np.isfinite(t).all() and np.isfinite(inv).all()
         and np.allclose(t@inv,np.eye(4),atol=1e-8,rtol=0),"NATIVE_FRAME_INVERSE")
    original=g["vertices_gltf"]
    reconstructed=original@t[:3,:3].T+t[:3,3]
    need(original.shape==v.shape and np.allclose(reconstructed,v,atol=1e-8,rtol=1e-10),
         "NATIVE_FRAME_REFERENCE_REPLAY")
    frame=display_frame_candidate_v1(v,f,json.loads((folder/"CAMERAS.json").read_text()))
    return dict(schema="BUSTED.NativeFrameNumericReview.v1",frame=frame,
         native_receipt_sha256=sha(folder/"RECEIPT.json"),source_asset_sha256=receipt["source_sha256"],
         source_reference_max_abs=float(np.max(np.abs(reconstructed-v))),
         canonical_frame_sha256=_json_digest(frame["canonical_from_reference_yup"]),
         canonical_semantic_frame_admission=False,teacher_admission=False,model_batch_bound=False)

def _rig_presence(folder):
    addresses=json.loads((folder/"ADDRESS_TABLE.json").read_text())
    return any(a.get("skin") not in (None,-1) for a in addresses)

def run_v1(plan,native_root,output_root,*,max_dense_skin_pairs=32_000_000,
           families=FAMILIES):
    import os
    import tempfile
    need(os.environ.get("GITHUB_ACTIONS")!="true","NATIVE_TEACHER_PRIVATE_WORKER_ONLY")
    rows=plan_manifest_v1(plan)
    need(len(rows)==98 and len({x["source_id"] for x in rows})==97
         and len({x["scope"] for x in rows})==98,"NATIVE_TEACHER_EXACT_POPULATION")
    need(type(max_dense_skin_pairs) is int and max_dense_skin_pairs>0
         and bool(families) and len(set(families))==len(families)
         and set(families)<=set(FAMILIES),"NATIVE_TEACHER_POLICY")
    native=Path(native_root).resolve(); out=Path(output_root).resolve()
    need(not out.is_relative_to(native) and not native.is_relative_to(out),
         "NATIVE_TEACHER_SEPARATE_OUTPUT")
    out.mkdir(parents=True,exist_ok=True)
    tax,taxsha=taxonomy_v1()
    policy=dict(max_dense_skin_pairs=max_dense_skin_pairs,taxonomy_sha256=taxsha,
                operators={name:sha(Path(__file__).with_name(name)) for name in OPERATORS})
    results=[]
    def publish():
        summary=dict(schema=SCHEMA,expected_sources=97,expected_scopes=98,policy=policy,
            families=list(families),processed_scopes=len(results),
            states={family:dict(Counter(r["families"][family]["state"] for r in results))
                    for family in families},rows=results,teacher_admission=False,
            model_batch_bound=False,canonical_semantic_frame_admission=False)
        _atomic_json(out/"SUMMARY.json",summary)
        return summary
    for item in sorted(rows,key=lambda x:x["scope"]):
        scope=item["scope"]; folder=native/scope; row=dict(scope=scope,source_id=item["source_id"],families={})
        try:
            _native_identity(item,folder)
            receipt=json.loads((folder/"RECEIPT.json").read_text())
            identity=dict(native_receipt_sha256=sha(folder/"RECEIPT.json"),
                          source_asset_sha256=receipt["source_sha256"],policy=policy)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            row["families"]={family:dict(state="HOLD",reason=str(exc)) for family in families}
            results.append(row);publish();continue
        for family in families:
            print("NATIVE_TEACHER_STAGE",scope,family,flush=True)
            target=out/family/scope
            try:
                names={"frame":("NATIVE_GEOMETRY.npz","CAMERAS.json"),
                       "rig":("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json",
                              "CAMERAS.json","MECHANICAL_RECIPE.json","SOURCE_SCENE.json"),
                       "surface":("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json",
                                  "CAMERAS.json","MANUAL_FACE_POLICY.npz","SURFACE_FIELD.npz")}[family]
                _verify_inputs(folder,receipt,names)
                target.parent.mkdir(parents=True,exist_ok=True)
                need(not target.is_symlink(),"NATIVE_TEACHER_OUTPUT_SYMLINK")
                if target.exists():
                    r=json.loads((target/"FACTORY_RECEIPT.json").read_text())
                    need(r.get("identity")==identity and r.get("family")==family
                         and r.get("teacher_admission") is False,"NATIVE_TEACHER_EXISTING_IDENTITY_DRIFT")
                    expected=r.get("files",{})
                    required={"REPORT.json"}
                    if r.get("state")=="NUMERIC_CANDIDATE" and family!="frame":
                        required.add("NATIVE_RIG_TARGETS.npz" if family=="rig" else "NATIVE_SURFACE_TARGETS.npz")
                    need(set(expected)==required,"NATIVE_TEACHER_EXISTING_FILE_DOMAIN")
                    _verify_inputs(target,r,required)
                    row["families"][family]=dict(state=r["state"],reused=True)
                    continue
                with tempfile.TemporaryDirectory(prefix=".native-",dir=target.parent) as tmp:
                    stage=Path(tmp)/"result"
                    state="NUMERIC_CANDIDATE"
                    if family=="frame":
                        stage.mkdir();_atomic_json(stage/"REPORT.json",_frame(folder,receipt))
                    elif family=="rig":
                        if not _rig_presence(folder):
                            stage.mkdir();state="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE"
                            _atomic_json(stage/"REPORT.json",dict(reason=state,
                                source_asset_sha256=identity["source_asset_sha256"],
                                native_receipt_sha256=identity["native_receipt_sha256"],
                                teacher_admission=False,model_batch_bound=False))
                        else:
                            materialize_native_rig_targets_v1(folder,stage,
                                role_names=tax["ROLE_NAMES_V2"],role_parents=tax["ROLE_PARENTS_V2"])
                    else:
                        materialize_native_surface_targets_v1(folder,stage,
                            max_dense_skin_pairs=max_dense_skin_pairs)
                    report=json.loads((stage/"REPORT.json").read_text())
                    need(report.get("teacher_admission") is False and report.get("model_batch_bound") is False,
                         "NATIVE_TEACHER_AUTHORITY_DRIFT")
                    files={p.name:sha(p) for p in stage.iterdir() if p.is_file()}
                    _atomic_json(stage/"FACTORY_RECEIPT.json",dict(schema=SCHEMA,identity=identity,
                        family=family,state=state,files=files,teacher_admission=False))
                    stage.rename(target)
                    row["families"][family]=dict(state=state,
                        report_sha256=files["REPORT.json"],reused=False)
            except (OSError,ValueError,KeyError,TypeError,IndexError,MemoryError,np.linalg.LinAlgError) as exc:
                row["families"][family]=dict(state="HOLD",reason=str(exc))
        results.append(row);publish()
    return publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True);p.add_argument("--native-root",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=FAMILIES)
    p.add_argument("--max-dense-skin-pairs",type=int,default=32_000_000)
    a=p.parse_args()
    report=run_v1(json.loads(Path(a.plan).read_text()),a.native_root,a.output,
        max_dense_skin_pairs=a.max_dense_skin_pairs,families=tuple(a.families))
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True),flush=True)
if __name__=="__main__":
    main()
