from __future__ import annotations

"""Offline measured component census. No model slot or admission authority.

Explicit manifest rows: source_id, scope, native_receipt_sha256. Each scope
must identify a single actor directory below native_root. The complete
First97 manifest has 97 sources and 98 scopes. Missing evidence is HOLD,
never silently removed from the population. No source assets are committed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from .native_surface_scope_v4 import build,sha

SCHEMA="BUSTED.First97.ComponentScopeCensus.v1"


def _address(x):
    return (isinstance(x,str) and bool(x) and len(x)<=256
            and x not in (".","..") and all(c.isalnum() or c in "_.-" for c in x))


def _source_id(x):
    return isinstance(x,str) and 0<len(x)<=256 and all(c.isalnum() or c in "_.:-" for c in x)


def _digest(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def plan_manifest_v1(plan):
    """Use V4's exact protected + pending plan, no Drive scan.

    Pending receipts cannot be silently pinned from an unrelated actor.
    Their independently supplied source/scene locator is required.
    This is census identity, not rights or canonical qualification.
    """
    if (plan.get("expected_sources"),plan.get("expected_scopes"))!=(97,98):
        raise ValueError("FIRST97_PLAN_POPULATION")
    protected=plan["protected_receipts"]
    pending=plan["pending"]
    locators=plan["source_locators"]
    if not isinstance(protected,dict) or not isinstance(pending,list) or plan.get("blocked"):
        raise ValueError("FIRST97_PLAN_BLOCKED_OR_DOMAIN")
    rows=[]
    for scope,expected in list(protected.items())+[(r["scope"],None) for r in pending]:
        if not _address(scope):
            raise ValueError("FIRST97_PLAN_SCOPE")
        base=scope.split("__variant_")[0]
        variant=scope[len(base)+10:] if scope!=base else None
        source_id="legacy:"+base[len("legacy__"):] if base.startswith("legacy__") else base
        row=dict(source_id=source_id,scope=scope,native_receipt_sha256=expected,
                 expected_variant=variant)
        if expected is None:
            locator=locators.get(base)
            if not isinstance(locator,dict) or any(not _digest(locator.get(k)) for k in ("source_sha256","scene_sha256")):
                row["pending_identity_unavailable"]=True
            else:
                row.update({k:locator[k] for k in ("source_sha256","scene_sha256")})
        rows.append(row)
    return rows


def census_first97_v1(manifest,native_root,*,require_first97=True,scope_builder=build,output_root=None):
    if type(manifest) is not list or not manifest or type(require_first97) is not bool:
        raise ValueError("FIRST97_CENSUS_MANIFEST_DOMAIN")
    scope_ids=set()
    sources=set()
    for row in manifest:
        if (type(row) is not dict or not _source_id(row.get("source_id"))
            or not _address(row.get("scope"))
            or (row.get("native_receipt_sha256") is not None and not _digest(row["native_receipt_sha256"]))
            or row["scope"] in scope_ids):
            raise ValueError("FIRST97_CENSUS_MANIFEST_IDENTITY")
        sources.add(row["source_id"]);scope_ids.add(row["scope"])
    if require_first97 and (len(sources)!=97 or len(scope_ids)!=98):
        raise ValueError("FIRST97_CENSUS_EXACT_POPULATION")
    root=Path(native_root).resolve()
    rows=[]
    for item in manifest:
        scope=item["scope"]
        folder=root/scope
        try:
            if folder.is_symlink() or not folder.resolve().is_relative_to(root):
                raise ValueError("SCOPE_PATH")
            receipt=folder/"RECEIPT.json"
            if not receipt.is_file() or receipt.is_symlink():
                raise ValueError("NATIVE_RECEIPT_MISSING")
            measured_hash=sha(receipt)
            pinned=item.get("native_receipt_sha256")
            if pinned is not None and measured_hash!=pinned:
                raise ValueError("NATIVE_RECEIPT_DRIFT")
            if "expected_variant" in item or pinned is None:
                record=json.loads(receipt.read_text())
                if (record.get("record_id")!=item["source_id"]
                    or record.get("variant")!=item.get("expected_variant")
                    or record.get("manual_complete") is not True
                    or record.get("teacher_admission") is not False):
                    raise ValueError("NATIVE_RECEIPT_IDENTITY")
                if pinned is None and any(not _digest(item.get(k)) or record.get(k)!=item[k]
                                           for k in ("source_sha256","scene_sha256")):
                    raise ValueError("NATIVE_PENDING_IDENTITY_HOLD")
            arrays,report=scope_builder(folder)
            if (report.get("native_receipt_sha256")!=measured_hash
                or report.get("teacher_admission") is not False
                or report.get("signed_field_admission") is not False
                or report.get("scope_join_authority") is not False
                or report.get("model_batch_bound") is not False):
                raise ValueError("SCOPE_AUTHORITY_DRIFT")
            for name in ("selected_faces","native_shells","raw_edge_charts",
                         "exact_position_edge_charts","scope_candidates"):
                if type(report.get(name)) is not int or report[name]<1:
                    raise ValueError("SCOPE_COUNT_DOMAIN")
            row={**report,**item,"native_receipt_sha256":measured_hash,"state":"MEASURED_CANDIDATES"}
            if output_root is not None:
                import numpy as np
                import tempfile
                out=Path(output_root).resolve()
                if out.is_relative_to(root) or root.is_relative_to(out):
                    raise ValueError("CENSUS_OUTPUT_MUST_BE_SEPARATE")
                out.mkdir(parents=True,exist_ok=True)
                target=out/scope
                if target.is_symlink():
                    raise ValueError("CENSUS_OUTPUT_SYMLINK")
                if target.exists():
                    saved=json.loads((target/"REPORT.json").read_text())
                    if (saved.get("native_receipt_sha256")!=measured_hash
                        or saved.get("operator_sha256")!=sha(Path(__file__).with_name("native_surface_scope_v4.py"))
                        or saved.get("arrays_sha256")!=sha(target/"SCOPE_CANDIDATES.npz")):
                        raise ValueError("CENSUS_EXISTING_OUTPUT_DRIFT")
                    row["arrays_sha256"]=saved["arrays_sha256"]
                else:
                    with tempfile.TemporaryDirectory(prefix=".scope-",dir=out) as tmp:
                        stage=Path(tmp)/"result";stage.mkdir()
                        np.savez_compressed(stage/"SCOPE_CANDIDATES.npz",**arrays)
                        row["arrays_sha256"]=sha(stage/"SCOPE_CANDIDATES.npz")
                        (stage/"REPORT.json").write_text(json.dumps({**row,
                            "operator_sha256":sha(Path(__file__).with_name("native_surface_scope_v4.py"))},
                            sort_keys=True,allow_nan=False))
                        stage.rename(target)
            rows.append(row)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            rows.append({**item,"state":"HOLD","reason":str(exc)})
    measured=[r for r in rows if r["state"]=="MEASURED_CANDIDATES"]
    complete_sources={s for s in sources if all(r["state"]=="MEASURED_CANDIDATES"
                      for r in rows if r["source_id"]==s)}
    def stats(field):
        values=sorted(r[field] for r in measured)
        n=len(values)
        if not n:
            return None
        return dict(total=sum(values),minimum=values[0],
                    median=(values[(n-1)//2]+values[n//2])/2,
                    maximum=values[-1],over32=sum(v>32 for v in values),
                    over64=sum(v>64 for v in values))
    return dict(schema=SCHEMA,expected_sources=len(sources),expected_scopes=len(scope_ids),
        measured_sources=len(complete_sources),measured_scopes=len(measured),
        population_complete=len(measured)==len(scope_ids),
        states=dict(Counter(r["state"] for r in rows)),
        indexed_shells=stats("native_shells"),raw_edge_charts=stats("raw_edge_charts"),
        geometric_scope_candidates=stats("scope_candidates"),
        candidate_counts_are_slot_targets=False,
        architecture_capacity_qualified=False,teacher_admission=False,
        signed_field_admission=False,model_batch_bound=False,rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--plan")
    parser.add_argument("--scope-output-root")
    parser.add_argument("--native-root",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    source=args.manifest or args.plan
    payload=json.loads(Path(source).read_text())
    manifest=plan_manifest_v1(payload) if args.plan else payload
    report=census_first97_v1(manifest,args.native_root,output_root=args.scope_output_root)
    report["manifest_file_sha256"]=sha(source)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_name(out.name+".tmp")
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False))
    temporary.replace(out)


if __name__=="__main__":
    main()
