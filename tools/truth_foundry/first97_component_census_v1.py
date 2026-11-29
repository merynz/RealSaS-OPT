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
            and x not in (".","..") and all(c.isalnum() or c in "_-" for c in x))


def _digest(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def census_first97_v1(manifest,native_root,*,require_first97=True,scope_builder=build):
    if type(manifest) is not list or not manifest or type(require_first97) is not bool:
        raise ValueError("FIRST97_CENSUS_MANIFEST_DOMAIN")
    scope_ids=set()
    sources=set()
    for row in manifest:
        if (type(row) is not dict or not _address(row.get("source_id"))
            or not _address(row.get("scope"))
            or not _digest(row.get("native_receipt_sha256"))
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
            if sha(receipt)!=item["native_receipt_sha256"]:
                raise ValueError("NATIVE_RECEIPT_DRIFT")
            arrays,report=scope_builder(folder)
            if (report.get("native_receipt_sha256")!=item["native_receipt_sha256"]
                or report.get("teacher_admission") is not False
                or report.get("signed_field_admission") is not False
                or report.get("scope_join_authority") is not False
                or report.get("model_batch_bound") is not False):
                raise ValueError("SCOPE_AUTHORITY_DRIFT")
            for name in ("selected_faces","native_shells","raw_edge_charts",
                         "exact_position_edge_charts","scope_candidates"):
                if type(report.get(name)) is not int or report[name]<1:
                    raise ValueError("SCOPE_COUNT_DOMAIN")
            rows.append({**item,"state":"MEASURED_CANDIDATES",**report})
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
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--native-root",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    manifest=json.loads(Path(args.manifest).read_text())
    report=census_first97_v1(manifest,args.native_root)
    report["manifest_file_sha256"]=sha(args.manifest)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_name(out.name+".tmp")
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False))
    temporary.replace(out)


if __name__=="__main__":
    main()
