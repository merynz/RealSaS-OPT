"""Native V8 loss calibration from actual per-term gradient reachability.

Measure weighted and raw gradient norms per owner, with equal actor
reduction within strata. No optimizer, gradient routing, automatic weights,
or quality/admission assertion. Norm shares describe magnitudes, NOT
contributions to the vector sum (cancellation requires separate measurement).
"""
from collections.abc import Mapping
from math import isfinite
from statistics import median


def summarize_native_gradient_audit_v1(report):
    if (not isinstance(report,Mapping)
            or report.get("schema")!="RSSvNext.ExactMaterialGradientReachability.v1"
            or report.get("full_trainable_tensor_coverage") is not True
            or not isinstance(report.get("terms"),Mapping) or not report["terms"]):
        raise ValueError("MATERIAL_CALIBRATION_EXACT_AUDIT_REQUIRED")
    owners={};terms={}
    for term,row in report["terms"].items():
        w=row["weight"]
        if type(w) not in (int,float) or not isfinite(w) or w<=0:
            raise ValueError("MATERIAL_CALIBRATION_WEIGHT_DOMAIN")
        by_owner={}
        for owner,data in row["owners"].items():
            norm=data["weighted_norm"]
            counts=[data[k] for k in ("disconnected","connected_zero","nonzero")]
            if (type(norm) not in (float,int) or not isfinite(norm) or norm<0
                    or any(type(v) is not int or v<0 for v in counts)
                    or (norm>0)!=(counts[2]>0)):
                raise ValueError("MATERIAL_CALIBRATION_GRADIENT_DOMAIN")
            state=("NONZERO" if counts[2] else "CONNECTED_ZERO" if counts[1] else "DISCONNECTED")
            by_owner[owner]=dict(state=state,weighted_norm=norm,raw_norm=norm/w)
            owners.setdefault(owner,{})[term]=by_owner[owner]
        terms[term]=dict(weight=w,loss=float(row["value"]),owners=by_owner)
    for owner,rows in owners.items():
        total=sum(r["weighted_norm"] for r in rows.values())
        if not isfinite(total):
            raise ValueError("MATERIAL_CALIBRATION_NORM_SUM")
        for r in rows.values():
            r["magnitude_share"]=r["weighted_norm"]/total if total>0 else None
    return dict(schema="RSSvNext.NativeGradientCalibration.v1",
        terms=terms,required_routes_connected=report["required_routes_connected"],
        route_failures=list(report["route_failures"]),
        magnitude_share_is_vector_contribution=False,optimizer_step_performed=False)


def aggregate_native_gradient_calibration_v1(expected_actors,rows):
    """Retain missing actor/term and zero/disconnected counts explicitly.

    expected_actors maps unique actor IDs to preregistered complexity strata.
    Each row is one actual per-actor summary at the same checkpoint/policy.
    Caller must bind that checkpoint and source provenance externally.
    No automatic inverse-norm weights: zero/detached terms need diagnosis,
    and owner tradeoffs cannot be solved by a single scalar norm target.
    """
    if (not isinstance(expected_actors,Mapping) or not expected_actors
            or any(type(a) is not str or not a or type(s) is not str or not s
                   for a,s in expected_actors.items())
            or not isinstance(rows,Mapping) or set(rows)-set(expected_actors)):
        raise ValueError("MATERIAL_CALIBRATION_ACTOR_DOMAIN")
    weights={};pairs=set()
    for row in rows.values():
        if row.get("schema")!="RSSvNext.NativeGradientCalibration.v1":
            raise ValueError("MATERIAL_CALIBRATION_SUMMARY_DOMAIN")
        for k,v in row["terms"].items():
            if k in weights and weights[k]!=v["weight"]:
                raise ValueError("MATERIAL_CALIBRATION_WEIGHT_DRIFT")
            weights[k]=v["weight"]
            pairs.update((k,o) for o in v["owners"])
    result=[]
    for stratum in sorted(set(expected_actors.values())):
        actors=[a for a,s in expected_actors.items() if s==stratum]
        for term,owner in sorted(pairs):
            counts=dict(unmeasured_actor=0,absent_term=0,absent_owner=0,
                disconnected=0,connected_zero=0,nonzero=0)
            norms=[];shares=[]
            for a in actors:
                if a not in rows:counts["unmeasured_actor"]+=1;continue
                item=rows[a]["terms"].get(term)
                if item is None:counts["absent_term"]+=1;continue
                r=item["owners"].get(owner)
                if r is None:counts["absent_owner"]+=1;continue
                counts[r["state"].lower()]+=1
                if r["state"]!="DISCONNECTED":norms.append(r["weighted_norm"])
                if r["magnitude_share"] is not None:shares.append(r["magnitude_share"])
            result.append(dict(stratum=stratum,term=term,owner=owner,actor_count=len(actors),
                weight=weights[term],**counts,
                median_connected_weighted_norm=median(norms) if norms else None,
                median_measured_magnitude_share=median(shares) if shares else None))
    return dict(schema="RSSvNext.NativeGradientCalibrationAggregate.v1",rows=result,
        expected_actor_count=len(expected_actors),measured_actor_count=len(rows),
        failed_route_actors=sorted(a for a,r in rows.items() if not r["required_routes_connected"]),
        unmeasured_actor_ids=sorted(set(expected_actors)-set(rows)),
        automatic_weight_update=False)
