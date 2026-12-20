"""Private CPU serial replay court for the historical V181 candidate.

No workflow upload, registry write, optimizer step, new actor admission or
source lookup from the decoder. Inputs must be the exact reviewed sources
reconstructed in the private notebook lane; a failed row stays visible.
"""
from pathlib import Path
from hashlib import sha256
import json
import math
import numpy as np
import torch
from models.rss_vnext.native_addressed_checkpoint_v181 import restore_historical_native_v181,_pin
from models.rss_vnext.native_addressed_codec_v181 import (
    encode_native_addressed_packet_v181,decode_native_addressed_base_v181,
    decode_native_addressed_packet_v181,save_native_addressed_packet_v181,read_native_addressed_packet_v181)
from models.rss_vnext.native_addressed_residual_v181 import require180
from models.rss_vnext.native_addressed_training_v181 import _lbs,_trs
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
from models.rss_vnext.native_indexed_authored_pose_v1 import native_reference_relative_trs_v1
from models.rss_vnext.native_dual_latent_sensitivity_v1 import skin_comparison_v1
from models.rss_vnext.native_material_training_v1 import _execute_projected_native_trs_bound_v1
from models.rss_vnext.native_dual_coupled_stationary_v1 import _frozen_pin
from models.rss_vnext.native_execution_v1 import native_execution_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8
from .native_projected_train_pilot_v1 import (verify_native_projected_pilot_actor_v1,
    validate_native_combined_pilot_plan_v134)
from models.rss_vnext.native_addressed_checkpoint_v181 import PLAN
from .native_addressed_supervision_v181 import native_addressed_source_inventory_v181

V181_RESULT_PIN="80484b9ec0d9f101f30eca16abc021446c5b5a55ae0aa5472d5057e07d5dc894"

def _rmse(e):return float(e.double().square().sum(-1).mean().sqrt())


@torch.no_grad()
def private_actor_replay_v181(model,codec,case,*,path,limits):
    source=case["source_invocation"];actor=case["actor"]
    # The original F16 was independently registered under the historical
    # source config, not the combined native owner config. Repeat that exact
    # plan/binder path; do not rehash the source profile to fit the new model.
    validate_native_combined_pilot_plan_v134(model.cfg,source_manifest=case["source_manifest"],
        plan=case["combined_plan"],expected_plan_sha256=PLAN)
    bound,audit=verify_native_projected_pilot_actor_v1(case["source_config"],
        manifest=case["source_manifest"],expected_plan_sha256=case["combined_plan"]["source_plan_sha256"],
        actor=actor,source_invocation=source,axis3_review=None,**case["source_evidence"])
    require180(audit["passed"] and bound["binding_sha256"]==case["expected_projected_binding_sha256"],"PRIVATE_ACTOR_BINDING")
    bound["sequence"].validate(model.cfg.axis_config())
    review=prepare_factory_axis3_review_candidate_v8(config=model.cfg,bound=bound,actor=actor,**case["axis3_review"])
    require180(review["review_sha256"]==case["combined_plan"]["axis3_review_pins"][actor],"PRIVATE_AXIS3_REVIEW")
    bound=dict(bound,axis3_review_candidate=review)
    pin_before=_frozen_pin(model)
    inventory=native_addressed_source_inventory_v181(model.cfg,bound,source_profile=source["profile"])
    require180(not inventory["candidate_capacity_holds"],"PRIVATE_ACTOR_CAPACITY")
    gt=bound["targets"]
    with native_execution_v1("compact"):
        diagnostic=_execute_projected_native_trs_bound_v1(model,source,bound,
            stationary_capture=True,post_graph_role_v81=True,parent_margin_v94=True)
        require180(_frozen_pin(model)==pin_before,"PRIVATE_NATIVE_OWNER_DRIFT")
        payload,ext,pins=encode_native_addressed_packet_v181(model,codec,diagnostic,
            dict(parents=gt["parents"],bind_xyz=gt["bind_xyz"],bind_parameters=gt["bind_parameters"],
                pose=gt["reference_pose"],skin=bound["skin"]),limits=limits)
        # Evaluation-only addresses retained outside the packet.
        flat=diagnostic["native_record_targets"].raw_vertex_ids
        order=list(decode_native_addressed_base_v181(model,payload,**limits)["core"]["material_order"])
        pin=save_native_addressed_packet_v181(path,payload,ext,pins=pins)
        del diagnostic,payload,ext
        payload,ext=read_native_addressed_packet_v181(path,expected_sha256=pin,expected_pins=pins,device="cpu")
        d=decode_native_addressed_packet_v181(model,codec,payload,ext,expected_pins=pins,limits=limits)
    # Independent evaluator only. Nothing below is passed to packet decode.
    ref=gt["reference_xyz"][flat];target_skin=bound["skin"][flat][:,order]
    raw_rows=np.asarray(bound["source_verified"]["actor_domain"]["native_vertex_rows"])[flat.cpu().numpy()]
    ref_pose={k:v[order] for k,v in _trs(gt["reference_pose"]).items()}
    inputs=source["objective_inputs"];rec=inputs["record"];a=bound["projection"]["arrays"]
    held=tuple(inputs["holdout_state_ids"]);fit=tuple(inputs["fit_state_ids"])
    require180(bool(fit) and bool(held) and not set(fit)&set(held)
        and set(fit)|set(held)==set(rec.motion_state_ids),"PRIVATE_COMPLETE_MOTION_SPLIT")
    out=dict(geometry_rmse=_rmse(d["xyz"]-ref),bind_rmse=_rmse(d["bind"].xyz-gt["bind_xyz"][flat]),
        reference_replay_rmse=_rmse(d["reference_replay"]-ref),skin=skin_comparison_v1(d["skin"],target_skin),
        packet_sha256=pin,inventory=inventory)
    def deg(x):
        t=x.double()[d["faces"]]
        return int((torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1).norm(dim=-1)<=1e-10).sum())
    out["new_degenerate_faces"]=max(0,deg(d["xyz"])-deg(ref))
    for part,ids in (("fit",fit),("held",held)):
        rows=[]
        for start in range(0,len(ids),8):
            chunk=ids[start:start+8];ix=[rec.state_ids.index(k) for k in chunk]
            cmd={k:torch.from_numpy(np.array(a[k][ix],copy=True)).to(d["xyz"])[:,order] for k in ref_pose}
            p=native_reference_relative_trs_v1(_trs(d["pose"]),ref_pose,cmd)
            mats=native_local_trs_skin_matrices_v1(d["parents"],**p,inverse_bind=d["inverse"])
            pred=_lbs(d["bind"].xyz,d["skin"],mats,d["pose"]["output_origin_offset"])
            truth=torch.from_numpy(np.array(a["posed_xyz"][ix][:,raw_rows],copy=True)).to(pred)
            rows.extend(dict(state_id=k,rmse=_rmse(pred[i]-truth[i])) for i,k in enumerate(chunk))
        out.update({part+"_executed":len(rows),part+"_rows":rows,
            part+"_mean_rmse":sum(r["rmse"] for r in rows)/len(rows),part+"_worst_rmse":max(r["rmse"] for r in rows)})
    return out


def compare_private_actor_v181(measured,historical):
    """Conservative proposed migration envelopes, not new scientific gates."""
    fail=[]
    for k in ("geometry_rmse","bind_rmse","reference_replay_rmse","fit_mean_rmse","fit_worst_rmse","held_mean_rmse","held_worst_rmse"):
        val=measured[k];limit=1.10*historical[k]+5e-5
        if not math.isfinite(val) or val>limit:fail.append(dict(metric=k,value=val,limit=limit))
    for part in ("fit","held"):
        if measured[part+"_executed"]!=historical[part+"_executed"] or {
            r["state_id"] for r in measured[part+"_rows"]}!={r["state_id"] for r in historical[part+"_rows"]}:
            fail.append(dict(metric=part+"_coverage"))
    for k in ("mean_tv","max_tv"):
        if measured["skin"][k]>1.10*historical["skin"][k]+5e-5:fail.append(dict(metric="skin_"+k))
    if measured["skin"]["support_exact_rows"]!=historical["skin"]["support_exact_rows"]:
        fail.append(dict(metric="exact_skin_support"))
    if measured["new_degenerate_faces"]>historical["new_degenerate_faces"]:
        fail.append(dict(metric="new_degenerate_faces"))
    return fail


def run_private_replay_v181(model,*,result_files,checkpoint_files,v181_result_file,case_factory,output_dir,limits):
    """case_factory(actor) reconstructs original private reviewed invocation.

    One actor at a time. Persist each report; never omit a failed or unavailable
    row. Output is private unqualified migration evidence, not a platform release.
    """
    historical=json.loads(_pin(v181_result_file,V181_RESULT_PIN).read_text())
    bindings=historical["source_bindings"]
    codec,restoration=restore_historical_native_v181(model,result_files=result_files,
        checkpoint_files=checkpoint_files,expected_source_bindings=bindings)
    directory=Path(output_dir);directory.mkdir(parents=True,exist_ok=False)
    (directory/"RESTORATION.json").write_text(json.dumps(restoration,indent=2))
    rows={}
    for i,actor in enumerate(historical["cohort"]):
        try:
            case=case_factory(actor)
            # Source binding check is against fixed historic evidence.
            require180(case["actor"]==actor and case["expected_projected_binding_sha256"]==bindings[actor],"PRIVATE_HISTORICAL_BINDING")
            m=private_actor_replay_v181(model,codec,case,path=directory/f"actor_{i:02}.safetensors",limits=limits)
            fails=compare_private_actor_v181(m,historical["actors"][actor]["arms"]["A_ANCHORED_CLEAN"]["metrics"])
            rows[actor]=dict(status="HOLD" if fails else "MATCH_PROPOSED_ENVELOPE",metrics=m,failures=fails)
        except Exception as exc:
            rows[actor]=dict(status="HOLD",error=type(exc).__name__+":"+str(exc)[:1000])
        (directory/f"actor_{i:02}.json").write_text(json.dumps(rows[actor],indent=2))
    r=dict(schema="BUSTED.NativePrivateMigrationReplay.v1",restoration=restoration,
        historical_result_sha256=V181_RESULT_PIN,rows=rows,
        all_rows_match_proposed_envelope=len(rows)==len(bindings) and all(x["status"]=="MATCH_PROPOSED_ENVELOPE" for x in rows.values()),
        independent_actor_validation=False,training_admission=False,production_admission=False)
    r["receipt_sha256"]=digest_json(r)
    (directory/"RESULTS.json").write_text(json.dumps(r,indent=2))
    return r
