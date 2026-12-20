"""Private historical weight restoration; no upload, optimizer resume or admission."""
import json
from hashlib import sha256
from pathlib import Path
import torch
from .factory_reference_layer_bank_v1 import digest_json
from .native_addressed_residual_v181 import NativeResidualCodecV181,require180
from .native_material_training_v1 import NATIVE_DUAL_MIRA_ACTIVE_PREFIXES
from .material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION

HISTORICAL_REPOSITORY="a2997124f462ac320672c1091ac19bb0dda70be5"
PLAN="220e9f712add42fe77c1b1517f770f59543974601327d3267ede52da2c4d29db"
RESULT_PINS={
    149:"fdec6ef52d3dc235794186a70f0d3d60945b9de60dface564bf97049c74f27d7",
    150:"97603dd4128f2a640cd55cb5bac67b791ae1a3c5f6617af44e296b03f6b9543c",
    151:"3c91e4486dc3f9c4cebfb8eb4f1b139dbd3b1fd015476373f6b5bcec903f104e",
    152:"f5941cf1e4461f1567d36b6a2f81f42f0953fbaa29ad6c6641cd818e54c0ea00",
    153:"40f4efe5f26469210dc2b89ba3773868a4dd8e62ad472ceae2e6942c2670e3d6",
    155:"9c96a45eb3b14341a3734104b027608a6bc4dae3b8a09b03ce86f01d7e33d4c7",
    156:"1275b45b3e5a993b324d5b9b3c12168d17d67720ed5281a1e292ea81dec454d1",
    159:"5800f6e1b71345e6456b2e1cfaba8f67773a7469e542b597544c3075ad64218c",
    161:"d8145a16db4aae6eb011b9877af5733c17406dd30b1ec400436c2de8c8245fd9",
    162:"b3f9bff40f2fdde5b5d319febfbbd5db8e1b0af736a763666ee0ab557bf78fbe",
    163:"f6f017d9a7f19bae349bd1daa6745c472139c3e0be6e9fbf9ecd224eea9357a6",
    164:"e2a2262df1d2ae57cf2fdd651b9acb2469415cbf0134fef366aa853f8120f5b8",
    177:"b20796eb427500e90891c2d1436ce094d73812cddf0323d36cf57aff96f81554",
    178:"f54553d665ec57a6de2cc51c3e968f53c596b291c55ed673ec5810e7dc428fb9",
    179:"94691db712d98bf374eab649b5b8ef87f8b51f4dfd25bd4534e8fb8bf923046b",
}
DENSITY_PINS={177:"384a82952f70903aedf255f43f6efe8e49585245817b3ac5d79c1bb1705c32bf",
              178:"ef867978c0706183c652d32e16d912c2afccc813754666d8e341f500f084b9b4",
              179:"01e8c0688e6d5caf7a1772b3f7a7be926aebb3a37902999af21293867602d512"}
BASE_PIN="d9ed680c6f178e14b71d03344f5a76e3f1409e3db387f4a9377be9fa94bac096"
V150_PROTOCOL_PIN="4acfe97dfa3812ebe6c6d1a06e480a08038d380f14e97dfc606d4b1a275dd1c9"
V150_PIN="320e0ae80aedcfe66af6d6485cde844fba6c22ec5aa08827669e8193588d1190"
V164_PIN="c443aa8e6733816c8aea9a364be7e1363d1757345c8b0e217222b042a41df201"
D="tessa.material_domain."
COUNT=D+"record_codec.base.count_head."
NEW=(COUNT+"residual.","axis.v155_latent_parent.","axis.v156_latent_mechanics.")
GEOM=tuple(D+k+"." for k in ("record_codec","record_coupler","articulation_code","articulation_decode"))
MIRA=NATIVE_DUAL_MIRA_ACTIVE_PREFIXES
SURF=D+"record_bind_relation.surface."
REL="axis.v155_latent_parent."
MECH="axis.v156_latent_mechanics."
SCHEMAS={150:"V150SharedGeometryOverlay",151:"V151ReadoutOverlay",152:"V152SharedRecoveryOverlay",
    153:"V153AxisReadoutOverlay",155:"V155LatentAddressRelationOverlay",156:"V156LatentMechanicsOverlay",
    159:"V159AllFitMotionGaugeOverlay",161:"V161BindChartIdentifiabilityOverlay",
    162:"V162AxisChartClosureOverlay",163:"V163OriginConstrainedClosureOverlay",
    164:"V164CardinalityClosureOverlay"}
OVERLAYS=tuple(SCHEMAS)


def _pin(path,digest,size=None):
    p=Path(path)
    require180(p.is_file() and (size is None or p.stat().st_size==size),"PRIVATE_CHECKPOINT_SIZE")
    h=sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    require180(h.hexdigest()==digest,"PRIVATE_CHECKPOINT_SHA")
    return p


def _load(path,rec):
    return torch.load(_pin(path,rec["sha256"],rec.get("bytes")),map_location="cpu",weights_only=True)


def _copy_exact(destination,values,expected):
    require180(set(values)==set(expected) and set(expected)<=set(destination),"PRIVATE_CHECKPOINT_KEYS")
    for k,v in values.items():
        p=destination[k]
        require180(isinstance(v,torch.Tensor) and v.shape==p.shape and v.dtype==p.dtype
            and (not v.is_floating_point() or bool(torch.isfinite(v).all())),"PRIVATE_CHECKPOINT_TENSOR:"+k)
    for k,v in values.items():destination[k].copy_(v.to(destination[k]))


def _validate_result_lineage(v,r,bindings):
    """V150's pinned RESULTS has no top-level source bindings.

    Its exact selected weight overlay carries the binding map and plan;
    restore_historical_native_v181 checks both before copying any V150
    tensor. Every other result must carry its own matching binding map.
    """
    require180(r.get("repository_commit")==HISTORICAL_REPOSITORY
        and not r.get("training_admission",False),"PRIVATE_RESULT_LINEAGE:"+str(v))
    if v==150:
        selected=r["selected_overlay"]
        require180(r["protocol_sha256"]==V150_PROTOCOL_PIN
            and selected["sha256"]==V150_PIN and selected["round"]==16
            and ("protocol_sha256" not in selected or selected["protocol_sha256"]==V150_PROTOCOL_PIN)
            and ("source_bindings" not in r or r["source_bindings"]==bindings),
            "PRIVATE_V150_HISTORICAL_RESULT")
        return V150_PROTOCOL_PIN
    require180(r.get("source_bindings")==bindings,"PRIVATE_RESULT_BINDINGS:"+str(v))
    return r.get("protocol_sha256")


@torch.no_grad()
def restore_historical_native_v181(model,*,result_files,checkpoint_files,expected_source_bindings):
    """All paths are private local files. Start from a fresh CPU V181 builder.

    Results are fixed to the executed V181 notebook's exact SHA256 lineage,
    including rejected V161/V162 *research* warm overlays. No old optimizer
    states/RNG restored. Failure invalidates the supplied model instance;
    discard it. Success still needs independent private replay.
    """
    require180(set(result_files)==set(checkpoint_files)==set(RESULT_PINS),"PRIVATE_LINEAGE_FILES")
    require180(model.tessa.material_domain.record_codec.revision==ADDRESS_ANCHORED_REVISION
        and all(p.device.type=="cpu" for p in model.parameters()),"PRIVATE_FRESH_CPU_OWNER")
    results={v:json.loads(_pin(result_files[v],RESULT_PINS[v]).read_text()) for v in RESULT_PINS}
    bindings=results[149]["source_bindings"]
    require180(bindings==expected_source_bindings and bool(bindings),"PRIVATE_SOURCE_BINDINGS")
    protocols={v:_validate_result_lineage(v,r,bindings) for v,r in results.items()}
    rec={149:results[149]["checkpoint"]}
    rec.update({v:results[v]["candidate_overlay" if v in (161,162) else "selected_overlay"] for v in OVERLAYS})
    require180(rec[149]["sha256"]==BASE_PIN and rec[149]["bytes"]==3002012486
        and rec[164]["sha256"]==V164_PIN,"PRIVATE_SELECTED_ROOTS")
    model.eval().requires_grad_(False)
    state=model.state_dict();params=dict(model.named_parameters())
    names=lambda prefixes:{n for n in params if n.startswith(prefixes)}
    expected={150:names(GEOM)-names(NEW),
        151:names((COUNT,D+"record_codec.base.xyz_head.",D+"record_codec.delta."))-names(NEW),
        152:names((COUNT+"residual.",)+MIRA),
        153:names(tuple("axis.factorized_native_graph."+k+"." for k in ("query","key","root"))),
        155:names(REL),156:names(REL),164:names((COUNT,D+"record_pointer.length."))}
    for v in (159,161,162,163):expected[v]=names((MECH,SURF)+MIRA)
    q=_load(checkpoint_files[149],rec[149])
    require180(q["schema"]=="BUSTED.V149SharedNativeCheckpoint.v1" and q["repository_commit"]==HISTORICAL_REPOSITORY
        and q["source_bindings"]==bindings and q["source_validation_plan_sha256"]==PLAN
        and q["protocol_sha256"]==rec[149]["protocol_sha256"] and q["round"]==16
        and q["steps"]==256 and not q["training_admission"],"PRIVATE_V149")
    _copy_exact(state,q["model"],set(state)-{n for n in state if n.startswith(NEW)})
    del q
    covered=set(state)-{n for n in state if n.startswith(NEW)}
    for v in OVERLAYS:
        q=_load(checkpoint_files[v],rec[v])
        require180(q["schema"]=="BUSTED."+SCHEMAS[v]+".v1"
            and q["protocol_sha256"]==(protocols[v] if v==150 else rec[v]["protocol_sha256"])
            and q["source_bindings"]==bindings and q["source_validation_plan_sha256"]==PLAN
            and not q.get("training_admission",False)
            and set(q["parameter_names"])==expected[v],"PRIVATE_OVERLAY:"+str(v))
        if v==150:require180(q["parent_checkpoint_sha256"]==rec[149]["sha256"]
            and q["round"]==rec[150]["round"],"PRIVATE_V150_PARENT")
        else:require180(q["parent_checkpoint"]==rec[149],"PRIVATE_OVERLAY_PARENT")
        if v==163:
            require180(all(torch.equal(q["model_delta"][k],params[k].cpu())
                           for k in names((SURF,)+MIRA)),"PRIVATE_V163_FROZEN")
        _copy_exact(params,q["model_delta"],expected[v]);covered|=expected[v]
        del q
    require180(covered==set(state),"PRIVATE_UNINITIALIZED_STATE")
    density={}
    for v,key in ((177,"ACTION"),(178,"COORD"),(179,"SPHERE")):
        r=results[v]
        require180(r["codec_checkpoint_sha256"]==DENSITY_PINS[v],"PRIVATE_DENSITY_SELECTION")
        q=_load(checkpoint_files[v],dict(sha256=DENSITY_PINS[v]))
        require180(q["protocol_sha256"]==r["protocol_sha256"] and q["production_admission"] is False
            and tuple(q["fit_actors"])==tuple(results[177]["codec_fit_actors"])
            and tuple(q["held_actors"])==tuple(results[177]["codec_held_actors"]),"PRIVATE_DENSITY_LINEAGE")
        if v>=178:require180(q["surface_sha256"]==DENSITY_PINS[177],"PRIVATE_DENSITY_SURFACE")
        if v==179:require180(q["axis_sha256"]==DENSITY_PINS[178],"PRIVATE_DENSITY_AXIS")
        density[v]=q["states"][key]
        if v==178:origin=(q["origin_mean"],q["origin_std"])
        del q
    s,a,m=(density[v] for v in (177,178,179))
    codec=NativeResidualCodecV181(surface_mean=s["mean"],surface_std=s["std"],
        axis_mean=a["mean"],axis_std=a["std"],skin_mean=m["mean"],skin_std=m["std"],
        origin_mean=origin[0],origin_std=origin[1])
    for mod,weights in ((codec.surface,s),(codec.axis,a),(codec.mira,m)):
        _copy_exact(mod.state_dict(),weights,set(mod.state_dict()))
    codec.eval().requires_grad_(False);codec.check_normalization()
    receipt=dict(schema="BUSTED.NativeHistoricalRestoration.v1",historical_repository=HISTORICAL_REPOSITORY,
        checkpoint_sha256={**{str(v):r["sha256"] for v,r in rec.items()},
                           **{str(v):p for v,p in DENSITY_PINS.items()}},result_sha256={str(v):p for v,p in RESULT_PINS.items()},
        source_bindings_sha256=digest_json(bindings),optimizer_restored=False,
        training_admission=False,production_admission=False,private_free_replay_required=True)
    return codec,{**receipt,"receipt_sha256":digest_json(receipt)}
