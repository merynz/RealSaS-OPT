"""Factory consumer audit for the V181 native addressed candidate.

Only the existing projected bound source is re-read. This is an inventory
and capacity court, not independent F07/F16 review, acceptance or inference.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_record_address_v1 import native_material_record_targets_v1
from models.rss_vnext.material_record_structure_packet_v181 import encode_native_structure_v181

def native_addressed_source_inventory_v181(config,bound,*,source_profile=None):
    """Read already verified projected data; leave optional unknowns unknown."""
    t=bound["targets"];w=bound["skin"]
    ch=bound["channels"];v=bound["source_verified"]
    n,j=w.shape
    if (t["reference_xyz"].shape!=(n,3) or t["bind_xyz"].shape!=(n,3) or
        t["bind_parameters"].shape!=(j,15) or len(t["parents"])!=j or
        not bool(torch.isfinite(w).all()) or bool((w<0).any()) or
        not torch.allclose(w.sum(-1),torch.ones_like(w[:,0]),atol=1e-6,rtol=0)):
        raise ValueError("FACTORY_V181_NATIVE_SOURCE_DOMAIN")
    # Native policy is model-versioned, not immutable source truth.
    rec=native_material_record_targets_v1(t["reference_xyz"],v["w"].faces,
        policy=config.material_record_policy_v1())
    k=(w>0).sum(-1)
    omitted=(w.double().sum(-1)-w.double().topk(min(4,j),dim=-1).values.sum(-1)).clamp_min(0)
    hold=[]
    if not 4<=j<=512:hold.append("JOINT_COUNT")
    if bool((k>4).any()):hold.append("SUPPORT_GT_K4")
    try:
        wire=encode_native_structure_v181(rec.record_cells,rec.counts,rec.face_addresses)
        structure=dict(status="EXACT_TYPED_STRUCTURE",lanes={q:{a:x[a] for a in ("rows","width","sha256")} for q,x in wire.items()})
    except ValueError as exc:
        hold.append("STRUCTURAL_FIELD_CAPACITY")
        structure=dict(status="HOLD",reason=str(exc))
    role=np.asarray(ch["role_known"])
    if role.shape!=(j,) or role.dtype!=np.bool_:
        raise ValueError("FACTORY_V181_ROLE_MASK_DOMAIN")
    ctrl=ch["parent_control_arrays"]
    control=None if not ctrl else int(np.asarray(ctrl["control_candidate_mask"]).sum())
    att=ch["attachment_address_candidate"]
    # Presence means verified sidecar exists; not a proof of positive semantic
    # supervision at every address nor of independent executable behavior.
    channels=dict(body_role_known=int(role.sum()),body_role_unknown=int(j-role.sum()),
        parent_control_known=control,attachment_candidate_present=bool(att),
        attachment_candidate_pairs=None if not att else len(att["held_carrier_action"]),
        appearance_binding_present=v.get("appearance_evidence") is not None,
        slr_role_binding_present=v.get("slr_binding") is not None,
        slr_instance_binding_present=v.get("instance_binding") is not None,
        attachment_world_trial_targets_transported=ch["source_world_trial_targets_transported"])
    # A verified sidecar with no positive mask does not supervise a loss;
    # typed diffuse is not base color. Public callers rehash the source profile.
    states=None
    if source_profile is not None:
        states={k:{a:v[a] for a in ("state","count") if a in v}
                for k,v in source_profile["channels"].items()}
    report=dict(schema="BUSTED.FactoryNativeAddressedSupervisionInventory.v1",
        projected_binding_sha256=bound["binding_sha256"],vertices=n,joints=j,
        records=len(rec.counts),faces=len(rec.face_addresses),structure=structure,channels=channels,
        source_profile_channels=states,
        source_profile_sha256=None if source_profile is None else digest_json(source_profile),
        source_split=None if source_profile is None else source_profile["source_purpose"]["split"],
        source_max_active_support=int(k.max()),source_rows_gt_k4=int((k>4).sum()),
        source_top4_omitted_mass_mean=float(omitted.mean()),source_top4_omitted_mass_max=float(omitted.max()),
        candidate_capacity_holds=hold,
        source_full_skin_preserved=True,teacher_admission=False,training_admission=False,
        independent_reference_review_required=True,independent_f16_review_required=True)
    return {**report,"inventory_sha256":digest_json(report)}

def audit_factory_native_addressed_supervision_v181(*,config,source_invocation,
        projection_review_bytes,expected_projection_review_byte_sha256,expected_projected_binding_sha256):
    """Public entry: repeat the actual F16 projection binder; a report only."""
    from .native_factory_objective_v8 import prepare_factory_projected_native_trs_candidate_v8
    bound=prepare_factory_projected_native_trs_candidate_v8(config=config,
        source_invocation=source_invocation,projection_review_bytes=projection_review_bytes,
        expected_projection_review_byte_sha256=expected_projection_review_byte_sha256)
    if bound["binding_sha256"]!=expected_projected_binding_sha256:
        raise ValueError("FACTORY_V181_PROJECTED_BINDING_DRIFT")
    return native_addressed_source_inventory_v181(config,bound,source_profile=source_invocation["profile"])

def materialize_factory_native_addressed_candidate_v181(model,codec,*,source_invocation,
        projection_review_bytes,expected_projection_review_byte_sha256,
        expected_projected_binding_sha256,limits,axis3_review=None):
    """Convert a re-bound F16 source to candidate D/Z; never write the registry.

    Uses the existing frozen CPU stationary capture gate, not a second source
    decoder. The inventory rejects reduced K4 or out-of-chart structure.
    """
    from .native_factory_objective_v8 import prepare_factory_projected_native_trs_candidate_v8
    from models.rss_vnext.native_material_training_v1 import native_material_projected_trs_diagnostic_objective_v1
    from models.rss_vnext.native_addressed_codec_v181 import encode_native_addressed_packet_v181
    bound=prepare_factory_projected_native_trs_candidate_v8(config=model.cfg,
        source_invocation=source_invocation,projection_review_bytes=projection_review_bytes,
        expected_projection_review_byte_sha256=expected_projection_review_byte_sha256)
    if bound["binding_sha256"]!=expected_projected_binding_sha256:
        raise ValueError("FACTORY_V181_PROJECTED_BINDING_DRIFT")
    inventory=native_addressed_source_inventory_v181(model.cfg,bound,source_profile=source_invocation["profile"])
    if inventory["candidate_capacity_holds"]:
        raise ValueError("FACTORY_V181_CAPABILITY_HOLD:"+",".join(inventory["candidate_capacity_holds"]))
    result=native_material_projected_trs_diagnostic_objective_v1(model,
        source_invocation=source_invocation,projection_review_bytes=projection_review_bytes,
        expected_projection_review_byte_sha256=expected_projection_review_byte_sha256,
        expected_projected_binding_sha256=expected_projected_binding_sha256,
        axis3_review=axis3_review,stationary_capture=True)
    t=bound["targets"]
    payload,ext,pins=encode_native_addressed_packet_v181(model,codec,result,
        dict(parents=t["parents"],bind_xyz=t["bind_xyz"],bind_parameters=t["bind_parameters"],
             pose=t["reference_pose"],skin=bound["skin"]),limits=limits)
    return dict(payload=payload,residual=ext,pins=pins,inventory=inventory,
                teacher_admission=False,training_admission=False)
