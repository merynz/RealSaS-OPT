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


@torch.no_grad()
def capture_factory_native_training_bank_v181(model,*,source_invocation,
        projection_review_bytes,expected_projection_review_byte_sha256,
        expected_projected_binding_sha256,stage,limits=None,axis3_review=None):
    """Rebind reviewed F16 and cache actual frozen owner inputs.

    This is explicitly diagnostic FIT authority only. The source's actor split
    remains unchanged (a historical VAL actor is NOT promoted to TRAIN).
    Held command IDs are carried as deny-list metadata, never held tensors.
    The codec partition is separately enforced by its training caller.
    """
    from .native_factory_objective_v8 import prepare_factory_projected_native_trs_candidate_v8
    from models.rss_vnext.native_material_training_v1 import native_material_projected_trs_diagnostic_objective_v1
    from models.rss_vnext.native_addressed_codec_v181 import (native_addressed_base_from_verified_result_v181,
        decode_native_addressed_base_v181,align_native_addressed_targets_v181)
    from models.rss_vnext.native_addressed_training_v181 import residual_fit_rows_v181,TRS,fit_bank_digest_v181
    from models.rss_vnext.native_dual_coupled_stationary_v1 import _frozen_pin
    from models.rss_vnext.native_execution_v1 import native_execution_v1
    from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
    from models.rss_vnext.material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
    if stage not in ("V159_ACTION","V163_CONSTRAINED","V164_CARDINALITY","V181_DENSITY","V152_MIRA","V155_PARENT","V150_GEOMETRY","V161_SURFACE","V162_CHART"):
        raise ValueError("FACTORY_V181_TRAINING_STAGE")
    if model.tessa.material_domain.record_codec.revision!=ADDRESS_ANCHORED_REVISION:
        raise ValueError("FACTORY_V181_TRAINING_REVISION")
    pin=_frozen_pin(model)
    bound=prepare_factory_projected_native_trs_candidate_v8(config=model.cfg,
        source_invocation=source_invocation,projection_review_bytes=projection_review_bytes,
        expected_projection_review_byte_sha256=expected_projection_review_byte_sha256)
    if bound["binding_sha256"]!=expected_projected_binding_sha256:
        raise ValueError("FACTORY_V181_PROJECTED_BINDING_DRIFT")
    with native_execution_v1("compact"):
        result=native_material_projected_trs_diagnostic_objective_v1(model,
            source_invocation=source_invocation,projection_review_bytes=projection_review_bytes,
            expected_projection_review_byte_sha256=expected_projection_review_byte_sha256,
            expected_projected_binding_sha256=expected_projected_binding_sha256,
            axis3_review=axis3_review,stationary_capture=True)
        d=model.tessa.material_domain;t=bound["targets"]
        if stage=="V181_DENSITY":
            inventory=native_addressed_source_inventory_v181(model.cfg,bound,source_profile=source_invocation["profile"])
            if inventory["candidate_capacity_holds"]:
                raise ValueError("FACTORY_V181_CAPABILITY_HOLD:"+",".join(inventory["candidate_capacity_holds"]))
            payload=native_addressed_base_from_verified_result_v181(result)
            base=decode_native_addressed_base_v181(model,payload,**limits)
            targets=align_native_addressed_targets_v181(base,result,dict(parents=t["parents"],
                bind_xyz=t["bind_xyz"],bind_parameters=t["bind_parameters"],pose=t["reference_pose"],skin=bound["skin"]))
            bank=residual_fit_rows_v181(base,targets)
        elif stage=="V150_GEOMETRY":
            from dataclasses import fields
            from models.rss_vnext.native_addressed_warm_fit_v181 import geometry_reopen_v150
            r=result["native_record_targets"]
            bank={**result["native_geometry_fit_inputs"],"record_targets":
                {f.name:getattr(r,f.name) for f in fields(r) if f.name!="policy"}}
            z,opened,_,terms=geometry_reopen_v150(d,bank)
            original=result["latent"]
            xyz=opened.realize(r.counts).xyz[r.raw_to_flat]
            if not (torch.equal(z.surface.cells,original.surface.cells)
                    and torch.allclose(z.surface.codes,original.surface.codes,atol=5e-5,rtol=5e-5)
                    and torch.allclose(z.articulation,original.articulation,atol=5e-5,rtol=5e-5)
                    and torch.allclose(xyz,result["decoded"].xyz[0],atol=5e-5,rtol=5e-5)
                    and all(torch.allclose(terms[key],result["terms"][key],atol=5e-5,rtol=5e-5)
                        for key in ("position","record_count","record_local_geometry"))):
                raise ValueError("FACTORY_V150_GEOMETRY_CACHE_PARITY")
        elif stage=="V152_MIRA":
            from models.rss_vnext.native_addressed_training_v181 import sampled_mira_forward_v144
            s=result["native_dual_snapshot_inputs"]["tensors"]
            h=s["context"];xyz=s["xyz"];j=s["joint_hidden"];piv=s["pivots"];parents=tuple(s["parents"].tolist())
            target=bound["skin"].float();w=bound["source_verified"]["w"]
            k=int((target>0).sum(-1).max())
            if not 1<=k<=12:
                raise ValueError("FACTORY_V152_MIRA_SUPPORT_HOLD")
            values,indices=torch.topk(target,k,dim=-1)
            if not torch.equal(torch.zeros_like(target).scatter_add_(1,indices,values),target):
                raise ValueError("FACTORY_V152_MIRA_SOURCE_SUPPORT")
            x,p,par=model.mira.native_dual_relation._chart(h,xyz,j,piv,parents,h.new_zeros((len(j),4,4)))
            bank=dict(h=h,xyz=xyz,j=j,target=target,mass=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces),
                indices=indices,values=values,x=x,p=p,par=par)
            check=sampled_mira_forward_v144(model.mira,bank,torch.arange(len(h)))
            if not (torch.equal(check["skin"]>0,result["skin"][0]>0) and
                    torch.allclose(check["skin"],result["skin"][0],atol=5e-5,rtol=0) and
                    torch.allclose(check["loss"],result["terms"]["skin"],atol=5e-5,rtol=5e-5) and
                    torch.allclose(check["quant"],result["terms"]["quantization"],atol=5e-5,rtol=5e-5)):
                raise ValueError("FACTORY_V152_MIRA_CACHE_PARITY")
        elif stage=="V155_PARENT":
            bank=dict(z=result["latent"].articulation[0].float(),parents=t["parents"])
        elif stage=="V164_CARDINALITY":
            opened,_=d.decode_native_records_v1(result["latent"]);r=result["native_record_targets"]
            h=opened.record_features;y=r.counts-1
            u=opened.realize(r.counts).features;v=d.record_pointer.events(r)[5]
            if not (torch.allclose(d.record_codec.base.count_head(h),opened.count_logits,rtol=3e-5,atol=3e-5)
                    and torch.equal(d.record_pointer.length(u).argmax(-1),d.record_pointer.predicted_counts(u))):
                raise ValueError("FACTORY_V181_COUNT_OWNER_PARITY")
            bank=dict(record=(h,y.long()),owner=(u,v.long()))
        else:
            inputs=source_invocation["objective_inputs"];record=inputs["record"]
            fit=tuple(inputs["fit_state_ids"]);held=tuple(inputs["holdout_state_ids"])
            if not fit or set(fit)&set(held) or len(set(fit))!=len(fit):
                raise ValueError("FACTORY_V181_FIT_SPLIT")
            ids=[record.state_ids.index(k) for k in fit]
            a=bound["projection"]["arrays"]
            tt=lambda k:torch.from_numpy(np.array(a[k][ids],copy=True)).float()
            fit_xyz=tt("posed_xyz")
            if "native_vertex_rows" in result:
                fit_xyz=fit_xyz[:,torch.as_tensor(result["native_vertex_rows"],dtype=torch.long)]
            out=result["decoded"];z=result["latent"].articulation[0].float()
            base=result["native_residual_fit_base"]
            w=bound["source_verified"]["w"]
            if fit_xyz.shape[1:]!=t["bind_xyz"].shape:
                raise ValueError("FACTORY_V181_FIT_VERTEX_JOIN")
            bank=dict(decoded_xyz=out.xyz[0].float(),surface_h=out.surface_h[0].float(),z=z,
                skin=result["skin"][0].float(),base_bind=base["bind_parameters"],base_pose=base["pose"],
                target_bind=t["bind_parameters"],target_bind_xyz=t["bind_xyz"],target_pose=t["reference_pose"],
                target_skin=bound["skin"],parents=t["parents"],area=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)[0],
                fit_ids=fit,held_ids=held,fit_motion={k:tt(k) for k in TRS},fit_xyz=fit_xyz)
    if _frozen_pin(model)!=pin:
        raise ValueError("FACTORY_V181_FIT_CAPTURE_DRIFT")
    def freeze(x):
        if isinstance(x,torch.Tensor):return x.detach().cpu().contiguous().clone()
        if isinstance(x,dict):return {k:freeze(v) for k,v in x.items()}
        if isinstance(x,tuple):return tuple(freeze(v) for v in x)
        return x
    bank=freeze(bank)
    receipt=dict(stage=stage,bank_sha256=fit_bank_digest_v181(bank),source_profile_sha256=digest_json(source_invocation["profile"]),
        source_split=source_invocation["profile"]["source_purpose"]["split"],
        projected_binding_sha256=bound["binding_sha256"],parent_state=pin,
        teacher_admission=False,training_admission=False)
    return dict(bank=bank,receipt={**receipt,"receipt_sha256":digest_json(receipt)})


class FactoryNativeCurriculumCandidateV181:
    """Explicit diagnostic refit on the selected source architecture.

    Reuse the actual F16 objective, one AdamW state across phase transitions,
    actor-macro round scheduling and FIT-only pose windows. Never reuse the
    sealed V134 pilot/optimizer admission. No public training authorization.
    """
    def __init__(self,model,*,source_evidence,fit_ids,held_ids=(),seed=47):
        from .native_factory_objective_v8 import prepare_factory_projected_native_trs_candidate_v8
        from models.rss_vnext.native_material_training_v1 import (
            NATIVE_STAGE,configure_material_stage_v1,NATIVE_DUAL_MIRA_ACTIVE_PREFIXES)
        from models.rss_vnext.material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
        from models.rss_vnext.native_dual_coupled_stationary_v1 import _frozen_pin
        from models.rss_vnext.native_addressed_training_v181 import require180
        if model.tessa.material_domain.record_codec.revision!=ADDRESS_ANCHORED_REVISION:
            raise ValueError("FACTORY_V181_TRAINING_REVISION")
        self.parent=_frozen_pin(model);self.model=model
        self.fit=tuple(fit_ids);self.held=tuple(held_ids);self.seed=seed;self.cursor=0;self.failed=False
        require180(bool(self.fit) and set(source_evidence)==set(self.fit) and len(set(self.fit))==len(self.fit)
            and len(set(self.held))==len(self.held) and not set(self.fit)&set(self.held),"CURRICULUM_ACTOR_SPLIT")
        self.bound={};profiles=set()
        for key in self.fit:
            e=source_evidence[key];source=e["source_invocation"]
            p=prepare_factory_projected_native_trs_candidate_v8(config=model.cfg,
                source_invocation=source,projection_review_bytes=e["projection_review_bytes"],
                expected_projection_review_byte_sha256=e["expected_projection_review_byte_sha256"])
            require180(p["binding_sha256"]==e["expected_projected_binding_sha256"],"CURRICULUM_SOURCE_PIN")
            if e.get("axis3_review") is not None:
                from .native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8
                ev=dict(e["axis3_review"]);pin=ev.pop("expected_review_sha256")
                review=prepare_factory_axis3_review_candidate_v8(config=model.cfg,bound=p,**ev)
                require180(review["review_sha256"]==pin,"CURRICULUM_AXIS3_PIN")
                p=dict(p,axis3_review_candidate=review)
            profile=digest_json(source["profile"])
            require180(profile not in profiles,"CURRICULUM_DUPLICATE_SOURCE")
            profiles.add(profile);self.bound[key]=(source,p)
        active=configure_material_stage_v1(model,NATIVE_STAGE)
        self.params={n:p for n,p in model.named_parameters() if n in active}
        self.geometry={n for n in active if n.startswith("tessa.material_domain.")
            and not n.startswith(("tessa.material_domain.record_pointer.","tessa.material_domain.record_bind_relation.surface.",
                                  "tessa.material_domain.record_bind_relation.joint.","tessa.material_domain.record_slr."))}
        self.structure={n for n in active if n.startswith(("tessa.material_domain.record_pointer.","axis.",
            *NATIVE_DUAL_MIRA_ACTIVE_PREFIXES,"surface_mechanics_context."))}
        require180(bool(self.geometry) and bool(self.structure),"CURRICULUM_OWNER_SCOPE")
        self.optimizer=torch.optim.AdamW(list(self.params.values()),lr=.0003,betas=(.9,.999),
            eps=1e-8,weight_decay=.01,foreach=False,fused=False)

    def step(self):
        from models.rss_vnext.native_addressed_training_v181 import curriculum_phase_v149,curriculum_loss_v149,require180
        from models.rss_vnext.native_material_training_v1 import _execute_projected_native_trs_bound_v1
        from models.rss_vnext.native_execution_v1 import native_execution_v1
        from hashlib import sha256
        require180(not self.failed,"CURRICULUM_SESSION_FAILED")
        round_index=self.cursor//len(self.fit)+1
        order=self.fit if round_index==1 else tuple(sorted(self.fit,key=lambda a:
            sha256(f"{self.seed}:{round_index}:{a}".encode()).hexdigest()))
        actor=order[self.cursor%len(order)];source,bound=self.bound[actor]
        phase,lr,ramp=curriculum_phase_v149(round_index)
        names=self.geometry if phase=="GEOMETRY" else self.structure if phase=="POINTER_GRAPH_SKIN" else set(self.params)
        for n,p in self.model.named_parameters():
            p.requires_grad_(n in names);p.grad=None
        frozen={n:p._version for n,p in self.model.named_parameters() if n not in names}
        for g in self.optimizer.param_groups:g["lr"]=lr
        try:
            with native_execution_v1("compact"):
                result=_execute_projected_native_trs_bound_v1(self.model,source,bound,
                    sampling_seed=round_index-1,post_graph_role_v81=True,parent_margin_v94=True)
                loss=curriculum_loss_v149(result,round_index)
                fit=source["objective_inputs"]["fit_state_ids"]
                require180(result["authored_state_ids"]==tuple(fit[((round_index-1)*8+k)%len(fit)] for k in range(min(8,len(fit)))),
                    "CURRICULUM_FIT_WINDOW")
                loss.backward()
                require180(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.params.values())
                    and all(p.grad is None for n,p in self.model.named_parameters() if n not in names),"CURRICULUM_GRADIENT")
                norm=torch.nn.utils.clip_grad_norm_(self.params.values(),1.,error_if_nonfinite=True)
                self.optimizer.step()
            require180(frozen=={n:p._version for n,p in self.model.named_parameters() if n not in names},"CURRICULUM_FROZEN_DRIFT")
            require180(all(bool(torch.isfinite(self.params[n]).all()) for n in names),"CURRICULUM_UPDATE_NONFINITE")
            self.cursor+=1
            return dict(actor=actor,round=round_index,phase=phase,lr=lr,pose_ramp=ramp,
                loss=float(loss.detach()),gradient_norm=float(norm),step=self.cursor,
                fit_state_ids=list(result["authored_state_ids"]),teacher_admission=False,training_admission=False)
        except BaseException:
            self.failed=True
            raise
        finally:self.optimizer.zero_grad(set_to_none=True)
