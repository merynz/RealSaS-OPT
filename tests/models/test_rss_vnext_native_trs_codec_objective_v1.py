"""Exercise actual coupled codec, causal AXIS and MIRA FSQ, no registry mint."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from models.axis.rig_program_model_v6 import RigTokenKindV6 as K
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1,canonical_axis_bins_v1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.native_material_training_v1 import (
    NATIVE_STAGE,configure_material_stage_v1,native_material_trs_diagnostic_objective_v1)
from tests.models.test_rss_vnext_material_domain_v1 import _case
from tests.models.test_rss_vnext_unified_character_model import model
from tests.models.test_rss_vnext_native_source_scene_v8 import fixture
from tools.truth_foundry.native_source_scene_v8 import read_native_source_scene_v8
from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_supervision_candidate_v1
from tools.truth_foundry.native_trs_record_v1 import (read_native_trs_record_v1,prepare_native_trs_encoder_payload_v1,
    prepare_native_trs_geometry_payload_v1)


@pytest.mark.parametrize('geometry_only,appearance_mode,graph_structure',[(False,None,False),(True,None,False),
    (True,'BASE',False),(True,'DIFFUSE',False),(True,'BASE',True)])
def test_actual_native_trs_core_objective_and_backward(tmp_path,geometry_only,appearance_mode,graph_structure):
    torch.manual_seed(47)
    old,_,seq,_=_case()
    slr_cfg={}
    if appearance_mode=='BASE':
        from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8
        slr_cfg=dict(semantic_role_names=SLR_ROLES_V8,
            semantic_role_schema_id="BUSTED.BroadHumanoidSLR.FourHairAccessoryRoles.v8",
            material_slr_policy="E2_DIRECT_SUPERVISION")
    config=replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,
        material_record_code_width=24,material_native_local_trs_readout=True,**slr_cfg)
    if graph_structure:
        from models.rss_vnext.busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
        config=replace(make_broad_humanoid_config_v2(config),
            material_native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    net=model(config)
    p,doc,x,kw=fixture(tmp_path)
    if appearance_mode=='DIFFUSE':
        import json
        from hashlib import sha256
        ext='KHR_materials_pbrSpecularGlossiness'
        doc['extensionsUsed']=[ext]
        doc['extensionsRequired']=[ext]
        kw['material_workflow_candidate']=True
        doc['materials']=[{'extensions':{ext:{'diffuseFactor':[1.,1.,1.,1.]}}}]
        doc['meshes'][0]['primitives'][0]['material']=0
        p.write_text(json.dumps(doc))
        kw['source_sha256']=sha256(p.read_bytes()).hexdigest()
    raw=read_native_source_scene_v8(p,**kw)
    world=raw["arrays"]["default_world_raw"].copy()
    motion=np.stack([world,world.copy(),world.copy()])
    motion[1,1,2,3]=3.;motion[1,1,0,0]=1.2
    motion[2,1,2,3]=4.;motion[2,1,1,1]=.8
    observed=np.stack([x+[0,0,.75],x*np.array([1.075,1.,1.])+[0,0,1.125],
        x*np.array([1.,.925,1.])+[0,0,1.5]])
    c=bind_native_trs_supervision_candidate_v1(raw,source_worlds=motion,
        independent_xyz=observed,state_ids=("default","fit","hold"),
        frame_origin=[.2,-.1,.7],frame_rotation=np.eye(3),frame_scale=2.,
        frame_review_sha256="c"*64,independent_evaluator_sha256="d"*64)
    rec=read_native_trs_record_v1(c["identity"],c["arrays"],
        expected_candidate_sha256=c["candidate_sha256"])
    samples=dict(sample_face_ids=np.array([0],np.int64),
        sample_barycentric=np.array([[.25,.25,.5]],np.float32),sample_mask=np.array([True]))
    if geometry_only:
        payload=prepare_native_trs_geometry_payload_v1(raw,rec,**samples)
        assert not hasattr(payload["witness"],"face_layer_ids")
    else:
        payload=prepare_native_trs_encoder_payload_v1(raw,rec,
            carrier_layer_ids=np.array([0],np.int64),carrier_component_ids=np.array([0],np.int64),
            carrier_layer_namespace_sha256="a"*64,**samples)
    bound_args={}
    if appearance_mode is not None:
        from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
        from tools.truth_foundry.native_actor_trs_payload_candidate_v1 import prepare_native_actor_trs_payload_candidate_v1
        from tools.truth_foundry.native_trs_structural_binding_candidate_v1 import prepare_native_trs_structural_binding_candidate_v1
        from tools.truth_foundry.native_trs_appearance_binding_candidate_v1 import (
            prepare_native_trs_appearance_binding_candidate_v1,measurement_evidence_sha256_v1)
        from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
        from tools.truth_foundry.native_source_appearance_v8 import POLICY,TYPED_POLICY
        scope=dict(schema='BUSTED.NativeActorScopeReviewCandidate.v1',
            source_candidate_sha256=raw['candidate_sha256'],ordered_faces_sha256=digest_json([[0,1,2]]),
            atlas_sha256='e'*64,ranges=[dict(start=0,end=1,scope='ACTOR',reason='synthetic triangle',
            evidence_sha256='f'*64)],teacher_admission=False)
        payload=prepare_native_actor_trs_payload_candidate_v1(raw,rec,payload,review=scope,
            expected_review_sha256=digest_json(scope))
        policy=net.tessa.material_domain.record_codec.policy
        structural=prepare_native_trs_structural_binding_candidate_v1(raw,rec,payload,policy=policy,
            expected_scope_review_sha256=digest_json(scope))
        ids=np.zeros(3,np.int64);b=np.array([[.5,.25,.25],[.25,.5,.25],[.25,.25,.5]],np.float64)
        uv=np.einsum('na,nad->nd',b,raw['arrays']['triangle_uv_gltf'][ids])
        rgba=np.ones((3,4),np.float64)
        sample=dict(face_ids=ids,barycentric=b,uv=uv)
        typed=appearance_mode=='DIFFUSE'
        m=dict(schema='BUSTED.NativeTypedSourceAppearanceMeasurementCandidate.v8' if typed else
            'BUSTED.NativeSourceAppearanceMeasurement.v8',policy=TYPED_POLICY if typed else POLICY,
            raw_source_candidate_sha256=raw['candidate_sha256'],rgba_sha256=array_digest_v1(rgba),
            **{k+'_sha256':array_digest_v1(v) for k,v in sample.items()})
        if typed:
            sample.update(rgba=rgba,parameter_ids=np.ones(3,np.int8))
            m.update(parameter_namespace=['BASE_COLOR_RGBA','DIFFUSE_RGBA'],
                parameter_ids_sha256=array_digest_v1(sample['parameter_ids']),
                material_workflow_sha256=digest_json(raw['identity']['material_workflow_candidate']),
                full_shader_qualified=False,teacher_admission=False)
            receipt=dict(identity=m,faces=1,base_color_claim=False,
                independent_rgba_max_abs=0.,independent_uv_max_abs=0.)
        else:
            sample.update(independent_rgba=rgba,area_fractions=np.full(3,1/3),mass=np.full(3,1/6))
            receipt=dict(measurement=m,covered_faces=1,max_rgba_abs=0.,max_uv_abs=0.,witness_bound=False)
        receipt.update(samples=3,measurement_sha256=digest_json(m),teacher_admission=False)
        ep=measurement_evidence_sha256_v1(receipt,sample)
        binding=prepare_native_trs_appearance_binding_candidate_v1(raw,rec,payload,policy=policy,
            structural_identity=structural['identity'],expected_structural_binding_sha256=structural['binding_sha256'],
            measurement_receipt=receipt,measurement_samples=sample,expected_evidence_sha256=ep)
        bound_args=dict(raw_candidate=raw,structural_binding=structural['identity'],
            expected_structural_binding_sha256=structural['binding_sha256'],appearance_measurement_receipt=receipt,
            appearance_measurement_samples=sample,expected_appearance_evidence_sha256=ep,
            appearance_binding=binding['identity'],expected_appearance_binding_sha256=binding['binding_sha256'])
        if appearance_mode=='BASE':
            from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import (
                REVIEW_SCHEMA,prepare_native_trs_slr_role_binding_candidate_v1)
            carrier=dict(schema="BUSTED.NativeCarrierVisualReviewCandidate.v1",
                source_candidate_sha256=raw["candidate_sha256"],binder_sha256=rec.candidate_sha256,
                ordered_faces_sha256=digest_json([[0,1,2]]),atlas_sha256="e"*64,
                ranges=[dict(start=0,end=1,group="fixture_surface",evidence_sha256="f"*64,
                    reason="synthetic test face")],teacher_admission=False)
            role_review=dict(schema=REVIEW_SCHEMA,carrier_review_sha256=digest_json(carrier),
                source_candidate_sha256=raw["candidate_sha256"],binder_sha256=rec.candidate_sha256,
                role_names=list(SLR_ROLES_V8),
                decisions={"fixture_surface":dict(role="anatomy",reason="synthetic test label")},
                teacher_admission=False)
            slr_kwargs=dict(carrier_review=carrier,expected_carrier_review_sha256=digest_json(carrier),
                role_review=role_review,expected_role_review_sha256=digest_json(role_review))
            slr=prepare_native_trs_slr_role_binding_candidate_v1(raw,rec,payload,policy=policy,
                structural_identity=structural["identity"],expected_structural_binding_sha256=structural["binding_sha256"],
                **slr_kwargs)
            bound_args["slr_role_binding_evidence"]=dict(**slr_kwargs,identity=slr["identity"],
                expected_binding_sha256=slr["binding_sha256"])
    w=payload["witness"];t=rec.reference_targets()
    adapter=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),4.,.8)
    jp=seq.kind_ids[0]==int(K.JOINT)
    coords=seq.coord_indices.clone()
    cfg=net.axis.config
    coords[0,jp]=canonical_axis_bins_v1(t["reference_joints"],adapter,
        coord_min=cfg.coord_min,coord_max=cfg.coord_max,coord_bins=cfg.coord_bins)
    seq=replace(seq,coord_indices=coords,dof_masks=torch.zeros_like(seq.dof_masks))
    review=dict(schema="BUSTED.NativeTRSCodecDiagnosticReview.v1",
        binder_sha256=rec.candidate_sha256,source_asset_sha256=rec.source_asset_sha256,
        witness_sha256=w.receipt_sha256(),skin_sha256=tensor_sha256_v1(payload["skin"]),
        sequence_sha256=axis_sequence_digest_v1(seq),adapter_sha256=adapter.sha256(),
        fit_state_ids=["fit"],holdout_state_ids=["hold"])
    if appearance_mode is not None:
        seq=replace(seq,frame_6d=torch.zeros_like(seq.frame_6d))
        review.update(schema='BUSTED.NativeBoundActorTRSAppearanceDiagnosticReview.v1',
            sequence_sha256=axis_sequence_digest_v1(seq),
            actor_domain_sha256=w.actor_domain_sha256,
            actor_sample_binding_sha256=payload['actor_scope']['sample_binding_sha256'],
            structural_binding_sha256=structural['binding_sha256'],appearance_binding_sha256=binding['binding_sha256'])
        if appearance_mode=='BASE':
            review.update(schema="BUSTED.NativeBoundActorTRSSLRRoleDiagnosticReview.v1",
                slr_role_binding_sha256=slr["binding_sha256"])
    configure_material_stage_v1(net,NATIVE_STAGE)
    kwargs=dict(record=rec,payload=payload,sequence=seq,adapter=adapter,review=review,
        fit_state_ids=("fit",),holdout_state_ids=("hold",),negative_budget=32,**bound_args)
    if appearance_mode is not None:
        from tools.truth_foundry.native_factory_objective_v8 import bind_factory_native_trs_candidate_v8
        from tools.truth_foundry.native_factory_objective_v8 import prepare_factory_native_trs_invocation_v8
        grid=dict(schema="BUSTED.NativeTRSSourceReferenceGridCandidate.v1",
            binder_sha256=rec.candidate_sha256,source_candidate_sha256=rec.source_candidate_sha256,
            grid_authority="PINNED_RENDERER_PROJECTION_ONLY",grid_center=adapter.center.tolist(),
            grid_radius_inf=adapter.radius_inf,grid_fill=adapter.fill,
            source_reference_adapter_sha256=adapter.sha256(),actor_native_extent_used=False,
            iris_grid_qualified=False,trellis_grid_qualified=False,teacher_admission=False,training_admission=False)
        assembled=prepare_factory_native_trs_invocation_v8(config=net.cfg,record=rec,payload=payload,
            source_grid_identity=grid,expected_source_grid_sha256=digest_json(grid),
            fit_state_ids=("fit",),holdout_state_ids=("hold",),negative_budget=32,**bound_args)
        assert assembled["profile"]["source_grid_binding_sha256"]==digest_json(grid)
        assert assembled["objective_inputs"]["review"]==review
        assert axis_sequence_digest_v1(assembled["objective_inputs"]["sequence"])==axis_sequence_digest_v1(seq)
        with pytest.raises(ValueError,match="SOURCE_GRID_PIN"):
            prepare_factory_native_trs_invocation_v8(config=net.cfg,record=rec,payload=payload,
                source_grid_identity={**grid,"binder_sha256":"0"*64},
                expected_source_grid_sha256=digest_json({**grid,"binder_sha256":"0"*64}),
                fit_state_ids=("fit",),holdout_state_ids=("hold",),**bound_args)
        review_pin=digest_json(review)
        pre=bind_factory_native_trs_candidate_v8(config=net.cfg,expected_review_sha256=review_pin,**kwargs)
        profile=pre["profile"]
        assert profile["source_purpose"]["split"]==raw["identity"]["split"]
        assert not profile["model_executed"] and not profile["training_admission"]
        assert profile["channels"]["tessa_record"]["state"]=="BOUND_CANDIDATE"
        assert profile["channels"]["legal_dof"]["state"]=="WITHHELD_UNKNOWN"
        assert profile["channels"]["native_material_appearance"]["state"]==(
            "BOUND_CANDIDATE" if appearance_mode=="BASE" else "WITHHELD_NO_BASE_COLOR")
        assert profile["channels"]["slr_instance"]["state"]=="WITHHELD_UNKNOWN"
        assert pre["profile_sha256"]==digest_json(profile)
        retained={k:v for k,v in kwargs.items() if k not in ("appearance_measurement_receipt","appearance_measurement_samples")}
        retained["retained_appearance_samples"]={k:v for k,v in binding["scoped_samples"].items() if isinstance(v,np.ndarray)}
        rr=bind_factory_native_trs_candidate_v8(config=net.cfg,expected_review_sha256=review_pin,**retained)
        assert rr["profile"]["channels"]["native_material_appearance"]["verification_route"]=="RETAINED_SCOPED_APPEARANCE_BYTES_V1"
        bad={**retained["retained_appearance_samples"],"rgba":retained["retained_appearance_samples"]["rgba"].copy()}
        bad["rgba"][0,0]=.123
        with pytest.raises(ValueError,match="RETAINED_ARRAY_PIN"):
            bind_factory_native_trs_candidate_v8(config=net.cfg,expected_review_sha256=review_pin,
                **{**retained,"retained_appearance_samples":bad})
        with pytest.raises(ValueError,match="CANDIDATE_INPUT_PIN"):
            bind_factory_native_trs_candidate_v8(config=net.cfg,expected_review_sha256="0"*64,**kwargs)
        with pytest.raises(ValueError,match="BINDING_PIN"):
            bind_factory_native_trs_candidate_v8(config=net.cfg,expected_review_sha256=review_pin,
                **{**kwargs,"appearance_binding":{**binding["identity"],"base_samples":99}})
    calls=[]
    hook=net.axis.register_forward_hook(lambda *args: calls.append(1))
    try:
        r=native_material_trs_diagnostic_objective_v1(net,**kwargs)
    finally:
        hook.remove()
    assert net.axis.config.dropout==0. and len(calls)==(0 if graph_structure else 1)
    if graph_structure:
        assert r["native_graph_readout_policy"]=="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1"
        assert r["native_graph_structure_receipt"]["review_present"] is False
        assert r["native_graph_fit_group_ids"].shape==(len(rec.parents),)
        assert "native_graph_morphology" not in r["weighted_axis_parts"]
        assert not r["native_graph_structure_receipt"]["training_admission"]
    assert r["authored_state_ids"]==("fit",) and not r["teacher_admission"]
    assert {"position","axis","skin","quantization","bind_shear","reference_cycle",
        "reference_local_logscale","authored_pose"}<=set(r["terms"])
    assert "chain" not in r["terms"] and "deformation" not in r["terms"]
    loss=r["terms"]["authored_pose"]
    own=(net.tessa.material_domain.record_bind_relation.joint.weight,
        net.axis.native_local_trs_head.weight,net.axis.native_origin_head.weight,
        net.mira.codec.latent_head.weight)
    grad=torch.autograd.grad(loss,own,retain_graph=True)
    assert all(torch.isfinite(g).all() and bool(g.abs().sum()>0) for g in grad)
    domain=net.tessa.material_domain
    term='native_material_appearance'
    if appearance_mode=='BASE':
        assert r['appearance_base_color_state']=='BOUND_CANDIDATE' and term in r['terms']
        assert r["slr_role_state"]=="BOUND_CANDIDATE" and "slr_role" in r["terms"]
        assert "slr_instance" not in r["terms"]
        sg=torch.autograd.grad(r["terms"]["slr_role"],domain.record_slr.role.weight,retain_graph=True)[0]
        assert torch.isfinite(sg).all() and bool(sg.abs().sum()>0)
        g=torch.autograd.grad(r['terms'][term],(domain.appearance_in.weight,
            domain.appearance_query[-1].weight),retain_graph=True)
        assert all(torch.isfinite(v).all() and bool(v.abs().sum()>0) for v in g)
    else:
        assert term not in r['terms']
        if appearance_mode=='DIFFUSE':
            assert r['appearance_base_color_state']=='WITHHELD_NO_BASE_COLOR'
            assert r['appearance_diffuse_state']=='TYPED_EVIDENCE_ONLY'
    r["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    if appearance_mode=='DIFFUSE':
        assert domain.appearance_in.weight.grad is None
        assert domain.appearance_query[-1].weight.grad is None
    if appearance_mode is not None:
        tampered={**kwargs,'appearance_binding':{**binding['identity'],'base_samples':99}}
        with pytest.raises(ValueError,match='BINDING_PIN'):
            native_material_trs_diagnostic_objective_v1(net,**tampered)
    with pytest.raises(ValueError,match="REVIEW_DRIFT"):
        native_material_trs_diagnostic_objective_v1(net,**{**kwargs,"fit_state_ids":("hold",)})
    with pytest.raises(ValueError,match="STATE_SPLIT"):
        native_material_trs_diagnostic_objective_v1(net,**{**kwargs,
            "holdout_state_ids":("fit",),"review":{**review,"holdout_state_ids":["fit"]}})


def test_native_mechanical_grid_is_not_camera_grid_or_clipping():
    from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
    from tools.truth_foundry.native_factory_objective_v8 import native_factory_mechanical_grid_candidate_v8
    from models.rss_vnext.material_canonical_frame_v1 import canonical_axis_unbins_v1
    adapter=CanonicalGridAdapterV1(torch.tensor([.25,-.5,1.],dtype=torch.float64),.7,1.)
    cfg=AXISRigProgramConfigV6(scene_dim=32)
    xyz=adapter.to_anatomical(torch.tensor([[-.94,0.,.1],[.94,.2,0.]],dtype=torch.float64))
    joints=adapter.to_anatomical(torch.tensor([[0.,0.,0.],[1.7938,.5,-.4]],dtype=torch.float64))
    pin=adapter.sha256()
    r=native_factory_mechanical_grid_candidate_v8(adapter,reference_xyz=xyz,
        reference_joints=joints,axis_config=cfg)
    assert r["identity"]["expansion"]==2
    assert r["identity"]["outside_source_joint_rows"]==[1]
    assert not r["identity"]["image_conditioned_qualified"]
    assert adapter.sha256()==pin and r["adapter"].sha256()!=pin
    y=canonical_axis_unbins_v1(r["bins"],r["adapter"],coord_min=-1.,coord_max=1.,coord_bins=cfg.coord_bins)
    assert float((y-joints).abs().max())<=r["identity"]["quantization_half_bin_bound"]+1e-12
    assert float(adapter.to_grid(y)[1,0])>1.
    inside=native_factory_mechanical_grid_candidate_v8(adapter,reference_xyz=xyz,
        reference_joints=joints[:1],axis_config=cfg)
    assert inside["adapter"] is adapter and inside["identity"]["expansion"]==1
    assert torch.equal(inside["bins"],canonical_axis_bins_v1(joints[:1],adapter,
        coord_min=-1.,coord_max=1.,coord_bins=cfg.coord_bins))
    with pytest.raises(ValueError,match="CANONICAL_GRID_OUT_OF_SUPPORT_HOLD"):
        native_factory_mechanical_grid_candidate_v8(adapter,reference_xyz=joints,
            reference_joints=joints,axis_config=cfg)
