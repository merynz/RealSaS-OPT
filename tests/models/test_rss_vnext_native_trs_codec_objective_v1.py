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


@pytest.mark.parametrize('geometry_only',[False,True])
def test_actual_native_trs_core_objective_and_backward(tmp_path,geometry_only):
    torch.manual_seed(47)
    old,_,seq,_=_case()
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,
        material_record_code_width=24,material_native_local_trs_readout=True))
    p,_,x,kw=fixture(tmp_path)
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
    configure_material_stage_v1(net,NATIVE_STAGE)
    kwargs=dict(record=rec,payload=payload,sequence=seq,adapter=adapter,review=review,
        fit_state_ids=("fit",),holdout_state_ids=("hold",),negative_budget=32)
    r=native_material_trs_diagnostic_objective_v1(net,**kwargs)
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
    r["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    with pytest.raises(ValueError,match="REVIEW_DRIFT"):
        native_material_trs_diagnostic_objective_v1(net,**{**kwargs,"fit_state_ids":("hold",)})
    with pytest.raises(ValueError,match="STATE_SPLIT"):
        native_material_trs_diagnostic_objective_v1(net,**{**kwargs,
            "holdout_state_ids":("fit",),"review":{**review,"holdout_state_ids":["fit"]}})
