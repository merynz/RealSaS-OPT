import torch
import pytest
from models.rss_vnext.mars_generated_physical_v1 import (
    GeneratedPhysicalLimitsV1,realize_generated_physical_v1,SKIN,RIGID,UNKNOWN,MORPH)
from models.rss_vnext.mars_generated_geometry_v1 import GeneratedMaterialGeometryV1
from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1

def _case():
    # Distinct coincident triangle chart rows; non-parent-first raw ordering.
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.]]).repeat(2,1)
    faces=torch.tensor([[0,1,2],[3,4,5]])
    rot=torch.tensor([1.,0.,0.,0.,1.,0.]).repeat(4,1)
    bp=torch.cat((torch.zeros(4,3),rot,torch.zeros(4,6)),1)
    return dict(reference_xyz=x,faces=faces,vertex_component_ids=torch.tensor([0,0,0,1,1,1]),
      parents=(2,0,-1,2),bind_parameters=bp,translation=torch.tensor([[.03,0,0],[.02,0,0],[.1,0,0],[0,.1,0]]),
      rotation6d=rot,logscale=torch.zeros(4,3),output_origin_offset=torch.tensor([.01,.01,0]),
      support_count=torch.tensor([2,1,1,1,1,1]),support_raw=torch.tensor([[0,1,0,0],[1,0,0,0],[2,0,0,0],[3,0,0,0],[3,0,0,0],[3,0,0,0]]),
      support_weight=torch.tensor([[.25,.75,0,0]]+[[1.,0,0,0]]*5),row_kind=torch.tensor([SKIN]*3+[RIGID]*3),
      row_valid=torch.ones(6,dtype=torch.bool),allow_forest=False,
      limits=GeneratedPhysicalLimitsV1(10,1e-4,1e-6,1000))

def test_generated_occurrence_and_inverse_reference():
    c=_case();r=realize_generated_physical_v1(**c)
    assert not r["training_admission"]
    assert r["causal_order"].tolist()==[2,0,3,1]
    assert r["supervision_skin_mask"].tolist()==[True]*3+[False]*3
    assert r["rigid_carrier_mask"].tolist()==[False]*3+[True]*3
    assert r["max_reference_replay"]<1e-6
    expected=c["reference_xyz"]-c["output_origin_offset"]-r["skin"]@r["reference_joints"]+c["output_origin_offset"]
    assert torch.allclose(r["bind_xyz"],expected,atol=1e-7)
    topo=r["witness"].explicit_topology_targets_v1()
    assert "source_witness_sha256" not in topo
    assert len(topo["raw_edges"])==6
    assert not torch.equal(r["bind_xyz"][0],r["bind_xyz"][3])
    feat=torch.ones(6,5)
    with pytest.raises(ValueError,match="SOURCE_REQUIRED"):
        native_bone_surface_pool_v1(witness=r["witness"],vertex_features=feat,vertex_weights=r["skin"])
    p=native_bone_surface_pool_v1(witness=r["witness"],vertex_features=feat,vertex_weights=r["skin"],generated_candidate=True)
    assert torch.allclose(p["feature"],torch.ones_like(p["feature"]))

@pytest.mark.parametrize("kind",[UNKNOWN,MORPH])
def test_no_unsupported_row_promotion(kind):
    c=_case();c["row_kind"][0]=kind
    with pytest.raises(ValueError,match="UNKNOWN_OR_MORPH_HOLD"):realize_generated_physical_v1(**c)

def test_graph_and_chart_and_duplicate_hold():
    c=_case();c["parents"]=(1,0,-1,2)
    with pytest.raises(ValueError,match="GRAPH"):realize_generated_physical_v1(**c)
    c=_case();c["faces"][0,2]=4
    with pytest.raises(ValueError,match="CROSS_CHART"):realize_generated_physical_v1(**c)
    c=_case();c["support_raw"][0,1]=0
    with pytest.raises(ValueError,match="DUPLICATE"):realize_generated_physical_v1(**c)

def test_singular_blended_carrier_holds_without_repair():
    c=_case();c["rotation6d"][1]=torch.tensor([-1.,0.,0.,0.,-1.,0.])
    c["support_weight"][0,:2]=.5
    with pytest.raises(ValueError,match="INVERSE_CONDITION_HOLD"):realize_generated_physical_v1(**c)

def test_actual_v181_owner_generated_bridge_random_weight_smoke():
    """Integration ABI, not pretrained or image-quality evidence."""
    from models.rss_vnext.material_record_refinement_v66 import make_busted_native_capacity_model_v66
    from models.rss_vnext.native_addressed_residual_v181 import NativeResidualCodecV181
    from models.rss_vnext.native_addressed_codec_v181 import native_addressed_codec_pins_v181
    from models.rss_vnext.mars_generated_v181_base_v1 import build_generated_v181_base_v1,replay_generated_v181_v1
    class ForbiddenVision(torch.nn.Module):
        def forward(self,*args,**kw):raise AssertionError("NO_IMAGE_REQUIRED")
    torch.manual_seed(1468)
    model=make_busted_native_capacity_model_v66(vision_encoder=ForbiddenVision(),
        native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1",native_dual_skin=True,
        native_residual_readouts=True,native_addressed_codec=True).cpu().eval().requires_grad_(False)
    c=_case();c["allow_forest"]=model.axis.config.allow_deform_forest
    lim=dict(max_candidate_slots=2000,max_weights=1000,max_faces=100)
    out=build_generated_v181_base_v1(model,physical=c,limits=lim)
    assert set(out["payload"])=={"latent","structure","token_ids","vertex_latent","joint_latent"}
    codec=NativeResidualCodecV181(surface_mean=torch.zeros(3),surface_std=torch.ones(3),
        axis_mean=torch.zeros(21),axis_std=torch.ones(21),skin_mean=torch.zeros(3),skin_std=torch.ones(3),
        origin_mean=torch.zeros(3),origin_std=torch.ones(3)).eval()
    pin=native_addressed_codec_pins_v181(model,codec)
    d=replay_generated_v181_v1(model,codec,out,expected_pins=pin,limits=lim)
    flat=out["decoded_to_generated_vertex"]
    assert torch.allclose(d["xyz"],c["reference_xyz"][flat],atol=2e-5,rtol=0)
    assert not out["training_admission"] and not d["compiler_admission"]
    assert out["decoded_rigid_carrier_mask"].sum()==3
    assert out["decoded_skin_supervision_mask"].sum()==3
