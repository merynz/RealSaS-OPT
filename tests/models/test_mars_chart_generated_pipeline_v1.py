import numpy as np,pytest,torch
from models.rss_vnext.mars_chart_z_v1 import validate_mars_chart_packet_v1
from models.rss_vnext.mars_chart_generated_pipeline_v1 import realize_chart_geometry_v1,build_chart_generated_expert_input_v1
from models.rss_vnext.mars_generated_physical_v1 import GeneratedPhysicalLimitsV1

def test_realized_generated_binding_and_stale_geometry_hold():
    p=validate_mars_chart_packet_v1(dict(node_cell=np.array([0,5],np.int32),local_slot=np.zeros(2,np.int16),
        features=np.zeros((2,32),np.float32),links26=np.empty((0,2),np.int32),dtype=np.array('torch.float32')),
        max_rows=20,max_links=100,max_components=5)
    def cb(coords,feat,dtype):
        x=np.array([[0.,0.,0.],[.1,0,0],[0,.1,0]],np.float32)+np.float32(coords[0,-1]/64)
        return x,np.array([[0,1,2]],np.int64)
    g=realize_chart_geometry_v1(p,cb,max_vertices=6,max_faces=2)
    assert len(g.faces)==2 and np.array_equal(g.vertex_component_ids,[0,0,0,1,1,1])
    assert not g.reference_xyz.flags.writeable
    with pytest.raises(ValueError,match='GEOMETRY_PIN'):
        build_chart_generated_expert_input_v1(None,g,predicted_fields={},expected_geometry_sha256="0"*64,physical_limits=GeneratedPhysicalLimitsV1(10,1e-5,1e-5,1000),codec_limits={})
    with pytest.raises(ValueError,match='PREDICTED_FIELDS'):
        build_chart_generated_expert_input_v1(None,g,predicted_fields={"source_face":None},expected_geometry_sha256=g.geometry_sha256,physical_limits=GeneratedPhysicalLimitsV1(10,1e-5,1e-5,1000),codec_limits={})

def test_actual_owner_chart_geometry_to_expert_replay_random_weights():
    from tests.models.test_mars_generated_physical_v1 import _case
    from models.rss_vnext.material_record_refinement_v66 import make_busted_native_capacity_model_v66
    from models.rss_vnext.native_addressed_residual_v181 import NativeResidualCodecV181
    from models.rss_vnext.native_addressed_codec_v181 import native_addressed_codec_pins_v181
    from models.rss_vnext.mars_chart_generated_pipeline_v1 import PREDICTED_FIELDS,replay_chart_generated_experts_v1
    class ForbiddenVision(torch.nn.Module):
        def forward(self,*args,**kw):raise AssertionError('NO_IMAGE_SOURCE_LOOKUP')
    torch.manual_seed(1468)
    model=make_busted_native_capacity_model_v66(vision_encoder=ForbiddenVision(),
      native_graph_readout_policy='FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1',native_dual_skin=True,
      native_residual_readouts=True,native_addressed_codec=True).cpu().eval().requires_grad_(False)
    p=validate_mars_chart_packet_v1(dict(node_cell=np.array([0,5],np.int32),local_slot=np.zeros(2,np.int16),features=np.zeros((2,32),np.float32),links26=np.empty((0,2),np.int32),dtype=np.array('torch.float32')),max_rows=20,max_links=100,max_components=5)
    c=_case()
    def cb(coords,feat,dtype):
        return c["reference_xyz"][:3].numpy().copy(),np.array([[0,1,2]],np.int64)
    g=realize_chart_geometry_v1(p,cb,max_vertices=6,max_faces=2)
    lim=dict(max_candidate_slots=2000,max_weights=1000,max_faces=100)
    q=build_chart_generated_expert_input_v1(model,g,predicted_fields={k:c[k] for k in PREDICTED_FIELDS},
         expected_geometry_sha256=g.geometry_sha256,physical_limits=c["limits"],codec_limits=lim)
    codec=NativeResidualCodecV181(surface_mean=torch.zeros(3),surface_std=torch.ones(3),
      axis_mean=torch.zeros(21),axis_std=torch.ones(21),skin_mean=torch.zeros(3),skin_std=torch.ones(3),
      origin_mean=torch.zeros(3),origin_std=torch.ones(3)).eval()
    d=replay_chart_generated_experts_v1(model,codec,q,expected_pins=native_addressed_codec_pins_v181(model,codec),codec_limits=lim)
    assert torch.allclose(d['xyz'],c['reference_xyz'][q['decoded_to_generated_vertex']],atol=2e-5,rtol=0)
    assert d['generated_geometry_sha256']==g.geometry_sha256 and not d['training_admission']
