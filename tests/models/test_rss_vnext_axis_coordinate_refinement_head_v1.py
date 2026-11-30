import numpy as np
import pytest
import torch
from models.rss_vnext.experts.axis.rig_coordinate_lattice_v1 import RigCoordinateLatticeV1
from models.rss_vnext.experts.axis.rig_coordinate_refinement_v1 import RigCoordinateRefinementV1
from models.rss_vnext.experts.axis.rig_coordinate_refinement_head_v1 import (
    AXISCoordinateRefinementHeadV1, teacher_addressed_refinement_loss_v1,
)
from models.rss_vnext.experts.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6, AXISRigProgramModelV6, AXISSequenceV6,
    RigProgramEventV6, RigTokenKindV6,
)

@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA unavailable"))])
def test_torch_codec_exact_numpy_parity_and_endpoint_masks(device):
    grid=RigCoordinateLatticeV1().grid()
    oracle=RigCoordinateRefinementV1(grid)
    rng=np.random.default_rng(9)
    x=np.r_[[-256.,256.,0.],rng.uniform(-256,256,30000)].reshape(-1,3)
    head=AXISCoordinateRefinementHeadV1(16).to(device)
    t=torch.tensor(x,device=device,dtype=torch.float64)
    coarse,fine=head.encode(t)
    a,b=oracle.encode(x)
    np.testing.assert_array_equal(coarse.cpu().numpy(),a)
    np.testing.assert_array_equal(fine.cpu().numpy(),b)
    np.testing.assert_allclose(head.decode(coarse,fine).cpu().numpy(),oracle.decode(a,b),atol=1e-12,rtol=0)
    assert float(head.radius(coarse).max())<=3**.5/255.+1e-12
    result=head(torch.zeros(1,16,device=device),coarse[:1])
    assert result.positions.tolist()==[[0,0],[0,1]]
    assert torch.isneginf(result.logits[0,:512]).all()
    assert torch.isneginf(result.logits[1,513:]).all()
    predicted=head.predict(result)
    assert predicted[0,2]==512
    assert torch.equal(head.straight_through_decode(result),head.decode(result.coarse,predicted))

def test_refinement_uses_previous_causal_hidden_and_backpropagates_to_axis():
    torch.manual_seed(3)
    cfg=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_sequence_length=12,max_pointer_entities=8,coord_bins=1024,
        coord_min=-256,coord_max=256,coordinate_policy="CORE_TAIL_V1")
    axis=AXISRigProgramModelV6(cfg)
    head=AXISCoordinateRefinementHeadV1(16)
    xyz=torch.tensor([[.1,-.4,100.3],[.2,-.3,.4]],dtype=torch.float64)
    coarse,fine=head.encode(xyz)
    seq=AXISSequenceV6.from_events([
        RigProgramEventV6(RigTokenKindV6.BOS),
        RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=tuple(coarse[0].tolist())),
        RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=tuple(coarse[1].tolist()),pointer_a=0),
    ],device=torch.device("cpu"))
    scene=torch.randn(1,4,16,requires_grad=True)
    out=axis(scene,seq)
    out["hidden"].retain_grad()
    addr=torch.tensor([[0,1],[0,2]])
    loss,result=teacher_addressed_refinement_loss_v1(head,seq,out,event_addresses=addr,source_xyz=xyz)
    assert result.positions.tolist()==[[0,2]]
    assert result.logits.shape==(1,1025)
    assert torch.isfinite(loss)
    (loss+head.straight_through_decode(result).square().mean()).backward()
    assert out["hidden"].grad[0,0].abs().sum()>0
    assert out["hidden"].grad[0,1:].count_nonzero()==0
    assert head.predictor[-1].weight.grad.abs().sum()>0
    assert head.cell_embedding.weight.grad.abs().sum()>0
    assert axis.kind_embedding.weight.grad.abs().sum()>0
    assert scene.grad.abs().sum()>0
    assert axis.coord_head.weight.grad is None
    # No fine label can silently change the previously selected coarse cell.
    wrong=xyz.clone();wrong[0,2]=-100.
    with pytest.raises(ValueError,match="COARSE_DRIFT"):
        teacher_addressed_refinement_loss_v1(head,seq,out,event_addresses=addr,source_xyz=wrong)
    with pytest.raises(ValueError,match="TEACHER_EVENT"):
        teacher_addressed_refinement_loss_v1(head,seq,out,event_addresses=torch.tensor([[0,0],[0,2]]),source_xyz=xyz)

def test_no_active_cells_no_loss_and_noncontiguous_prediction():
    head=AXISCoordinateRefinementHeadV1(8)
    coarse,fine=head.encode(torch.zeros(2,3,3))
    coarse=coarse.transpose(0,1);fine=fine.transpose(0,1)
    hidden=torch.randn(3,2,8,requires_grad=True)
    result=head(hidden,coarse)
    assert result.logits.shape==(0,1025)
    loss=head.loss(result,fine)
    assert loss==0
    loss.backward()
    assert hidden.grad.count_nonzero()==0
    assert torch.equal(head.predict(result),fine)
    fine=fine.clone();fine[0,0,0]=513
    with pytest.raises(ValueError,match="FINE_TOKEN"):
        head.loss(result,fine)
    coarse,fine=head.encode(torch.full((2,3,3),100.) )
    result=head(hidden,coarse.transpose(0,1))
    pred=head.predict(result)
    assert torch.equal(pred.reshape(-1,3)[result.positions[:,0],result.positions[:,1]],result.logits.argmax(-1))
