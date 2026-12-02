import pytest
import torch
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import (
    NativeStageBPlanV1,stage_b_cfg_masks_v1,stage_b_min_snr_loss_v1,
)
from models.rss_vnext.reference_slrm_construction_v1 import (
    stage_b_input_from_canonical_v1,restore_square_view_bank_v1,
    predicted_head_frame_v1,project_head_boxes_v1,
)


def test_stage_b_progressive_and_actor_grouped_dropout():
    plan=NativeStageBPlanV1((2,3,4),8).validate()
    assert [plan.resolution(i) for i in (0,1,2,4,5,8)]==[512,512,768,768,1024,1024]
    with pytest.raises(ValueError,match="CURRICULUM_COMPLETE"):
        plan.resolution(9)
    im,cl=stage_b_cfg_masks_v1(torch.tensor([.01,.075,.125,.5]))
    assert im.reshape(2,4,6)[:, :, 0].tolist()==[[True,False,False,True]]*2
    assert cl.reshape(2,4,6)[:, :, 0].tolist()==[[False,False,True,True]]*2
    assert (im.reshape(8,6)==im.reshape(8,6)[:,:1]).all()


def test_stage_b_min_snr_gradient_exact():
    p=torch.ones(2,1,1,1,requires_grad=True)
    t=torch.zeros_like(p)
    alphas=torch.tensor([.9,.5])
    loss=stage_b_min_snr_loss_v1(p,t,torch.tensor([0,1]),alphas)
    torch.testing.assert_close(loss,torch.tensor((5/9+1)/2))
    loss.backward()
    torch.testing.assert_close(p.grad.flatten(),torch.tensor([5/9,1.]))


def test_reference_preprocessing_white_pad_and_native_crop():
    rgb=torch.zeros(1,3,64,32)
    cropped=stage_b_input_from_canonical_v1(rgb,height=64,width=32)
    assert cropped.shape==(1,3,64,32)
    # central crop retains black actor; bicubic edge pixels can mix.
    assert not cropped[:,:,8:-8,8:-8].any()
    bank=restore_square_view_bank_v1(torch.zeros(1,6,3,64,32))
    assert bank.shape==(1,6,3,1024,1024)
    assert bank[...,512,0].eq(1).all()
    assert not bank[...,512,512].any()


def test_predicted_head_frame_and_view_crop_no_native_truth():
    vertices=torch.tensor([[-.1,-.1,.6],[.1,-.1,.6],[-.1,.1,.8],[.1,.1,.8],[0.,0.,-.6]])
    semantic=torch.tensor([[0.,1.,0.,0.]]*4+[[0.,0.,1.,0.]])
    frame=predicted_head_frame_v1(vertices,semantic,scale_policy="PAPER_HEAD_025_FULL_EXTENT",face_probability=.7,margin=1.5)
    torch.testing.assert_close(torch.tensor(frame.center_body),torch.tensor([0.,0.,.7]))
    assert frame.body_units_per_head_unit==pytest.approx(1.2)
    c2w=torch.eye(4).repeat(6,1,1);c2w[:,2,3]=2.
    box=project_head_boxes_v1(frame,scale_policy="PAPER_HEAD_025_FULL_EXTENT",c2w=c2w,
                             ortho_extent=torch.full((6,),2.),image_size=100)
    assert box.shape==(1,6,4)
    assert box[0,0].tolist()==[42,42,58,58]
    with pytest.raises(ValueError,match="SUPPORT_HOLD"):
        predicted_head_frame_v1(vertices,semantic*0,scale_policy="PAPER_HEAD_025_FULL_EXTENT",face_probability=.7,margin=1.5)
