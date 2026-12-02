import pytest
import torch
from models.rss_vnext.reference_slrm_dual_branch_v1 import (
    HeadFrameV1, crop_normalized_intrinsics_v1, overlap_weight_v1,
    blend_signed_overlap_v1, DualBranchStateV1, DualOverlapConfigV1,
    query_dual_overlap_v1, measure_branch_overlap_v1, ReferenceGridV1,
)


def test_head_similarity_and_projection_invariance():
    for center,scale in [((.1,-.2,.6),.25),((-.2,.1,.8),.4)]:
        frame=HeadFrameV1(center,scale)
        xyz=torch.tensor([[.2,.1,.7],[-.3,.2,.5]])
        torch.testing.assert_close(frame.head_to_body(frame.body_to_head(xyz)),xyz)
        cam=torch.eye(4)
        cam[:3,3]=torch.tensor([0.,0.,2.])
        head_cam=frame.c2w_to_head(cam)
        local=(xyz-cam[:3,3])@cam[:3,:3]
        head=(frame.body_to_head(xyz)-head_cam[:3,3])@head_cam[:3,:3]
        torch.testing.assert_close(head,local/scale)
        torch.testing.assert_close(head[:,:2]/head[:,2:],local[:,:2]/local[:,2:])
    with pytest.raises(ValueError,match="HEAD_FRAME"):
        HeadFrameV1((0.,0.,0.),0.).validate()


def test_crop_intrinsics_reproject_original_pixels():
    k=torch.tensor([[[1.2,.1,.5],[0.,1.3,.4],[0.,0.,1.]]])
    boxes=torch.tensor([[20,10,80,60]])
    out=crop_normalized_intrinsics_v1(k,boxes,height=100,width=100)
    point=torch.tensor([.1,.2,1.])
    uv=k@point
    actual=out@point
    expected=torch.stack(((100*uv[:,0]-20)/60,(100*uv[:,1]-10)/50,uv[:,2]),-1)
    torch.testing.assert_close(actual,expected)


def test_compact_overlap_and_scale_calibration():
    frame=HeadFrameV1((0.,0.,0.),1.)
    xyz=torch.tensor([[[0.,0.,0.],[.075,0.,0.],[.1,0.,0.],[.2,0.,0.]]])
    w=overlap_weight_v1(xyz,frame,inner_half_extent=.05,outer_half_extent=.1)
    torch.testing.assert_close(w,torch.tensor([[1.,.5,0.,0.]]))
    a=torch.ones_like(w)
    b=-a
    f=blend_signed_overlap_v1(a,b,w,head_to_body_field_scale=2.)
    torch.testing.assert_close(f,torch.tensor([[-2.,-.5,1.,1.]]))
    with pytest.raises(ValueError,match="OVERLAP_DOMAIN"):
        blend_signed_overlap_v1(a,b,w,head_to_body_field_scale=0.)


class AnalyticField:
    def __init__(self,value,color):
        self.value=value
        self.color=color
    def __call__(self,planes,xyz):
        f=xyz[...,0]*0+self.value
        p=xyz.new_tensor([0.,1.,0.,0.]).expand(*f.shape,4)
        return dict(field=f,rgb=torch.ones_like(xyz)*self.color,
                    semantic=p,deformation_raw=torch.zeros_like(xyz))


def test_overlap_preserves_body_outside_and_head_inside():
    frame=HeadFrameV1((0.,0.,0.),1.)
    state=DualBranchStateV1(torch.zeros(1),torch.zeros(1),frame,"a"*64,"b"*64,"c"*64)
    config=DualOverlapConfigV1(ReferenceGridV1((8,8,8)),
        "PAPER_HEAD_025_FULL_EXTENT",.05,.1,2.).validate()
    xyz=torch.tensor([[[0.,0.,0.],[.075,0.,0.],[.3,0.,0.]]])
    a,b=AnalyticField(1.,0.),AnalyticField(-1.,1.)
    out=query_dual_overlap_v1(a,b,state,xyz,config,level=0)
    torch.testing.assert_close(out["field"],torch.tensor([[-2.,-.5,1.]]))
    torch.testing.assert_close(out["rgb"][0,:,0],torch.tensor([1.,.5,0.]))
    m=measure_branch_overlap_v1(a,b,state,xyz,inner_half_extent=.05,outer_half_extent=.1)
    assert m["overlap_samples"]==1 and m["sign_disagreement"]==1.
