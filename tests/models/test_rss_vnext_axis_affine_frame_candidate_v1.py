import numpy as np
import pytest
import torch
from tools.truth_foundry.native_affine_frame_candidate_v1 import decompose_native_affine_v1
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISSequenceV6,RigProgramEventV6,RigTokenKindV6 as K
from models.rss_vnext.teacher_addressed_student_pivot_fk_v1 import student_axis_pivots_v1,_skin_translation
from models.rss_vnext.axis_spatial_joint_confidence_v1 import source_spatial_joint_confidence_loss_v1


def test_native_affine_parity_and_shear_are_not_rotation_labels():
    a=np.repeat(np.eye(4)[None],5,axis=0)
    r=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    s=np.array([[2.,.4,0.],[.4,1.,0.],[0.,0.,.5]])
    f=np.diag([-1.,1.,1.])
    a[0,:3,:3]=2*r
    a[1,:3,:3]=r@s
    a[2,:3,:3]=r@s@f
    a[3,:3,:3]=r@f
    a[4,:3,:3]=np.diag([1.,1.,0.])
    arrays,report=decompose_native_affine_v1(a)
    valid=arrays["affine_numeric_valid"]
    assert valid.tolist()==[True,True,True,True,False]
    assert arrays["rotation_only_similarity_candidate"].tolist()==[True,False,False,False,False]
    assert arrays["reflected"][valid].tolist()==[False,False,True,True]
    np.testing.assert_allclose(
        (arrays["rotation"]@arrays["stretch"]@arrays["reflection"])[valid],
        a[valid,:3,:3],atol=1e-10,rtol=0)
    np.testing.assert_allclose(np.linalg.det(arrays["rotation"][valid]),1.,atol=1e-10,rtol=0)
    assert report["max_relative_reconstruction_error"]<1e-10
    assert report["teacher_admission"] is False
    assert report["affine_execution_qualified"] is False


def test_non_affine_bottom_row_rejected():
    a=np.eye(4)[None]
    a[0,3,2]=.1
    with pytest.raises(ValueError,match="MATRIX_DOMAIN"):
        decompose_native_affine_v1(a)


def test_core_tail_student_pivots_match_actual_codec_and_gradients():
    cfg=AXISRigProgramConfigV6(scene_dim=8,coord_bins=1024,coord_min=-256.,
        coord_max=256.,coordinate_policy="CORE_TAIL_V1")
    ids=cfg.quantize_coordinates(torch.tensor([[.3,0.,-.2],[12.,0.,-.4]]))
    seq=AXISSequenceV6.from_events([RigProgramEventV6(K.BOS),
        RigProgramEventV6(K.JOINT,coord_indices=tuple(ids[0].tolist()),pointer_a=-1),
        RigProgramEventV6(K.JOINT,coord_indices=tuple(ids[1].tolist()),pointer_a=0)],
        device=torch.device("cpu"))
    logits=torch.zeros(1,3,3,1024)
    logits[0,:2].scatter_(-1,ids[...,None],8.)
    logits.requires_grad_()
    pivots=student_axis_pivots_v1(coord_logits=logits,sequence=seq,config=cfg)
    torch.testing.assert_close(pivots,cfg.decode_coordinates(ids),atol=0.,rtol=0.)
    pivots.sum().backward()
    assert logits.grad[0,:2].abs().sum()>0
    assert logits.grad[0,2].abs().sum()==0


def test_forest_root_displacements_are_independent():
    pivots=torch.tensor([[0.,0.,0.],[1.,0.,0.],[3.,0.,0.]])
    rotations=torch.eye(3).expand(1,3,3,3).clone()
    delta=torch.tensor([[[1.,0.,0.],[0.,0.,0.],[-2.,0.,0.]]])
    t=_skin_translation(pivots=pivots,rotations=rotations,parents=(-1,0,-1),root_delta=delta)
    torch.testing.assert_close(t,torch.tensor([[[1.,0.,0.],[1.,0.,0.],[-2.,0.,0.]]]))


def test_spatial_confidence_respects_core_tail_and_forest():
    cfg=AXISRigProgramConfigV6(scene_dim=8,coord_bins=1024,coord_min=-256.,
        coord_max=256.,coordinate_policy="CORE_TAIL_V1",root_policy="NATIVE_FOREST_V1")
    ids=cfg.quantize_coordinates(torch.tensor([[-.5,0.,0.],[.5,0.,0.]]))
    logits=torch.full((2,3,1024),-30.)
    logits.scatter_(-1,ids[...,None],30.)
    logits.requires_grad_()
    kw=dict(predicted_joint_coordinate_logits=logits,source_joint_coordinate_bins=ids,
        source_parent_joint_indices=torch.tensor([-1,-1]),
        source_surface_xyz=torch.tensor([[-.5,.01,0.],[.5,.01,0.]]),
        source_surface_valid_mask=torch.tensor([True,True]),coord_min=-256.,coord_max=256.,
        source_frame_independently_qualified=True,coordinate_config=cfg)
    result=source_spatial_joint_confidence_loss_v1(**kw)
    assert result.covered_joint_count==2 and result.loss<1e-10
    with pytest.raises(ValueError,match="FRAME_DRIFT"):
        source_spatial_joint_confidence_loss_v1(**{**kw,"source_surface_xyz":torch.tensor([[2.,0.,0.],[.5,0.,0.]])})
