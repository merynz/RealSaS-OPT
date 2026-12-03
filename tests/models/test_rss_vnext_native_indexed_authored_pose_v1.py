import torch
import pytest
from models.rss_vnext.native_indexed_authored_pose_v1 import (
    SCHEMA,ADMISSION,NativeIndexedAuthoredPoseV1,native_indexed_authored_pose_loss_v1,
)
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices
from tests.models.test_rss_vnext_native_r3_skin_field_v1 import _source

def test_authored_native_pose_exact_and_bad_skin_without_mstar():
    t,_=_source()
    w=t.source_face_witness
    m=torch.eye(4).repeat(1,2,2,1,1)
    m[0,:,1,0,3]=torch.tensor([.25,.5])
    y=posed_lbs_from_joint_matrices(w.vertices[None],t.native_skin[None],m)
    mask=torch.ones(y.shape[:3],dtype=torch.bool)
    pose=NativeIndexedAuthoredPoseV1(m,y,mask)
    receipt=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256="e"*64,source_qualification_key=t.source_qualification_key,
        source_asset_sha256=w.source_asset_sha256,
        native_face_witness_sha256=w.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(t.native_skin),
        axis_teacher_sequence_sha256=t.axis_teacher_sequence_sha256,
        native_skin_joint_order_sha256=t.native_skin_joint_order_sha256,
        source_matrices_sha256=tensor_sha256_v1(m),
        source_posed_vertices_sha256=tensor_sha256_v1(y),
        source_pose_vertex_mask_sha256=tensor_sha256_v1(mask),
        independently_observed_native_pose=True,
        canonical_source_joint_order_verified=True,masked_vertices_lbs_comparable=True,
        source_pose_loss_only=True,rights_source_qualified=True)
    kwargs=dict(pose=pose,witness=w,native_skin=t.native_skin,
        tri=w.faces[w.sample_face_ids],bary=w.sample_barycentric,mass=torch.tensor([.5,.5]),
        registry={t.source_qualification_key+":native_authored_pose":receipt},
        manifest="e"*64,source_key=t.source_qualification_key,
        axis_sequence_sha256=t.axis_teacher_sequence_sha256,
        native_joint_order_sha256=t.native_skin_joint_order_sha256,step=0)
    exact,np,ns=native_indexed_authored_pose_loss_v1(student_skin=t.native_skin[None],**kwargs)
    assert exact.abs()<1.e-7 and np==2 and ns==4
    bad=torch.full_like(t.native_skin[None],.5,requires_grad=True)
    loss,_,_=native_indexed_authored_pose_loss_v1(student_skin=bad,**kwargs)
    assert loss>0
    loss.backward()
    assert bad.grad.abs().sum()>0
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        native_indexed_authored_pose_loss_v1(student_skin=bad,**{**kwargs,"registry":{}})


def test_authored_mixed_rotation_replay_preserves_nonrotation_truth_and_pivot_gradient():
    from models.rss_vnext.native_indexed_chain_deformation_v1 import native_rotation_probes_v1
    t,_=_source()
    w=t.source_face_witness
    source=torch.tensor([[0.,0.,0.],[0.,.5,0.]])
    parents=(-1,0)
    m=native_rotation_probes_v1(source,parents,seed=5)[:,:2].clone()
    m[0,1,1,0,3]+=.25 # independently observed child translation, not rotation-only
    y=posed_lbs_from_joint_matrices(w.vertices[None],t.native_skin[None],m)
    mask=torch.ones(y.shape[:3],dtype=torch.bool)
    pose=NativeIndexedAuthoredPoseV1(m,y,mask)
    receipt=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256="e"*64,source_qualification_key=t.source_qualification_key,
        source_asset_sha256=w.source_asset_sha256,
        native_face_witness_sha256=w.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(t.native_skin),
        axis_teacher_sequence_sha256=t.axis_teacher_sequence_sha256,
        native_skin_joint_order_sha256=t.native_skin_joint_order_sha256,
        source_matrices_sha256=tensor_sha256_v1(m),
        source_posed_vertices_sha256=tensor_sha256_v1(y),
        source_pose_vertex_mask_sha256=tensor_sha256_v1(mask),
        independently_observed_native_pose=True,canonical_source_joint_order_verified=True,
        masked_vertices_lbs_comparable=True,source_pose_loss_only=True,rights_source_qualified=True)
    kw=dict(pose=pose,witness=w,native_skin=t.native_skin,
        tri=w.faces[w.sample_face_ids],bary=w.sample_barycentric,mass=torch.tensor([.5,.5]),
        registry={t.source_qualification_key+":native_authored_pose":receipt},
        manifest="e"*64,source_key=t.source_qualification_key,
        axis_sequence_sha256=t.axis_teacher_sequence_sha256,
        native_joint_order_sha256=t.native_skin_joint_order_sha256,step=0,
        student_skin=t.native_skin[None])
    exact,n,_=native_indexed_authored_pose_loss_v1(**kw,student_fk=(source,source,parents,1.e-5),
        retain_nonrotation=True)
    assert n==2 and exact<1.e-6
    predicted=(source+torch.tensor([[0.,0.,0.],[.2,0.,0.]])).requires_grad_()
    rotation,nr,_=native_indexed_authored_pose_loss_v1(**kw,
        student_fk=(source,predicted,parents,1.e-5))
    mixed,nm,_=native_indexed_authored_pose_loss_v1(**kw,
        student_fk=(source,predicted,parents,1.e-5),retain_nonrotation=True)
    assert nr==1 and nm==2 and mixed>0
    torch.testing.assert_close(mixed,rotation/2,atol=1.e-6,rtol=1.e-5)
    g=torch.autograd.grad(mixed,predicted)[0]
    assert bool(torch.isfinite(g).all()) and g[1].norm()>0
