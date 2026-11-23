from __future__ import annotations

"""Source-only native R3 queries train the SAME predicted skin field without
source mesh topology/GT normals entering student conditioning.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)
from models.rss_vnext.native_source_skin_field_v1 import (
    ADMISSION,SCHEMA,SourceNativeR3SkinFieldTeacherV1,
    native_r3_mira_skin_loss_v1,
)


def _source(*, overlap=False):
    verts=torch.tensor([
        [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
        [0.,0.,0. if overlap else .03],
        [1.,0.,0. if overlap else .03],
        [0.,1.,0. if overlap else .03],
    ])
    witness=NativeFaceLayerSamplesV1(
        vertices=verts,
        faces=torch.tensor([[0,1,2],[3,4,5]],dtype=torch.long),
        face_layer_ids=torch.tensor([0,1],dtype=torch.long),
        face_component_ids=torch.tensor([1,2],dtype=torch.long),
        sample_face_ids=torch.tensor([0,1],dtype=torch.long),
        sample_barycentric=torch.tensor([[.2,.3,.5],[.2,.3,.5]]),
        source_asset_sha256="a"*64,layer_namespace_sha256="b"*64,
    )
    skin=torch.zeros(6,2)
    skin[:3,0]=1.
    skin[3:,1]=1.
    teacher=SourceNativeR3SkinFieldTeacherV1(
        source_face_witness=witness,native_skin=skin,
        source_qualification_key="qualified",
        axis_teacher_sequence_sha256="c"*64,
        native_skin_joint_order_sha256="d"*64,
        sample_mask=torch.tensor([True,True]),
    )
    receipt={
        "schema":SCHEMA,
        "admission_status":ADMISSION,
        "dataset_manifest_sha256":"e"*64,
        "source_asset_sha256":witness.source_asset_sha256,
        "source_face_witness_sha256":witness.receipt_sha256(),
        "teacher_receipt_sha256":teacher.receipt_sha256(),
        "native_skin_sha256":tensor_sha256_v1(skin),
        "axis_teacher_sequence_sha256":"c"*64,
        "native_skin_joint_order_sha256":"d"*64,
        "source_geometry_rig_skin_share_original_asset_identity":True,
        "source_surface_barycentric_is_native_not_student_nearest":True,
        "source_skin_visible_only_to_loss":True,
        "rights_source_qualified":True,
    }
    return teacher,{"qualified":receipt}


class _IRIS(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(3,8)
    def query(self,planes,xyz):
        return {"H":self.proj(xyz)}


class _MIRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(8,2)
        self.received_normals="UNSET"
    def forward(self,h,xyz,hidden,logits,seq,*,vertex_normals=None):
        self.received_normals=vertex_normals
        return (
            F.softmax(self.proj(h),dim=-1),
            torch.ones(1,2,dtype=torch.bool),
            torch.zeros(1,2,3),
        )


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.iris=_IRIS()
        self.mira=_MIRA()
        self.cfg=SimpleNamespace(iris=SimpleNamespace(local_feature_dim=8))


def test_same_field_r3_source_skin_gradients_and_no_gt_normal_leak():
    model=_Model()
    teacher,registry=_source()
    state=SimpleNamespace(scene_triplanes=torch.ones(1,3,2,2,2))
    seq=SimpleNamespace(kind_ids=torch.tensor([[1,2,2]]))
    loss,parts=native_r3_mira_skin_loss_v1(
        model=model,state=state,
        axis_hidden=torch.zeros(1,3,8),
        axis_skin_code_logits=torch.zeros(1,3,8),
        axis_teacher_sequence=seq,
        teacher=teacher,registry=registry,
        dataset_manifest_sha256="e"*64,
        axis_sequence_sha256="c"*64,
    )
    assert parts["qualified_point_count"]==2
    assert model.mira.received_normals is None
    loss.backward()
    assert model.iris.proj.weight.grad is not None
    assert model.mira.proj.weight.grad is not None
    assert torch.isfinite(model.iris.proj.weight.grad).all()


def test_same_xyz_different_slr_surface_weights_must_not_be_mixed():
    model=_Model()
    teacher,registry=_source(overlap=True)
    with pytest.raises(ValueError,match="OVERLAPPING_SLR_IDENTITY"):
        native_r3_mira_skin_loss_v1(
            model=model,
            state=SimpleNamespace(scene_triplanes=torch.ones(1,3,2,2,2)),
            axis_hidden=torch.zeros(1,3,8),
            axis_skin_code_logits=torch.zeros(1,3,8),
            axis_teacher_sequence=SimpleNamespace(
                kind_ids=torch.tensor([[1,2,2]]),
            ),
            teacher=teacher,registry=registry,
            dataset_manifest_sha256="e"*64,
            axis_sequence_sha256="c"*64,
        )


def test_missing_external_source_admission_rejected():
    teacher,_=_source()
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        teacher.replay(
            trusted_registry={},
            dataset_manifest_sha256="e"*64,
            expected_axis_sequence_sha256="c"*64,
        )
