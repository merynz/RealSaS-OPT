from __future__ import annotations

"""Branch-contiguous source ordering must NOT change rig/skin/motion identity."""

import pytest
import torch

from models.rss_vnext.branch_centric_joint_address_v1 import (
    branch_causal_joint_address_v1,
    reorder_native_joint_columns_v1,
    restore_native_joint_columns_v1,
)
from models.rss_vnext.contracts import RSSvNextConfig


def _dense_tree(n=495):
    # BODY chain (0..49) and four 64/86-joint wing families under body joint 25.
    lengths = (86, 86, 64, 64)
    parents = [-1] + list(range(0, 49))
    rest = [[0., 0., float(i)/50] for i in range(50)]
    for branch, count in enumerate(lengths):
        start = len(parents)
        parents.append(25)
        rest.append([1. + branch, 0., .5])
        for k in range(1, count):
            parents.append(start + k - 1)
            rest.append([1. + branch, k/float(count), .5])
    while len(parents) < n:
        k=len(parents)
        parents.append(k-1)
        rest.append([10., (k-n)/float(n), 0.])
    return (
        torch.tensor(parents,dtype=torch.long),
        torch.tensor(rest,dtype=torch.float32),
    )


def test_pieta_density_identity_skin_and_pose_are_permutation_invariant():
    torch.manual_seed(72)
    parents, rest = _dense_tree()
    mapping = branch_causal_joint_address_v1(
        source_parent=parents, source_rest_xyz=rest,
        body_template_joint_mask=torch.arange(len(parents)) < 50,
    )
    mapping.validate()
    assert len(mapping.new_to_source)==495
    assert mapping.branch_count >= 6
    assert torch.equal(
        mapping.source_to_new[mapping.new_to_source],
        torch.arange(495),
    )
    assert (mapping.causal_parent[1:] < torch.arange(1,495)).all()
    gt_skin=torch.rand(137,495)
    gt_skin=gt_skin/gt_skin.sum(-1,keepdim=True)
    poses=torch.eye(4)[None,None].repeat(1,7,495,1,1)
    poses[0,:,:,0:3,3]=torch.randn(7,495,3)
    ordered_skin=reorder_native_joint_columns_v1(
        values=gt_skin,mapping=mapping,joint_axis=1,
    )
    ordered_poses=reorder_native_joint_columns_v1(
        values=poses,mapping=mapping,joint_axis=2,
    )
    assert torch.allclose(
        ordered_skin @ ordered_poses[0,0,:,0:3,3],
        gt_skin @ poses[0,0,:,0:3,3],atol=1.e-5,rtol=1.e-5,
    )
    assert torch.equal(
        restore_native_joint_columns_v1(
            values=ordered_skin,mapping=mapping,joint_axis=1,
        ),gt_skin,
    )
    assert torch.equal(
        restore_native_joint_columns_v1(
            values=ordered_poses,mapping=mapping,joint_axis=2,
        ),poses,
    )


def test_cycle_and_disconnected_source_are_rejected():
    parents,rest=_dense_tree()
    corrupted=parents.clone()
    corrupted[1]=2
    corrupted[2]=1
    with pytest.raises(ValueError,match="CYCLE|DISCONNECTED"):
        branch_causal_joint_address_v1(
            source_parent=corrupted,source_rest_xyz=rest,
        )


def test_large_capacity_is_explicit_and_baseline_is_preserved():
    cfg=RSSvNextConfig()
    assert cfg.axis_config().max_sequence_length==4096
    assert cfg.axis_config().max_pointer_entities==1024
    dense=cfg.with_dense_auxiliary_capacity(
        joint_count=512,auxiliary_event_reserve=2048,
    )
    assert dense.axis_config().max_sequence_length>=512*6+2048
    assert dense.axis_config().max_pointer_entities>=512
    assert cfg.axis_config().max_sequence_length==4096
    with pytest.raises(ValueError):
        cfg.with_dense_auxiliary_capacity(
            joint_count=5000,auxiliary_event_reserve=2048,
        )
