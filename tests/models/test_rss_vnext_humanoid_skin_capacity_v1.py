from __future__ import annotations

import pytest

from models.rss_vnext.humanoid_skin_capacity_v1 import (
    HUMANOID_SKIN_CAPACITY_ABI,
    MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS,
    plan_humanoid_skin_capacity_v2,
    qualify_humanoid_skin_capacity_v1,
)
from compiler.rss_vnext.core.rss_vnext_discrete_skin_replay_v1 import (
    _MAX_REPLAY_WEIGHTS,
)


def test_exact_model_and_compiler_capacity_not_two_mismatched_limits():
    assert HUMANOID_SKIN_CAPACITY_ABI == "BUSTED.HumanoidSkinCapacity.v2"
    assert MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS == 32_000_000
    assert MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS == _MAX_REPLAY_WEIGHTS
    assert qualify_humanoid_skin_capacity_v1(
        vertex_count=50_000, joint_count=60,
    ) == 3_000_000
    assert qualify_humanoid_skin_capacity_v1(
        vertex_count=200_000, joint_count=160,
    ) == MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS


def test_real_pieta_source_capacity_without_fake_joint_palette_reduction():
    plan = plan_humanoid_skin_capacity_v2(
        vertex_count=55_794, joint_count=495,
    )
    assert plan.dense_pairs == 27_618_030
    assert plan.dense_fp32_bytes == 110_472_120
    assert plan.geodesic_fp64_bytes == 220_944_240
    assert plan.chunk_count == 55
    assert plan.chunk_dense_fp32_bytes == 1024 * 495 * 4
    assert plan.gpu_throughput_qualified is False
    assert plan.sparse_influence_counts_observed is False


@pytest.mark.parametrize("v,j", [
    (0, 40), (40, 0), (250_000, 200), (-1, 10),
    (True, 495), (55_794, False),
])
def test_out_of_bounds_pairs_abstain(v, j):
    with pytest.raises(ValueError, match="CAPACITY_EXCEEDED"):
        qualify_humanoid_skin_capacity_v1(vertex_count=v, joint_count=j)


@pytest.mark.parametrize("chunk", [0, -1, 8193, 1.5, True])
def test_chunk_policy_rejects_invalid(chunk):
    with pytest.raises(ValueError, match="CHUNK_POLICY_INVALID"):
        plan_humanoid_skin_capacity_v2(
            vertex_count=55_794, joint_count=495, vertex_chunk=chunk,
        )


def test_oversized_actual_workload_is_not_admitted_by_claiming_sparse_weights():
    with pytest.raises(ValueError, match="CAPACITY_EXCEEDED"):
        plan_humanoid_skin_capacity_v2(vertex_count=70_000, joint_count=495)


@pytest.mark.parametrize("v,j,output,pairs",[
    (57484,742,6000,42653128),(36149,1207,6000,43631843),
])
def test_compact_native_output_does_not_forge_global_capacity_admission(v,j,output,pairs):
    from models.rss_vnext.humanoid_skin_capacity_v1 import plan_native_student_skin_workload_v1
    p=plan_native_student_skin_workload_v1(vertex_count=v,joint_count=j,
        output_vertex_upper_bound=output,chain_count_upper_bound=j)
    assert p.global_pairs==pairs
    assert p.host_bone_geodesic_fp32_bytes==4*pairs
    assert p.student_output_fp32_upper_bytes==4*output*j
    assert p.student_three_output_tables_fp32_upper_bytes==12*output*j
    assert p.one_device_distance_chunk_fp32_upper_bytes==512*j*4
    assert p.global_capacity_state=="HOLD"
    assert p.hold_reasons==("GLOBAL_VERTEX_JOINT_CAPACITY",)
    assert not p.gpu_throughput_qualified and not p.training_admitted


def test_native_student_static_bound_is_not_admission():
    from models.rss_vnext.humanoid_skin_capacity_v1 import plan_native_student_skin_workload_v1
    p=plan_native_student_skin_workload_v1(vertex_count=55794,joint_count=495,
        output_vertex_upper_bound=10000,chain_count_upper_bound=32)
    assert p.global_capacity_state=="STATIC_BOUND_ONLY"
    assert p.chain_probability_fp32_upper_bytes==55794*32*4
    assert not p.training_admitted
    with pytest.raises(ValueError,match="WORKLOAD_DOMAIN"):
        plan_native_student_skin_workload_v1(vertex_count=3,joint_count=2,
            output_vertex_upper_bound=4,chain_count_upper_bound=2)
