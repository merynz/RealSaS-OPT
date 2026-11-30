from __future__ import annotations

"""BUSTED humanoid+auxiliary skin workload admission.

The legacy V1 import path is kept for checkpoint/backward compatibility; the
capacity POLICY is V2. This is a bounded workload declaration, NOT evidence of
GPU throughput, source semantic truth, or a trained MIRA checkpoint.

A source skin joint count is not automatically the deployed deform palette.
The caller must preserve source joint indices and explicitly document any
reduction; this guard never silently removes bones or drops influences.
"""

from dataclasses import dataclass

HUMANOID_SKIN_CAPACITY_ABI = "BUSTED.HumanoidSkinCapacity.v2"
MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS = 32_000_000
MAX_HUMANOID_SKIN_DENSE_BYTES_FP32 = 128_000_000
MAX_HUMANOID_SKIN_GEODESIC_BYTES_FP64 = 256_000_000
DEFAULT_VERTEX_CHUNK = 1024
# Bound SciPy's temporary float64 Dijkstra result, not the final FP32 matrix.
MAX_GEODESIC_DIJKSTRA_WORKSPACE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class HumanoidSkinCapacityPlanV2:
    vertex_count: int
    joint_count: int
    dense_pairs: int
    dense_fp32_bytes: int
    geodesic_fp64_bytes: int
    vertex_chunk: int
    chunk_count: int
    chunk_dense_fp32_bytes: int
    schema: str = HUMANOID_SKIN_CAPACITY_ABI
    gpu_throughput_qualified: bool = False
    sparse_influence_counts_observed: bool = False


def qualify_humanoid_skin_capacity_v1(*, vertex_count: int, joint_count: int) -> int:
    """Backward-compatible function, used by actual MIRA and Compiler replay."""
    if (
        type(vertex_count) is not int or type(joint_count) is not int
        or vertex_count < 3 or joint_count < 1
        or vertex_count * joint_count > MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS
    ):
        raise ValueError("BUSTED_HUMANOID_SKIN_PAIR_CAPACITY_EXCEEDED")
    return vertex_count * joint_count


def geodesic_dijkstra_joint_chunk_v1(*,vertex_count:int,joint_count:int)->int:
    qualify_humanoid_skin_capacity_v1(
        vertex_count=vertex_count,joint_count=joint_count,
    )
    row_bytes=(vertex_count+joint_count)*8
    if row_bytes>MAX_GEODESIC_DIJKSTRA_WORKSPACE_BYTES:
        raise ValueError("BUSTED_HUMANOID_GEODESIC_SINGLE_ROW_WORKSPACE")
    return min(joint_count,MAX_GEODESIC_DIJKSTRA_WORKSPACE_BYTES//row_bytes)


def plan_humanoid_skin_capacity_v2(
    *, vertex_count: int, joint_count: int, vertex_chunk: int = DEFAULT_VERTEX_CHUNK,
) -> HumanoidSkinCapacityPlanV2:
    """Return explicit memory bounds; never masquerade as a measured GPU PASS.

    The geodesic matrix is currently dense in the selected implementation.
    This plan bounds it, and records a chunk size for subsequent kernel work.
    It does NOT claim the current product MIRA kernels are fully streamed.
    """
    pairs = qualify_humanoid_skin_capacity_v1(
        vertex_count=vertex_count, joint_count=joint_count,
    )
    if type(vertex_chunk) is not int or not 1 <= vertex_chunk <= 8192:
        raise ValueError("BUSTED_HUMANOID_SKIN_CHUNK_POLICY_INVALID")
    dense_bytes = pairs * 4
    geo_bytes = pairs * 8
    if (
        dense_bytes > MAX_HUMANOID_SKIN_DENSE_BYTES_FP32
        or geo_bytes > MAX_HUMANOID_SKIN_GEODESIC_BYTES_FP64
    ):
        raise ValueError("BUSTED_HUMANOID_SKIN_MEMORY_BUDGET_EXCEEDED")
    chunk = min(vertex_chunk, vertex_count)
    return HumanoidSkinCapacityPlanV2(
        vertex_count=vertex_count,
        joint_count=joint_count,
        dense_pairs=pairs,
        dense_fp32_bytes=dense_bytes,
        geodesic_fp64_bytes=geo_bytes,
        vertex_chunk=chunk,
        chunk_count=(vertex_count + chunk - 1)//chunk,
        chunk_dense_fp32_bytes=chunk*joint_count*4,
    )


@dataclass(frozen=True)
class NativeStudentSkinWorkloadV1:
    """Upper bounds for actual indexed R3, not a total allocator model.

    The global graph and chain context are independent of output addresses.
    A source CSR archive cannot certify the student or compiler capacity.
    """
    vertex_count: int
    joint_count: int
    output_vertex_upper_bound: int
    chain_count_upper_bound: int
    global_pairs: int
    host_bone_geodesic_fp32_bytes: int
    host_chain_distance_fp32_upper_bytes: int
    student_output_fp32_upper_bytes: int
    student_three_output_tables_fp32_upper_bytes: int
    one_device_distance_chunk_fp32_upper_bytes: int
    chain_probability_fp32_upper_bytes: int
    global_capacity_state: str
    hold_reasons: tuple[str, ...]
    gpu_throughput_qualified: bool = False
    training_admitted: bool = False
    schema: str = "BUSTED.NativeStudentSkinWorkload.v1"


def plan_native_student_skin_workload_v1(*,vertex_count:int,joint_count:int,
        output_vertex_upper_bound:int,chain_count_upper_bound:int,
        vertex_chunk:int=512,host_resident:bool=True)->NativeStudentSkinWorkloadV1:
    """Separate actual global work from selected rows; never override V2."""
    if (any(type(x) is not int for x in (vertex_count,joint_count,
            output_vertex_upper_bound,chain_count_upper_bound,vertex_chunk))
        or vertex_count<3 or joint_count<1
        or not 1<=output_vertex_upper_bound<=vertex_count
        or not 1<=chain_count_upper_bound<=joint_count
        or not 1<=vertex_chunk<=8192 or type(host_resident) is not bool):
        raise ValueError("BUSTED_NATIVE_STUDENT_WORKLOAD_DOMAIN")
    pairs=vertex_count*joint_count
    output=output_vertex_upper_bound*joint_count*4
    chain=vertex_count*chain_count_upper_bound*4
    holds=[]
    try:
        qualify_humanoid_skin_capacity_v1(vertex_count=vertex_count,joint_count=joint_count)
    except ValueError:
        holds.append("GLOBAL_VERTEX_JOINT_CAPACITY")
    # Even with compact logits, reciprocal attention and host graph still
    # consume global geometry. This is a separate unresolved resource gate.
    return NativeStudentSkinWorkloadV1(
        vertex_count,joint_count,output_vertex_upper_bound,chain_count_upper_bound,
        pairs,pairs*4 if host_resident else 0,chain if host_resident else 0,
        output,3*output,min(vertex_chunk,vertex_count)*joint_count*4 if host_resident else pairs*4,
        chain,"HOLD" if holds else "STATIC_BOUND_ONLY",tuple(holds),
    )


__all__ = [
    "HUMANOID_SKIN_CAPACITY_ABI",
    "MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS",
    "MAX_HUMANOID_SKIN_DENSE_BYTES_FP32",
    "MAX_HUMANOID_SKIN_GEODESIC_BYTES_FP64",
    "HumanoidSkinCapacityPlanV2",
    "NativeStudentSkinWorkloadV1",
    "plan_native_student_skin_workload_v1",
    "plan_humanoid_skin_capacity_v2",
    "qualify_humanoid_skin_capacity_v1",
    "geodesic_dijkstra_joint_chunk_v1",
    "MAX_GEODESIC_DIJKSTRA_WORKSPACE_BYTES",
]
