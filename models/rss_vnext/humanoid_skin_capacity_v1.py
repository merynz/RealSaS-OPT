from __future__ import annotations

"""BUSTED v1 single mesh/joint budget for MIRA, CAS and Compiler replay.

This is a memory admission contract, NOT a measured throughput claim. Real
CUDA/CAS stress measurements can change it only in a versioned release.
"""

HUMANOID_SKIN_CAPACITY_ABI = "BUSTED.HumanoidSkinCapacity.v1"
MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS = 8_000_000


def qualify_humanoid_skin_capacity_v1(*, vertex_count: int, joint_count: int) -> int:
    if (
        type(vertex_count) is not int or type(joint_count) is not int
        or vertex_count < 3 or joint_count < 1
        or vertex_count * joint_count > MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS
    ):
        raise ValueError("BUSTED_HUMANOID_SKIN_PAIR_CAPACITY_EXCEEDED")
    return vertex_count * joint_count


__all__ = [
    "HUMANOID_SKIN_CAPACITY_ABI",
    "MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS",
    "qualify_humanoid_skin_capacity_v1",
]
