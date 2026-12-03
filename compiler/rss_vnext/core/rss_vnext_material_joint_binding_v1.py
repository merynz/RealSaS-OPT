from __future__ import annotations

"""Independent material articulation address court, no learned-model execution.

This checks the predicted bank's bijection into the emitted causal JOINT
events. It does not certify semantic ownership, pose correctness, or that
the learned scores were optimal. Embedded MIRA replay independently checks
skin using the serialized bound joint hidden rows.
"""
import numpy as np

SCHEMA="RSSvNext.MaterialJointAddressBinding.v1"
KEYS={"material_articulation_xyz","material_joint_addresses"}
# Existing AXIS V6 product coordinate ABI. No receipt-controlled scale.
COORD_BINS=256
COORD_MIN=-1.
COORD_MAX=1.


def validate_material_joint_binding_v1(arrays,events,*,joint_count):
    if type(joint_count) is not int or not 1<=joint_count<=1024:
        raise RuntimeError("MATERIAL_JOINT_PROOF_COUNT")
    if not KEYS<=set(arrays):
        raise RuntimeError("MATERIAL_JOINT_PROOF_MISSING")
    xyz=np.asarray(arrays["material_articulation_xyz"])
    order=np.asarray(arrays["material_joint_addresses"])
    if (xyz.shape!=(1,joint_count,3) or xyz.dtype.kind!="f"
        or not np.isfinite(xyz).all() or (xyz<COORD_MIN).any() or (xyz>COORD_MAX).any()
        or order.shape!=(joint_count,) or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order),np.arange(joint_count))):
        raise RuntimeError("MATERIAL_JOINT_PROOF_DOMAIN")
    # Identical FP64 round-to-nearest-even as native selector.
    bins=np.rint((xyz[0].astype(np.float64)-COORD_MIN)/
        (COORD_MAX-COORD_MIN)*(COORD_BINS-1)).astype(np.int64)
    joints=[e for e in events if e["kind"]==2]
    if len(joints)!=joint_count:
        raise RuntimeError("MATERIAL_JOINT_PROOF_EVENT_COUNT")
    if not np.array_equal(np.asarray([e["coord_indices"] for e in joints]),bins[order]):
        raise RuntimeError("MATERIAL_JOINT_PROOF_PIVOT_DRIFT")
    return {"material_joint_binding_schema":SCHEMA,
            "material_joint_binding_count":joint_count}
