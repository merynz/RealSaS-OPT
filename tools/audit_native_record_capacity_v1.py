from __future__ import annotations

"""Read-only native record capacity audit for an existing numeric witness.

Accepts the historical numeric NPZ schema used by the Pieta V4 witness; not
Factory preparation, training admission or a new source of native truth.
The trial frame is a diagnostic affine transform, not a product frame.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from models.rss_vnext.material_corner_fans_v1 import material_corner_fans_v1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1, native_material_record_targets_v1


def audit_capacity(path: Path, *, expected_sha256: str, spacings, capacities):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("RECORD_CAPACITY_SOURCE_DIGEST_DRIFT")
    from io import BytesIO
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        raw = torch.from_numpy(data['source_rest_xyz_f32'])
        faces = torch.from_numpy(data['source_faces_i32']).long()
        uv = torch.from_numpy(data['source_uv_f32'])
        joints = torch.from_numpy(data['source_joint_indices_4_i32'])
        weights = torch.from_numpy(data['source_skin_weights_4_f32'])
        poses = torch.from_numpy(data['source_7_poses_xyz_f32'])
        joint_nodes = torch.from_numpy(data['source_skin_joint_node_ids_i32'])
    n = len(raw)
    if (raw.shape != (n, 3) or uv.shape != (n, 2) or joints.shape != (n, 4)
            or weights.shape != joints.shape or poses.ndim != 3 or poses.shape[1:] != raw.shape
            or joint_nodes.ndim != 1 or not len(joint_nodes)
            or len(joint_nodes.unique()) != len(joint_nodes)
            or any(not bool(torch.isfinite(x).all()) for x in (raw, uv, weights, poses))
            or bool((weights < 0).any()) or bool(((joints < 0) | (joints >= len(joint_nodes))).any())):
        raise ValueError("RECORD_CAPACITY_SOURCE_DOMAIN")
    low, high = raw.amin(0), raw.amax(0)
    extent = (high - low).max()
    if not bool(extent > 0):
        raise ValueError("RECORD_CAPACITY_FRAME_DOMAIN")
    center, scale = (low + high) / 2, 2 / extent
    xyz = (raw - center) * scale
    fan = material_corner_fans_v1(faces, n)
    corner_uv = uv[faces]
    rows = []
    for spacing in spacings:
        for cap in capacities:
            start = perf_counter()
            t = native_material_record_targets_v1(xyz, faces,
                policy=MaterialRecordPolicyV1((-1., -1., -1.), spacing, cap))
            elapsed = perf_counter() - start
            p = len(t.counts)
            checks = dict(faces=torch.equal(t.restore_faces(), faces),
                corner_uv=torch.equal(t.restore_corners(t.encode_corners(corner_uv)), corner_uv),
                vertex_fields=all(torch.equal(v[t.raw_vertex_ids][t.raw_to_flat], v)
                    for v in (raw, uv, joints, weights)),
                poses=torch.equal(poses[:, t.raw_vertex_ids][:, t.raw_to_flat], poses))
            if not all(checks.values()):
                raise RuntimeError("RECORD_CAPACITY_ROUNDTRIP_DRIFT")
            from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1
            levels=MaterialOrientedPointerV1._route_levels(p)
            route_scores=sum(min(MaterialOrientedPointerV1.ROUTE_RADIX, count) for _,count,_ in levels)
            rows.append(dict(spacing=spacing, max_vertices=cap, records=p,
                mean_vertices_per_record=n/p, cross_record_faces=int(t.cross_record.sum()),
                cross_record_fraction=float(t.cross_record.double().mean()),
                padded_slots=p*cap, padded_slot_ratio=p*cap/n,
                max_owner_faces=int(t.owner_offsets.diff().max()),
                historical_flat_pointer_record_score_upper_bound=2*len(faces)*p,
                radix8_pointer_record_score_upper_bound=2*len(faces)*route_scores,
                partition_seconds=elapsed, exact_roundtrip=checks))
    tri = raw.double()[faces]
    area2 = torch.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0], dim=-1).norm(dim=-1)
    return dict(schema="RSSvNext.NativeRecordCapacityAudit.v1", authority="READ_ONLY_NATIVE_WITNESS_MEASUREMENT",
        source_npz_sha256=expected_sha256, native_geometry=fan.summary(),
        native_joint_count=len(joint_nodes), native_pose_count=len(poses),
        native_zero_area_faces=int((area2 == 0).sum()),
        native_skin_max_sum_error=float((weights.sum(-1)-1).abs().max()),
        trial_frame=dict(center=center.tolist(), scale=float(scale), policy="AABB_CENTER_MAX_EXTENT_2_FP32_DIAGNOSTIC"),
        trials=rows, model_fit_performed=False, training_admission=False, product_qualification=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--spacing', nargs='+', type=float, required=True)
    parser.add_argument('--capacity', nargs='+', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit_capacity(args.source, expected_sha256=args.expected_sha256,
        spacings=args.spacing, capacities=args.capacity)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
