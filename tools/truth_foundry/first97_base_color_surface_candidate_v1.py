"""Bind native replay hits to the existing numeric surface frame, never admission."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError('BASE_COLOR_BIND_' + reason)


def read(p, expected):
    need(sha(p) == expected, 'HASH_DRIFT:' + str(p))
    return json.loads(Path(p).read_text())


def load(p, expected):
    need(sha(p) == expected, 'HASH_DRIFT:' + str(p))
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def select_queries(xyz, rgb, face, budget):
    # Exact FP32 conflicts across ALL supplied views, before subsampling.
    _, first, inverse, counts = np.unique(xyz, axis=0, return_index=True, return_inverse=True, return_counts=True)
    lo = np.full((len(first), 3), np.inf, np.float32)
    hi = np.full_like(lo, -np.inf)
    np.minimum.at(lo, inverse, rgb)
    np.maximum.at(hi, inverse, rgb)
    conflict = np.max(hi-lo, axis=1) > 5e-5
    keep = first[~conflict]
    # First cover distinct native faces, then additional points per face.
    order = keep[np.argsort(face[keep], kind='stable')]
    starts = np.r_[True, face[order][1:] != face[order][:-1]] if len(order) else np.empty(0, bool)
    rank = np.arange(len(order)) - np.maximum.accumulate(np.where(starts, np.arange(len(order)), 0))
    selected = order[np.argsort(rank, kind='stable')[:budget]]
    return selected, dict(exact_conflicting_groups=int(conflict.sum()), exact_conflicting_hits=int(counts[conflict].sum()), unique_compatible_points=len(keep))


def bind(manifest, native, summary, frame_dir, surface_dir, replays, scope, budget=65536, *, recovery_summary=None):
    need(type(budget) is int and 1 <= budget <= 65536, 'BUDGET')
    m = json.loads(manifest.read_text())
    rows = [r for r in m['rows'] if r['scope'] == scope]
    need(len(rows) == 1, 'SCOPE')
    row = rows[0]
    nr = read(native/'RECEIPT.json', row['native_receipt_sha256'])
    sm = json.loads(summary.read_text())
    need(sm['schema'] == 'BUSTED.First97NativeTeacherFactory.v1' and sm['teacher_admission'] is False, 'FACTORY_SUMMARY')
    sr = [r for r in sm['rows'] if r['scope'] == scope]
    need(len(sr) == 1 and sr[0]['source_id'] == row['source_id'], 'FACTORY_SCOPE')
    reports = {}; family_origins = {}; report_hashes = {}
    recovery = None
    if recovery_summary is not None:
        recovery = json.loads(recovery_summary.read_text())
        need(recovery['schema'] == 'BUSTED.First97NativeTeacherHoldRecovery.v1' and recovery['baseline_summary_sha256'] == sha(summary) and recovery['baseline_untouched'] is True and recovery['teacher_admission'] is False and recovery['model_batch_bound'] is False, 'RECOVERY_SUMMARY')
    for family, folder in [('frame', frame_dir), ('surface', surface_dir)]:
        meta = sr[0]['families'][family]
        if meta['state'] == 'NUMERIC_CANDIDATE':
            origin = 'baseline'
            receipt = json.loads((folder/'FACTORY_RECEIPT.json').read_text())
            need(receipt['family'] == family and receipt['state'] == 'NUMERIC_CANDIDATE' and receipt['identity']['source_asset_sha256'] == nr['source_sha256'], 'BASELINE_RECEIPT')
        else:
            need(meta['state'] == 'HOLD' and recovery is not None, 'FAMILY_HOLD:' + family)
            recovered = [x for x in recovery['rows'] if x['scope'] == scope and x['family'] == family]
            need(len(recovered) == 1 and recovered[0]['baseline_reason'] == meta['reason'] and recovered[0]['state'] == 'NUMERIC_CANDIDATE', 'RECOVERY_ROW')
            meta = recovered[0]; origin = 'recovery'
            receipt = json.loads((folder/'RECOVERY_RECEIPT.json').read_text())
            identity = receipt['identity']
            need(identity['scope'] == scope and identity['family'] == family and identity['baseline_summary_sha256'] == sha(summary), 'RECOVERY_RECEIPT')
        need(receipt['teacher_admission'] is False and receipt['identity']['native_receipt_sha256'] == row['native_receipt_sha256'] and receipt['files']['REPORT.json'] == meta['report_sha256'], 'FAMILY_RECEIPT')
        r = read(folder/'REPORT.json', meta['report_sha256'])
        if family == 'surface':
            need(receipt['files']['NATIVE_SURFACE_TARGETS.npz'] == r['targets_sha256'], 'SURFACE_RECEIPT')
        family_origins[family] = origin; report_hashes[family] = meta['report_sha256']
        need(r['native_receipt_sha256'] == row['native_receipt_sha256'] and r['source_asset_sha256'] == nr['source_sha256'] and r['teacher_admission'] is False and r['model_batch_bound'] is False, 'FAMILY_IDENTITY')
        reports[family] = r
    fr, sf = reports['frame'], reports['surface']
    t = np.asarray(fr['frame']['canonical_from_reference_yup'], np.float64)
    digest = hashlib.sha256(json.dumps(t.tolist(), separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    need(t.shape == (4,4) and np.isfinite(t).all() and np.array_equal(t, np.asarray(sf['frame']['canonical_from_reference_yup'])) and digest == fr['canonical_frame_sha256'], 'FRAME_DRIFT')
    g = load(native/'NATIVE_GEOMETRY.npz', nr['files']['NATIVE_GEOMETRY.npz'])
    s = load(surface_dir/'NATIVE_SURFACE_TARGETS.npz', sf['targets_sha256'])
    ids = g['native_face_ids']; vids = s['native_vertex_rows']; faces = s['faces']; face_ids = s['native_face_ids']
    need(np.array_equal(ids, np.arange(len(ids))) and np.array_equal(face_ids, g['selected_face_ids']) and np.array_equal(vids[faces], g['triangles'][face_ids]), 'FACE_TRANSPORT')
    want = g['vertices_reference_yup'][vids] @ t[:3,:3].T + t[:3,3]
    err = float(np.max(np.abs(want - s['vertices'])))
    need(err <= 2e-6, 'VERTEX_TRANSPORT')
    lookup = np.full(len(ids), -1, np.int64); lookup[face_ids] = np.arange(len(face_ids))
    chunks = []; sources = []; angles = set()
    for folder, report_sha in replays:
        r = read(folder/'REPLAY_RECEIPT.json', report_sha)
        need(r['schema'] == 'BUSTED.First97BaseColorReplay.v1' and r['scope'] == scope and r['native_receipt_sha256'] == row['native_receipt_sha256'] and r['source_sha256'] == nr['source_sha256'] and r['manifest_sha256'] == sha(manifest) and r['reference_pose'] == nr['reference_pose'] and r['camera_sha256'] == nr['files']['CAMERAS.json'] and r['color_space'] == 'LINEAR_RGB' and r['teacher_admission'] is False, 'REPLAY_IDENTITY')
        angle = r['inventory']['angle']; need(angle not in angles, 'DUPLICATE_VIEW'); angles.add(angle)
        h = load(folder/'BASE_COLOR_HIT_REPLAY.npz', r['artifact_sha256'])
        n = r['hit_count']; f = h['source_face']; b = h['barycentric']; rgb = h['base_color_linear']; mat = h['material_id']
        need(f.shape == mat.shape == (n,) and f.dtype.kind in 'iu' and mat.dtype.kind in 'iu' and b.shape == rgb.shape == (n,3) and b.dtype == rgb.dtype == np.float32 and np.isfinite(b).all() and np.isfinite(rgb).all() and np.all((f>=0)&(f<len(ids))) and np.all(b>=-1e-6) and np.allclose(b.sum(1),1,atol=1e-5,rtol=0) and np.all((rgb>=0)&(rgb<=1)), 'HIT_DOMAIN')
        for k in ('replay_valid','source_eligible','source_material_valid'):
            need(h[k].shape == (n,) and h[k].dtype == np.bool_, 'MASK_DOMAIN')
        valid = h['replay_valid']; need(int(valid.sum()) == r['replay_valid_hits'] and np.all(h['source_eligible'][valid]&h['source_material_valid'][valid]) and np.all(mat[valid]>=0), 'REPLAY_MASK')
        pick = np.flatnonzero(valid & (lookup[f]>=0)); local = lookup[f[pick]]
        # Compute in FP64 then cast once. Cross-check the existing surface archive.
        xyz = ((g['vertices_reference_yup'][g['triangles'][f[pick]]] * b[pick,:,None]).sum(1) @ t[:3,:3].T + t[:3,3]).astype(np.float32)
        check = (s['vertices'][faces[local]] * b[pick,:,None]).sum(1)
        e = float(np.max(np.abs(xyz-check))) if len(pick) else 0.
        need(e <= 2e-6 and np.all(np.abs(xyz)<=1.000001), 'QUERY_TRANSPORT')
        chunks.append(dict(query_xyz=xyz, native_face=f[pick].astype(np.int64), barycentric=b[pick], material_id=mat[pick].astype(np.int64), rgb_linear=rgb[pick], source_angle=np.full(len(pick),angle,np.int16), source_hit=pick.astype(np.int64)))
        sources.append(dict(angle=angle, report_sha256=report_sha, artifact_sha256=r['artifact_sha256'], hit_count=n, selected_surface_hits=len(pick), transport_max_abs=e))
    need(bool(chunks), 'NO_REPLAYS')
    a = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    ix, stats = select_queries(a['query_xyz'], a['rgb_linear'], a['native_face'], budget)
    out = {k:v[ix][None] for k,v in a.items()}
    out['numeric_candidate_mask'] = np.ones((1,len(ix)), bool)
    out['trainer_mask'] = np.zeros((1,len(ix)), bool)
    return out, dict(schema='BUSTED.First97BaseColorSurfaceCandidate.v1', scope=scope, source_id=row['source_id'], source_asset_sha256=nr['source_sha256'], native_receipt_sha256=row['native_receipt_sha256'], manifest_sha256=sha(manifest), factory_summary_sha256=sha(summary), frame_report_sha256=report_hashes['frame'], surface_report_sha256=report_hashes['surface'], family_origins=family_origins, recovery_summary_sha256=sha(recovery_summary) if recovery_summary is not None else None, canonical_frame_sha256=digest, input_views=sources, selected_surface_faces=len(face_ids), observed_faces=int(len(np.unique(a['native_face']))), sampled_faces=int(len(np.unique(out['native_face']))), query_count=len(ix), input_queries=len(a['native_face']), vertex_transport_max_abs=err, **stats, coordinate_authority='NUMERIC_DISPLAY_FRAME_CANDIDATE', near_surface_compatibility_verified=False, teacher_admission=False, model_batch_bound=False, training_started=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','native','summary','frame-dir','surface-dir','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--recovery-summary',type=Path); p.add_argument('--scope',required=True); p.add_argument('--replay',nargs=2,action='append',required=True,metavar=('DIR','REPORT_SHA256')); p.add_argument('--budget',type=int,default=65536)
    a=p.parse_args(); out,r=bind(a.manifest,a.native,a.summary,a.frame_dir,a.surface_dir,[(Path(d),h) for d,h in a.replay],a.scope,a.budget,recovery_summary=a.recovery_summary)
    a.output.mkdir(parents=True,exist_ok=False); artifact=a.output/'BASE_COLOR_SURFACE_CANDIDATE.npz'; np.savez_compressed(artifact,**out); r['artifact_sha256']=sha(artifact)
    (a.output/'REPORT.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n'); print(json.dumps(r,indent=2))


if __name__ == '__main__':
    main()
