"""Read-only First97 appearance census. No material or trainer admission."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SCHEMA = 'BUSTED.First97AppearanceInventory.v1'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(root, relative, hashes):
    path = root / relative
    expected = hashes.get(relative)
    require(isinstance(expected, str) and len(expected) == 64, 'UNPINNED:' + relative)
    require(path.is_file(), 'MISSING_LOCAL:' + relative)
    require(sha256(path) == expected, 'HASH_DRIFT:' + relative)
    return path


def audit_view(root, receipt, angle, camera):
    prefix = f'views/AZ{angle:03d}/'
    names = ('HITS.npz', 'ALL_PIXELS.npz', 'ALL_RGBA.png')
    hashes = receipt['files']
    paths = [checked(root, prefix + n, hashes) for n in names]
    with np.load(paths[0], allow_pickle=False) as h, np.load(paths[1], allow_pickle=False) as p:
        rgba = p['linear_rgba_premultiplied']
        require(rgba.ndim == 3 and rgba.shape[2] == 4, 'PIXEL_RGBA_SHAPE')
        height, width = rgba.shape[:2]
        offsets = h['offsets']
        base, effective = h['base_rgba'], h['effective_rgba']
        n = len(base)
        require(offsets.dtype.kind in 'iu' and offsets.shape == (height*width+1,) and offsets[0] == 0 and offsets[-1] == n and np.all(offsets[1:] >= offsets[:-1]), 'CSR_OFFSETS')
        for name, value in [('base', base), ('effective', effective), ('pixels', rgba)]:
            require(np.issubdtype(value.dtype, np.floating) and np.isfinite(value).all() and np.all((value >= 0) & (value <= 1)), 'RGBA_DOMAIN:' + name)
        require(base.shape == effective.shape == (n, 4), 'HIT_RGBA_SHAPE')
        face, bary, uv = h['source_face'], h['barycentric'], h['uv']
        require(face.shape == (n,) and face.dtype.kind in 'iu' and np.all((face >= 0) & (face < receipt['faces'])), 'NATIVE_FACE_ADDRESS')
        require(bary.shape == (n,3) and np.isfinite(bary).all() and np.all(bary >= -1e-5) and np.allclose(bary.sum(1), 1, atol=1e-5, rtol=0), 'BARYCENTRIC_DOMAIN')
        require(uv.shape == (n,2), 'UV_SHAPE')
        for key in ('eligible', 'material_valid', 'uv_valid'):
            require(h[key].shape == (n,) and h[key].dtype == np.bool_, 'HIT_MASK:' + key)
        require(np.isfinite(uv[h['uv_valid']]).all(), 'UV_DOMAIN')
        for key in ('composite_numeric_valid', 'graphics_source_candidate', 'equal_depth_hold', 'trainer_mask'):
            require(p[key].shape == (height,width) and p[key].dtype == np.bool_, 'PIXEL_MASK:' + key)
        counts = np.diff(offsets)
        pixels = np.flatnonzero(counts == 1)
        hits = offsets[pixels]
        good = h['eligible'][hits] & h['material_valid'][hits] & (effective[hits,3] == 1) & p['composite_numeric_valid'].ravel()[pixels] & ~p['equal_depth_hold'].ravel()[pixels]
        pixels, hits = pixels[good], hits[good]
        error = float(np.max(np.abs(rgba.reshape(-1,4)[pixels,:3] - base[hits,:3]))) if len(hits) else None
        with Image.open(paths[2]) as image:
            require(image.mode == 'RGBA' and image.size == (width,height), 'PNG_LAYOUT')
            alpha_error = float(np.max(np.abs(np.asarray(image)[...,3]/255.0-rgba[...,3])))
        return dict(angle=angle, camera_13=camera, resolution=[width,height],
                    artifact_status='AVAILABLE_VERIFIED', base_color_status='PRODUCED_UNBOUND',
                    base_color_authority='NATIVE_HIT_BASE_RGBA_CANDIDATE_REPLAY_REQUIRED',
                    artifacts={name:dict(path=prefix+name, sha256=hashes[prefix+name], bytes=path.stat().st_size) for name,path in zip(names,paths)},
                    hit_count=n, material_valid_hits=int(h['material_valid'].sum()), eligible_hits=int(h['eligible'].sum()), uv_valid_hits=int(h['uv_valid'].sum()),
                    opaque_single_hit_pixels=len(hits), opaque_single_hit_base_rgb_max_abs=error,
                    base_effective_rgba_max_abs=float(np.max(np.abs(base-effective))) if n else None,
                    png_alpha_max_abs=alpha_error, graphics_candidate_pixels=int(p['graphics_source_candidate'].sum()), trainer_mask_pixels=int(p['trainer_mask'].sum()),
                    consumer_binding='NOT_VERIFIED', independent_material_replay=False, teacher_admission=False)


def audit_manifest(manifest_path, native_root, scopes=(), angles=()):
    manifest = json.loads(manifest_path.read_text())
    rows = manifest['rows']
    require(len(rows) == manifest['expected_actors'] and len({r['scope'] for r in rows}) == len(rows), 'ACTOR_CENSUS')
    require(len({r['source_id'] for r in rows}) == manifest['expected_sources'], 'SOURCE_CENSUS')
    require(set(scopes) <= {r['scope'] for r in rows}, 'UNKNOWN_SCOPE')
    results = []
    for row in rows:
        if scopes and row['scope'] not in scopes:
            continue
        item = dict(scope=row['scope'], source_id=row['source_id'], archive_sha256=row['archive_sha256'], native_receipt_sha256=row['native_receipt_sha256'], views=[])
        results.append(item)
        root = native_root / 'actors' / row['scope']
        try:
            receipt_path = checked(root, 'RECEIPT.json', {'RECEIPT.json':row['native_receipt_sha256']})
            receipt = json.loads(receipt_path.read_text())
            item.update(source_sha256=receipt['source_sha256'], reference_pose=receipt['reference_pose'], variant=receipt.get('variant'))
            camera_path = checked(root, 'CAMERAS.json', receipt['files'])
            cameras = json.loads(camera_path.read_text())
            item['camera_sha256'] = receipt['files']['CAMERAS.json']
            view_angles = cameras['view_angles']
            require(len(view_angles) == len(cameras['camera_13']) and len(set(view_angles)) == len(view_angles), 'CAMERA_CENSUS')
            require(set(angles) <= set(view_angles), 'UNKNOWN_ANGLE')
            for angle, camera in zip(view_angles, cameras['camera_13']):
                if angles and angle not in angles:
                    continue
                try:
                    item['views'].append(audit_view(root, receipt, angle, camera))
                except (ValueError, KeyError, OSError, TypeError) as e:
                    item['views'].append(dict(angle=angle, artifact_status='MISSING' if str(e).startswith('MISSING_LOCAL:') else 'UNKNOWN', reason=str(e), teacher_admission=False))
        except (ValueError, KeyError, OSError, TypeError) as e:
            item['artifact_status'] = 'MISSING' if str(e).startswith('MISSING_LOCAL:') else 'UNKNOWN'
            item['reason'] = str(e)
    return dict(schema=SCHEMA, manifest_sha256=sha256(manifest_path), manifest_commit=manifest['manifest_commit'], expected_sources=manifest['expected_sources'], expected_actors=manifest['expected_actors'], audited_actors=len(results), audited_sources=len({r['source_id'] for r in results}), verified_views=sum(v['artifact_status']=='AVAILABLE_VERIFIED' for r in results for v in r['views']), rows=results, teacher_admission=False, model_batch_bound=False, training_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope', action='append', default=[])
    parser.add_argument('--angle', type=int, action='append', default=[])
    args = parser.parse_args()
    report = audit_manifest(args.manifest, args.native_root, args.scope, args.angle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}, indent=2))


if __name__ == '__main__':
    main()
