"""Independent base-level glTF material replay; candidate only, never admission.

Accepts OPAQUE/BLEND straight source color, including reviewed glTF specular
and specular-glossiness diffuse policies, with explicit bilinear repeat. Unsupported
material policies HOLD. No mip/derivative, alpha coverage or canonical-frame
claim is made. The original native artifacts are read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .first97_appearance_inventory_v1 import audit_view, checked, require, sha256
else:
    from first97_appearance_inventory_v1 import audit_view, checked, require, sha256

RGB_TOL = 5e-5
UV_TOL = 1e-6


def srgb_to_linear(value):
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def sample_linear_repeat(image, uv):
    """glTF top-left UV, texel centers, repeat; decode before filtering."""
    h, w = image.shape[:2]
    xy = (uv.astype(np.float64) % 1) * [w, h] - 0.5
    ij = np.floor(xy).astype(np.int64)
    frac = xy - ij
    x, y = ij.T
    fx, fy = frac.T[:, :, None]
    return (image[y % h, x % w] * (1-fx)*(1-fy)
            + image[y % h, (x+1) % w] * fx*(1-fy)
            + image[(y+1) % h, x % w] * (1-fx)*fy
            + image[(y+1) % h, (x+1) % w] * fx*fy)


def source_color_terms(mat):
    """Straight source color, never effective opacity or BRDF equivalence."""
    ext = mat.get('extensions', {})
    require(isinstance(ext, dict) and set(ext) <= {'KHR_materials_specular', 'KHR_materials_pbrSpecularGlossiness', 'KHR_materials_unlit'}, 'UNSUPPORTED_MATERIAL_EXTENSION')
    require(mat.get('alphaMode', 'OPAQUE') in ('OPAQUE', 'BLEND'), 'UNSUPPORTED_ALPHA_MODE')
    require(all(isinstance(v, dict) for v in ext.values()), 'MATERIAL_EXTENSION_DOMAIN')
    if 'KHR_materials_unlit' in ext:
        require(ext == {'KHR_materials_unlit': {}}, 'CONFLICTING_OR_INVALID_UNLIT_POLICY')
        p = mat.get('pbrMetallicRoughness', {})
        return p.get('baseColorFactor', [1,1,1,1]), p.get('baseColorTexture'), 'KHR_MATERIALS_UNLIT_SOURCE_BASE_COLOR'
    if 'KHR_materials_pbrSpecularGlossiness' in ext:
        require('KHR_materials_specular' not in ext, 'CONFLICTING_MATERIAL_WORKFLOWS')
        p = ext['KHR_materials_pbrSpecularGlossiness']
        return p.get('diffuseFactor', [1,1,1,1]), p.get('diffuseTexture'), 'SPECULAR_GLOSSINESS_SOURCE_DIFFUSE'
    p = mat.get('pbrMetallicRoughness', {})
    return p.get('baseColorFactor', [1,1,1,1]), p.get('baseColorTexture'), 'METALLIC_ROUGHNESS_SOURCE_BASE_COLOR'


def replay(root, receipt, angle, camera):
    inventory = audit_view(root, receipt, angle, camera)
    hashes = receipt['files']
    scene, addresses, resources = [json.loads(checked(root, p, hashes).read_text()) for p in ('SOURCE_SCENE.json', 'ADDRESS_TABLE.json', 'resources/INDEX.json')]
    image_map = {r['image']: r for r in resources}
    require(len(image_map) == len(resources), 'DUPLICATE_RESOURCE')
    cache = {}
    with np.load(checked(root, 'RAW_ACCESSORS.npz', hashes), allow_pickle=False) as raw, np.load(checked(root, 'NATIVE_GEOMETRY.npz', hashes), allow_pickle=False) as geom, np.load(checked(root, f'views/AZ{angle:03d}/HITS.npz', hashes), allow_pickle=False) as hit:
        face, bary, uv = hit['source_face'], hit['barycentric'], hit['uv']
        base = hit['base_rgba']
        n = len(face)
        source_mask = hit['eligible'] & hit['material_valid']
        rgb = np.zeros((n, 3), np.float32)
        replay_valid = np.zeros(n, bool)
        material_ids = np.full(n, -1, np.int32)
        claimed = np.zeros(n, bool)
        reports = []
        for address in addresses:
            start, count = int(address['face_start']), int(address['face_count'])
            sel = np.flatnonzero((face >= start) & (face < start+count))
            if not len(sel):
                continue
            require(not claimed[sel].any(), 'OVERLAPPING_NATIVE_FACE_ADDRESS')
            claimed[sel] = True
            report = dict(prefix=address['prefix'], hits=len(sel), replay_valid_hits=0)
            reports.append(report)
            try:
                prim = scene['meshes'][scene['nodes'][address['node']]['mesh']]['primitives'][address['primitive']]
                mid = prim.get('material', -1)
                require(mid == address['material'] and mid >= 0, 'MATERIAL_ADDRESS')
                material_ids[sel] = mid
                mat = scene['materials'][mid]
                require(prim.get('mode', 4) == 4 and not prim.get('extensions') and 'COLOR_0' not in prim['attributes'], 'UNSUPPORTED_PRIMITIVE')
                factor_value, tex, color_policy = source_color_terms(mat)
                report.update(source_color_policy=color_policy, alpha_mode=mat.get('alphaMode','OPAQUE'), opacity_authority=False)
                tri = raw['a'+str(prim['indices'])].reshape(-1,3)
                require(len(tri) == count and tri.dtype.kind in 'iu', 'INDEX_DOMAIN')
                local_face = face[sel]-start
                corners = tri[local_face]
                require(np.array_equal(geom['native_face_ids'][face[sel]], face[sel]) and np.array_equal(geom['triangles'][face[sel]]-address['vertex_start'], corners), 'FACE_INDEX_REPLAY')
                factor = np.asarray(factor_value, dtype=np.float64)
                require(factor.shape == (4,) and np.isfinite(factor).all() and np.all((factor >= 0) & (factor <= 1)), 'BASE_FACTOR_DOMAIN')
                valid = source_mask[sel].copy()
                uv_error = None
                if tex is None:
                    pred = np.broadcast_to(factor, (len(sel),4))
                else:
                    require(not tex.get('extensions') and tex.get('texCoord', 0) == 0, 'UNSUPPORTED_TEXTURE_COORDINATE')
                    texture = scene['textures'][tex['index']]
                    require(not texture.get('extensions'), 'UNSUPPORTED_TEXTURE_EXTENSION')
                    sampler = scene['samplers'][texture['sampler']]
                    require(sampler.get('magFilter') == 9729 and sampler.get('wrapS',10497) == sampler.get('wrapT',10497) == 10497, 'UNSUPPORTED_BASE_LEVEL_SAMPLER')
                    uv_accessor = prim['attributes']['TEXCOORD_0']
                    source_uv = raw['a'+str(uv_accessor)]
                    require(source_uv.dtype.kind == 'f' and source_uv.ndim == 2 and source_uv.shape[1] == 2, 'UNSUPPORTED_UV_ACCESSOR')
                    query_uv = (source_uv[corners] * bary[sel,:,None]).sum(1)
                    require(np.isfinite(query_uv).all(), 'NONFINITE_REPLAY_UV')
                    uv_delta = np.max(np.abs(query_uv-uv[sel]), axis=1)
                    valid &= hit['uv_valid'][sel] & (uv_delta <= UV_TOL)
                    uv_error = float(uv_delta[hit['uv_valid'][sel]].max()) if hit['uv_valid'][sel].any() else None
                    image_id = texture['source']
                    if image_id not in cache:
                        entry = image_map[image_id]
                        file = checked(root, 'resources/'+entry['file'], hashes)
                        require(entry['sha256'] == hashes['resources/'+entry['file']], 'RESOURCE_INDEX_DRIFT')
                        with Image.open(file) as im:
                            require(im.format in ('PNG','JPEG') and im.mode in ('RGB','RGBA'), 'UNSUPPORTED_TEXTURE_ENCODING')
                            image = np.asarray(im.convert('RGBA'), dtype=np.float64)/255
                        image[:,:,:3] = srgb_to_linear(image[:,:,:3])
                        cache[image_id] = image
                    pred = sample_linear_repeat(cache[image_id], query_uv) * factor
                delta = np.max(np.abs(pred-base[sel]),axis=1)
                valid &= np.isfinite(delta) & (delta <= RGB_TOL)
                chosen = sel[valid]
                rgb[chosen] = pred[valid,:3]
                replay_valid[chosen] = True
                report.update(material_id=mid, rgba_max_abs=float(delta.max()), uv_max_abs=uv_error, replay_valid_hits=int(valid.sum()), status='REPLAY_PASS' if valid.all() else 'PARTIAL_OR_HOLD')
            except (ValueError, KeyError, OSError, TypeError, IndexError) as e:
                report.update(status='HOLD', reason=str(e))
        result = dict(schema='BUSTED.First97BaseColorReplay.v1', inventory=inventory, color_space='LINEAR_RGB', sampling='BASE_LEVEL_BILINEAR_REPEAT_TEXEL_CENTER', rgb_tolerance=RGB_TOL, uv_tolerance=UV_TOL, hit_count=n, replay_valid_hits=int(replay_valid.sum()), unaddressed_hits=int((~claimed).sum()), material_reports=reports, source_frame='NATIVE_REFERENCE_NOT_CANONICAL_REST', teacher_admission=False, model_batch_bound=False, training_started=False)
        arrays = dict(source_face=face, barycentric=bary, uv=uv, material_id=material_ids, base_color_linear=rgb, replay_valid=replay_valid, source_eligible=hit['eligible'], source_material_valid=hit['material_valid'])
    return result, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--native-root', type=Path, required=True)
    p.add_argument('--scope', required=True)
    p.add_argument('--angle', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    rows = [r for r in manifest['rows'] if r['scope'] == a.scope]
    require(len(rows) == 1, 'SCOPE_IDENTITY')
    row = rows[0]
    root = a.native_root/'actors'/a.scope
    receipt = json.loads(checked(root,'RECEIPT.json',{'RECEIPT.json':row['native_receipt_sha256']}).read_text())
    camera_doc = json.loads(checked(root,'CAMERAS.json',receipt['files']).read_text())
    camera = camera_doc['camera_13'][camera_doc['view_angles'].index(a.angle)]
    report, arrays = replay(root,receipt,a.angle,camera)
    report.update(scope=a.scope, source_id=row['source_id'], archive_sha256=row['archive_sha256'], source_sha256=receipt['source_sha256'], native_receipt_sha256=row['native_receipt_sha256'], manifest_sha256=sha256(a.manifest), reference_pose=receipt['reference_pose'], camera_sha256=receipt['files']['CAMERAS.json'])
    a.output.mkdir(parents=True,exist_ok=False)
    artifact = a.output/'BASE_COLOR_HIT_REPLAY.npz'
    np.savez_compressed(artifact,**arrays)
    report['artifact_sha256'] = sha256(artifact)
    with (a.output/'REPLAY_RECEIPT.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print(json.dumps({k:report[k] for k in ('scope','hit_count','replay_valid_hits','unaddressed_hits','artifact_sha256','teacher_admission')},indent=2))


if __name__ == '__main__':
    main()
