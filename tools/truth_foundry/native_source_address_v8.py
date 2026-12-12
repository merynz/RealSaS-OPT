"""Diagnostic glTF source-row transport. No Factory qualification or pose authority."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import numpy as np

ATTR = '_BUSTED_SOURCE_ROW'
URI = 'busted_source_rows_v8.bin'


def require(ok, reason):
    if not ok:
        raise ValueError('FACTORY_SOURCE_ADDRESS_' + reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _integer_rows(x, n):
    a = np.asarray(x)
    require(a.ndim == 1 and a.dtype.kind in 'iuf' and np.isfinite(a).all(), 'ROW_DOMAIN')
    require(np.all(a == np.floor(a)) and np.all((a >= 1) & (a <= n)), 'ROW_RANGE')
    return a.astype(np.int64) - 1


def tag_scene(doc, records, n, *, shared_accessor_rows=False):
    """Append one FLOAT SCALAR attribute per native primitive; source doc unchanged.

    Current scope: one source mesh instance per mesh; no compressed primitives.
    Row zero in the transported domain is reserved for missing values.
    Explicit shared-accessor profile reuses the identical native row interval.
    """
    from .native_source_shared_rows_v1 import claim_shared_source_rows_v1
    require(0 < n <= 2**24 and type(shared_accessor_rows) is bool, 'FLOAT32_EXACT_CAP')
    out = deepcopy(doc)
    for k in ('buffers', 'bufferViews', 'accessors'):
        require(isinstance(out.get(k), list), 'GLTF_DOMAIN')
    require(not any(b.get('uri') == URI for b in out['buffers']), 'URI_COLLISION')
    meshes = out['meshes']; nodes = out['nodes']
    mesh_nodes = [i for i, x in enumerate(nodes) if 'mesh' in x]
    require(len({nodes[i]['mesh'] for i in mesh_nodes}) == len(mesh_nodes), 'SHARED_MESH_INSTANCE_HOLD')
    # The initial strict path covers the entire source mesh domain, no silent exclusions.
    expected = {(i, nodes[i]['mesh'], j) for i in mesh_nodes for j in range(len(meshes[nodes[i]['mesh']]['primitives']))}
    actual = [(p['node'], p['mesh'], p['primitive']) for p in records]
    require(len(set(actual)) == len(actual) and set(actual) == expected, 'PRIMITIVE_DOMAIN_HOLD')
    seen = np.zeros(n, dtype=bool); blob = bytearray(); bi = len(out['buffers'])
    domains={}; row_accessors={}; cursor=0
    for p in records:
        start, count = p['vertex_start'], p['vertex_count']
        require(type(start) is int and type(count) is int and 0 <= start < start+count <= n, 'PRIMITIVE_ROW_RANGE')
        prim = meshes[p['mesh']]['primitives'][p['primitive']]; attrs = prim['attributes']
        require(ATTR not in attrs and attrs == p['attributes'], 'PRIMITIVE_ATTRIBUTE_DRIFT')
        require(prim.get('mode', 4) == 4 and not prim.get('extensions'), 'PRIMITIVE_UNSUPPORTED')
        require(out['accessors'][attrs['POSITION']]['count'] == count, 'POSITION_COUNT_DRIFT')
        if shared_accessor_rows:
            node=nodes[p['node']]
            require(p.get('skin')==node.get('skin'), 'PRIMITIVE_SKIN_DRIFT')
            resolved, fresh=claim_shared_source_rows_v1(domains,node=p['node'],mesh=p['mesh'],skin=node.get('skin'),primitive=prim,count=count,next_row=cursor)
            require(start==resolved, 'SHARED_ROW_ADDRESS_DRIFT')
            if not fresh:
                attrs[ATTR]=row_accessors[start]
                continue
            cursor+=count
        require(not seen[start:start+count].any(), 'PRIMITIVE_ROW_OVERLAP')
        seen[start:start+count] = True
        payload = np.arange(start+1, start+count+1, dtype=np.float32).astype('<f4').tobytes()
        vi = len(out['bufferViews']); ai = len(out['accessors'])
        out['bufferViews'].append(dict(buffer=bi, byteOffset=len(blob), byteLength=len(payload), target=34962))
        out['accessors'].append(dict(bufferView=vi, componentType=5126, count=count, type='SCALAR', min=[start+1], max=[start+count]))
        attrs[ATTR] = ai; blob.extend(payload); row_accessors[start]=ai
    require(seen.all(), 'ROW_COVERAGE')
    out['buffers'].append(dict(uri=URI, byteLength=len(blob)))
    return out, bytes(blob)

def audit_rows(row_values, triangles, xyz, source_faces, expected_xyz, *, tolerance=2e-5):
    """Validate actual transported IDs. Reorder only by explicit ID, never XYZ.

    Face multiset comparison is cyclic-orientation preserving, not a corner ABI.
    Duplicate source faces and degenerate index triples are held explicitly.
    """
    expected_xyz = np.asarray(expected_xyz, dtype=np.float64); n = len(expected_xyz)
    require(expected_xyz.shape == (n, 3) and n > 0 and np.isfinite(expected_xyz).all(), 'EXPECTED_XYZ')
    require(np.isfinite(tolerance) and 0 < tolerance <= 2e-5, 'TOLERANCE')
    row = _integer_rows(row_values, n)
    require(len(row) == n and np.array_equal(np.sort(row), np.arange(n)), 'ROW_BIJECTION')
    xyz = np.asarray(xyz, dtype=np.float64)
    require(xyz.shape == (n, 3) and np.isfinite(xyz).all(), 'EVALUATED_XYZ')
    f = np.asarray(triangles); sf = np.asarray(source_faces)
    for a in (f, sf):
        require(a.ndim == 2 and a.shape[1] == 3 and a.dtype.kind in 'iu' and len(a) > 0 and np.all((a >= 0) & (a < n)), 'FACE_DOMAIN')
        require(np.all(np.diff(np.sort(a, axis=1), axis=1) > 0), 'DEGENERATE_FACE_HOLD')
    def orient(a):
        a = np.asarray(a, dtype=np.int64)
        a = a[np.arange(len(a))[:, None], (np.argmin(a, axis=1)[:, None]+np.arange(3))%3]
        return a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]
    require(len(np.unique(np.sort(sf, axis=1), axis=0)) == len(sf), 'DUPLICATE_FACE_HOLD')
    require(np.array_equal(orient(row[f]), orient(sf)), 'ORIENTED_FACE_DRIFT')
    ordered = np.empty_like(xyz); ordered[row] = xyz
    err = np.linalg.norm(ordered-expected_xyz, axis=1)
    result = dict(vertices=n, faces=len(sf), reordered_rows=int(np.count_nonzero(row != np.arange(n))),
        max_l2=float(err.max()), rms_l2=float(np.sqrt(np.mean(err**2))), tolerance=tolerance,
        explicit_row_bijection=True, oriented_face_multiset_equal=True,
        evaluated_xyz_within_tolerance=bool(err.max() <= tolerance),
        full_node_world_join_qualified=False, corner_provenance_qualified=False,
        teacher_admission=False)
    return result, ordered


def source_corner_addresses(row_values, triangles, source_faces, source_corner_ids, n):
    """Map evaluated triangle/corner addresses using transported row IDs only.

    A unique unordered source triple identifies its face; cyclic winding must
    agree. This establishes topology addresses, not measured UV/material truth.
    """
    row = _integer_rows(row_values, n)
    require(len(row) == n and np.array_equal(np.sort(row), np.arange(n)), 'ROW_BIJECTION')
    f, sf, sc = map(np.asarray, (triangles, source_faces, source_corner_ids))
    for a in (f, sf):
        require(a.ndim == 2 and a.shape[1] == 3 and a.dtype.kind in 'iu'
                and len(a) > 0 and np.all((a >= 0) & (a < n)), 'FACE_DOMAIN')
        require(np.all(np.diff(np.sort(a, axis=1), axis=1) > 0), 'DEGENERATE_FACE_HOLD')
    require(sc.shape == sf.shape and sc.dtype.kind in 'iu' and np.all(sc >= 0)
            and len(np.unique(sc)) == sc.size, 'CORNER_ID_DOMAIN')
    require(len(f) == len(sf), 'FACE_COUNT_DRIFT')
    def canonical(a):
        a = a.astype(np.int64, copy=False)
        shift = (np.argmin(a, axis=1)[:, None] + np.arange(3)) % 3
        b = np.take_along_axis(a, shift, axis=1)
        order = np.lexsort((b[:, 2], b[:, 1], b[:, 0]))
        return b, shift, order
    require(len(np.unique(np.sort(sf, axis=1), axis=0)) == len(sf), 'DUPLICATE_FACE_HOLD')
    a, ashift, ao = canonical(row[f]); b, bshift, bo = canonical(sf)
    require(np.array_equal(a[ao], b[bo]), 'ORIENTED_FACE_DRIFT')
    face = np.empty(len(f), dtype=np.int64); face[ao] = bo
    corners = np.empty_like(f, dtype=np.int64)
    corners[ao[:, None], ashift[ao]] = sc[bo[:, None], bshift[bo]]
    return face, corners


def audit_corner_uv(row_values, triangles, source_faces, source_corner_ids,
                    source_uv, source_valid, measured_uv, n, *, tolerance=1e-6):
    """Compare measured glTF-convention UVs on exact addressed corners.

    Caller must separately prove exporter/importer UV-set and convention identity.
    Invalid source UV rows are excluded, never treated as zero observations.
    """
    require(np.isfinite(tolerance) and 0 < tolerance <= 1e-6, 'UV_TOLERANCE')
    face, corners = source_corner_addresses(row_values, triangles, source_faces, source_corner_ids, n)
    uv, valid, measured = map(np.asarray, (source_uv, source_valid, measured_uv))
    require(uv.shape == (len(face), 3, 2) and measured.shape == uv.shape
            and valid.shape == (len(face),) and valid.dtype.kind == 'b', 'UV_DOMAIN')
    sc = np.asarray(source_corner_ids); flat = np.argsort(sc.ravel())
    indices = flat[np.searchsorted(sc.ravel()[flat], corners)]
    target = uv.reshape(-1, 2)[indices]
    mask = valid[face]
    require(np.isfinite(target[mask]).all() and np.isfinite(measured[mask]).all(), 'UV_NONFINITE')
    err = np.abs(measured[mask] - target[mask])
    max_abs = float(err.max(initial=0))
    return dict(faces=len(face), addressed_corners=int(corners.size),
                measured_valid_faces=int(mask.sum()), max_uv_abs=max_abs if mask.any() else None,
                uv_within_tolerance=bool(mask.any() and max_abs <= tolerance),
                corner_provenance_qualified=False, teacher_admission=False), face, corners
