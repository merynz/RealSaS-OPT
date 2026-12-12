"""Exact positive source-skin support, not physical attachment authority."""
import numpy as np
from .native_source_gauge_v8 import _valid
from .native_reference_render_plan_v1 import array_digest_v1


def _need(ok, why):
    if not ok:
        raise ValueError('FACTORY_ACTION_SUPPORT_' + why)


def measure_native_action_support_v1(raw_candidate, *, source_node):
    """Return exact support and source-world translation response coefficients.

    No weight threshold, nearest point, legal DOF, or semantic inference.
    A node may affect both a body surface and an independently named object.
    """
    a, _ = _valid(raw_candidate)
    p, pal, f = a['parent_ids'], a['palette_node_ids'], a['faces']
    ptr, col, w = a['indptr'], a['columns'], a['weights']
    n = len(a['bind_vertices'])
    _need(type(source_node) is int and 0 <= source_node < len(p)
          and p.ndim == pal.ndim == 1 and p.dtype.kind == 'i'
          and pal.dtype.kind in 'iu' and len(np.unique(pal)) == len(pal)
          and np.all((p >= -1) & (p < len(p)))
          and np.all((pal >= 0) & (pal < len(p))), 'GRAPH')
    _need(ptr.shape == (n+1,) and ptr.dtype.kind in 'iu' and ptr[0] == 0
          and ptr[-1] == len(col) == len(w) and np.all(np.diff(ptr.astype(np.int64)) > 0)
          and col.ndim == w.ndim == 1 and col.dtype.kind in 'iu'
          and w.dtype.kind == 'f' and np.all((col >= 0) & (col < len(pal)))
          and np.isfinite(w).all() and np.all(w > 0), 'CSR')
    _need(f.ndim == 2 and f.shape[1] == 3 and len(f) > 0
          and f.dtype.kind in 'iu' and np.all((f >= 0) & (f < n)), 'FACES')
    descendants = np.zeros(len(p), dtype=bool)
    for j in range(len(p)):
        seen = set()
        k = j
        while k != -1:
            _need(k not in seen, 'CYCLE')
            seen.add(k)
            k = int(p[k])
        descendants[j] = source_node in seen
    count = np.diff(ptr.astype(np.int64))
    rows = np.repeat(np.arange(n), count)
    selected = descendants[pal[col]]
    hit = np.bincount(rows, weights=selected, minlength=n)
    mass = np.bincount(rows, weights=w.astype(np.float64)*selected, minlength=n)
    total = np.bincount(rows, weights=w.astype(np.float64), minlength=n)
    _need(np.max(abs(total-1.)) <= 1e-5, 'WEIGHT_SUM')
    full, partial = hit == count, hit > 0
    exclusive = np.flatnonzero(full[f].all(1))
    affected = np.flatnonzero(partial[f].any(1))
    return dict(source_node=source_node, source_candidate_sha256=raw_candidate['candidate_sha256'],
                descendants=descendants, exclusive_face_ids=exclusive,
                affected_face_ids=affected, vertex_translation_mass=mass,
                exclusive_face_ids_sha256=array_digest_v1(exclusive),
                attachment_qualified=False, legal_dof_qualified=False,
                teacher_admission=False)
