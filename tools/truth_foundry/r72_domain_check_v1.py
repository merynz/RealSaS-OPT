"""Private R70/R72 candidate bridge. Never an F16, role or sign authority."""
from pathlib import Path
import hashlib
import json
import numpy as np
from tools.truth_foundry.component_domain_v2 import Leaf, Domain, validate_inventory, field_batches
from tools.truth_foundry.surface_embedding_v2 import inspect_embedding


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(r70, r72, r70_pin, r72_pin):
    roots = [Path(r70).resolve(), Path(r72).resolve()]
    manifests = []
    for root, pin in zip(roots, (r70_pin, r72_pin)):
        p = root / 'MANIFEST.json'
        if sha(p) != pin:
            raise ValueError('MANIFEST_PIN_DRIFT')
        manifests.append(json.loads(p.read_text()))

    def read(index, relative):
        p = (roots[index] / relative).resolve()
        if not p.is_relative_to(roots[index]) or not p.is_file() or sha(p) != manifests[index][relative]:
            raise ValueError('EVIDENCE_DRIFT:' + relative)
        return p

    suffix = '/F03_DOMAIN_CANDIDATES.json'
    names = sorted(k[:-len(suffix)] for k in manifests[1] if k.endswith(suffix))
    if not names or set(names) != {k.split('/')[0] for k in manifests[1] if k.endswith('/WORKING_RECIPE.json')}:
        raise ValueError('ACTOR_COVERAGE')
    out = []
    for n in names:
        a = json.loads(read(0, n + '/NATIVE_REVIEW.json').read_text())
        p = read(1, n + suffix)
        d = json.loads(p.read_text())
        recipe = json.loads(read(1, n + '/WORKING_RECIPE.json').read_text())
        if d['actor_key'] != recipe['actor_key'] or d['actor_key'][1:] != [a['source_sha256'], a['scene_sha256']] or d['actor_key'][0] not in [x['actor_id'] for x in a['actor_addresses']]:
            raise ValueError('ACTOR_IDENTITY')
        with np.load(read(0, n + '/NATIVE_ADDRESS_DIAGNOSTIC.npz'), allow_pickle=False) as g, np.load(read(1, n + '/F04_SLR_REFINEMENT.npz'), allow_pickle=False) as s:
            v, f, ids, roles = g['vertices'], g['triangles'], s['source_face_id'], s['slr_candidate']
            if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu' or f.min() < 0 or f.max() >= len(v):
                raise ValueError('GEOMETRY_DOMAIN')
            shell = g['vertex_shell'][f[:, 0]]
            if not np.array_equal(ids, np.arange(len(f))) or s['teacher_valid'].any() or g['teacher_valid'].any() or not np.all(g['vertex_shell'][f] == shell[:, None]):
                raise ValueError('FACE_ADDRESS_OR_AUTHORITY')
            if roles.shape != (len(f),) or not np.isin(roles, [-1, 0, 1, 2, 3]).all():
                raise ValueError('LEGACY_ROLE_DOMAIN')
            leaves, domains, emb = [], [], []
            order = np.argsort(shell, kind='stable')
            groups = np.split(order, np.flatnonzero(np.diff(shell[order])) + 1)
            by = {x['shell']: x for x in d['components']}
            if set(by) != set(shell.tolist()) or len(by) != len(d['components']):
                raise ValueError('SHELL_DOMAIN')
            for ix in groups:
                k = int(shell[ix[0]])
                r = by[k]
                kind = {-1: 'UNKNOWN', 0: 'OPEN', 1: 'CLOSED_CANDIDATE'}[r['state']]
                if len(ix) != r['faces']:
                    raise ValueError('SHELL_FACE_COUNT')
                leaves.append(Leaf(k, tuple(ids[ix].tolist()), (k,), kind))
                domains.append(Domain(k, (k,), sha(p)))
                if kind == 'CLOSED_CANDIDATE':
                    emb.append(dict(shell=k, **inspect_embedding(v, f[ix])))
            result = validate_inventory(shell, leaves, domains, native_face_ids=ids)
            batches = sum(sl.stop - sl.start for _, sl in field_batches(leaves, query_count=13, pair_budget=5))
            if batches != 13 * len(leaves):
                raise ValueError('QUERY_TRUNCATION')
            out.append(dict(actor=n, inventory=result, scheduled_leaf_query_pairs=batches, embedding=emb,
                legacy_slr_counts={str(k): int((roles == k).sum()) for k in [-1, 0, 1, 2, 3]},
                v8_role_transport='REVIEW_REQUIRED_NO_ORDINAL_CAST', render_membership='REVIEW_REQUIRED_INDEPENDENT_OF_SLR',
                stage_ab_admitted=False, source_pose_admitted=False, teacher_admission=False))
    return out


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    for name in ('r70', 'r72', 'r70_pin', 'r72_pin'):
        p.add_argument(name)
    a = p.parse_args()
    print(json.dumps(check(a.r70, a.r72, a.r70_pin, a.r72_pin), indent=2))
