"""Source-native loss addresses, independent of neural slots and student mesh.
Candidate evidence only: reference frame, rights and trainer admission stay separate.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

SCHEMA = 'BUSTED.NativeTeacherReplay.v3.1'
INPUTS = ('NATIVE_GEOMETRY.npz', 'NATIVE_SKIN.npz', 'ADDRESS_TABLE.json',
          'MANUAL_FACE_POLICY.npz', 'SURFACE_FIELD.npz')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def replay(root):
    root = Path(root).resolve()
    r = json.loads((root/'RECEIPT.json').read_text())
    need(r['schema'] in ('BUSTED.First97NativeFoundryReceipt.v1',
                         'BUSTED.First97NativeFoundryReceipt.v2') and
         r['teacher_admission'] is False and r['model_batch_bound'] is False,
         'NATIVE_REPLAY_RECEIPT')
    hashes = {}
    for name in INPUTS:
        p = root/name
        need(p.resolve().is_relative_to(root) and p.is_file(), 'NATIVE_REPLAY_INPUT')
        hashes[name] = sha(p)
        need(hashes[name] == r['files'].get(name), 'NATIVE_REPLAY_HASH')
    g, s, p, q = (load(root/n) for n in (INPUTS[0], INPUTS[1], INPUTS[3], INPUTS[4]))
    v, f, ids = (g[k] for k in ('vertices_reference_yup','triangles','native_face_ids'))
    need(v.shape == (r['vertices'],3) and np.isfinite(v).all() and
         f.shape == (r['faces'],3) and f.dtype.kind in 'iu' and
         f.min() >= 0 and f.max() < len(v) and ids.shape == (len(f),) and
         ids.dtype.kind in 'iu' and len(np.unique(ids)) == len(ids), 'NATIVE_REPLAY_GEOMETRY')
    policy_layout = 'FLAT_FACE' if 'native_face_ids' in p else 'PRIMITIVE_FACE'
    if policy_layout == 'FLAT_FACE':
        need(np.array_equal(p['native_face_ids'],ids) and np.array_equal(p['triangles'],f) and
             np.array_equal(p['slr_candidate'],g['slr_candidate']), 'NATIVE_REPLAY_POLICY')
    elif 'primitive_index' in p and 'native_face_index' in p:
        # Historical compact flat policy addresses are (primitive ordinal,
        # primitive-local face index), not global native IDs.
        policy_layout = 'COMPACT_FLAT_PRIMITIVE_ADDRESS'
        need('triangles' not in p and np.array_equal(ids,np.arange(len(f)))
             and all(k in p and k in g and np.array_equal(p[k],g[k])
                     for k in ('slr_candidate','scope_candidate','domain_candidate'))
             and p['slr_candidate_valid'].dtype==np.bool_
             and np.array_equal(p['slr_candidate_valid'],p['slr_candidate']>=0)
             and p['trainer_mask'].dtype==np.bool_
             and p['trainer_mask'].shape==(len(f),) and not p['trainer_mask'].any()
             and all(p[k].shape==(len(f),) and p[k].dtype.kind in 'iu'
                     for k in ('primitive_index','native_face_index')),
             'NATIVE_REPLAY_COMPACT_POLICY_DRIFT')
    else:
        need(not any(k in p for k in ('triangles','slr_candidate','primitive_index','native_face_index')),
             'NATIVE_REPLAY_MIXED_POLICY')
    selected = g['selected_face_ids']
    need(selected.ndim == 1 and len(np.unique(selected)) == len(selected) == r['selected_faces'] and
         np.isin(selected,ids).all(), 'NATIVE_REPLAY_SCOPE')
    face = q['surface_face']; bary = q['surface_barycentric'].astype(np.float64)
    need(face.ndim == 1 and face.dtype.kind in 'iu' and len(face) > 0 and
         bary.shape == (len(face),3) and np.isfinite(bary).all() and
         (bary >= 0).all() and np.allclose(bary.sum(1),1,atol=1e-6,rtol=0) and
         np.isin(face,selected).all(), 'NATIVE_REPLAY_ADDRESS')
    lookup = {int(k):i for i,k in enumerate(ids)}
    ix = np.array([lookup[int(k)] for k in face], np.int64)
    corners = f[ix]
    xyz = (v[corners]*bary[...,None]).sum(1)
    need(q['surface_xyz'].shape == xyz.shape and np.isfinite(q['surface_xyz']).all() and
         np.allclose(xyz,q['surface_xyz'],atol=2e-6,rtol=0) and
         np.array_equal(q['surface_slr_candidate'],g['slr_candidate'][ix]) and
         q['surface_indexed_component'].shape == face.shape and
         q['surface_indexed_component'].dtype.kind in 'iu',
         'NATIVE_REPLAY_SAMPLE_DRIFT')
    # Historical component labels are not native face addresses. Preserve both
    # namespaces and the exact disagreement, never use either to bind skin.
    stored_shell=q['surface_indexed_component']
    shell_disagreement=stored_shell!=g['indexed_component'][ix]
    native_nodes = set(g['native_node_ids'].tolist())
    weights = [None]*len(v)
    seen = np.zeros(len(v),bool)
    face_seen = np.zeros(len(f),bool)
    for primitive_ordinal,a in enumerate(json.loads((root/INPUTS[2]).read_text())):
        start,count,fs,fc = (a[k] for k in ('vertex_start','vertex_count','face_start','face_count'))
        sl = slice(start,start+count); fl = slice(fs,fs+fc)
        need(start >= 0 and count >= 0 and start+count <= len(v) and fs >= 0 and fc >= 0 and
             fs+fc <= len(f) and not seen[sl].any() and not face_seen[fl].any() and
             (f[fl] >= start).all() and (f[fl] < start+count).all(), 'NATIVE_REPLAY_PRIMITIVE')
        seen[sl] = True; face_seen[fl] = True
        if policy_layout == 'PRIMITIVE_FACE':
            prefix=a['prefix']
            for key in ('slr_candidate','scope_candidate'):
                need(np.array_equal(p[prefix+'_'+key],g[key][fl]),'NATIVE_REPLAY_PRIMITIVE_POLICY_DRIFT')
            mask=p[prefix+'_trainer_mask']
            need(mask.shape==(fc,) and mask.dtype==np.bool_ and not mask.any(),
                 'NATIVE_REPLAY_PRIMITIVE_POLICY_AUTHORITY')
        if policy_layout == 'COMPACT_FLAT_PRIMITIVE_ADDRESS':
            need(np.array_equal(p['primitive_index'][fl],np.full(fc,primitive_ordinal))
                 and np.array_equal(p['native_face_index'][fl],np.arange(fc)),
                 'NATIVE_REPLAY_COMPACT_FACE_ADDRESS_DRIFT')
        if a.get('skin') in (None,-1):
            continue
        prefix = a['prefix']
        j,w,l,palette = (s[prefix+k] for k in ('_joint_native_nodes','_weight_normalized',
                         '_joint_skin_local','_palette_native_nodes'))
        need(j.shape == w.shape == l.shape and j.ndim == 2 and len(j) == count and
             j.dtype.kind in 'iu' and l.dtype.kind in 'iu' and palette.ndim == 1 and
             palette.dtype.kind in 'iu' and np.isfinite(w).all() and (w >= 0).all(),
             'NATIVE_REPLAY_SKIN')
        positive = w > 0
        need(set(j[positive].tolist()) <= native_nodes and (l[positive] >= 0).all() and
             (l[positive] < len(palette)).all() and np.array_equal(palette[l[positive]],j[positive]),
             'NATIVE_REPLAY_PALETTE')
        for i,(jj,ww) in enumerate(zip(j,w)):
            total = float(ww.sum())
            if total == 0: continue
            need(abs(total-1) <= 1e-6,'NATIVE_REPLAY_SIMPLEX')
            d = {}
            for node,weight in zip(jj,ww):
                if weight > 0: d[int(node)] = d.get(int(node),0.)+float(weight)
            weights[start+i] = d
    need(seen.all() and face_seen.all(),'NATIVE_REPLAY_PRIMITIVE_COVERAGE')
    # Exact barycentric skin support, not face-average approximation or top-K.
    ptr,nodes,mass,known = [0],[],[],[]
    for cc,bb in zip(corners,bary):
        valid = all(weights[int(c)] is not None for c,b in zip(cc,bb) if b > 0)
        if valid:
            d = {}
            for c,b in zip(cc,bb):
                if b > 0:
                    for j,w in weights[int(c)].items(): d[j] = d.get(j,0.)+float(b)*w
            need(abs(sum(d.values())-1) <= 2e-6,'NATIVE_REPLAY_SAMPLE_SIMPLEX')
            for j in sorted(d): nodes.append(j); mass.append(d[j])
        known.append(valid); ptr.append(len(nodes))
    out = dict(sample_native_face=face.copy(), sample_barycentric=bary,
               sample_xyz_reference_yup=xyz, sample_indexed_shell=g['indexed_component'][ix],
               sample_stored_component_label=stored_shell.copy(), sample_component_label_disagreement=shell_disagreement,
               sample_slr_candidate=g['slr_candidate'][ix], sample_skin_known=np.array(known,bool),
               sample_skin_indptr=np.array(ptr,np.int64), sample_skin_native_node=np.array(nodes,np.int64),
               sample_skin_weight=np.array(mass,np.float64), trainer_mask=np.zeros(len(face),bool))
    report = dict(schema=SCHEMA, native_receipt_sha256=sha(root/'RECEIPT.json'), input_sha256=hashes,
                  selected_faces=len(selected), indexed_shells=int(len(np.unique(g['indexed_component'][np.isin(ids,selected)]))),
                  samples=len(face), skin_known_samples=int(sum(known)), skin_nnz=len(nodes),
                  unknown_slr_samples=int((out['sample_slr_candidate']<0).sum()),
                  policy_layout=policy_layout, stored_component_disagreement_samples=int(shell_disagreement.sum()),
                  component_label_identity_admission=False,
                  max_sample_xyz_error=float(np.abs(xyz-q['surface_xyz']).max()),
                  source_geometry_preserved=True, native_component_slot_required=False,
                  student_mesh_required=False, canonical_frame_admission=False,
                  teacher_admission=False, model_batch_bound=False)
    return out,report
