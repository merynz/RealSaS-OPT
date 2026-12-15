"""Candidate-only retained evidence adapter. Never writes admission or registry.
Run with explicit immutable archive pins; old field labels are provenance, not V8 truth.
"""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import numpy as np
from PIL import Image


def sha(b):
    return hashlib.sha256(b).hexdigest()


def need(ok, why):
    if not ok:
        raise ValueError(why)


class Packet:
    def __init__(self, path, expected_sha):
        self.path = Path(path)
        need(re.fullmatch(r'[0-9a-f]{64}', expected_sha) is not None, 'ARCHIVE_PIN_DOMAIN')
        self.pin = sha(self.path.read_bytes())
        need(self.pin == expected_sha, 'ARCHIVE_PIN_DRIFT')
        self.z = zipfile.ZipFile(self.path)
        names = self.z.namelist()
        need(len(names) == len(set(names)), 'DUPLICATE_MEMBER')
        m = json.loads(self.z.read('MANIFEST.json'))
        self.pins = m.get('files', m)
        self.present = set(names) - {'MANIFEST.json'}
        need(self.present <= self.pins.keys(), 'UNPINNED_MEMBER')
        for n in self.present:
            self.read(n)

    def read(self, n):
        b = self.z.read(n)
        need(sha(b) == self.pins.get(n), 'MEMBER_PIN_DRIFT:' + n)
        return b

    def obj(self, n):
        return json.loads(self.read(n))

    def arrays(self, n):
        with np.load(io.BytesIO(self.read(n)), allow_pickle=False) as a:
            return {k: a[k] for k in a.files}

    def inventory(self):
        return dict(archive_sha256=self.pin, members_verified=len(self.present),
                    referenced_members_not_present=len(set(self.pins) - self.present))


def audit_actor(native, index, name):
    prefix = name + '/'
    report = native.obj(prefix+'NATIVE_REVIEW.json')
    scope = native.obj(prefix+'MANUAL_SCOPE_DECISION_R70.json')
    recipe = index.obj(prefix+'WORKING_RECIPE.json')
    audit = index.obj(prefix+'F03_F06_AUDIT.json')
    key = recipe['actor_key']
    need(key == scope['actor_key'] == audit['actor_key'], 'ACTOR_SCOPE_DRIFT')
    need(key[1:] == [report['source_sha256'], report['scene_sha256']], 'SOURCE_DRIFT')
    need(any(a['actor_id'] == key[0] for a in report['actor_addresses']), 'OWNER_DRIFT')
    a = native.arrays(prefix+'NATIVE_ADDRESS_DIAGNOSTIC.npz')
    x, f = a['vertices'], a['triangles']
    need(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), 'VERTEX_DOMAIN')
    need(f.ndim == 2 and f.shape[1] == 3 and f.dtype.kind in 'iu' and f.min() >= 0 and f.max() < len(x), 'FACE_DOMAIN')
    need(len(f) == audit['faces'], 'FACE_COUNT_DRIFT')
    area = np.linalg.norm(np.cross(x[f[:,1]]-x[f[:,0]], x[f[:,2]]-x[f[:,0]]),axis=1)/2
    need(np.allclose(area,a['face_area'],rtol=1e-10,atol=1e-12), 'FACE_AREA_DRIFT')
    # Historical candidate enum kept as-is, never interpreted as V8 membership.
    sc = native.arrays(prefix+'MANUAL_SCOPE_R70.npz')
    need(sc['face_scope'].shape == (len(f),) and sc['slr_manual'].shape == (len(f),), 'SCOPE_DOMAIN')
    need(not a['teacher_valid'].any() and not sc['teacher_valid'].any(), 'UNEXPECTED_TEACHER_MASK')
    rows = {}
    for k, row in sorted(recipe['fields'].items()):
        need(row['field'] == k and row['teacher_admission'] is False, 'FIELD_AUTHORITY_DRIFT')
        refs=[]
        for ref in row['new_evidence']:
            p=ref['path'];need(index.pins.get(p)==ref['sha256'], 'EVIDENCE_REFERENCE_DRIFT')
            refs.append(dict(**ref, bytes_verified_here=p in index.present))
        rows[k]=dict(historical_state=row['state'],reason=row['reason'],evidence=refs,teacher_admission=False)
    need(set(rows)=={f'F{i:02}' for i in range(17)},'FIELD_INVENTORY_DOMAIN')
    return dict(actor_key=key,vertices=len(x),faces=len(f),zero_area_faces=int((area==0).sum()),
                face_area_max_abs=float(np.max(abs(area-a['face_area']))),
                historical_channels=rows, stage_a='HOLD_ORIGINAL_OBSERVATION_AND_CURRENT_OWNER',
                stage_b='HOLD_CURRENT_CAMERA_NORMAL_AND_IMAGE_OWNER',shared_h='HOLD_A_B_EXPORTS_AND_RAY_AUTHORITY',
                teacher_admission=False,training_admission=False)


def audit_removal(native, review, name):
    p=name+'/'
    report=review.obj(p+'REPORT.json')
    a=native.arrays(p+'NATIVE_ADDRESS_DIAGNOSTIC.npz')
    sc=native.arrays(p+'MANUAL_SCOPE_R70.npz')
    c=review.arrays(p+'SLR_REVIEW_CANDIDATE.npz')
    f=a['triangles'];x=a['vertices']
    need(report['actor_key']==native.obj(p+'MANUAL_SCOPE_DECISION_R70.json')['actor_key'],'REMOVAL_ACTOR_DRIFT')
    need(np.array_equal(c['source_face_id'],np.arange(len(f))) and np.array_equal(c['face_scope'],sc['face_scope']),'REMOVAL_SCOPE_DRIFT')
    need(not c['teacher_valid'].any(), 'REMOVAL_TEACHER_MASK')
    vn=(x-np.array(report['camera_center']))*report['scale']
    rows=[]
    for vr in report['view_records']:
        v=vr['view'];b=review.arrays(p+v+'_FIRST_CONTRIBUTOR.npz')
        imgs={k:np.asarray(Image.open(io.BytesIO(review.read(p+v+'_'+k+'.png'))).convert('RGBA')) for k in ['ALL','HOST_ONLY','WEAPON']}
        h,w=imgs['ALL'].shape[:2];need(all(im.shape==(h,w,4) for im in imgs.values()),'REMOVAL_IMAGE_SHAPE')
        ids=b['source_face'];pix=b['pixel'];beta=b['barycentric'].astype(float)
        need(np.all((ids>=0)&(ids<len(f))) and np.all((pix>=0)&(pix<h*w)) and len(np.unique(pix))==len(pix),'RAY_ADDRESS_DOMAIN')
        need(np.max(abs(beta.sum(1)-1))<1e-6 and beta.min()>=-1e-6,'BARYCENTRIC_DOMAIN')
        q=np.einsum('ni,nij->nj',beta,vn[f[ids]])@b['basis'].T
        err=float(np.max(abs((q[:,:2]/2+.5)*[w,h]-np.c_[pix%w+.5,pix//w+.5])))
        dep=float(np.max(abs(q[:,2]+2-b['depth'])))
        need(err<1e-3 and dep<1e-6,'RAY_REPLAY_DRIFT')
        full,host,weapon=(imgs[k][...,3]>0 for k in ['ALL','HOST_ONLY','WEAPON'])
        need(np.array_equal(full,host|weapon),'REMOVAL_ALPHA_UNION_DRIFT')
        need(np.array_equal(np.flatnonzero(full),pix),'FIRST_CONTRIBUTOR_PIXEL_DRIFT')
        front_weapon=np.zeros(h*w,bool);front_weapon[pix]=sc['face_scope'][ids]==1
        front_weapon=front_weapon.reshape(h,w)
        rows.append(dict(view=v,foreground=int(full.sum()),removed_only=int((full&~host).sum()),
                         revealed_host_behind_weapon=int((front_weapon&host).sum()),
                         ray_pixel_max_abs=err,depth_max_abs=dep))
    return dict(actor_key=report['actor_key'],retained_faces=int((sc['face_scope']==0).sum()),
                excluded_faces=int((sc['face_scope']==1).sum()),views=rows,
                status='WEAPON_REMOVAL_DIAGNOSTIC_NOT_L1',teacher_admission=False)


def prepare_reference_candidates(*,plan, arrays, levels, require_full_reference=True):
    """Current owner adapter. Caller supplies independently pinned plan/receipts.
    Only requested measured slots are emitted; omitted slots remain withheld.
    An explicitly partial file job may measure L1/L2 on its original plan,
    without misbinding an earlier L0 receipt or completing a Stage B profile.
    Full owner execution requires the actual repository dependencies.
    """
    from tools.truth_foundry.native_reference_render_plan_v1 import verify_reference_render_plan_v1
    from tools.truth_foundry.native_reference_batch_files_v8 import measure_source_observation_image_bank_v8
    verify_reference_render_plan_v1(plan,arrays)
    need(type(require_full_reference) is bool and bool(levels)
         and all(type(i) is int and 0<=i<=2 for i in levels)
         and (not require_full_reference or 0 in levels),'REFERENCE_LEVEL_DOMAIN')
    result={}
    for i in range(3):
        if i not in levels:
            result[i]=dict(status='WITHHELD_NO_PINNED_OBSERVATION',teacher_admission=False);continue
        job=levels[i]
        rgba,payload,receipt=measure_source_observation_image_bank_v8(plan=plan,arrays=arrays,level=i,
            render_root=job['root'],render_receipt=job['receipt'],expected_receipt_sha256=job['receipt_sha256'])
        need(receipt['teacher_admission'] is False,'UNEXPECTED_TEACHER_AUTHORITY')
        result[i]=dict(status='MEASURED_CANDIDATE_ONLY',rgba=rgba,payload=payload,receipt=receipt,teacher_admission=False)
    return result


def main():
    p=argparse.ArgumentParser()
    for n in ['native','index','removal']:
        p.add_argument('--'+n,required=True);p.add_argument('--'+n+'-sha',required=True)
    p.add_argument('--removal-actor',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    n,i,r=[Packet(getattr(a,k),getattr(a,k+'_sha')) for k in ['native','index','removal']]
    names=[x['name'] for x in i.obj('SUMMARY.json')['actors']]
    need(len(set(names))==len(names),'DUPLICATE_ACTOR_NAME_IN_INDEX')
    actors=[audit_actor(n,i,name) for name in names]
    need(len({tuple(x['actor_key']) for x in actors})==len(actors),'DUPLICATE_ACTOR_SCOPE')
    # Reuse only explicitly pinned historical experiment, not guessed L1 membership.
    removal_name=a.removal_actor
    need(removal_name in names,'REMOVAL_ACTOR_NOT_IN_COHORT')
    result=dict(schema='BUSTED.FactoryRetainedPreparationCandidate.v1',packets=[x.inventory() for x in [n,i,r]],actors=actors,
                removal=audit_removal(n,r,removal_name),teacher_admission=False,training_admission=False)
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
