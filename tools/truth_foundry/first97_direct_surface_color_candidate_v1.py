"""Camera-independent base-level source surface sampling; numeric candidate only.

The existing multi-view candidate pins source/frame identity and provides
a cross-check at actual hit addresses. New sample locations are chosen from
native triangles, not from a camera, and do not claim observed visibility.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

if __package__:
    from .first97_base_color_replay_v1 import sample_linear_repeat, srgb_to_linear, source_color_terms
    from .first97_base_color_surface_candidate_v1 import sha, need, read, load
else:
    from first97_base_color_replay_v1 import sample_linear_repeat, srgb_to_linear, source_color_terms
    from first97_base_color_surface_candidate_v1 import sha, need, read, load

SCHEMA = 'BUSTED.First97DirectSurfaceColorCandidate.v1'
TOL = 5e-5


def pinned(root, name, hashes):
    p = root/name
    need(p.resolve().is_relative_to(root.resolve()) and name in hashes and sha(p)==hashes[name], 'DIRECT_PIN:'+name)
    return p


class NativeMaterialSampler:
    def __init__(self, root, receipt, geometry):
        self.root=root; self.hashes=receipt['files']; self.g=geometry
        self.scene,self.addresses,resources=[json.loads(pinned(root,p,self.hashes).read_text()) for p in ('SOURCE_SCENE.json','ADDRESS_TABLE.json','resources/INDEX.json')]
        self.resources={x['image']:x for x in resources}
        need(len(resources)==len(self.resources),'DIRECT_RESOURCE_DUPLICATE')
        self.raw=load(root/'RAW_ACCESSORS.npz',self.hashes['RAW_ACCESSORS.npz'])
        self.cache={}
        self.owner=np.full(len(geometry['native_face_ids']),-1,np.int64)
        for i,a in enumerate(self.addresses):
            start,count=a['face_start'],a['face_count']
            need(type(start) is int and type(count) is int and 0<=start<=start+count<=len(self.owner) and (self.owner[start:start+count]<0).all(),'DIRECT_FACE_OWNER')
            self.owner[start:start+count]=i

    def image(self, image_id):
        if image_id not in self.cache:
            entry=self.resources[image_id]; name='resources/'+entry['file']
            p=pinned(self.root,name,self.hashes)
            need(entry['sha256']==self.hashes[name],'DIRECT_RESOURCE_HASH')
            with Image.open(p) as im:
                need(im.format in ('PNG','JPEG') and im.mode in ('RGB','RGBA'),'DIRECT_TEXTURE_ENCODING')
                image=np.asarray(im.convert('RGBA'),np.float64)/255
            image[:,:,:3]=srgb_to_linear(image[:,:,:3]); self.cache[image_id]=image
        return self.cache[image_id]

    def sample(self, face, bary):
        n=len(face)
        need(face.shape==(n,) and face.dtype.kind in 'iu' and ((face>=0)&(face<len(self.owner))).all() and bary.shape==(n,3) and np.isfinite(bary).all() and (bary>=-1e-6).all() and np.allclose(bary.sum(1),1,atol=1e-5,rtol=0),'DIRECT_QUERY_DOMAIN')
        rgb=np.zeros((n,3),np.float32); uv=np.zeros((n,2),np.float32)
        mat_ids=np.full(n,-1,np.int64); valid=np.zeros(n,bool); uv_valid=np.zeros(n,bool); reports=[]
        owner=self.owner[face]
        for i in np.unique(owner):
            sel=np.flatnonzero(owner==i)
            if i<0:
                reports.append(dict(status='HOLD',reason='UNADDRESSED_FACE',queries=len(sel))); continue
            a=self.addresses[i]; report=dict(prefix=a['prefix'],queries=len(sel)); reports.append(report)
            try:
                prim=self.scene['meshes'][self.scene['nodes'][a['node']]['mesh']]['primitives'][a['primitive']]
                mid=prim.get('material',-1); need(mid==a['material'] and mid>=0,'DIRECT_MATERIAL')
                mat=self.scene['materials'][mid]
                need(prim.get('mode',4)==4 and not prim.get('extensions') and 'COLOR_0' not in prim['attributes'],'DIRECT_UNSUPPORTED_POLICY')
                tri=self.raw['a'+str(prim['indices'])].reshape(-1,3)
                need(tri.dtype.kind in 'iu' and len(tri)==a['face_count'],'DIRECT_INDEX_DOMAIN')
                corners=tri[face[sel]-a['face_start']]
                need(np.array_equal(self.g['triangles'][face[sel]]-a['vertex_start'],corners),'DIRECT_INDEX_REPLAY')
                factor_value,tex,color_policy=source_color_terms(mat); factor=np.asarray(factor_value,np.float64)
                report.update(source_color_policy=color_policy,alpha_mode=mat.get('alphaMode','OPAQUE'),opacity_authority=False)
                need(factor.shape==(4,) and np.isfinite(factor).all() and ((factor>=0)&(factor<=1)).all(),'DIRECT_FACTOR')
                if tex is None:
                    color=np.broadcast_to(factor[:3],(len(sel),3))
                else:
                    need(not tex.get('extensions') and tex.get('texCoord',0)==0,'DIRECT_TEXCOORD')
                    texture=self.scene['textures'][tex['index']]
                    need(not texture.get('extensions'),'DIRECT_TEXTURE_EXTENSION')
                    sampler=self.scene['samplers'][texture['sampler']]
                    need(sampler.get('magFilter')==9729 and sampler.get('wrapS',10497)==sampler.get('wrapT',10497)==10497,'DIRECT_SAMPLER')
                    coords=self.raw['a'+str(prim['attributes']['TEXCOORD_0'])]
                    need(coords.ndim==2 and coords.shape[1]==2 and coords.dtype.kind=='f','DIRECT_UV_ACCESSOR')
                    q=(coords[corners]*bary[sel,:,None]).sum(1)
                    need(np.isfinite(q).all(),'DIRECT_UV')
                    color=(sample_linear_repeat(self.image(texture['source']),q)*factor)[:,:3]
                    uv[sel]=q; uv_valid[sel]=True
                need(np.isfinite(color).all() and ((color>=0)&(color<=1)).all(),'DIRECT_COLOR')
                rgb[sel]=color; mat_ids[sel]=mid; valid[sel]=True
                report.update(status='NUMERIC_CANDIDATE',material_id=mid)
            except (ValueError,KeyError,IndexError,TypeError,OSError) as e:
                report.update(status='HOLD',reason=str(e))
        return dict(rgb_linear=rgb,uv=uv,uv_valid=uv_valid,material_id=mat_ids,valid=valid),reports


def sample_addresses(face, area, budget, seed):
    need(type(budget) is int and 1<=budget<=65536 and len(face)==len(area) and np.isfinite(area).all() and (area>0).all(),'DIRECT_SAMPLE_DOMAIN')
    if not len(face): return face,np.empty((0,3),np.float32)
    rng=np.random.default_rng(seed); p=area/area.sum()
    if len(face)>budget:
        chosen=rng.choice(face,budget,replace=False,p=p)
    else:
        chosen=np.concatenate((face,rng.choice(face,budget-len(face),replace=True,p=p)))
    # Uniform triangle area sampling, away from exact triangle edges.
    u=rng.uniform(1e-6,1-1e-6,len(chosen)); v=rng.uniform(1e-6,1-1e-6,len(chosen)); q=np.sqrt(u)
    return chosen,np.stack((1-q,q*(1-v),q*v),axis=1).astype(np.float32)


def compatible(xyz, rgb, other_xyz, other_rgb):
    x=np.concatenate((xyz,other_xyz)); c=np.concatenate((rgb,other_rgb))
    _,inv,counts=np.unique(x,axis=0,return_inverse=True,return_counts=True)
    lo=np.full((len(counts),3),np.inf,np.float32); hi=np.full_like(lo,-np.inf)
    np.minimum.at(lo,inv,c); np.maximum.at(hi,inv,c)
    bad=np.max(hi-lo,axis=1)>TOL
    return ~bad[inv[:len(xyz)]],int(bad.sum()),int(counts[bad].sum())


def build(root, manifest, scope, frame_report, surface_report, surface_array, witness_dir, witness_sha, budget=65536, seed=20261130):
    m=json.loads(manifest.read_text()); rows=[r for r in m['rows'] if r['scope']==scope]
    need(len(rows)==1,'DIRECT_SCOPE'); row=rows[0]
    nr=read(root/'RECEIPT.json',row['native_receipt_sha256'])
    w=read(witness_dir/'REPORT.json',witness_sha)
    need(w['schema']=='BUSTED.First97BaseColorSurfaceCandidate.v1' and w['scope']==scope and w['native_receipt_sha256']==row['native_receipt_sha256'] and w['source_asset_sha256']==nr['source_sha256'] and w['manifest_sha256']==sha(manifest) and w['teacher_admission'] is False and w['model_batch_bound'] is False,'DIRECT_WITNESS_IDENTITY')
    wa=load(witness_dir/'BASE_COLOR_SURFACE_CANDIDATE.npz',w['artifact_sha256'])
    need(not wa['trainer_mask'].any() and wa['numeric_candidate_mask'].all() and w['query_count']>0,'DIRECT_WITNESS_MASK')
    fr=read(frame_report,w['frame_report_sha256']); sr=read(surface_report,w['surface_report_sha256'])
    for r in (fr,sr):
        need(r['native_receipt_sha256']==row['native_receipt_sha256'] and r['source_asset_sha256']==nr['source_sha256'] and r['teacher_admission'] is False and r['model_batch_bound'] is False,'DIRECT_FRAME_IDENTITY')
    t=np.asarray(fr['frame']['canonical_from_reference_yup'],np.float64)
    need(t.shape==(4,4) and np.isfinite(t).all() and np.array_equal(t,np.asarray(sr['frame']['canonical_from_reference_yup'])) and fr['canonical_frame_sha256']==w['canonical_frame_sha256'],'DIRECT_FRAME')
    g=load(root/'NATIVE_GEOMETRY.npz',nr['files']['NATIVE_GEOMETRY.npz']); s=load(surface_array,sr['targets_sha256'])
    f=s['native_face_ids']; tri=g['triangles']; ref=g['vertices_reference_yup']; v=s['native_vertex_rows']
    need(np.array_equal(g['native_face_ids'],np.arange(len(tri))) and np.array_equal(f,g['selected_face_ids']) and np.array_equal(v[s['faces']],tri[f]),'DIRECT_SURFACE_ADDRESS')
    err=float(np.max(np.abs(ref[v]@t[:3,:3].T+t[:3,3]-s['vertices'])))
    need(err<=2e-6,'DIRECT_SURFACE_TRANSPORT')
    sampler=NativeMaterialSampler(root,nr,g)
    observed=wa['native_face'][0]; ob=wa['barycentric'][0]
    measured,_=sampler.sample(observed,ob)
    replay_error=float(np.max(np.abs(measured['rgb_linear']-wa['rgb_linear'][0])))
    need(measured['valid'].all() and np.array_equal(measured['material_id'],wa['material_id'][0]) and replay_error<=TOL,'DIRECT_WITNESS_COLOR_DRIFT')
    centroid=np.full((len(f),3),1/3,np.float32); probe,policies=sampler.sample(f,centroid)
    corners=ref[tri[f]]; area=np.linalg.norm(np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0]),axis=1)*.5
    mask=probe['valid'] & np.isfinite(area) & (area>0)
    face,bary=sample_addresses(f[mask],area[mask],budget,seed)
    color,reports=sampler.sample(face,bary)
    need(color['valid'].all(),'DIRECT_SAMPLE_POLICY_DRIFT')
    xyz=((ref[tri[face]]*bary[:,:,None]).sum(1)@t[:3,:3].T+t[:3,3]).astype(np.float32)
    need(np.isfinite(xyz).all() and (np.abs(xyz)<=1.000001).all(),'DIRECT_XYZ')
    keep,conflicts,conflict_hits=compatible(xyz,color['rgb_linear'],wa['query_xyz'][0],wa['rgb_linear'][0])
    face=face[keep]; fields=dict(query_xyz=xyz[keep],native_face=face,barycentric=bary[keep],rgb_linear=color['rgb_linear'][keep],material_id=color['material_id'][keep],uv=color['uv'][keep],uv_valid=color['uv_valid'][keep])
    out={k:v[None] for k,v in fields.items()}; out['numeric_candidate_mask']=np.ones((1,len(face)),bool); out['trainer_mask']=np.zeros((1,len(face)),bool)
    report=dict(schema=SCHEMA,scope=scope,source_asset_sha256=nr['source_sha256'],native_receipt_sha256=row['native_receipt_sha256'],manifest_sha256=sha(manifest),witness_report_sha256=witness_sha,witness_artifact_sha256=w['artifact_sha256'],frame_report_sha256=w['frame_report_sha256'],surface_report_sha256=w['surface_report_sha256'],canonical_frame_sha256=w['canonical_frame_sha256'],operator_sha256=sha(__file__),numpy_version=np.__version__,seed=seed,budget=budget,selected_faces=len(f),supported_nondegenerate_faces=int(mask.sum()),unsupported_material_faces=int((~probe['valid']).sum()),degenerate_or_nonfinite_faces=int((~np.isfinite(area)|(area<=0)).sum()),sampled_faces=len(np.unique(face)),new_faces_relative_to_witness=len(np.setdiff1d(face,observed)),witness_faces=len(np.unique(observed)),witness_color_max_abs=replay_error,vertex_transport_max_abs=err,query_count=len(face),exact_conflicting_groups=conflicts,exact_conflicting_hits=conflict_hits,material_policies=policies,sample_reports=reports,source_sampling='NATIVE_TRIANGLE_AREA_NOT_CAMERA',coordinate_authority='NUMERIC_DISPLAY_FRAME_CANDIDATE',near_surface_compatibility_verified=False,teacher_admission=False,model_batch_bound=False,training_started=False)
    return out,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('native','manifest','frame-report','surface-report','surface-array','witness-dir','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--scope',required=True); p.add_argument('--witness-sha',required=True); p.add_argument('--budget',type=int,default=65536); p.add_argument('--seed',type=int,default=20261130)
    a=p.parse_args(); out,r=build(a.native,a.manifest,a.scope,a.frame_report,a.surface_report,a.surface_array,a.witness_dir,a.witness_sha,a.budget,a.seed)
    need(not a.output.resolve().is_relative_to(a.native.resolve()) and not a.output.resolve().is_relative_to(a.witness_dir.resolve()),'DIRECT_OUTPUT_OVERLAP')
    a.output.mkdir(parents=True,exist_ok=False); artifact=a.output/'DIRECT_SURFACE_COLOR_CANDIDATE.npz'; np.savez_compressed(artifact,**out); r['artifact_sha256']=sha(artifact)
    (a.output/'REPORT.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n'); print(json.dumps({k:v for k,v in r.items() if k not in ('material_policies','sample_reports')},indent=2))


if __name__=='__main__': main()
