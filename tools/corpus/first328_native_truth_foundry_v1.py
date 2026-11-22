#!/usr/bin/env python3
"""BUSTED First328 source-native geometry, mechanics and 1024px ray foundry.

Every output is backed by actual indexed source numeric bytes and immutable
source identity. Source scene metadata is copied, never guessed. A derived
ray-hit is geometry authority, NOT Blender material/opacity parity. SLR labels,
source->M* mappings, authored IK/physics and trainer admission are NOT minted.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
import time
import subprocess
import tempfile
import traceback
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

SCHEMA = "BUSTED.First328NativeTruthFoundry.v1"
PART_RE = re.compile(r'^n\d{5}_p\d{3}$')
VIEWS = ('front','right','back','left','top','threequarter')


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp,path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**arrays)
    os.replace(tmp,path)


def json_or_none(path):
    if not path.is_file(): return None
    try:
        value=json.loads(path.read_text('utf-8'))
        return value if isinstance(value,dict) else None
    except (OSError,ValueError,UnicodeError): return None


def check_array(a, shape_tail, name):
    a=np.asarray(a)
    if a.ndim < len(shape_tail) or tuple(a.shape[-len(shape_tail):])!=tuple(shape_tail) or not np.isfinite(a).all():
        raise ValueError('INVALID_NUMERIC_'+name)
    return a


def source_dirs(root,sid):
    return [root/'BUSTED_NATIVE_SOURCE_TRUTH_v7'/'per_asset'/sid,
            root/'BUSTED_SOURCE_TRUTH_v9'/'new20_source_numeric_v7'/'per_asset'/sid]


def paths_for(root,sid):
    for p in source_dirs(root,sid):
        if (p/'SOURCE_SURFACE.npz').is_file() and (p/'SOURCE_REST_POSE.npz').is_file():
            return p
    return None


def reports_for(root,sid):
    scene=json_or_none(root/'BUSTED_SOURCE_SCENE_ENTITY_v1'/'per_asset'/sid/'SCENE_ENTITY_REPORT.json')
    return scene if scene and scene.get('source_id')==sid else None


def _numba_kernel():
    from numba import njit
    @njit(cache=False)
    def raster(xy, z, tri, uv, partidx, faceidx, depth, face_id, part_id, bary, texcoord):
        h,w=depth.shape
        for fi in range(len(tri)):
            a,b,c=tri[fi]
            ax,ay=xy[a,0],xy[a,1]; bx,by=xy[b,0],xy[b,1]; cx,cy=xy[c,0],xy[c,1]
            det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
            if abs(det)<1.e-12: continue
            xmin=max(0,int(math.floor(min(ax,bx,cx)-0.5)))
            xmax=min(w-1,int(math.ceil(max(ax,bx,cx)-0.5)))
            ymin=max(0,int(math.floor(min(ay,by,cy)-0.5)))
            ymax=min(h-1,int(math.ceil(max(ay,by,cy)-0.5)))
            if xmin>xmax or ymin>ymax:continue
            for iy in range(ymin,ymax+1):
                py=iy+0.5
                for ix in range(xmin,xmax+1):
                    px=ix+0.5
                    u=((by-cy)*(px-cx)+(cx-bx)*(py-cy))/det
                    v=((cy-ay)*(px-cx)+(ax-cx)*(py-cy))/det
                    t=1.-u-v
                    if min(u,v,t)<-1.e-6:continue
                    d=u*z[a]+v*z[b]+t*z[c]
                    if d<=0. or d>=depth[iy,ix]:continue
                    depth[iy,ix]=d
                    face_id[iy,ix]=faceidx[fi]
                    part_id[iy,ix]=partidx[fi]
                    bary[iy,ix,0]=u; bary[iy,ix,1]=v; bary[iy,ix,2]=t
                    texcoord[iy,ix,0]=u*uv[a,0]+v*uv[b,0]+t*uv[c,0]
                    texcoord[iy,ix,1]=u*uv[a,1]+v*uv[b,1]+t*uv[c,1]
    return raster


def validate_and_materialize(source_path, out, *, source_id, receipt, scene, seed=0):
    surface_path=source_path/'SOURCE_SURFACE.npz'
    rest_path=source_path/'SOURCE_REST_POSE.npz'
    part_info={p['array_prefix']:p for p in (receipt.get('source_pointer') or {}).get('parts',[]) if isinstance(p,dict)}
    table=[]
    rest_arrays=[]
    triangles=[]
    uvs=[]
    part_ids=[]
    face_ids=[]
    geom_reports=[]
    out_index=out/'geometry'/'indexed'
    with np.load(surface_path,allow_pickle=False) as surface, np.load(rest_path,allow_pickle=False) as rest:
        parts=sorted(k[:-10] for k in surface.files if k.endswith('_triangles') and PART_RE.fullmatch(k[:-10]))
        if not parts: raise ValueError('NO_INDEXED_SOURCE_PARTS')
        for index,p in enumerate(parts):
            xyz=check_array(surface[p+'_positions_local'],(3,),p+' local xyz')
            xyz_rest=check_array(rest[p+'_rest_world_canonical_zup'],(3,),p+' rest world')
            faces=np.asarray(surface[p+'_triangles'],np.int64)
            if xyz.ndim!=2 or xyz_rest.shape!=xyz.shape or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces):
                raise ValueError('MESH_SHAPE_MISMATCH:'+p)
            if faces.min()<0 or faces.max()>=len(xyz):raise ValueError('FACE_INDEX_OUT_OF_BOUNDS:'+p)
            uv=np.asarray(surface[p+'_texcoord_0'] if p+'_texcoord_0' in surface else np.full((len(xyz),2),np.nan),np.float32)
            normal=np.asarray(surface[p+'_normal_local'] if p+'_normal_local' in surface else np.full_like(xyz,np.nan),np.float32)
            joints=np.asarray(surface[p+'_skin_joints_local'] if p+'_skin_joints_local' in surface else np.zeros((0,4),np.int32))
            weights=np.asarray(surface[p+'_skin_weights'] if p+'_skin_weights' in surface else np.zeros((0,4),np.float32))
            if uv.shape!=(len(xyz),2) or normal.shape!=(len(xyz),3):raise ValueError('UV_NORMAL_DOMAIN:'+p)
            if len(joints) and (joints.shape!=weights.shape or joints.shape[0]!=len(xyz) or joints.ndim!=2):
                raise ValueError('SKIN_DOMAIN:'+p)
            if len(joints) and (not np.isfinite(weights).all() or np.min(weights)<-1e-6 or np.max(weights)>1+1e-6):
                raise ValueError('SKIN_NUMERIC:'+p)
            # Source-part addresses are original; never merge components into characters.
            anchor=part_info.get(p,{}).get('source_address')
            a={'positions_local':xyz.astype(np.float32),'rest_world_canonical_zup':xyz_rest.astype(np.float32),
               'faces':faces.astype(np.int32), 'uv_0':uv,'normal_local':normal,
               'skin_joint_indices_local':joints,'skin_weights':weights.astype(np.float32)}
            for key in ('component_ids','boundary_edges','nonmanifold_edges'):
                if p+'_'+key in surface: a[key]=np.asarray(surface[p+'_'+key])
            atomic_npz(out_index/(p+'.npz'),**a)
            table.append({'source_part':p,'part_index':index,'source_address':anchor,'vertex_count':len(xyz),
                          'face_count':len(faces),'skin_present':len(joints)>0,
                          'has_uv':bool(np.isfinite(uv).all()),'has_normals':bool(np.isfinite(normal).all()),
                          'boundary_edge_count':len(a.get('boundary_edges',[])),
                          'nonmanifold_edge_count':len(a.get('nonmanifold_edges',[])),
                          'indexed_truth_sha256':sha(out_index/(p+'.npz'))})
            rest_arrays.append(xyz_rest.astype(np.float64))
            triangles.append(faces+sum(len(v) for v in rest_arrays[:-1]))
            uvs.append(uv)
            part_ids.append(np.full(len(faces),index,np.int32))
            face_ids.append(np.arange(len(faces),dtype=np.int32))
            geom_reports.append((p,xyz_rest,faces))
        joint_sets={}
        for key in surface.files:
            if key.startswith('skin_') and (key.endswith('_joint_nodes') or key.endswith('_inverse_bind_matrices')):
                joint_sets[key]=np.asarray(surface[key])
        if joint_sets: atomic_npz(out/'mechanics'/'native_skin_joint_tables.npz',**joint_sets)
        transform=np.asarray(rest['glTF_to_canonical_zup'],np.float64) if 'glTF_to_canonical_zup' in rest else None
        if transform is None or transform.shape!=(4,4) or not np.isfinite(transform).all():
            raise ValueError('MISSING_SOURCE_ZUP_TRANSFORM')
        if scene:
            declared=(scene.get('canonical_transform') or {}).get('source_to_canonical_zup')
            if declared is not None and not np.allclose(transform,np.asarray(declared),atol=1e-5):
                raise ValueError('SCENE_CANONICAL_TRANSFORM_MISMATCH')
        atomic_npz(out/'geometry'/'coordinates.npz',source_to_canonical_zup=transform,
                   canonical_zup_to_source=np.linalg.inv(transform))
    positions=np.concatenate(rest_arrays)
    faces=np.concatenate(triangles)
    return {'parts':parts,'tables':table,'positions':positions,'triangles':faces,
            'uv':np.concatenate(uvs),'part_face_indices':np.concatenate(part_ids),
            'source_face_indices':np.concatenate(face_ids),'individual':geom_reports}


def emit_field_truth(out, geometry, *, rng_seed=13, per_part=128):
    try: import trimesh
    except ImportError:
        return {'status':'NOT_AVAILABLE_TRIMESH_REQUIRED'}
    rng=np.random.default_rng(rng_seed)
    results=[]
    for part,verts,faces in geometry['individual']:
        if not len(faces):continue
        mesh=trimesh.Trimesh(vertices=verts,faces=faces,process=False)
        # Samples are deterministic probes near actual source triangles;
        # neither watertightness nor skin semantics are inferred from names.
        try:
            idx=rng.integers(0,len(faces),size=per_part)
            tri=verts[faces[idx]]
            w=rng.dirichlet((1.,1.,1.),size=per_part)
            on_surface=np.einsum('qij,qi->qj',tri,w)
            source_scale=float(np.linalg.norm(verts.max(0)-verts.min(0)))
            query=on_surface+rng.normal(size=on_surface.shape)*max(source_scale,1e-5)*0.003
            nearest,distance,nearest_face=trimesh.proximity.closest_point(mesh,query)
            if not np.isfinite(distance).all():raise ValueError('NONFINITE_UDF')
            state='UDF_DERIVED_EQUIVALENT'
            sdf=np.full(len(query),np.nan,np.float32)
            if mesh.is_volume:
                # trimesh signed_distance is positive inside; BUSTED standard
                # signed SDF is positive outside and negative inside.
                sdf=-np.asarray(trimesh.proximity.signed_distance(mesh,query),np.float32)
                state='UDF_AND_CLOSED_ORIENTED_SDF_DERIVED_EQUIVALENT'
            path=out/'geometry'/'distance_fields'/(part+'.npz')
            atomic_npz(path, query_world_canonical_zup=query.astype(np.float32),
                       closest_world_canonical_zup=nearest.astype(np.float32),
                       unsigned_distance=distance.astype(np.float32),
                       signed_distance_positive_outside=sdf,
                       nearest_source_face=nearest_face.astype(np.int32),
                       signed_valid=np.full(len(query),mesh.is_volume,np.bool_))
            results.append({'part':part,'status':state,'count':len(query),'is_closed_oriented_volume':bool(mesh.is_volume),
                            'sha256':sha(path)})
        except Exception as exc:
            results.append({'part':part,'status':'NOT_DERIVED', 'reason':type(exc).__name__+':'+str(exc)[:200]})
    return results


def emit_motion(source_path,out,geometry):
    clips_dir=source_path/'clips'
    summaries=[]
    for path in sorted(clips_dir.glob('clip_*.npz')) if clips_dir.is_dir() else []:
        with np.load(path,allow_pickle=False) as z:
            if 'sample_times_seconds' not in z or 'world_matrices_canonical_z_up' not in z:
                summaries.append({'clip':path.name,'status':'SOURCE_CLIP_INVALID_FIELDS'});continue
            t=np.asarray(z['sample_times_seconds'],np.float64)
            matrices=np.asarray(z['world_matrices_canonical_z_up'],np.float32)
            if t.ndim!=1 or not len(t) or matrices.shape[0]!=len(t) or matrices.shape[-2:]!=(4,4) or not np.isfinite(t).all() or not np.isfinite(matrices).all() or np.any(np.diff(t)<=0):
                summaries.append({'clip':path.name,'status':'SOURCE_CLIP_INVALID_NUMERIC'});continue
            output={'sample_times_seconds':t,'world_matrices_canonical_z_up':matrices}
            part_metrics=[]
            for part in geometry['parts']:
                key=part+'_world_vertices_canonical_z_up'
                if key not in z:
                    part_metrics.append({'part':part,'state':'MISSING_POSED_VERTICES'});continue
                v=np.asarray(z[key],np.float32)
                reference=next(ref for name,ref,f in geometry['individual'] if name==part)
                if v.shape!=(len(t),len(reference),3) or not np.isfinite(v).all():
                    part_metrics.append({'part':part,'state':'INVALID_POSED_VERTICES'});continue
                delta=v-v[0:1]
                vel=np.zeros_like(v)
                if len(t)>1:vel[1:]=(v[1:]-v[:-1])/(t[1:,None,None]-t[:-1,None,None])
                output[part+'_posed_vertices_world_canonical_zup']=v
                output[part+'_displacement_from_clip_start']=delta
                output[part+'_finite_difference_velocity']=vel
                part_metrics.append({'part':part,'state':'SOURCE_SAMPLES_DERIVED_MOTION',
                                     'max_displacement':float(np.max(np.linalg.norm(delta,axis=-1))),
                                     'max_speed_sampled':float(np.max(np.linalg.norm(vel,axis=-1)))})
            target=out/'mechanics'/'clips'/path.name
            atomic_npz(target,**output)
            summaries.append({'clip':path.name,'status':'SOURCE_SAMPLED_POSE_AND_DERIVED_MOTION',
                              'times_seconds':t.tolist(),'source_npz_sha256':sha(path),
                              'output_sha256':sha(target),'parts':part_metrics,
                              'continuous_source_keyframes_included':False})
    return summaries


def emit_gbuffer(out, geometry, cams, *, resolution=1024, views=VIEWS, destination=None):
    if not cams:return {'status':'MISSING_SOURCE_CAMERA_LEDGER'}
    render=_numba_kernel()
    pts=geometry['positions'];tri=geometry['triangles'];uv=geometry['uv']
    cam_map={c.get('name'):c for c in cams if isinstance(c,dict)}
    views_out=[]
    for name in views:
        cam=cam_map.get(name)
        if not cam:
            views_out.append({'view':name,'state':'SOURCE_CAMERA_MISSING'});continue
        eye=np.asarray(cam['eye'],np.float64)
        right=np.asarray(cam['right'],np.float64)
        up=np.asarray(cam['up'],np.float64)
        forward=np.asarray(cam['forward'],np.float64)
        scale=float(cam['ortho_scale'])
        if (eye.shape!=(3,) or right.shape!=(3,) or up.shape!=(3,) or forward.shape!=(3,)
                or scale<=0 or not all(np.isfinite(a).all() for a in (eye,right,up,forward))):
            raise ValueError('CAMERA_INVALID:'+name)
        delta=pts-eye
        xy=np.column_stack((resolution*(0.5+delta@right/scale),resolution*(0.5-delta@up/scale)))
        z=delta@forward
        depth=np.full((resolution,resolution),np.inf,np.float32)
        face=np.full((resolution,resolution),-1,np.int32)
        part=np.full((resolution,resolution),-1,np.int32)
        bc=np.full((resolution,resolution,3),np.nan,np.float32)
        tex=np.full((resolution,resolution,2),np.nan,np.float32)
        render(xy.astype(np.float64),z.astype(np.float64),tri,uv,
               geometry['part_face_indices'],geometry['source_face_indices'],depth,face,part,bc,tex)
        valid=face>=0
        depth[~valid]=np.nan
        # Source oriented geometry normal at actual selected face; independent
        # numeric data, not source material normal-map/opacity rendering.
        normals=np.full((resolution,resolution,3),np.nan,np.float32)
        if valid.any():
            # Need stable global face index: (part, source face) -> triangle.
            offsets=np.cumsum([0]+[len(f) for _,_,f in geometry['individual']])
            global_face=offsets[part[valid]]+face[valid]
            triangles_at_hit=pts[tri[global_face]]
            v1=triangles_at_hit[:,1]-triangles_at_hit[:,0]
            v2=triangles_at_hit[:,2]-triangles_at_hit[:,0]
            n=np.cross(v1,v2)
            mag=np.linalg.norm(n,axis=-1)
            n=n/np.maximum(mag[:,None],1e-12)
            normals[valid]=n.astype(np.float32)
        dst=(Path(destination) if destination is not None else out/'graphics'/'geometry_rays_1024')/(name+'.npz')
        atomic_npz(dst,valid=valid,depth_source_units=depth,source_part_index=part,
                   source_face_index=face,barycentric=bc,source_uv=tex,
                   geometry_world_normal=normals)
        views_out.append({'view':name,'state':'GEOMETRIC_FIRST_HIT_DERIVED_EQUIVALENT',
                          'pixels':int(valid.sum()),'resolution':resolution,
                          'source_camera':{k:cam[k] for k in ('eye','target','up','right','forward','ortho_scale') if k in cam},
                          'sha256':sha(dst),'rgba_or_alpha_authority':False})
    return views_out


def emit_posed_geometry_rays(source_path,out,geometry,cams,*,resolution=1024,max_frames=2):
    """Actual source clip samples in screen space, never imagined in-betweens.

    Keeps exact source part and triangle identities under source-native pose.
    Image values remain geometric ray evidence, not authored alpha/material.
    """
    results=[]
    clips_dir=source_path/'clips'
    for path in sorted(clips_dir.glob('clip_*.npz')) if clips_dir.is_dir() else []:
        with np.load(path,allow_pickle=False) as clip:
            t=np.asarray(clip['sample_times_seconds'],np.float64) if 'sample_times_seconds' in clip else np.array([])
            if not len(t):continue
            selected=np.unique(np.linspace(0,len(t)-1,num=min(max_frames,len(t))).round().astype(np.int64))
            for index in selected:
                positions=[]
                for part in geometry['parts']:
                    key=part+'_world_vertices_canonical_z_up'
                    if key not in clip or clip[key].shape[0]<=index:
                        positions=[];break
                    v=np.asarray(clip[key][index],np.float64)
                    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():
                        positions=[];break
                    positions.append(v)
                if not positions:
                    results.append({'clip':path.name,'sample_index':int(index),'status':'INCOMPLETE_SOURCE_POSED_VERTICES'})
                    continue
                pose_xyz=np.concatenate(positions,axis=0)
                if pose_xyz.shape!=geometry['positions'].shape:
                    results.append({'clip':path.name,'sample_index':int(index),'status':'POSED_VERTEX_IDENTITY_DRIFT'})
                    continue
                posed=dict(geometry)
                posed['positions']=pose_xyz
                dst=out/'graphics'/'source_pose_geometry_rays_1024'/path.stem/f'sample_{index:04d}'
                render=emit_gbuffer(out,posed,cams,resolution=resolution,views=('front','right'),destination=dst)
                results.append({'clip':path.name,'sample_index':int(index),'sample_time_seconds':float(t[index]),
                                'status':'SOURCE_NATIVE_POSED_GEOMETRIC_RAYS', 'views':render,
                                'source_clip_sha256':sha(path), 'material_rgb_alpha_parity':False})
    return results


def scene_authority(scene, sid, expected_archive_sha256=None):
    if scene is None:return {'source_scene':'UNKNOWN','scene_graph':None}
    native=scene.get('source_scene') or {}
    verified=(native.get('verified_archive') is True and
              isinstance(expected_archive_sha256,str) and
              scene.get('source_archive_sha256')==expected_archive_sha256)
    return {'source_id':sid,'scene_report_hash':None,
            'original_scene_verified':verified,'source_scene':native if verified else None,
            'scene_candidate_structure':None if verified else scene.get('entity_candidates'),
            'canonical_transform':scene.get('canonical_transform'),
            'source_parts':scene.get('source_parts'),
            'authored_constraints': 'PRESERVED_ONLY_WHEN_PRESENT_IN_NATIVE_GRAPH',
            'character_identity_assigned':False,
            'source_mstar_correspondence':'NOT_PRESENT_STUDENT_MSTAR_REQUIRED'}


def find_source_archive(root,sid,receipt,scene):
    """Bounded source-address lookup; never recursively walk a Drive mount.

    An original source-scene report already gives the authoritative archive
    address. Recursive glob on the entire batch9 acquisition tree previously
    ran for every source, potentially hanging for hours on Google Drive FUSE.
    """
    expected=receipt.get('source_archive_sha256')
    if not isinstance(expected,str) or len(expected)!=64:
        return None,'SOURCE_HASH_MISSING'
    root=root.resolve()
    candidates=[]
    if scene:
        src=scene.get('source_scene')
        src=src if isinstance(src,dict) else {}
        original=src.get('archive_path')
        if isinstance(original,str):candidates.append(Path(original))
    # Exact source filenames, bounded per-source directories. No ** recursion.
    candidates.append(root/'BUSTED_HAND_PICKED_NATIVE_INBOX'/f'{sid}__sketchfab_gltf.zip')
    batch=root/'BUSTED_SOURCE_TRUTH_v9'/'batch9_acquisition'
    candidates.extend((batch/f'{sid}__sketchfab_gltf.zip',
                       batch/'per_asset'/sid/f'{sid}__sketchfab_gltf.zip'))
    inspected=set()
    for candidate in candidates:
        try:
            path=candidate.resolve()
            if path in inspected or not path.is_relative_to(root) or not path.is_file():
                continue
            inspected.add(path)
            if sha(path)==expected:return path,'SOURCE_HASH_VERIFIED'
        except (OSError,ValueError):
            continue
    return None,'NATIVE_ARCHIVE_NOT_FOUND_OR_SHA_MISMATCH'

def emit_original_gltf_authority(archive, out):
    """Preserve actual glTF scene graph and authored animation/skin pointers.

    A glTF node is NOT a character entity; a glTF constraint extension is not
    an XPBD teacher unless its exact authored definition is retained.
    """
    if archive is None:return {'status':'NATIVE_ARCHIVE_UNAVAILABLE'}
    try:
        with zipfile.ZipFile(archive) as z:
            names=[x.filename for x in z.infolist() if x.filename.lower().endswith('.gltf')]
            if len(names)!=1:return {'status':'GLTF_JSON_MISSING_OR_AMBIGUOUS'}
            info=z.getinfo(names[0])
            if info.file_size>64*1024*1024:return {'status':'GLTF_JSON_EXCEEDS_BOUNDED_READER'}
            gltf=json.loads(z.read(info))
        if not isinstance(gltf,dict) or not isinstance(gltf.get('nodes',[]),list):
            return {'status':'NATIVE_GLTF_INVALID_OBJECT'}
        preserved={k:gltf[k] for k in ('asset','scene','scenes','nodes','meshes','skins',
                  'animations','materials','textures','images','samplers','cameras',
                  'extensionsUsed','extensionsRequired','extensions','accessors',
                  'bufferViews','buffers') if k in gltf}
        dst=out/'scene'/'NATIVE_GLTF_AUTHORING.json'
        atomic_json(dst,{'schema':'BUSTED.SourceNativeGLTFAuthoring.v1',
                         'source_archive_sha256':sha(archive),'gltf':preserved})
        return {'status':'SOURCE_GLTF_AUTHORING_PRESERVED',
                'nodes':len(gltf.get('nodes',[])),
                'skins':len(gltf.get('skins',[])),
                'animations':len(gltf.get('animations',[])),
                'cameras':len(gltf.get('cameras',[])),
                'sha256':sha(dst)}
    except (OSError,ValueError,KeyError,zipfile.BadZipFile,UnicodeError) as exc:
        return {'status':'GLTF_AUTHORING_FAILED','reason':type(exc).__name__+':'+str(exc)[:200]}


def blender_source_render(root, source_archive, out, cams, resolution, *, blender_bin='blender'):
    driver=Path(__file__).with_name('first328_blender_source_render_v1.py')
    if not source_archive:return {'status':'NATIVE_ARCHIVE_UNAVAILABLE'}
    if not driver.is_file():return {'status':'BLENDER_DRIVER_NOT_INSTALLED'}
    if not shutil.which(blender_bin):return {'status':'BLENDER_BINARY_MISSING'}
    config={'archive':str(source_archive),'output':str(out/'graphics'/'blender_rgba_1024'),
            'resolution':resolution,'cams':cams,'expected_sha256':sha(source_archive)}
    config_file=out/'graphics'/'blender_render_config.json'
    atomic_json(config_file,config)
    stdout_path=out/'graphics'/'blender_render.log'
    try:
        proc=subprocess.run([blender_bin,'--background','--factory-startup','--python',str(driver),'--',str(config_file)],
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
    except subprocess.TimeoutExpired:
        return {'status':'BLENDER_SOURCE_RENDER_TIMEOUT','timeout_seconds':900}
    stdout_path.write_text(proc.stdout[-200000:],encoding='utf-8')
    status=json_or_none(out/'graphics'/'blender_rgba_1024'/'RENDER_RECEIPT.json')
    if proc.returncode:return {'status':'BLENDER_FAILED','returncode':proc.returncode,'log_sha256':sha(stdout_path)}
    return {'status':'SOURCE_NATIVE_RGBA_RENDERED_NOT_INDEXED_PARITY',
            'render_receipt':status,'log_sha256':sha(stdout_path)}


def source_one(root, output_root, sid, *, resolution=1024, render_rgba=True, source_record=None):
    if not PART_RE.fullmatch('n00000_p000'):raise AssertionError()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',sid):raise ValueError('SOURCE_ID_INVALID')
    out=output_root/'per_source'/sid
    out.mkdir(parents=True,exist_ok=True)
    source=paths_for(root,sid)
    scene=reports_for(root,sid)
    if source is None:
        report={'schema':SCHEMA,'source_id':sid,'state':'SOURCE_NATIVE_NUMERIC_MISSING',
                'source_record':source_record,'scene':scene_authority(scene,sid),
                'teacher_admitted':False,'SLR_truth':'SEPARATE_FOUNDRY_REQUIRED'}
        atomic_json(out/'TRUTH_REPORT.json',report)
        return report
    receipt=json_or_none(source/'SOURCE_RECEIPT.json') or {}
    if receipt.get('source_id')!=sid: raise ValueError('SOURCE_RECEIPT_MISMATCH:'+sid)
    ge=validate_and_materialize(source,out,source_id=sid,receipt=receipt,scene=scene)
    atomic_json(out/'geometry'/'PART_INDEX.json',{'schema':SCHEMA,'source_id':sid,'source_sha256':sha(source/'SOURCE_SURFACE.npz'),
                                                    'parts':ge['tables']})
    cam_list=receipt.get('cams') or []
    rays=emit_gbuffer(out,ge,cam_list,resolution=resolution)
    motion=emit_motion(source,out,ge)
    posed_rays=emit_posed_geometry_rays(source,out,ge,cam_list,resolution=resolution)
    fields=emit_field_truth(out,ge,rng_seed=int(hashlib.sha256(sid.encode()).hexdigest()[:8],16))
    scene_record=scene_authority(scene,sid,receipt.get('source_archive_sha256'))
    atomic_json(out/'scene'/'SCENE_SOURCE.json',scene_record)
    archive,archive_state=find_source_archive(root,sid,receipt,scene)
    authored_gltf=emit_original_gltf_authority(archive,out)
    rgb=blender_source_render(root,archive,out,cam_list,resolution) if render_rgba else {'status':'NOT_REQUESTED'}
    report={'schema':SCHEMA,'source_id':sid,'source_record':source_record,'state':'SOURCE_NUMERIC_TRUTH_MATERIALIZED',
            'native_source_dir':str(source.relative_to(root)),
            'source_surface_sha256':sha(source/'SOURCE_SURFACE.npz'),
            'source_rest_sha256':sha(source/'SOURCE_REST_POSE.npz'),
            'render_resolution':resolution,'pipeline_script_sha256':sha(Path(__file__)),
            'source_archive_sha256':receipt.get('source_archive_sha256'),
            'native_archive':archive_state,'original_gltf_authored_structure':authored_gltf,'scene':scene_record,
            'indexed_parts':len(ge['parts']), 'indexed_vertices':int(len(ge['positions'])),
            'indexed_faces':int(len(ge['triangles'])),
            'geometry_rays':rays, 'geometry_distance_fields':fields,
            'source_motion':motion,'source_posed_geometry_rays':posed_rays,'native_blender_render':rgb,
            'SDF_policy':'SIGNED_ONLY_FOR_WATERTIGHT_ORIENTED_POSITIVE_VOLUME',
            'barycentric_policy':'SOURCE_FACE_BARYCENTRIC_ONLY_NOT_MSTAR',
            'graphics_rgb_ray_parity':'NOT_CLAIMED_UNTIL_INDEPENDENT_CAMERA_SURFACE_PIXEL_PARITY',
            'source_continuous_native_clip':'NOT_RECOMPUTED_SAMPLED_SOURCE_POSES_ONLY',
            'semantic_SLR_truth':'SEPARATE_FOUNDRY_REQUIRED',
            'authored_IK_physics_attachment':'ONLY_FROM_INDEPENDENT_SOURCE_GRAPH_AUTHORITY',
            'teacher_admitted':False}
    atomic_json(out/'TRUTH_REPORT.json',report)
    return report


def completed_receipt(root, output, sid, *, resolution, source_record):
    """Resume only fully reported, source-bound products, never partial folders.

    Existing legacy v1 reports are accepted because the numeric/render contract
    is unchanged; an orchestrator-only patch must not regenerate 20 expensive
    source products. Source bytes and mandatory materialized output existence
    are checked. Missing or changed outputs trigger regeneration.
    """
    out=output/'per_source'/sid
    report=json_or_none(out/'TRUTH_REPORT.json')
    if not report or report.get('schema')!=SCHEMA or report.get('source_id')!=sid:
        return None
    if report.get('source_record')!=source_record:
        return None
    source=paths_for(root,sid)
    if report.get('state')=='SOURCE_NATIVE_NUMERIC_MISSING':
        return report if source is None else None
    if report.get('state')!='SOURCE_NUMERIC_TRUTH_MATERIALIZED' or source is None:
        return None
    if report.get('render_resolution')!=resolution:
        return None
    for name,key in [('SOURCE_SURFACE.npz','source_surface_sha256'),
                     ('SOURCE_REST_POSE.npz','source_rest_sha256')]:
        if sha(source/name)!=report.get(key):
            return None
    def valid_file(rel):
        dest=(out/rel).resolve()
        if not dest.is_relative_to(out.resolve()) or not dest.is_file() or dest.stat().st_size<=0:
            return False
        if dest.suffix=='.npz' and not zipfile.is_zipfile(dest):
            return False
        return True
    mandatory=['geometry/PART_INDEX.json','geometry/coordinates.npz']
    part_manifest=json_or_none(out/'geometry/PART_INDEX.json')
    if not part_manifest:return None
    for row in part_manifest.get('parts',[]):
        mandatory.append('geometry/indexed/'+row['source_part']+'.npz')
    if len(mandatory)!=2+report.get('indexed_parts',-1):return None
    rays=report.get('geometry_rays',[])
    if isinstance(rays,dict):rays=[]
    for r in rays:
        if r.get('state')=='GEOMETRIC_FIRST_HIT_DERIVED_EQUIVALENT':
            mandatory.append('graphics/geometry_rays_1024/'+r['view']+'.npz')
    for r in report.get('source_motion',[]):
        if r.get('status')=='SOURCE_SAMPLED_POSE_AND_DERIVED_MOTION':
            mandatory.append('mechanics/clips/'+r['clip'])
    for r in report.get('geometry_distance_fields',[]):
        if r.get('status','').startswith('UDF_'):
            mandatory.append('geometry/distance_fields/'+r['part']+'.npz')
    for r in report.get('source_posed_geometry_rays',[]):
        if r.get('status')=='SOURCE_NATIVE_POSED_GEOMETRIC_RAYS':
            for v in r.get('views',[]):
                if v.get('state')=='GEOMETRIC_FIRST_HIT_DERIVED_EQUIVALENT':
                    mandatory.append('graphics/source_pose_geometry_rays_1024/'+
                        Path(r['clip']).stem+'/sample_%04d/'%r['sample_index']+v['view']+'.npz')
    authored=report.get('original_gltf_authored_structure') or {}
    if authored.get('status')=='SOURCE_GLTF_AUTHORING_PRESERVED':
        mandatory.append('scene/NATIVE_GLTF_AUTHORING.json')
    if not all(valid_file(name) for name in mandatory):return None
    if report.get('native_blender_render',{}).get('status')=='SOURCE_NATIVE_RGBA_RENDERED_NOT_INDEXED_PARITY':
        if not valid_file('graphics/blender_rgba_1024/RENDER_RECEIPT.json'):
            return None
    return report


def source_record_for(rec):
    return {k:rec.get(k) for k in
            ('source_uuid','source_url','morphology_lane','rights_source_state')}


def run(root,output,roster,*,resolution=1024,render_rgba=True,limit=0,
        source_timeout_seconds=1800,time_budget_minutes=300):
    """Supervise sources in isolated OS processes to survive one bad asset.

    Clean completed receipts are skipped, including outputs from previous
    compatible worker revisions. Partial R809 is rerun, not promoted.
    """
    assert 64<=resolution<=2048
    manifest=json.loads(Path(roster).read_text('utf-8'))
    sources=manifest.get('sources',[])
    if len(sources)!=328:raise ValueError('FIRST328_SELECTION_ROSTER_REQUIRED')
    selected=sources[:limit or None]
    output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    counts=Counter();rows=[];attempted=0;reused=0;paused=False
    for n,record in enumerate(selected,1):
        sid=record['source_id']
        try:
            prior=completed_receipt(root,output,sid,resolution=resolution,
                                    source_record=source_record_for(record))
        except (OSError,ValueError,zipfile.BadZipFile) as exc:
            # Drive mount can vanish between listing and hashing. Preserve
            # explicit uncertainty; the isolated child will retry the asset.
            prior=None
            print(f'RESUME_PROBE_UNAVAILABLE {sid}: {type(exc).__name__}: {exc}',flush=True)
        if prior:
            state=prior['state'];reused+=1
            print(f'[{n}/{len(selected)}] {sid} {state} REUSED_VERIFIED_OUTPUT',flush=True)
        else:
            if time_budget_minutes>0 and attempted>0 and \
                (time.monotonic()-started)/60>=time_budget_minutes:
                paused=True
                print(f'PAUSED_TIME_BUDGET before source {sid}; rerun Run All to resume',flush=True)
                break
            attempted+=1
            atomic_json(output/'ACTIVE_SOURCE.json',{
                'source_id':sid,'index':n,'state':'PROCESSING_ISOLATED',
                'resolution':resolution,'source_timeout_seconds':source_timeout_seconds})
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),
                 '--drive-root',str(root),'--output',str(output),
                 '--roster',str(roster),'--single-source',sid,
                 '--resolution',str(resolution)]
            if not render_rgba:cmd.append('--no-blender')
            proc=None;stdout_tail='';stderr_tail=''
            try:
                # Launch entire asset in an independent process group: a
                # timed-out worker may itself be running Blender. Killing
                # only its direct PID leaves an orphan rendering indefinitely.
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE,text=True,
                                      start_new_session=True)
                try:
                    stdout_tail,stderr_tail=proc.communicate(
                        timeout=source_timeout_seconds)
                except subprocess.TimeoutExpired as exc:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    stdout_tail,stderr_tail=proc.communicate()
                    raise TimeoutError(
                        'SOURCE_TIMEOUT_KILLED_WORKER_AND_BLENDER_GROUP:'
                        +str(source_timeout_seconds)) from exc
                if proc.returncode:
                    raise RuntimeError('CHILD_EXIT_CODE_'+str(proc.returncode)+
                                       '; STDERR='+stderr_tail[-2500:])
                report=json_or_none(output/'per_source'/sid/'TRUTH_REPORT.json')
                if not report or report.get('source_id')!=sid:
                    raise RuntimeError('CHILD_MISSING_COMPLETE_TRUTH_REPORT')
                state=report['state']
            except Exception as exc:
                state='SOURCE_PROCESS_ERROR'
                err={'schema':SCHEMA,'source_id':sid,'state':state,
                     'type':type(exc).__name__,'message':str(exc),
                     'traceback':traceback.format_exc(),
                     'process_stdout_tail':stdout_tail[-6000:],
                     'process_stderr_tail':stderr_tail[-6000:],
                     'teacher_admitted':False}
                error_path=output/'per_source'/sid/'ERROR.json'
                try:atomic_json(error_path,err)
                except OSError as write_exc:
                    print('COULD_NOT_SAVE_SOURCE_ERROR:',sid,str(write_exc),flush=True)
                print(f'[{n}/{len(selected)}] {sid} {state}: '
                      f'{err["type"]}: {err["message"][:1000]}',flush=True)
            else:
                print(f'[{n}/{len(selected)}] {sid} {state}',flush=True)
        counts[state]+=1
        rows.append({'source_id':sid,'state':state})
        atomic_json(output/'PROGRESS.json',{
            'completed':len(rows),'total':len(selected),'counts':dict(counts),
            'attempted_this_run':attempted,'reused_this_run':reused,
            'next_source':selected[n]['source_id'] if n<len(selected) else None})
    atomic_json(output/'ACTIVE_SOURCE.json',{
        'state':'PAUSED_RESUMABLE' if paused else 'RUN_FINISHED',
        'completed':len(rows),'total':len(selected)})
    with (output/'SOURCE_STATUS.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,['source_id','state']);writer.writeheader();writer.writerows(rows)
    summary={'schema':SCHEMA,'resolution':resolution,'processed':len(rows),
             'total':len(selected),'complete':not paused and len(rows)==len(selected),
             'resumable':paused,'attempted_this_run':attempted,
             'reused_this_run':reused,'counts':dict(counts),
             'source_rights_not_overridden':True,'full_teacher_admission':False,
             'graphics_rays_are_geometry_not_aligned_rgb_authority':True,
             'SLR_is_separate':True}
    atomic_json(output/'SUMMARY.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--drive-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--roster',type=Path,required=True)
    p.add_argument('--resolution',type=int,default=1024)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--no-blender',action='store_true')
    p.add_argument('--single-source',type=str,default=None)
    p.add_argument('--source-timeout-seconds',type=int,default=1800)
    p.add_argument('--time-budget-minutes',type=float,default=300)
    a=p.parse_args()
    if a.single_source:
        records=json.loads(a.roster.read_text('utf-8')).get('sources',[])
        rec=next((x for x in records if x['source_id']==a.single_source),None)
        if not rec:raise ValueError('SINGLE_SOURCE_NOT_IN_ROSTER')
        result=source_one(a.drive_root,a.output,a.single_source,resolution=a.resolution,
                          render_rgba=not a.no_blender,
                          source_record=source_record_for(rec))
        print('SOURCE_RESULT:',result['source_id'],result['state'],flush=True)
    else:
        print(json.dumps(run(a.drive_root,a.output,a.roster,
            resolution=a.resolution,limit=a.limit,
            render_rgba=not a.no_blender,
            source_timeout_seconds=a.source_timeout_seconds,
            time_budget_minutes=a.time_budget_minutes),indent=2))


if __name__=='__main__':main()
