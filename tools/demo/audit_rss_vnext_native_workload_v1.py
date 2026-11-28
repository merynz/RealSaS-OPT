"""Read-only native workload audit; no compiler, renderer or teacher qualification."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(root, key, files):
    path=root/key
    if not path.is_file():
        path=root/Path(key).name  # explicitly supported flat local copy
    if not path.is_file() or sha(path)!=files.get(key):
        raise ValueError('NATIVE_WORKLOAD_HASH_MISMATCH:'+key)
    return path


def tile_load(xy, triangles, resolution):
    # Exact bounding-box tile references, not triangle hits or layer counts.
    # Same tile clipping as the native GPU binning domain.
    q=xy[triangles].astype(np.float32)
    lo=q.min(1);hi=q.max(1)
    keep=(hi[:,0]>=0)&(hi[:,1]>=0)&(lo[:,0]<resolution)&(lo[:,1]<resolution)
    tiles=(resolution+7)//8
    l=np.clip(np.floor(lo[keep]/8).astype(np.int64),0,tiles-1)
    h=np.clip(np.floor(hi[keep]/8).astype(np.int64),0,tiles-1)
    diff=np.zeros((tiles+1,tiles+1),np.int64)
    for x,y,sign in ((l[:,0],l[:,1],1),(h[:,0]+1,l[:,1],-1),
                     (l[:,0],h[:,1]+1,-1),(h[:,0]+1,h[:,1]+1,1)):
        np.add.at(diff,(y,x),sign)
    counts=diff.cumsum(0).cumsum(1)[:-1,:-1]
    return int(counts.sum()),int(counts.max())


def audit(root, clip=0, resolution=1024, samples=9):
    if not 8<=resolution<=2048 or not 2<=samples<=64 or not 0<=clip<=9999:
        raise ValueError('NATIVE_WORKLOAD_DOMAIN')
    receipt=json.loads((root/'RECEIPT.json').read_text())
    files=receipt['files'];prefix=f'clips/{clip:04d}/'
    geometry=checked(root,'NATIVE_GEOMETRY.npz',files)
    times_path=checked(root,prefix+'TIMES.npz',files)
    with np.load(geometry,allow_pickle=False) as g:
        xyz=g['vertices_reference_yup'];faces=g['triangles'];selected=g['selected_face_ids'];ids=g['native_face_ids']
    if (xyz.shape!=(receipt['vertices'],3) or faces.shape!=(receipt['faces'],3)
        or not np.isfinite(xyz).all() or not np.array_equal(ids,np.arange(len(faces)))
        or not np.issubdtype(faces.dtype,np.integer) or faces.min()<0 or faces.max()>=len(xyz)
        or not np.issubdtype(selected.dtype,np.integer) or len(selected)!=receipt['selected_faces']
        or selected.min()<0 or selected.max()>=len(faces) or len(np.unique(selected))!=len(selected)):
        raise ValueError('NATIVE_WORKLOAD_GEOMETRY_DOMAIN')
    triangles=faces[selected];used=np.unique(triangles)
    with np.load(times_path,allow_pickle=False) as t: times=t['times_seconds']
    if times.ndim!=1 or len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('NATIVE_WORKLOAD_TIME_DOMAIN')
    # Read all hash-bound chunks to determine one fixed camera envelope;
    # sample actual authored replay frames, not interpolated poses.
    wanted=set(np.unique(np.linspace(0,len(times)-1,min(samples,len(times))).round().astype(int)).tolist())
    frames={};cursor=0;minimum=np.full(3,np.inf);maximum=-minimum.copy()
    for key in sorted(k for k in files if k.startswith(prefix) and k[len(prefix):-4].isdigit() and k.endswith('.npz')):
        with np.load(checked(root,key,files),allow_pickle=False) as m:
            p=m['posed_vertices_reference'];t=m['times_seconds']
            if (p.shape!=(len(t),len(xyz),3) or not np.isfinite(p).all()
                or int(Path(key).stem)!=cursor or not np.array_equal(t,times[cursor:cursor+len(t)])):
                raise ValueError('NATIVE_WORKLOAD_POSE_DOMAIN:'+key)
            active=p[:,used];minimum=np.minimum(minimum,active.min((0,1)));maximum=np.maximum(maximum,active.max((0,1)))
            for i in range(len(t)):
                if cursor+i in wanted:frames[cursor+i]=p[i].copy()
            cursor+=len(t)
    if cursor!=len(times) or set(frames)!=wanted:raise ValueError('NATIVE_WORKLOAD_INCOMPLETE_CLIP')
    center=(minimum+maximum)/2;span=maximum-minimum
    extent=float(max(np.hypot(span[0],span[2]),span[1])*.55)
    if not np.isfinite(extent) or extent<=0:raise ValueError('NATIVE_WORKLOAD_CAMERA')
    loads=[]
    for frame,p in sorted(frames.items()):
        for view in range(8):
            angle=view*np.pi/4;right=np.array([np.cos(angle),0,-np.sin(angle)])
            xy=(np.stack(((p-center)@right,-(p-center)[:,1]),1)/extent+1)*resolution/2
            refs,max_bin=tile_load(xy,triangles,resolution)
            loads.append({'frame':frame,'view':view,'references':refs,'max_tile_candidates':max_bin})
    return {'schema':'RSS_NATIVE_WORKLOAD_DIAGNOSTIC_V1','record_id':receipt['record_id'],
        'receipt_sha256':sha(root/'RECEIPT.json'),'source_rights_status':receipt['field_status']['F00'],
        'geometry_sha256':files['NATIVE_GEOMETRY.npz'],'clip':clip,'verified_pose_frames':cursor,
        'native_vertices':len(xyz),'native_faces':len(faces),'selected_faces':len(triangles),
        'selected_referenced_vertices':len(used),'resolution':resolution,'sampled_pose_views':len(loads),
        'face_cap_32768_exceeded':len(triangles)>32768,
        'packed_texels_32_lower_bound_bytes':len(triangles)*32**2*20,
        'packed_texels_16_lower_bound_bytes':len(triangles)*16**2*20,
        'stored_pose_xyz_f64_8view_lower_bound_bytes':len(used)*cursor*8*24,
        'tile_reference_max':max(x['references'] for x in loads),
        'tile_reference_median':float(np.median([x['references'] for x in loads])),
        'max_tile_candidates':max(x['max_tile_candidates'] for x in loads),'loads':loads,
        'claims':{'product_qualified':False,'teacher_admission':False,'gpu_benchmark':False,
                  'camera':'DIAGNOSTIC_FIXED_ENVELOPE_Y_UP','layer_count_measured':False}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--clip',type=int,default=0);p.add_argument('--resolution',type=int,default=1024)
    p.add_argument('--samples',type=int,default=9);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit(a.root,a.clip,a.resolution,a.samples)
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='loads'},indent=2))
