#!/usr/bin/env python3
"""Unqualified orthographic *source vertex* diagnostic contact sheet.
Does not render materials, LBS, alpha, occlusion, or prove humanoid anatomy.
Preserves source indexing; reads real embedded POSITION buffers. No teacher labels.
"""
from pathlib import Path
import argparse, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from BUSTED_RSSVNEXT_SHELF_NORMALIZER_v1 import parse_glb

DTYPES={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
TYPES={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}

def accessor_array(doc, blob, chunk, ai):
    a=doc['accessors'][ai]
    if a.get('sparse') or 'bufferView' not in a:return None
    v=doc['bufferViews'][a['bufferView']];typ=DTYPES.get(a['componentType']);dim=TYPES.get(a['type'])
    if not typ or not dim or v.get('buffer',0)!=0:return None
    dt=np.dtype(typ);width=dt.itemsize*dim;stride=v.get('byteStride',width)
    offset=chunk[0]+v.get('byteOffset',0)+a.get('byteOffset',0)
    count=a.get('count',0)
    if count<1 or offset+(count-1)*stride+width>chunk[0]+chunk[1]:return None
    return np.ndarray((count,dim),dtype=dt,buffer=blob,offset=offset,strides=(stride,dt.itemsize))

def qrot(q):
    x,y,z,w=[float(n) for n in q]
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=float)

def node_matrix(n):
    if 'matrix' in n:return np.array(n['matrix'],dtype=float).reshape(4,4).T
    out=np.eye(4,dtype=float)
    out[:3,:3]=qrot(n.get('rotation',[0,0,0,1]))@np.diag(n.get('scale',[1,1,1]))
    out[:3,3]=n.get('translation',[0,0,0]);return out

def world_matrices(doc):
    nodes=doc.get('nodes',[]);parents={}
    for i,n in enumerate(nodes):
        for c in n.get('children',[]):parents[c]=i
    cache={}
    def world(i,seen=frozenset()):
        if i in cache:return cache[i]
        if i in seen:raise ValueError('GRAPH_CYCLE')
        m=node_matrix(nodes[i]); p=parents.get(i)
        cache[i]=world(p,seen|{i})@m if p is not None else m
        return cache[i]
    return [world(i) for i in range(len(nodes))]

def preview(path,out_path,sz=(320,400),max_total=75000):
    doc,blob,chunk=parse_glb(path);frames=world_matrices(doc);nodes=doc.get('nodes',[])
    parts=[];part_indices=[]
    for ni,n in enumerate(nodes):
        if 'mesh' not in n:continue
        mesh=doc['meshes'][n['mesh']]
        for pi,p in enumerate(mesh.get('primitives',[])):
            ai=p.get('attributes',{}).get('POSITION')
            if ai is None:continue
            pos=accessor_array(doc,blob,chunk,ai)
            if pos is None or pos.shape[1]!=3:continue
            step=max(1,int(math.ceil(pos.shape[0]/12000)))
            ps=np.asarray(pos[::step],dtype=np.float32)
            ps=(ps@frames[ni][:3,:3].T)+frames[ni][:3,3]
            parts.append(ps);part_indices.extend([len(parts)-1]*len(ps))
    if not parts:raise ValueError('NO_VERTEX_POINTS')
    coords=np.concatenate(parts);parts_i=np.array(part_indices,dtype=int)
    if len(coords)>max_total:
        inds=np.linspace(0,len(coords)-1,max_total).astype(int);coords=coords[inds];parts_i=parts_i[inds]
    # X = right; Y = up; Z = depth. VRM0 nominal front faces -Z.
    rng=np.nanpercentile(coords,[0.5,99.5],axis=0)
    if not np.isfinite(rng).all():raise ValueError('INVALID_GEOMETRY_NONFINITE')
    width,height=sz; margin=30;panels=[]
    for view in ('FRONT_NATIVE_NEG_Z','RIGHT_NATIVE_POS_X','BACK_NATIVE_POS_Z','LEFT_NATIVE_NEG_X'):
        if view=='FRONT_NATIVE_NEG_Z':u=coords[:,0];v=coords[:,1];depth=coords[:,2]
        elif view=='RIGHT_NATIVE_POS_X':u=coords[:,2];v=coords[:,1];depth=coords[:,0]
        elif view=='BACK_NATIVE_POS_Z':u=-coords[:,0];v=coords[:,1];depth=-coords[:,2]
        else:u=-coords[:,2];v=coords[:,1];depth=-coords[:,0]
        extent=max(np.ptp(u),np.ptp(v),1e-6)
        scale=min((width-2*margin)/extent,(height-2*margin)/extent)
        cx=float(np.median(u));cy=float(np.median(v))
        px=np.int32((u-cx)*scale+width/2)
        py=np.int32(height/2-(v-cy)*scale)
        valid=(px>=0)&(px<width)&(py>=0)&(py<height)
        order=np.argsort(depth)
        img=Image.new('RGB',sz,'#101827');pix=ImageDraw.Draw(img)
        colors=['#67e8f9','#fbbf24','#f472b6','#a3e635','#c4b5fd','#fb7185','#86efac','#fdba74']
        for i in order:
            if valid[i]:
                x=int(px[i]);y=int(py[i]);pix.point((x,y),fill=colors[parts_i[i]%len(colors)])
        pix.text((9,8),view,fill='#f8fafc')
        pix.text((9,height-18),f'VERTICES • {len(coords)} displayed',fill='#aab4c5')
        panels.append(img)
    board=Image.new('RGB',(width*4,height+42),'#0a0f1d')
    p=ImageDraw.Draw(board);p.text((12,12),f'SOURCE BYTE INSPECTION • {Path(path).name} • NOT TEACHER / NOT QUALIFIED',fill='#e2e8f0')
    for i,img in enumerate(panels):board.paste(img,(i*width,42))
    Path(out_path).parent.mkdir(parents=True,exist_ok=True);board.save(out_path)
    return {'source':str(path),'output':str(out_path),'actual_positions_sampled':int(len(coords)),
            'source_mesh_objects':len(parts),'method':'native_position_only_point_preview'}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('out');a=ap.parse_args()
    print(json.dumps(preview(a.source,a.out),indent=2))