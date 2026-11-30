"""Optional base-color sidecar on existing UV chart layout; never source RGB.

The pure page kernel is independent of the legacy archive ABI. The production
adapter validates the canonical mesh and reopens the actual parent UV page.
No source teacher or posed coordinates enter this inference operation.
"""
from __future__ import annotations
import hashlib
import io
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np

SCHEMA = 'BUSTED.BaseColorUVSidecar.v1'
MAX_DIM = 2048
MAX_FACES = 4096
MAX_CHUNK = 8192


def need(ok, reason):
    if not ok:
        raise ValueError('BASE_COLOR_UV_'+reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def chart_layout(arrays, meta):
    w,h = meta['atlas_size']; n=meta['face_count']; gutter=meta['per_face_chart_gutter_px']
    charts=arrays['face_chart_xywh_i32']; uv=arrays['face_vertex_uv_f32']
    need(type(w) is int and type(h) is int and 0<w<=MAX_DIM and 0<h<=MAX_DIM and type(n) is int and 0<n<=MAX_FACES and gutter==2,'PAGE_DOMAIN')
    need(charts.shape==(n,4) and charts.dtype==np.int32 and uv.shape==(n,3,2) and uv.dtype==np.float32,'CHART_ABI')
    occupied=np.zeros((h,w),bool); mask=np.zeros_like(occupied)
    for i,(x,y,s,t) in enumerate(charts.tolist()):
        need(s==t and s>2*gutter+1 and x>=0 and y>=0 and x+s<=w and y+s<=h and not occupied[y:y+s,x:x+s].any(),'CHART_OVERLAP_OR_BOUNDS')
        occupied[y:y+s,x:x+s]=True
        inner=s-2*gutter-1; x0=x+gutter; y0=y+gutter
        expected=np.array([[(x0+.5)/w,(y0+.5)/h],[(x0+inner+.5)/w,(y0+.5)/h],[(x0+.5)/w,(y0+inner+.5)/h]],np.float32)
        need(np.array_equal(uv[i],expected),'CHART_UV_DRIFT')
        k=np.arange(inner+1); inside=k[:,None]+k[None,:]<=inner
        mask[y0:y0+inner+1,x0:x0+inner+1]=inside
    return mask


def bake_page(arrays, meta, rest_triangles, query_logits, *, chunk=MAX_CHUNK):
    """Query exact atlas texel centers, not interpolated vertex colors.

    query_logits accepts [Q,3] FP32 canonical coordinates and returns [Q,3]
    finite logits. Output is linear RGB16 + independent binary support mask.
    Uncovered texels are zero bytes, not known black or transparent pixels.
    """
    mask=chart_layout(arrays,meta); h,w=mask.shape; n=meta['face_count']
    tri=np.asarray(rest_triangles)
    need(tri.shape==(n,3,3) and tri.dtype==np.float32 and np.isfinite(tri).all() and np.all(np.abs(tri)<=1.000001),'REST_DOMAIN')
    need(type(chunk) is int and 1<=chunk<=MAX_CHUNK,'CHUNK')
    result=np.zeros((h,w,3),dtype='<u2'); pending=[]; locations=[]; count=0
    def flush():
        nonlocal count
        if not pending: return
        xyz=np.concatenate(pending); yy,xx=np.concatenate(locations).T
        for start in range(0,len(xyz),chunk):
            end=min(start+chunk,len(xyz)); logits=np.asarray(query_logits(xyz[start:end]))
            need(logits.shape==(end-start,3) and logits.dtype.kind=='f' and np.isfinite(logits).all(),'LOGITS_DOMAIN')
            rgb=1/(1+np.exp(-np.clip(logits.astype(np.float64),-30,30)))
            result[yy[start:end],xx[start:end]]=np.rint(rgb*65535).astype('<u2'); count+=end-start
        pending.clear(); locations.clear()
    for i,(x,y,s,_) in enumerate(arrays['face_chart_xywh_i32'].tolist()):
        inner=s-5; yy,xx=np.nonzero(mask[y+2:y+s-2,x+2:x+s-2]); u=xx.astype(np.float64)/inner; v=yy.astype(np.float64)/inner
        bary=np.stack((1-u-v,u,v),axis=-1)
        pending.append((bary@tri[i].astype(np.float64)).astype(np.float32)); locations.append(np.stack((yy+y+2,xx+x+2),axis=-1))
        if sum(len(a) for a in pending)>=chunk: flush()
    flush(); need(count==int(mask.sum()),'TEXEL_COUNT')
    return result,mask.astype(np.uint8)


def shared_h_query(iris, scene_triplanes, projection):
    import torch
    from models.rss_vnext.surface_base_color_supervision_v1 import SurfaceBaseColorProjectionV1
    need(isinstance(projection,SurfaceBaseColorProjectionV1) and scene_triplanes.ndim==5 and scene_triplanes.shape[0]==1,'SHARED_H_ABI')
    need(not iris.training and not projection.training,'EVAL_REQUIRED')
    def query(xyz):
        with torch.no_grad():
            x=torch.from_numpy(xyz).to(device=scene_triplanes.device,dtype=torch.float32)[None]
            h=iris.query(scene_triplanes.float(),x)['H']
            return projection(h)[0].float().cpu().numpy()
    return query


def archive(arrays,meta):
    out=io.BytesIO(); entries={**arrays,'manifest_utf8':np.frombuffer(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),np.uint8)}
    with ZipFile(out,'w') as z:
        for key,value in sorted(entries.items()):
            b=io.BytesIO(); np.lib.format.write_array(b,value,allow_pickle=False)
            i=ZipInfo(key+'.npy',date_time=(1980,1,1,0,0,0));i.compress_type=ZIP_DEFLATED;z.writestr(i,b.getvalue(),compresslevel=6)
    return out.getvalue()


def compile_sidecar(*, mesh, parent_page, iris, scene_triplanes, projection, scene_sha256, checkpoint_sha256):
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1
    from .rss_vnext_uv_texture_atlas_v1 import reopen_rss_vnext_uv_texture_atlas_v1
    validate_canonical_mesh_domain_v1(mesh)
    need(mesh.mesh_lineage_hash==canonical_mesh_lineage_hash_v1(mesh) and is_sha(scene_sha256) and is_sha(checkpoint_sha256),'LINEAGE')
    arrays,meta=reopen_rss_vnext_uv_texture_atlas_v1(parent_page)
    need(meta['canonical_mesh_lineage_hash']==mesh.mesh_lineage_hash,'PARENT_MESH')
    first=meta.get('first_global_face_id',0); n=meta['face_count']
    need(meta.get('global_face_count',n)==len(mesh.faces) and 0<=first<=len(mesh.faces)-n,'FACE_RANGE')
    index={v.canonical_mesh_vertex_id:v.P for v in mesh.vertices}
    triangles=np.array([[index[k] for k in f] for f in mesh.faces[first:first+n]],np.float32)
    rgb,mask=bake_page(arrays,meta,triangles,shared_h_query(iris,scene_triplanes,projection))
    receipt=dict(schema=SCHEMA,parent_uv_page_sha256=digest(parent_page),canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,scene_sha256=scene_sha256,checkpoint_sha256=checkpoint_sha256,first_global_face_id=first,face_count=n,atlas_size=meta['atlas_size'],color_encoding='LINEAR_RGB_UNORM16',sample_policy='EXACT_CANONICAL_TEXEL_CENTER_SHARED_H',texel_count=int(mask.sum()),rgb_sha256=digest(rgb.tobytes()),mask_sha256=digest(mask.tobytes()),source_rgb_authority=False,opacity_authority=False,trained_quality_qualified=False,runtime_parity_qualified=False)
    return archive(dict(base_color_linear_u16=rgb,base_color_mask_u8=mask),receipt),receipt


def reopen_sidecar(blob,parent_page,*,expected_scene_sha256,expected_checkpoint_sha256):
    from .rss_vnext_uv_texture_atlas_v1 import reopen_rss_vnext_uv_texture_atlas_v1
    parent,meta=reopen_rss_vnext_uv_texture_atlas_v1(parent_page)
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        need(set(z.files)=={'manifest_utf8','base_color_linear_u16','base_color_mask_u8'},'ARCHIVE_KEYS')
        r=json.loads(z['manifest_utf8'].tobytes()); rgb=z['base_color_linear_u16']; mask=z['base_color_mask_u8']
    expected=chart_layout(parent,meta)
    need(r['schema']==SCHEMA and r['parent_uv_page_sha256']==digest(parent_page) and r['canonical_mesh_lineage_hash']==meta['canonical_mesh_lineage_hash'] and r['scene_sha256']==expected_scene_sha256 and r['checkpoint_sha256']==expected_checkpoint_sha256 and r['first_global_face_id']==meta.get('first_global_face_id',0) and r['face_count']==meta['face_count'] and r['atlas_size']==meta['atlas_size'],'REOPEN_BINDING')
    need(rgb.shape==(*expected.shape,3) and rgb.dtype==np.dtype('<u2') and mask.dtype==np.uint8 and np.array_equal(mask,expected) and not rgb[~expected].any(),'REOPEN_DOMAIN')
    need(r['color_encoding']=='LINEAR_RGB_UNORM16' and r['sample_policy']=='EXACT_CANONICAL_TEXEL_CENTER_SHARED_H' and r['texel_count']==int(mask.sum()) and r['rgb_sha256']==digest(rgb.tobytes()) and r['mask_sha256']==digest(mask.tobytes()) and all(r[k] is False for k in ('source_rgb_authority','opacity_authority','trained_quality_qualified','runtime_parity_qualified')),'REOPEN_AUTHORITY')
    return dict(base_color_linear_u16=rgb,base_color_mask_u8=mask),r
