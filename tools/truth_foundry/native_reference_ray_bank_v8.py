"""F06 exact rectangular pixel-centre ray stacks on selected native faces.

Geometry only; no opacity, material visibility, or admission is inferred.
CSR rows are top-down pixel indices, hit addresses are ORIGINAL face rows.
Bounds cap both tested face/pixel pairs and retained hits before expansion.
"""
from __future__ import annotations
import numpy as np


def measure_rectangular_ray_bank_v8(vertices, faces, selected_faces, camera, *,
        height, width, max_pairs, max_hits, tie_epsilon, chunk_pairs=65536):
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces);ids=np.asarray(selected_faces)
    if (v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu'
            or np.any(f<0) or np.any(f>=len(v)) or ids.ndim!=1 or ids.dtype.kind not in 'iu'
            or not len(ids) or np.any(ids<0) or np.any(ids>=len(f)) or np.any(ids[1:]<=ids[:-1])):
        raise ValueError('FACTORY_RAY_NATIVE_ADDRESS')
    if (any(type(n) is not int or n<1 for n in (height,width,max_pairs,max_hits,chunk_pairs))
            or max(height,width)>2048 or max_pairs>96_000_000 or max_hits>16_000_000
            or chunk_pairs>1_048_576 or not np.isfinite(tie_epsilon) or tie_epsilon<0):
        raise ValueError('FACTORY_RAY_BUDGET')
    o,r,u,d=(np.asarray(camera[k],dtype=np.float64) for k in ('origin','right','up','forward'))
    basis=np.stack((r,u,-d),axis=1)
    cw,ch,near,far=(float(camera[k]) for k in ('ortho_width','ortho_height','clip_start','clip_end'))
    if (any(a.shape!=(3,) or not np.isfinite(a).all() for a in (o,r,u,d))
            or not np.allclose(basis.T@basis,np.eye(3),atol=1e-7,rtol=0) or np.linalg.det(basis)<=0
            or not np.isfinite([cw,ch,near,far]).all() or not 0<near<far or min(cw,ch)<=0
            or abs(cw/ch-width/height)>1e-8):
        raise ValueError('FACTORY_RAY_CAMERA')
    tri=f[ids];p=v-o;z=p@d
    if np.any(z[tri]<=near) or np.any(z[tri]>=far):
        raise ValueError('FACTORY_RAY_CLIPPING_HOLD')
    xy=np.stack(((p@r/cw+.5)*width,(.5-p@u/ch)*height),axis=1)
    t=xy[tri];zt=z[tri];a=t[:,1]-t[:,0];b=t[:,2]-t[:,0]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    nonsingular=np.abs(det)>1e-10
    # Projected edge-on triangles do not have a unique surface crossing.
    # Preserve ordinary shared-edge and coincident hits; no top-left tie break.
    lo=np.ceil(t.min(1)-.5-1e-8).clip([0,0],[width,height]).astype(np.int64)
    hi=np.floor(t.max(1)-.5+1e-8).clip([-1,-1],[width-1,height-1]).astype(np.int64)
    span=np.maximum(hi-lo+1,0);counts=span[:,0]*span[:,1]
    total_all=int(counts.sum())
    if total_all>max_pairs:raise ValueError('FACTORY_RAY_PAIR_BUDGET_HOLD')
    parallel=np.zeros((height,width),bool)
    for i in np.flatnonzero((~nonsingular)&(counts>0)):
        parallel[lo[i,1]:hi[i,1]+1,lo[i,0]:hi[i,0]+1]=True
    counts[~nonsingular]=0
    total=int(counts.sum())
    ends=np.cumsum(counts);starts=ends-counts
    pix_parts=[];face_parts=[];bary_parts=[];depth_parts=[];hits=0
    for start in range(0,total,chunk_pairs):
        q=np.arange(start,min(start+chunk_pairs,total),dtype=np.int64)
        j=np.searchsorted(ends,q,side='right');local=q-starts[j]
        xx=lo[j,0]+local%span[j,0];yy=lo[j,1]+local//span[j,0]
        delta=np.stack((xx+.5,yy+.5),axis=1)-t[j,0]
        s=(delta[:,0]*b[j,1]-delta[:,1]*b[j,0])/det[j]
        w=(a[j,0]*delta[:,1]-a[j,1]*delta[:,0])/det[j]
        beta=np.stack((1-s-w,s,w),axis=1);keep=np.all(beta>=-1e-10,axis=1)
        j=j[keep];beta=np.clip(beta[keep],0,1);beta/=beta.sum(1,keepdims=True)
        hits+=len(j)
        if hits>max_hits:raise ValueError('FACTORY_RAY_HIT_BUDGET_HOLD')
        pix_parts.append((yy[keep]*width+xx[keep]).astype(np.int64))
        face_parts.append(ids[j].astype(np.int64));bary_parts.append(beta)
        depth_parts.append(np.sum(zt[j]*beta,axis=1))
    pix=np.concatenate(pix_parts) if pix_parts else np.empty(0,np.int64)
    face=np.concatenate(face_parts) if face_parts else np.empty(0,np.int64)
    bary=np.concatenate(bary_parts) if bary_parts else np.empty((0,3),np.float64)
    depth=np.concatenate(depth_parts) if depth_parts else np.empty(0,np.float64)
    order=np.lexsort((face,depth,pix));pix,face,bary,depth=(x[order] for x in (pix,face,bary,depth))
    indptr=np.concatenate(([0],np.cumsum(np.bincount(pix,minlength=height*width))))
    tie=np.zeros(height*width,bool)
    if hits>1:
        ambiguous=(pix[1:]==pix[:-1])&(np.diff(depth)<=tie_epsilon)
        tie[pix[1:][ambiguous]]=True
    return dict(indptr=indptr,face_ids=face,barycentric=bary,depth=depth,
        depth_tie=tie.reshape(height,width),parallel_uncertain=parallel,height=height,width=width,
        tested_pairs=total_all,geometric_hit_count=hits,
        projected_edge_on_face_count=int((~nonsingular).sum()))


def replay_ray_bank_v8(bank, vertices, faces, camera, *, tolerance=2e-7):
    """Reconstruct every stored hit from native face+bary and camera ray."""
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces)
    h,w=bank['height'],bank['width'];ip=bank['indptr'];ids=bank['face_ids'];b=bank['barycentric'];z=bank['depth']
    if (ip.shape!=(h*w+1,) or ip[0]!=0 or ip[-1]!=len(ids) or np.any(np.diff(ip)<0)
            or b.shape!=(len(ids),3) or z.shape!=(len(ids),) or np.any(ids<0) or np.any(ids>=len(f))
            or not np.isfinite(b).all() or not np.isfinite(z).all() or np.any(b<0)
            or not np.allclose(b.sum(1),1,atol=1e-10,rtol=0)):
        raise ValueError('FACTORY_RAY_CSR_DOMAIN')
    o,r,u,d=(np.asarray(camera[k],dtype=np.float64) for k in ('origin','right','up','forward'))
    rows=np.repeat(np.arange(h*w,dtype=np.int64),np.diff(ip));maximum=0.
    for lo in range(0,len(ids),65536):
        sl=slice(lo,lo+65536);pixel=rows[sl]
        x=((pixel%w+.5)/w-.5)*camera['ortho_width'];y=(.5-(pixel//w+.5)/h)*camera['ortho_height']
        q=o+x[:,None]*r+y[:,None]*u+z[sl,None]*d
        native=np.einsum('na,nad->nd',b[sl],v[f[ids[sl]]])
        maximum=max(maximum,float(np.max(np.abs(native-q),initial=0)))
    if maximum>tolerance:raise ValueError('FACTORY_RAY_REPLAY_DRIFT')
    return maximum


def opaque_pixel_candidates_v8(bank, *, rgba, face_opaque, face_semantic):
    """Conditional owner/depth, NOT material-alpha or complete normal truth.

    Only an explicitly reviewed opaque FIRST hit, no depth tie, opaque RGBA
    pixel, and matching foreground geometry can identify a centre candidate.
    Translucency, missing alpha, AA boundaries and ties remain unknown.
    Background is only a candidate if both ray and rendered alpha are empty.
    """
    h,w=bank['height'],bank['width'];a=np.asarray(rgba);opaque=np.asarray(face_opaque);sem=np.asarray(face_semantic)
    if (a.shape!=(h,w,4) or a.dtype!=np.uint8 or opaque.ndim!=1 or opaque.dtype!=np.bool_
            or sem.shape!=opaque.shape or sem.dtype.kind!='i' or np.any(sem< -1)
            or np.any(bank['face_ids']>=len(opaque))):raise ValueError('FACTORY_RAY_PIXEL_DOMAIN')
    ip=bank['indptr'];counts=np.diff(ip);alpha=a[...,3].reshape(-1)
    owner=np.full(h*w,-1,np.int64);depth=np.zeros(h*w,np.float32);semantic=owner.copy()
    clear=~(bank['depth_tie']|bank['parallel_uncertain']).reshape(-1)
    pixels=np.flatnonzero((counts>0)&clear&(alpha==255))
    first=ip[pixels];faces=bank['face_ids'][first];keep=opaque[faces]
    pixels=pixels[keep];first=first[keep];faces=faces[keep]
    owner[pixels]=faces;depth[pixels]=bank['depth'][first];semantic[pixels]=sem[faces]
    background=(counts==0)&(alpha==0)&clear
    known=(owner>=0)|background
    return dict(pixel_owner=owner.reshape(h,w),depth=depth.reshape(h,w),semantic=semantic.reshape(h,w),
        centre_candidate_known=known.reshape(h,w),background_candidate=background.reshape(h,w))
