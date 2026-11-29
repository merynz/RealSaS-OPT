from __future__ import annotations

"""Bounded per-page detail allocation against the SAME H lattice, not source truth.

Reallocate flat inferred-only storage to faces whose 64px chart measurably
reduces the 32px chart's interpolation residual. Source/generated charts
remain byte-identical. No new H queries; same canonical face addresses.
"""
import numpy as np
from .rss_vnext_uv_flat_compaction_v1 import BASE, SMALL, GUTTER, _flat, _triangle, _uv

POLICY="DETAIL_RESIDUAL_UV_ALLOCATION_V1"
LARGE=64
MAX_PROBES=256
MIN_ERROR=2.
MIN_GAIN=1.
NEURAL=("neural_rgb_candidate_rgba_u8","neural_rgb_candidate_mask_u8",
        "neural_rgb_log_uncertainty_f16")
SPATIAL=("texture_rgba_u8","texture_source_sample_mask_u8","source_view_conflict_u8",
         *NEURAL,"generated_rgb_candidate_rgba_u8","generated_rgb_candidate_mask_u8",
         "generated_rgb_candidate_confidence_u8","generated_rgb_candidate_view_u8")


def _pack(sides,rw,rh):
    # Dyadic first-fit, largest first. Use the original page rectangle as a
    # hard bound. Face identity/order is independent of storage order.
    occupied=np.zeros((rh//SMALL,rw//SMALL),dtype=bool)
    charts=np.empty((len(sides),4),dtype=np.int32)
    for side in (LARGE,BASE,SMALL):
        block=side//SMALL
        rows,cols=occupied.shape[0]//block,occupied.shape[1]//block
        ids=np.flatnonzero(sides==side)
        if not len(ids):continue
        if not rows or not cols:return None
        free=~occupied[:rows*block,:cols*block].reshape(rows,block,cols,block).any(axis=(1,3))
        slots=np.argwhere(free)
        if len(slots)<len(ids):return None
        for f,(y,x) in zip(ids,slots[:len(ids)],strict=True):
            y,x=int(y)*block,int(x)*block
            occupied[y:y+block,x:x+block]=True
            charts[f]=(x*SMALL,y*SMALL,side,side)
    return charts,int((charts[:,0]+sides).max()),int((charts[:,1]+sides).max())


def _compact_pack(sides,rw,rh):
    # The full reference envelope is always the feasibility check.
    # Search aligned widths only ONCE for the accepted allocation, not
    # during every prospective promotion. Never grow either dimension.
    best=_pack(sides,rw,rh)
    if best is None:return None
    area=int(np.sum(sides.astype(np.int64)**2))
    lo=max(int(sides.max()),((area+rh*SMALL-1)//(rh*SMALL))*SMALL)
    score=(best[1]*best[2],abs(best[1]-best[2]),best[1])
    for width in range(lo,rw,SMALL):
        trial=_pack(sides,width,rh)
        if trial is None:continue
        candidate=(trial[1]*trial[2],abs(trial[1]-trial[2]),trial[1])
        if candidate<score:
            best,score=trial,candidate
        if score[0]==area:break
    return best


def _protected(arrays,chart):
    x,y,s,_=map(int,chart)
    return bool(arrays["texture_source_sample_mask_u8"][:,y:y+s,x:x+s].any()
        or arrays["source_view_conflict_u8"][y:y+s,x:x+s].any()
        or ("generated_rgb_candidate_mask_u8" in arrays
            and arrays["generated_rgb_candidate_mask_u8"][y:y+s,x:x+s].any()))


def _grid(m):
    return np.asarray([(1.-(i+j)/m,i/m,j/m)
                       for j in range(m+1) for i in range(m+1-j)],dtype=np.float64)


def _field(values,opacity,idx,weights):
    logits=np.einsum("...k,...kc->...c",weights,values[idx])
    rgb=255./(1.+np.exp(-np.clip(logits[...,:3],-30.,30.)))
    if opacity is None:
        alpha=np.full((*rgb.shape[:-1],1),255.)
    else:
        a=np.einsum("...k,...k->...",weights,opacity[idx])
        alpha=(255./(1.+np.exp(-np.clip(a,-30.,30.))))[...,None]
    return np.concatenate((rgb,alpha),axis=-1),np.clip(logits[...,4],-20.,20.)


def _bake(values,opacity,n,side):
    from .rss_vnext_uv_texture_atlas_v1 import _lattice_texel_weights_v1
    inner=side-2*GUTTER-1
    uv=np.arange(inner+1,dtype=np.float64)/inner
    u,v=np.meshgrid(uv,uv,indexing="xy")
    bary=np.stack((1.-u-v,u,v),axis=-1)
    idx,weights=_lattice_texel_weights_v1(n,bary)
    rgba,unc=_field(values,opacity,idx,weights)
    mask=_triangle(side)
    out=np.zeros((side,side,4),np.uint8)
    uncertainty=np.zeros((side,side),np.float16)
    inside=mask[GUTTER:GUTTER+inner+1,GUTTER:GUTTER+inner+1]
    out[GUTTER:GUTTER+inner+1,GUTTER:GUTTER+inner+1][inside]=np.rint(rgba[inside]).astype(np.uint8)
    uncertainty[GUTTER:GUTTER+inner+1,GUTTER:GUTTER+inner+1][inside]=unc[inside].astype(np.float16)
    return out,mask.astype(np.uint8),uncertainty


def _residual(tile,mask,bary,reference):
    # Match the native inferred sampling rule: discard out-of-triangle
    # taps and renormalize only the supported taps.
    side=len(mask);inner=side-2*GUTTER-1
    xy=bary[:,1:]*inner+GUTTER
    low=np.floor(xy).astype(np.int64);frac=xy-low
    sums=np.zeros_like(reference);mass=np.zeros(len(bary))
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        x=low[:,0]+dx;y=low[:,1]+dy
        w=(frac[:,0] if dx else 1.-frac[:,0])*(frac[:,1] if dy else 1.-frac[:,1])
        w=w*mask[y,x]
        sums+=tile[y,x]*w[:,None];mass+=w
    if np.any(mass<=1.e-12):raise RuntimeError("UV_DETAIL_PROBE_UNSUPPORTED")
    return float(np.max(np.abs(sums/mass[:,None]-reference)))


def allocate_detail_page_v1(arrays,meta,lattice,n,opacity=None):
    from .rss_vnext_uv_texture_atlas_v1 import _lattice_texel_weights_v1
    rw,rh=meta["atlas_size"];source=arrays["face_chart_xywh_i32"]
    if (meta.get("face_tile_size")!=BASE or "page_plan_sha256" not in meta
        or rw%BASE or rh%BASE or np.any(source[:,2:]!=BASE)):
        raise RuntimeError("UV_DETAIL_REFERENCE_LAYOUT")
    if lattice is not None and (n not in (2,4,8,16)
        or lattice.shape!=(len(source),(n+1)*(n+2)//2,5)
        or (opacity is not None and opacity.shape!=lattice.shape[:2])):
        raise RuntimeError("UV_DETAIL_LATTICE_DOMAIN")
    sides=np.full(len(source),BASE,np.int32)
    candidates=[]
    if lattice is not None:
        bary=_grid(2*n)
        idx,weights=_lattice_texel_weights_v1(n,bary)
    for f,chart in enumerate(source):
        if _protected(arrays,chart):continue
        # Flat baked data alone is not enough if a nonconstant H lattice
        # could have been undersampled. Keep all its relevant variation.
        flat=_flat(arrays,chart)
        if flat and lattice is not None:
            field=lattice[f][:,[0,1,2,4]]
            flat=bool(np.all(field==field[0]) and
                      (opacity is None or np.all(opacity[f]==opacity[f,0])))
        if flat:
            sides[f]=SMALL
            continue
        if lattice is None or min(rw,rh)<LARGE:continue
        x,y,s,_=map(int,chart)
        mask=arrays[NEURAL[1]][y:y+s,x:x+s]
        if not np.array_equal(mask,_triangle(BASE)):continue
        reference,_=_field(lattice[f],None if opacity is None else opacity[f],idx,weights)
        error=_residual(arrays[NEURAL[0]][y:y+s,x:x+s],mask,bary,reference)
        if error>=MIN_ERROR:candidates.append((error,f))
    # Bound expensive high-resolution candidate bakes; ties by canonical ID.
    gains=[]
    for error,f in sorted(candidates,key=lambda x:(-x[0],x[1]))[:MAX_PROBES]:
        reference,_=_field(lattice[f],None if opacity is None else opacity[f],idx,weights)
        tile,mask,unc=_bake(lattice[f],None if opacity is None else opacity[f],n,LARGE)
        better=_residual(tile,mask,bary,reference)
        gain=error-better
        if gain>=MIN_GAIN and better<=.8*error:
            gains.append((gain,f,error,better))
    accepted=[]
    for gain,f,error,better in sorted(gains,key=lambda x:(-x[0],x[1])):
        if int(np.sum(sides.astype(np.int64)**2))+LARGE**2-BASE**2>rw*rh:continue
        sides[f]=LARGE
        if _pack(sides,rw,rh) is None:
            sides[f]=BASE
            continue
        accepted.append((f,error,better))
    layout=_compact_pack(sides,rw,rh)
    if layout is None:raise RuntimeError("UV_DETAIL_PAGE_BUDGET")
    charts,w,h=layout
    out=dict(arrays);receipt=dict(meta)
    for key in SPATIAL:
        if key not in arrays:continue
        a=arrays[key];source_layer=key.startswith("texture_")
        shape=((2,h,w)+a.shape[3:] if source_layer else (h,w)+a.shape[2:])
        out[key]=np.full(shape,255 if key=="generated_rgb_candidate_view_u8" else 0,dtype=a.dtype)
        for f,(old,new) in enumerate(zip(source,charts,strict=True)):
            x,y,s,_=map(int,old);xx,yy,ss,_=map(int,new)
            src=(slice(y,y+s),slice(x,x+s));dst=(slice(yy,yy+ss),slice(xx,xx+ss))
            if ss==BASE:
                if source_layer:out[key][:,dst[0],dst[1]]=a[:,src[0],src[1]]
                else:out[key][dst]=a[src]
            elif ss==SMALL and key in NEURAL:
                known=arrays[NEURAL[1]][src].astype(bool)
                if known.any():out[key][dst][_triangle(ss)]=a[src][known][0]
    # Rebake selected detail only once for final storage.
    for f,_,_ in accepted:
        x,y,s,_=map(int,charts[f])
        data=_bake(lattice[f],None if opacity is None else opacity[f],n,LARGE)
        for key,a in zip(NEURAL,data,strict=True):out[key][y:y+s,x:x+s]=a
    out["face_chart_xywh_i32"]=charts
    out["face_vertex_uv_f32"]=_uv(charts,w,h)
    receipt.update({
        "atlas_size":[w,h],"neural_graphics_color_texel_count":int(out[NEURAL[1]].sum()),
        "adaptive_uv_policy":POLICY,"adaptive_reference_atlas_size":[rw,rh],
        "adaptive_reduced_face_count":int(np.count_nonzero(sides==SMALL)),
        "adaptive_saved_texels":rw*rh-w*h,"adaptive_source_quality_qualified":False,
        "detail_upgraded_face_count":len(accepted),
        "detail_probe_count":min(len(candidates),MAX_PROBES),
        "detail_residual_domain":"SAME_H_RGBA_MAX_ABS_8BIT_PROBE_NOT_SOURCE",
        "detail_accepted_residual_before_sum":float(sum(x[1] for x in accepted)),
        "detail_accepted_residual_after_sum":float(sum(x[2] for x in accepted)),
    })
    validate_detail_page_v1(out,receipt)
    return out,receipt


def validate_detail_page_v1(arrays,meta):
    ref=meta.get("adaptive_reference_atlas_size")
    if (meta.get("adaptive_uv_policy")!=POLICY or meta.get("adaptive_source_quality_qualified") is not False
        or meta.get("face_tile_size")!=BASE or "page_plan_sha256" not in meta
        or type(ref) is not list or len(ref)!=2
        or any(type(x) is not int or not BASE<=x<=1024 or x%BASE for x in ref)
        or meta.get("detail_residual_domain")!="SAME_H_RGBA_MAX_ABS_8BIT_PROBE_NOT_SOURCE"):
        raise RuntimeError("UV_DETAIL_MANIFEST")
    charts=arrays["face_chart_xywh_i32"];sides=charts[:,2]
    if not np.isin(sides,(SMALL,BASE,LARGE)).all() or not np.array_equal(sides,charts[:,3]):
        raise RuntimeError("UV_DETAIL_CHART_SIDE")
    layout=_compact_pack(sides,*ref)
    if layout is None:raise RuntimeError("UV_DETAIL_PAGE_BUDGET")
    expected,w,h=layout
    upgraded=int(np.count_nonzero(sides==LARGE))
    before=meta.get("detail_accepted_residual_before_sum")
    after=meta.get("detail_accepted_residual_after_sum")
    probes=meta.get("detail_probe_count")
    if (not np.array_equal(expected,charts) or meta["atlas_size"]!=[w,h]
        or not np.array_equal(arrays["face_vertex_uv_f32"],_uv(charts,w,h))
        or meta["adaptive_reduced_face_count"]!=int(np.count_nonzero(sides==SMALL))
        or meta["adaptive_saved_texels"]!=ref[0]*ref[1]-w*h
        or meta.get("detail_upgraded_face_count")!=upgraded
        or type(probes) is not int or not upgraded<=probes<=MAX_PROBES
        or type(before) not in (int,float) or type(after) not in (int,float)
        or not np.isfinite([before,after]).all() or after<0 or before-after+1.e-8<upgraded*MIN_GAIN
        or after>.8*before+1.e-8
        or (upgraded==0 and (before!=0 or after!=0))
        or (upgraded>0 and "surface_appearance_logits_sha256" not in meta)
        or any(not _flat(arrays,c) for c in charts[sides==SMALL])):
        raise RuntimeError("UV_DETAIL_LAYOUT_OR_EVIDENCE")
    for c in charts[sides==LARGE]:
        x,y,s,_=map(int,c)
        if _protected(arrays,c) or not np.array_equal(arrays[NEURAL[1]][y:y+s,x:x+s],_triangle(s)):
            raise RuntimeError("UV_DETAIL_UPGRADED_EVIDENCE")
