from __future__ import annotations

"""Conservative adaptive packing of already baked canonical UV pages.

Only empty or exactly constant inferred-only triangles may use smaller
charts. Original and generated candidate support is never resampled.
The global face address, page range, mesh, and visibility calculation remain
unchanged. This policy makes no claim about unseen source appearance.
"""
import numpy as np

POLICY = "FLAT_INFERRED_ONLY_UV_COMPACTION_V1"
BASE = 32
SMALL = 16
GUTTER = 2


def _triangle(side):
    inner=side-2*GUTTER-1
    axis=np.arange(side)-GUTTER
    x,y=np.meshgrid(axis,axis,indexing="xy")
    return (x>=0)&(y>=0)&(x+y<=inner)


def _flat(arrays, chart):
    x,y,s,_=map(int,chart)
    sl=(slice(y,y+s),slice(x,x+s))
    if arrays["texture_source_sample_mask_u8"][:,sl[0],sl[1]].any():
        return False
    if arrays["source_view_conflict_u8"][sl].any():
        return False
    if ("generated_rgb_candidate_mask_u8" in arrays
            and arrays["generated_rgb_candidate_mask_u8"][sl].any()):
        return False
    mask=arrays["neural_rgb_candidate_mask_u8"][sl]
    unc=arrays["neural_rgb_log_uncertainty_f16"][sl]
    if not mask.any():
        return not unc.any()
    if not np.array_equal(mask,_triangle(s)):
        return False
    rgba=arrays["neural_rgb_candidate_rgba_u8"][sl][mask.astype(bool)]
    confidence=unc[mask.astype(bool)]
    return (np.all(rgba==rgba[0]) and np.all(confidence==confidence[0])
            and not unc[~mask.astype(bool)].any())


def _layout(sides, reference_width, reference_height):
    max_columns=reference_width//BASE
    slots=[]
    slot=0
    small_slot=-1
    quadrant=4
    for side in sides:
        if side==BASE:
            tile=slot
            slot+=1
            dx=dy=0
        else:
            if quadrant==4:
                small_slot=slot
                slot+=1
                quadrant=0
            tile=small_slot
            dx=(quadrant%2)*SMALL
            dy=(quadrant//2)*SMALL
            quadrant+=1
        slots.append((tile,dx,dy,side))
    tile,dx,dy,side=np.asarray(slots,dtype=np.int32).T
    best=None
    # Choose a smaller rectangular storage envelope without increasing
    # either reference dimension. Global face order does not change.
    for columns in (range(1,max_columns+1) if np.any(side==SMALL) else (max_columns,)):
        x=(tile%columns)*BASE+dx
        y=(tile//columns)*BASE+dy
        w,h=int(np.max(x+side)),int(np.max(y+side))
        if w>reference_width or h>reference_height:
            continue
        score=(w*h,abs(w-h),-columns)
        if best is None or score<best[0]:
            best=(score,np.stack((x,y,side,side),axis=1),w,h)
    if best is None:
        raise RuntimeError("UV_FLAT_COMPACTION_LAYOUT_BUDGET")
    return best[1:]


def _uv(charts,w,h):
    result=np.empty((len(charts),3,2),dtype=np.float32)
    for f,(x,y,s,_) in enumerate(charts):
        x0,y0=x+GUTTER,y+GUTTER
        inner=s-2*GUTTER-1
        result[f]=(((x0+.5)/w,(y0+.5)/h),
                   ((x0+inner+.5)/w,(y0+.5)/h),
                   ((x0+.5)/w,(y0+inner+.5)/h))
    return result


def compact_flat_inferred_page_v1(arrays,meta):
    if meta.get("face_tile_size")!=BASE or "page_plan_sha256" not in meta:
        raise RuntimeError("UV_FLAT_COMPACTION_REFERENCE_POLICY")
    rw,rh=meta["atlas_size"]
    source=arrays["face_chart_xywh_i32"]
    if (rw%BASE or rh%BASE or np.any(source[:,2:]!=BASE)):
        raise RuntimeError("UV_FLAT_COMPACTION_REFERENCE_LAYOUT")
    eligible=np.array([_flat(arrays,c) for c in source],dtype=bool)
    sides=np.where(eligible,SMALL,BASE)
    charts,w,h=_layout(sides,rw,rh)
    # No remapping when the page would not actually get smaller.
    if w*h>=rw*rh:
        sides=np.full(len(source),BASE)
        charts,w,h=source,rw,rh
    out=dict(arrays)
    meta=dict(meta)
    if w*h<rw*rh:
        spatial={
            "texture_rgba_u8":(2,rh,rw,4),
            "texture_source_sample_mask_u8":(2,rh,rw),
            "source_view_conflict_u8":(rh,rw),
            "neural_rgb_candidate_rgba_u8":(rh,rw,4),
            "neural_rgb_candidate_mask_u8":(rh,rw),
            "neural_rgb_log_uncertainty_f16":(rh,rw),
            "generated_rgb_candidate_rgba_u8":(rh,rw,4),
            "generated_rgb_candidate_mask_u8":(rh,rw),
            "generated_rgb_candidate_confidence_u8":(rh,rw),
            "generated_rgb_candidate_view_u8":(rh,rw),
        }
        for key in spatial:
            if key not in arrays:
                continue
            a=arrays[key]
            source_layer=key.startswith("texture_")
            shape=((2,h,w)+a.shape[3:] if source_layer else (h,w)+a.shape[2:])
            out[key]=np.full(shape,255 if key=="generated_rgb_candidate_view_u8" else 0,dtype=a.dtype)
            for old,new in zip(source,charts,strict=True):
                x,y,s,_=map(int,old);xx,yy,ss,_=map(int,new)
                src=(slice(y,y+s),slice(x,x+s))
                dst=(slice(yy,yy+ss),slice(xx,xx+ss))
                if ss==BASE:
                    if source_layer:
                        out[key][:,dst[0],dst[1]]=a[:,src[0],src[1]]
                    else:
                        out[key][dst]=a[src]
                elif key in ("neural_rgb_candidate_rgba_u8","neural_rgb_candidate_mask_u8",
                             "neural_rgb_log_uncertainty_f16"):
                    known=arrays["neural_rgb_candidate_mask_u8"][src].astype(bool)
                    if known.any():
                        out[key][dst][_triangle(ss)]=a[src][known][0]
        out["face_chart_xywh_i32"]=charts
        out["face_vertex_uv_f32"]=_uv(charts,w,h)
        meta["atlas_size"]=[w,h]
        meta["neural_graphics_color_texel_count"]=int(out["neural_rgb_candidate_mask_u8"].sum())
    meta.update({
        "adaptive_uv_policy":POLICY,
        "adaptive_reference_atlas_size":[rw,rh],
        "adaptive_reduced_face_count":int(np.count_nonzero(sides==SMALL)),
        "adaptive_saved_texels":rw*rh-w*h,
        "adaptive_source_quality_qualified":False,
    })
    validate_compacted_page_v1(out,meta)
    return out,meta


def validate_compacted_page_v1(arrays,meta):
    keys={"adaptive_uv_policy","adaptive_reference_atlas_size",
          "adaptive_reduced_face_count","adaptive_saved_texels",
          "adaptive_source_quality_qualified"}
    if not keys.intersection(meta):
        return
    ref=meta.get("adaptive_reference_atlas_size")
    if (not keys<=set(meta) or meta["adaptive_uv_policy"]!=POLICY
        or meta["adaptive_source_quality_qualified"] is not False
        or meta.get("face_tile_size")!=BASE or "page_plan_sha256" not in meta
        or type(ref) is not list or len(ref)!=2
        or any(type(x) is not int or not BASE<=x<=1024 or x%BASE for x in ref)):
        raise RuntimeError("UV_FLAT_COMPACTION_MANIFEST")
    rw,rh=ref
    charts=arrays["face_chart_xywh_i32"]
    sides=charts[:,2]
    if not np.isin(sides,(BASE,SMALL)).all() or not np.array_equal(sides,charts[:,3]):
        raise RuntimeError("UV_FLAT_COMPACTION_CHART_SIDE")
    expected,w,h=_layout(sides,rw,rh)
    if (not np.array_equal(expected,charts) or meta["atlas_size"]!=[w,h]
        or not np.array_equal(arrays["face_vertex_uv_f32"],_uv(charts,w,h))
        or meta["adaptive_reduced_face_count"]!=int(np.count_nonzero(sides==SMALL))
        or meta["adaptive_saved_texels"]!=rw*rh-w*h
        or any(not _flat(arrays,c) for c in charts[sides==SMALL])):
        raise RuntimeError("UV_FLAT_COMPACTION_LAYOUT_OR_EVIDENCE")
