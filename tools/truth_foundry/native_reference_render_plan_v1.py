"""F05 candidate render jobs: one F07 pose, one camera bank, native face IDs.

This module is usable in a NumPy-only Blender worker. It never writes
training admission, interprets an unknown role as absence, or creates normals
from a flat triangle soup. Camera calibration and renderer parity are separate.
"""
from __future__ import annotations
import numpy as np
from hashlib import sha256
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    build_native_face_selection_v1, build_native_face_selection_bounds_v2, digest_json,
)

SCHEMA = "BUSTED.NativeReferenceRenderPlan.v1"
VIEWS = ("front", "front_right", "right", "back", "left", "front_left")
FACE_FIELDS = ("faces", "face_owner_privileged", "face_material_privileged",
               "triangle_uv", "triangle_uv_valid")


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def array_digest_v1(x):
    x=np.ascontiguousarray(x)
    h=sha256()
    h.update(digest_json(dict(dtype=x.dtype.str,shape=list(x.shape))).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def _geometry(arrays):
    x=np.asarray(arrays["reference_vertices_source_world"])
    f,o,m,uv,valid=(np.asarray(arrays[k]) for k in FACE_FIELDS)
    if (x.ndim!=2 or x.shape[1]!=3 or not len(x) or x.dtype.kind!="f"
        or not np.isfinite(x).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f)
        or f.dtype.kind not in "iu" or np.any(f<0) or np.any(f>=len(x))
        or o.shape!=(len(f),) or m.shape!=(len(f),)
        or any(a.dtype.kind not in "iu" or np.any(a<0) for a in (o,m))
        or uv.shape!=(len(f),3,2) or uv.dtype.kind!="f" or not np.isfinite(uv).all()
        or valid.shape!=(len(f),) or valid.dtype.kind!="b"):
        raise ValueError("FACTORY_REFERENCE_RENDER_GEOMETRY")
    return x,f


def _cameras(cameras, resolution):
    if type(resolution) is not int or resolution not in (512,768,1024):
        raise ValueError("FACTORY_REFERENCE_RENDER_RESOLUTION")
    h,w=resolution,resolution*9//16
    if not isinstance(cameras,(list,tuple)) or len(cameras)!=6:
        raise ValueError("FACTORY_REFERENCE_CAMERA_COUNT")
    keys={"view","origin","right","up","forward","ortho_width","ortho_height","clip_start","clip_end"}
    for view,c in zip(VIEWS,cameras):
        if not isinstance(c,dict) or set(c)!=keys or c["view"]!=view:
            raise ValueError("FACTORY_REFERENCE_CAMERA_ORDER")
        r,u,d,o=(np.asarray(c[k],dtype=np.float64) for k in ("right","up","forward","origin"))
        if any(a.shape!=(3,) or not np.isfinite(a).all() for a in (r,u,d,o)):
            raise ValueError("FACTORY_REFERENCE_CAMERA_BASIS")
        b=np.stack((r,u,-d),axis=1)
        if not np.allclose(b.T@b,np.eye(3),atol=1e-7,rtol=0) or np.linalg.det(b)<=0:
            raise ValueError("FACTORY_REFERENCE_CAMERA_BASIS")
        cw,ch,near,far=(c[k] for k in ("ortho_width","ortho_height","clip_start","clip_end"))
        if (any(type(v) not in (float,int) or not np.isfinite(v) for v in (cw,ch,near,far))
            or not 0<near<far or cw<=0 or ch<=0 or abs(cw/ch-w/h)>1e-8):
            raise ValueError("FACTORY_REFERENCE_CAMERA_FRUSTUM")
    return h,w


def build_reference_render_plan_v1(*, arrays, max_level=None, membership_bounds=None, membership_only=False, level_reviewed, cameras,
        resolution, source_asset_sha256, reference_program_sha256,
        appearance_policy_sha256, renderer_sha256, native_reference_selection=None):
    x,f=_geometry(arrays)
    h,w=_cameras(cameras,resolution)
    if any(not _sha(s) for s in (source_asset_sha256,reference_program_sha256,
                                 appearance_policy_sha256,renderer_sha256)):
        raise ValueError("FACTORY_REFERENCE_RENDER_IDENTITY")
    if (type(membership_only) is not bool or (membership_only and membership_bounds is None)
            or (max_level is None) == (membership_bounds is None)):
        raise ValueError("FACTORY_REFERENCE_RENDER_MEMBERSHIP_POLICY")
    if membership_bounds is None:
        selected,receipt=build_native_face_selection_v1(faces=f.tolist(),
            max_level=max_level,level_reviewed=level_reviewed)
        membership_fields=dict(max_level=list(max_level))
    else:
        selected,receipt=build_native_face_selection_bounds_v2(faces=f.tolist(),
            membership_bounds=membership_bounds,level_reviewed=level_reviewed)
        membership_fields=dict(membership_bounds=[list(b) for b in membership_bounds])
        if membership_only:
            membership_fields["membership_only"]=True
    base=dict(schema=SCHEMA,source_asset_sha256=source_asset_sha256,
        reference_program_sha256=reference_program_sha256,
        reference_xyz_sha256=array_digest_v1(x),
        geometry_sha256={k:array_digest_v1(arrays[k]) for k in FACE_FIELDS},
        appearance_policy_sha256=appearance_policy_sha256,renderer_sha256=renderer_sha256,
        cameras=list(cameras),height=h,width=w,selection=receipt,
        **membership_fields,level_reviewed=list(level_reviewed))
    if native_reference_selection is not None:
        from models.rss_vnext.reference_pose_policy_v8 import validate_native_reference_render_selection_v8
        base["native_reference_selection"]=validate_native_reference_render_selection_v8(
            native_reference_selection,asset=source_asset_sha256,program=reference_program_sha256)
    base_sha=digest_json(base)
    jobs=[]
    for i,ids in enumerate(selected):
        if not receipt["level_valid"][i]:
            jobs.append(dict(level=i,status="WITHHELD_NATIVE_FACE_LEVEL"))
        else:
            job=dict(level=i,status="RENDER_CANDIDATE",base_sha256=base_sha,
                selected_faces=list(ids),selected_faces_sha256=receipt["selected_sha256"][i])
            jobs.append(dict(job,recipe_sha256=digest_json(job)))
    return dict(base=base,base_sha256=base_sha,jobs=jobs,teacher_admission=False)


def verify_reference_render_plan_v1(plan, arrays):
    b=plan["base"]
    expected=build_reference_render_plan_v1(arrays=arrays,
        max_level=b.get("max_level"),membership_bounds=b.get("membership_bounds"),
        membership_only=b.get("membership_only",False),level_reviewed=b["level_reviewed"],
        cameras=b["cameras"],resolution=b["height"],
        source_asset_sha256=b["source_asset_sha256"],
        reference_program_sha256=b["reference_program_sha256"],
        appearance_policy_sha256=b["appearance_policy_sha256"],renderer_sha256=b["renderer_sha256"],
        native_reference_selection=b.get("native_reference_selection"))
    if plan!=expected:
        raise ValueError("FACTORY_REFERENCE_RENDER_PLAN_DRIFT")
    return expected


def reference_soup_inputs_v1(plan, arrays, level):
    """Keep original face row IDs; the Blender worker selects actual polygons."""
    verified=verify_reference_render_plan_v1(plan,arrays)
    if type(level) is not int or not 0<=level<3:
        raise ValueError("FACTORY_REFERENCE_RENDER_LEVEL")
    job=verified["jobs"][level]
    if job["status"]!="RENDER_CANDIDATE":
        raise ValueError("FACTORY_REFERENCE_RENDER_LEVEL_WITHHELD")
    payload={k:np.asarray(arrays[k]).copy() for k in FACE_FIELDS}
    payload["rest_vertices_source_world"]=np.asarray(arrays["reference_vertices_source_world"]).copy()
    return payload,tuple(job["selected_faces"])
