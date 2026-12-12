"""R15E source-address observation policy. No qualification or pose/format change."""
from __future__ import annotations
import hashlib
import json
import numpy as np

SCHEMA = "BUSTED.NativeReferenceObservation.v8"
GEOMETRIC = "ORIENTED_TRIANGLE"
SOURCE_VERTEX = "SOURCE_VERTEX_INTERPOLATED"
BASE_COLOR_RGB_POLICY = "GLTF_BASE_COLOR_LINEAR_RGBA_PARAMETER_V8"
TYPED_RGB_POLICY = "GLTF_TYPED_DIFFUSE_OR_BASE_COLOR_LINEAR_RGBA_PARAMETER_V8"
NORMAL_POLICIES = {
    GEOMETRIC: "CAMERA_X_RIGHT_Y_UP_Z_TOWARD_CAMERA_ORIENTED_TRIANGLE_MOMENT_LINEAR_RGB_V8",
    SOURCE_VERTEX: "CAMERA_X_RIGHT_Y_UP_Z_TOWARD_CAMERA_SOURCE_VERTEX_MOMENT_LINEAR_RGB_V8",
}


def _need(ok, code):
    if not ok:
        raise ValueError("FACTORY_REFERENCE_OBSERVATION_" + code)


def _pin(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _array_pin(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(json.dumps(dict(dtype=a.dtype.str, shape=list(a.shape)), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def observation_policy_sha256_v8(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def native_reference_observation_identity_v8(*, arrays, source_asset_sha256, dependencies,
        vertex_color, normal_kind, reference_vertex_normals=None, source_address_evidence_sha256,
        normal_transport_evidence_sha256=None, rgb_policy=BASE_COLOR_RGB_POLICY,
        material_workflow_sha256=None):
    """Seal exact input arrays, not claims of independent approval."""
    _need(_pin(source_asset_sha256) and _pin(source_address_evidence_sha256)
        and type(dependencies) is dict and all(type(k) is str and bool(k) and _pin(v)
        for k, v in dependencies.items()), "SOURCE_PIN")
    _need(normal_kind in NORMAL_POLICIES, "NORMAL_KIND")
    _need((rgb_policy==BASE_COLOR_RGB_POLICY and material_workflow_sha256 is None)
        or (rgb_policy==TYPED_RGB_POLICY and _pin(material_workflow_sha256)), "RGB_POLICY_HOLD")
    x = np.asarray(arrays["reference_vertices_source_world"])
    f = np.asarray(arrays["faces"])
    uv = np.asarray(arrays["triangle_uv"])
    valid = np.asarray(arrays["triangle_uv_valid"])
    mat = np.asarray(arrays["face_material_privileged"])
    col = np.asarray(vertex_color)
    _need(x.ndim == 2 and x.shape[1] == 3 and len(x) and x.dtype.kind == "f"
        and np.isfinite(x).all() and f.ndim == 2 and f.shape[1] == 3 and len(f)
        and f.dtype.kind in "iu" and np.all((f >= 0) & (f < len(x)))
        and uv.shape == (len(f), 3, 2) and uv.dtype.kind == "f" and np.isfinite(uv).all()
        and valid.shape == (len(f),) and valid.dtype == np.bool_ and valid.all()
        and mat.shape == (len(f),) and mat.dtype.kind in "iu" and np.all(mat >= 0)
        and col.shape == (len(x), 4) and col.dtype.kind == "f" and np.isfinite(col).all()
        and np.all((col >= 0) & (col <= 1)), "ARRAY_DOMAIN")
    n = None
    if normal_kind == SOURCE_VERTEX:
        n = np.asarray(reference_vertex_normals)
        _need(_pin(normal_transport_evidence_sha256) and n.shape == x.shape and n.dtype.kind == "f"
            and np.isfinite(n).all() and np.max(abs(np.linalg.norm(n, axis=1) - 1)) <= 1e-5,
            "NORMAL_TRANSPORT_HOLD")
    else:
        _need(reference_vertex_normals is None and normal_transport_evidence_sha256 is None,
            "UNUSED_NORMAL_INPUT")
    identity = dict(schema=SCHEMA, source_asset_sha256=source_asset_sha256, dependencies=dict(dependencies),
        source_address_evidence_sha256=source_address_evidence_sha256,
        native_arrays_sha256={k: _array_pin(arrays[k]) for k in (
            "reference_vertices_source_world", "faces", "face_owner_privileged",
            "face_material_privileged", "triangle_uv", "triangle_uv_valid")},
        vertex_color_sha256=_array_pin(col), material_index_space="GLTF_GLOBAL",
        uv_origin="GLTF_TOP_LEFT", rgb_policy=rgb_policy,
        normal_kind=normal_kind, normal_policy=NORMAL_POLICIES[normal_kind],
        reference_vertex_normals_sha256=None if n is None else _array_pin(n),
        normal_transport_evidence_sha256=normal_transport_evidence_sha256,
        culling="VIEW_NATIVE_WINDING_AND_GLTF_DOUBLE_SIDED", pixel_filter="BOX",
        filter_width=1.0, samples=256, adaptive_sampling=False, denoising=False,
        transparent_max_bounces=64, teacher_admission=False)
    if rgb_policy==TYPED_RGB_POLICY:
        identity["material_workflow_sha256"]=material_workflow_sha256
    return identity


def observation_view_faces_v8(arrays, selected, camera, double_sided):
    """View-only subset; never renumber or modify the SLR/native face bank."""
    x = np.asarray(arrays["reference_vertices_source_world"], dtype=np.float64)
    f = np.asarray(arrays["faces"])
    mat = np.asarray(arrays["face_material_privileged"])
    ds = np.asarray(double_sided)
    ids = np.asarray(selected)
    _need(ids.ndim == 1 and len(ids) and ids.dtype.kind in "iu"
        and np.all((ids >= 0) & (ids < len(f))) and np.all(ids[1:] > ids[:-1])
        and ds.ndim == 1 and ds.dtype == np.bool_ and len(ds)
        and mat.shape == (len(f),) and mat.dtype.kind in "iu" and np.all((mat >= 0) & (mat < len(ds))),
        "FACE_ADDRESS")
    tri = x[f[ids]]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    _need(np.isfinite(norm).all() and np.all(norm > 0), "DEGENERATE_FACE_HOLD")
    n = cross / norm[:, None]
    d = np.asarray(camera["forward"], dtype=np.float64)
    _need(d.shape == (3,) and np.isfinite(d).all() and abs(np.linalg.norm(d)-1) <= 1e-7, "CAMERA_DIRECTION")
    keep = ds[mat[ids]] | ((n @ -d) > 0)
    _need(bool(keep.any()), "EMPTY_VIEW_HOLD")
    return ids[keep].astype(np.int64), n[keep]


def verify_observation_plan_binding_v8(identity, arrays, source_asset_sha256, appearance_policy_sha256):
    _need(type(identity) is dict and identity.get("schema") == SCHEMA
        and identity.get("source_asset_sha256") == source_asset_sha256
        and identity.get("teacher_admission") is False
        and observation_policy_sha256_v8(identity) == appearance_policy_sha256,
        "PLAN_BINDING")
    expected = {k: _array_pin(arrays[k]) for k in (
        "reference_vertices_source_world", "faces", "face_owner_privileged",
        "face_material_privileged", "triangle_uv", "triangle_uv_valid")}
    _need(identity.get("native_arrays_sha256") == expected, "PLAN_ARRAY_DRIFT")
    _need((identity.get("rgb_policy")==BASE_COLOR_RGB_POLICY and "material_workflow_sha256" not in identity)
        or (identity.get("rgb_policy")==TYPED_RGB_POLICY and _pin(identity.get("material_workflow_sha256"))),
        "RGB_POLICY_HOLD")
    return identity


def material_specs_v8(doc, *, rgb_policy=BASE_COLOR_RGB_POLICY, material_workflow_sha256=None):
    """Explicit source color parameter observation, never a PBR conversion."""
    _need(doc.get("asset", {}).get("version") == "2.0", "GLTF_CAPABILITY_HOLD")
    typed=rgb_policy==TYPED_RGB_POLICY
    review=None
    if typed:
        from .native_material_workflow_candidate_v1 import validate_required_material_candidate_v1
        review=validate_required_material_candidate_v1(doc)
        _need(_pin(material_workflow_sha256) and observation_policy_sha256_v8(review)==material_workflow_sha256,
              "MATERIAL_WORKFLOW_DRIFT")
    else:
        _need(rgb_policy==BASE_COLOR_RGB_POLICY and material_workflow_sha256 is None
              and not doc.get("extensionsRequired"), "GLTF_CAPABILITY_HOLD")
    materials = doc.get("materials", [])
    _need(type(materials) is list and len(materials), "MATERIAL_DOMAIN")
    specs = []
    for mi,m in enumerate(materials):
        p = m.get("pbrMetallicRoughness", {})
        parameter=review["material_parameters"][mi] if typed else None
        factor = np.asarray(parameter["factor"] if typed else p.get("baseColorFactor", [1., 1., 1., 1.]), dtype=np.float64)
        mode = m.get("alphaMode", "OPAQUE")
        cutoff = m.get("alphaCutoff", .5)
        ds = m.get("doubleSided", False)
        allowed={"KHR_materials_unlit", "KHR_materials_clearcoat", "KHR_materials_specular", "KHR_materials_emissive_strength"}
        if typed: allowed.add("KHR_materials_pbrSpecularGlossiness")
        _need(set(m.get("extensions", {})) <= allowed
            and factor.shape == (4,) and np.isfinite(factor).all() and np.all((factor >= 0) & (factor <= 1))
            and mode in ("OPAQUE", "MASK", "BLEND") and type(ds) is bool
            and type(cutoff) in (int, float) and np.isfinite(cutoff) and 0 <= cutoff <= 1,
            "MATERIAL_CAPABILITY_HOLD")
        uri = None
        info = parameter["texture"] if typed else p.get("baseColorTexture")
        if info is not None:
            _need(type(info.get("index")) is int and 0 <= info["index"] < len(doc.get("textures", []))
                and info.get("texCoord", 0) == 0 and not info.get("extensions"), "TEXTURE_CAPABILITY_HOLD")
            tex = doc["textures"][info["index"]]
            _need(not tex.get("extensions") and type(tex.get("source")) is int
                and 0 <= tex["source"] < len(doc.get("images", [])), "IMAGE_CAPABILITY_HOLD")
            sid = tex.get("sampler")
            _need(sid is None or type(sid) is int and 0 <= sid < len(doc.get("samplers", [])), "SAMPLER_ADDRESS")
            sampler = {} if sid is None else doc["samplers"][sid]
            _need(sampler.get("wrapS", 10497) == sampler.get("wrapT", 10497) == 10497
                and sampler.get("magFilter", 9729) == 9729, "SAMPLER_CAPABILITY_HOLD")
            im = doc["images"][tex["source"]]
            uri = im.get("uri")
            _need(type(uri) is str and bool(uri) and not uri.startswith("data:") and not im.get("extensions"),
                "IMAGE_URI_HOLD")
        spec=dict(factor=factor.tolist(), alpha_mode=mode, alpha_cutoff=float(cutoff),
            double_sided=ds, uri=uri)
        if typed: spec.update(workflow=parameter["workflow"],parameter=parameter["parameter"])
        specs.append(spec)
    return specs


def embedded_glb_observation_images_v1(raw):
    """Resolve embedded source images for the existing color-parameter adapter.

    Derived URIs are local image keys only. The original GLB byte digest
    remains the source identity. No re-encoding, texture conversion or
    inference of VRM shader semantics is performed.
    """
    import struct
    import json
    from copy import deepcopy
    def need(ok, reason):
        if not ok:
            raise ValueError('FACTORY_REFERENCE_OBSERVATION_GLB_'+reason)
    need(type(raw) is bytes and 28<=len(raw)<=512*1024**2, 'SIZE')
    magic,version,size=struct.unpack_from('<III',raw)
    need(magic==0x46546c67 and version==2 and size==len(raw), 'HEADER')
    n,kind=struct.unpack_from('<II',raw,12); end=20+n
    need(kind==0x4e4f534a and n>0 and n%4==0 and end+8<=len(raw), 'JSON_CHUNK')
    doc=json.loads(raw[20:end]); n,kind=struct.unpack_from('<II',raw,end)
    need(kind==0x004e4942 and n%4==0 and end+8+n==len(raw), 'BIN_CHUNK')
    blob=memoryview(raw)[end+8:]; buffers=doc.get('buffers')
    need(type(buffers) is list and len(buffers)==1 and buffers[0].get('uri') is None, 'BUFFER')
    size=buffers[0].get('byteLength')
    need(type(size) is int and size>0 and 0<=len(blob)-size<=3 and not any(blob[size:]), 'BIN_LENGTH')
    views=doc.get('bufferViews',[]); images=doc.get('images',[])
    need(type(views) is list and type(images) is list and len(images)<=4096, 'IMAGE_DOMAIN')
    out=deepcopy(doc); payload={}; total=0
    for j,im in enumerate(images):
        v=im.get('bufferView'); mime=im.get('mimeType')
        need(im.get('uri') is None and not im.get('extensions') and type(v) is int and 0<=v<len(views)
             and mime in ('image/png','image/jpeg'), 'IMAGE_ADDRESS')
        row=views[v]; start=row.get('byteOffset',0); length=row.get('byteLength')
        need(row.get('buffer')==0 and type(start) is int and type(length) is int and start>=0
             and length>0 and start+length<=size and 'byteStride' not in row, 'IMAGE_RANGE')
        total+=length; need(total<=512*1024**2, 'IMAGE_BUDGET')
        data=bytes(blob[start:start+length]); ext='png' if mime=='image/png' else 'jpg'
        need(data.startswith(b'\x89PNG\r\n\x1a\n') if ext=='png' else data.startswith(b'\xff\xd8\xff'), 'IMAGE_SIGNATURE')
        uri=f'busted_embedded_image_{j:04d}.{ext}'
        payload[uri]=data; out['images'][j].pop('bufferView'); out['images'][j]['uri']=uri
    return out,payload
