"""F12 glTF native face-addressed base colour and effective opacity.

Explicit point-sampling policy at texture level zero; not screen-space
shading or a mip/anisotropic rasterizer. Independent measurements must
use the same policy. Unsupported material features HOLD, never substitute
lit RGB or weld native material addresses.
"""
import base64
from hashlib import sha256
from io import BytesIO
from PIL import Image
import numpy as np
from .native_source_scene_v8 import (
    SCHEMA, SourceGLTF, _checked_accessor, _resource, _need, _sha,
    pinned_native_gltf_snapshot_v8,
)
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

POLICY="GLTF_BASE_COLOR_LINEAR_TEXTURE_LOD0_MAG_FILTER_STRAIGHT_SRGB_V1"
TYPED_POLICY="GLTF_TYPED_COLOR_PARAMETER_LINEAR_TEXTURE_LOD0_MAG_FILTER_STRAIGHT_SRGB_V1"


def _linear(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def _srgb(x):
    return np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055)


def _wrap(i,n,mode):
    if mode==33071: return np.clip(i,0,n-1)
    if mode==10497: return i%n
    if mode==33648:
        a=i%(2*n)
        return np.where(a<n,a,2*n-1-a)
    raise ValueError("FACTORY_APPEARANCE_TEXTURE_WRAP")


def _texture_sample(image,uv,*,wrap_s,wrap_t,mag):
    # glTF UV origin is the upper-left image corner. RGB texels are
    # decoded BEFORE interpolation; alpha is always linear.
    h,w=image.shape[:2]
    _need(np.isfinite(uv).all() and np.max(abs(uv),initial=0)<=1e6,
          "APPEARANCE_UV_BUDGET")
    def get(x,y):
        q=image[_wrap(y,h,wrap_t),_wrap(x,w,wrap_s)].astype(np.float64)/255.
        q[:,:3]=_linear(q[:,:3])
        return q
    p=uv*np.array([w,h])
    if mag==9728:
        x,y=np.floor(p).astype(np.int64).T
        return get(x,y)
    _need(mag==9729,"APPEARANCE_MAG_FILTER")
    p-=.5; ij=np.floor(p).astype(np.int64); f=p-ij
    x,y=ij.T; u,v=f.T
    return ((1-u)*(1-v))[:,None]*get(x,y)+(u*(1-v))[:,None]*get(x+1,y)+(
        (1-u)*v)[:,None]*get(x,y+1)+(u*v)[:,None]*get(x+1,y+1)


def _image_bytes(g,p,row):
    _need(not row.get("extensions") and ("uri" in row)!=("bufferView" in row),
          "APPEARANCE_IMAGE_DOMAIN")
    if "uri" in row:
        uri=row["uri"]
        if uri.startswith("data:"):
            header,payload=uri.split(",",1)
            _need(header in ("data:image/png;base64","data:image/jpeg;base64"),
                  "APPEARANCE_IMAGE_MIME")
            return base64.b64decode(payload,validate=True)
        return (p.parent/_resource(uri)).read_bytes()
    _need(row.get("mimeType") in ("image/png","image/jpeg"),"APPEARANCE_IMAGE_MIME")
    ix=row["bufferView"]
    _need(type(ix) is int and 0<=ix<len(g.doc["bufferViews"]),"APPEARANCE_IMAGE_VIEW")
    r=g.doc["bufferViews"][ix]; start=r.get("byteOffset",0); n=r["byteLength"]; b=r["buffer"]
    _need(type(b) is int and 0<=b<len(g.buffers) and type(start) is int and start>=0
          and type(n) is int and n>0 and start+n<=len(g.buffers[b])
          and not r.get("extensions"),"APPEARANCE_IMAGE_VIEW")
    return g.buffers[b][start:start+n]


def evaluate_native_gltf_appearance_v8(source,*,raw_candidate,face_ids,barycentric,
        max_bytes=512*1024**2,max_decoded_pixels=32_000_000):
    """Legacy strict base-color measurement; does not accept required SG."""
    return _evaluate_native_gltf_parameter_v8(source,raw_candidate=raw_candidate,
        face_ids=face_ids,barycentric=barycentric,max_bytes=max_bytes,max_decoded_pixels=max_decoded_pixels,
        typed=False)


def evaluate_native_gltf_typed_appearance_candidate_v8(source,*,raw_candidate,face_ids,barycentric,
        max_bytes=512*1024**2,max_decoded_pixels=32_000_000):
    """Explicit source diffuse/base-color parameter, never a base-color teacher.

    Requires the existing reviewed material-only SG workflow identity.
    Parameter codes are per sample, 0=base color, 1=diffuse. No conversion.
    """
    return _evaluate_native_gltf_parameter_v8(source,raw_candidate=raw_candidate,
        face_ids=face_ids,barycentric=barycentric,max_bytes=max_bytes,max_decoded_pixels=max_decoded_pixels,
        typed=True)


def _evaluate_native_gltf_parameter_v8(source,*,raw_candidate,face_ids,barycentric,max_bytes,max_decoded_pixels,typed):
    ident=raw_candidate["identity"]; a=raw_candidate["arrays"]
    _need(ident.get("schema")==SCHEMA and raw_candidate["candidate_sha256"]==digest_json(ident)
          and ident["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
          and raw_candidate.get("teacher_admission") is False,"APPEARANCE_RAW_PARENT_DRIFT")
    ids=np.asarray(face_ids); b=np.asarray(barycentric); n=len(ids) if ids.ndim==1 else 0
    _need(1<=n<=2_000_000 and ids.dtype.kind in "iu" and np.all((ids>=0)&(ids<len(a["faces"])))
          and b.shape==(n,3) and b.dtype.kind=="f" and np.isfinite(b).all()
          and np.all(b>=0) and np.allclose(b.sum(1),1,rtol=0,atol=1e-6)
          and type(max_decoded_pixels) is int and 1<=max_decoded_pixels<=64_000_000,
          "APPEARANCE_SAMPLE_DOMAIN")
    b=b.astype(np.float64)
    uv=np.einsum("na,nad->nd",b,a["triangle_uv_gltf"][ids].astype(np.float64))
    rgba=np.empty((n,4),np.float64); image_cache={}; image_pins={}; pixels=0
    with pinned_native_gltf_snapshot_v8(source,source_sha256=ident["source_asset_sha256"],
            dependencies=ident["dependencies"],max_bytes=max_bytes) as (p,d):
        g=SourceGLTF(p)
        _need(ident["materials"]==d.get("materials",[])
              and ident["textures"]==d.get("textures",[]) and ident["images"]==d.get("images",[]),
              "APPEARANCE_SOURCE_MATERIAL_DRIFT")
        workflow=None;parameter_ids=np.zeros(n,dtype=np.int8)
        if typed:
            from .native_material_workflow_candidate_v1 import validate_required_material_candidate_v1
            workflow=validate_required_material_candidate_v1(d)
            _need(workflow==ident.get("material_workflow_candidate"),"APPEARANCE_TYPED_WORKFLOW_DRIFT")
        else:
            _need(not d.get("extensionsRequired"),"APPEARANCE_SOURCE_MATERIAL_DRIFT")
        owners=a["primitive_owner"][ids]; records=ident["primitive_records"]
        _need(np.all((owners>=0)&(owners<len(records))),"APPEARANCE_OWNER_ADDRESS")
        for owner in np.unique(owners):
            q=np.flatnonzero(owners==owner); rec=records[int(owner)]
            prim=d["meshes"][rec["mesh"]]["primitives"][rec["primitive"]]
            attrs=prim["attributes"]; mid=prim.get("material",-1)
            _need(attrs==rec["attributes"] and mid==rec["material"]
                  and np.all(a["material_ids"][ids[q]]==mid)
                  and np.all((ids[q]>=rec["face_start"])&(ids[q]<rec["face_start"]+rec["face_count"])),
                  "APPEARANCE_PRIMITIVE_DRIFT")
            mat={} if mid==-1 else d["materials"][mid]
            allowed={"KHR_materials_unlit","KHR_materials_clearcoat","KHR_materials_specular","KHR_materials_emissive_strength"}
            if typed:allowed.add("KHR_materials_pbrSpecularGlossiness")
            _need(set(mat.get("extensions",{}))<=allowed,"APPEARANCE_MATERIAL_EXTENSION_HOLD")
            # These extensions (including emissive strength) do not replace
            # the core base-color/opacity parameter.
            # This is NOT an approximation or approval of their full shader.
            pbr=mat.get("pbrMetallicRoughness",{})
            spec=None if not typed or mid==-1 else workflow["material_parameters"][mid]
            if spec is not None:
                parameter_ids[q]=int(spec["parameter"]=="DIFFUSE_RGBA")
            factor=np.asarray(pbr.get("baseColorFactor",[1.,1.,1.,1.]) if spec is None else spec["factor"],np.float64)
            _need(factor.shape==(4,) and np.isfinite(factor).all() and np.all((factor>=0)&(factor<=1)),
                  "APPEARANCE_FACTOR_DOMAIN")
            value=np.broadcast_to(factor,(len(q),4)).copy()
            if "COLOR_0" in attrs:
                c=_checked_accessor(g,attrs["COLOR_0"],262144)
                _need(c.shape[0]==rec["vertex_count"] and c.shape[1] in (3,4)
                      and c.dtype.kind=="f" and np.all((c>=0)&(c<=1)),"APPEARANCE_VERTEX_COLOR_DOMAIN")
                f=a["faces"][ids[q]]-rec["vertex_start"]
                _need(np.all((f>=0)&(f<len(c))),"APPEARANCE_VERTEX_COLOR_ADDRESS")
                color=np.einsum("na,nad->nd",b[q],c[f].astype(np.float64))
                value[:,:color.shape[1]]*=color
            info=pbr.get("baseColorTexture") if spec is None else spec["texture"]
            if info is not None:
                _need(not info.get("extensions") and info.get("texCoord",0)==0
                      and a["triangle_uv_valid"][ids[q]].all(),"APPEARANCE_TEXTURE_UV_HOLD")
                ti=info["index"]
                _need(type(ti) is int and 0<=ti<len(d.get("textures",[])),"APPEARANCE_TEXTURE_ADDRESS")
                texture=d["textures"][ti]; ii=texture.get("source")
                _need(not texture.get("extensions") and type(ii) is int
                      and 0<=ii<len(d.get("images",[])),"APPEARANCE_TEXTURE_SOURCE_HOLD")
                if ii not in image_cache:
                    raw=_image_bytes(g,p,d["images"][ii])
                    with Image.open(BytesIO(raw)) as im:
                        _need(im.format in ("PNG","JPEG") and im.mode in ("RGB","RGBA","L","LA","P")
                              and not getattr(im,"is_animated",False)
                              and im.width>0 and im.height>0 and pixels+im.width*im.height<=max_decoded_pixels,
                              "APPEARANCE_DECODE_BUDGET_OR_FORMAT")
                        pixels+=im.width*im.height
                        image_cache[ii]=np.asarray(im.convert("RGBA")).copy()
                    image_pins[str(ii)]=sha256(raw).hexdigest()
                si=texture.get("sampler")
                _need(si is None or (type(si) is int and 0<=si<len(d.get("samplers",[]))),
                      "APPEARANCE_SAMPLER_ADDRESS")
                s={} if si is None else d["samplers"][si]
                _need(not s.get("extensions"),"APPEARANCE_SAMPLER_EXTENSION")
                value*=_texture_sample(image_cache[ii],uv[q],wrap_s=s.get("wrapS",10497),
                    wrap_t=s.get("wrapT",10497),mag=s.get("magFilter",9729))
            mode=mat.get("alphaMode","OPAQUE")
            _need(mode in ("OPAQUE","MASK","BLEND"),"APPEARANCE_ALPHA_MODE")
            if mode=="OPAQUE": value[:,3]=1.
            elif mode=="MASK":
                cutoff=mat.get("alphaCutoff",.5)
                _need(type(cutoff) in (int,float) and np.isfinite(cutoff) and cutoff>=0,
                      "APPEARANCE_ALPHA_CUTOFF")
                value[:,3]=(value[:,3]>=cutoff).astype(np.float64)
            value[:,:3]=_srgb(np.clip(value[:,:3],0.,1.))
            rgba[q]=np.clip(value,0.,1.)
    report=dict(schema="BUSTED.NativeSourceAppearanceMeasurement.v8",policy=POLICY,
        raw_source_candidate_sha256=raw_candidate["candidate_sha256"],image_sha256=image_pins,
        face_ids_sha256=array_digest_v1(ids),barycentric_sha256=array_digest_v1(b),
        uv_sha256=array_digest_v1(uv),rgba_sha256=array_digest_v1(rgba))
    if typed:
        report.update(schema="BUSTED.NativeTypedSourceAppearanceMeasurementCandidate.v8",
            policy=TYPED_POLICY,material_workflow_sha256=digest_json(workflow),
            parameter_namespace=["BASE_COLOR_RGBA","DIFFUSE_RGBA"],
            parameter_ids_sha256=array_digest_v1(parameter_ids),full_shader_qualified=False,
            teacher_admission=False)
        return dict(identity=report,measurement_sha256=digest_json(report),uv=uv,rgba=rgba,
                    parameter_ids=parameter_ids,teacher_admission=False)
    return dict(identity=report,measurement_sha256=digest_json(report),uv=uv,rgba=rgba,
                teacher_admission=False)


def prepare_gltf_corner_appearance_candidate_v8(source,*,raw_candidate,teacher,face_ids,
        barycentric,area_fractions,independent_rgba,independent_sampler_sha256,
        tolerance=2e-5,native_trs_record=None):
    """Compare independent same-policy measurements and use the existing F12 binder."""
    import torch
    from .native_factory_conditional_v8 import prepare_corner_appearance_candidate_v8
    tensors=(face_ids,barycentric,area_fractions,independent_rgba)
    dev=teacher.source_face_witness.vertices.device
    _need(all(isinstance(t,torch.Tensor) and t.device==dev and not t.requires_grad for t in tensors)
          and face_ids.dtype==torch.long and _sha(independent_sampler_sha256)
          and type(tolerance) in (int,float) and 0<tolerance<=2e-5,
          "APPEARANCE_INDEPENDENT_DOMAIN")
    ids,b,_,rgba=[t.detach().cpu().numpy() for t in tensors]
    measured=evaluate_native_gltf_appearance_v8(source,raw_candidate=raw_candidate,face_ids=ids,barycentric=b)
    _need(rgba.shape==measured["rgba"].shape and rgba.dtype.kind=="f" and np.isfinite(rgba).all()
          and np.all((rgba>=0)&(rgba<=1)),"APPEARANCE_INDEPENDENT_RGBA_DOMAIN")
    err=float(np.max(abs(rgba-measured["rgba"])))
    _need(err<=tolerance,"APPEARANCE_INDEPENDENT_RGBA_HOLD")
    measurement=digest_json(dict(source_measurement_sha256=measured["measurement_sha256"],
        independent_sampler_sha256=independent_sampler_sha256,
        independent_rgba_sha256=array_digest_v1(rgba),max_abs_error=err,tolerance=tolerance))
    return prepare_corner_appearance_candidate_v8(teacher=teacher,raw_candidate=raw_candidate,
        face_ids=face_ids,barycentric=barycentric,
        sampled_uv=torch.from_numpy(measured["uv"]).to(dev),sampled_rgba=independent_rgba,
        area_fractions=area_fractions,independent_sampler_sha256=independent_sampler_sha256,
        appearance_measurement_sha256=measurement,allow_untextured_uvless=True,
        native_trs_record=native_trs_record)
