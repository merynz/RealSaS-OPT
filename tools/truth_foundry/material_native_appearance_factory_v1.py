from __future__ import annotations

"""Bounded original glTF appearance materialization, never teacher admission.

Source ZIP (one glTF JSON with local dependencies) or self-contained GLB.
Exact original node/mesh/primitive and raw position/index/UV crosswalk.
No Blender lit pixels, proximity matching, UV repacking or invented samples.
The output measures base level texture sampling, not mip/lighting/render parity.
"""
import base64
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import struct
from urllib.parse import unquote,urlsplit
import zipfile
import numpy as np
from PIL import Image

from tools.corpus.build_gltf_rig_skin_authority_v1 import _accessor,sha256
from models.rss_vnext.native_material_appearance_v1 import NativeMaterialAppearanceV1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1

POLICY="GLTF_NATIVE_FACE_BASE_LEVEL_COLOR_OPACITY_V1"
MAX_BYTES=512*1024*1024
MAX_IMAGE_PIXELS=32*1024*1024
MAX_SAMPLES=2_000_000


def _require(ok,code):
    if not ok:
        raise ValueError("FACTORY_APPEARANCE_"+code)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


class _Source:
    def __init__(self,path,expected_sha):
        self.path=Path(path)
        _require(self.path.stat().st_size<=MAX_BYTES,"ARCHIVE_BUDGET")
        _require(sha256(self.path)==expected_sha,"ARCHIVE_SHA_DRIFT")
        self.zip=None
        self.binary=None
        self.bytes_read=0
        self.image_pixels=0
        self.images={}
        self.digest=expected_sha
        if self.path.suffix.lower()==".glb":
            from tools.observation.source_scene_contract_v2 import _json_and_chunks
            self.doc,chunks=_json_and_chunks(self.path)
            binary=[data for kind,data in chunks if kind==0x004E4942]
            _require(len(binary)<=1,"GLB_BINARY_DOMAIN")
            self.binary=binary[0] if binary else None
        else:
            self.zip=zipfile.ZipFile(self.path)
            try:
                names=self.zip.namelist()
                _require(len(names)==len(set(names)) and len(names)<=10000,"ARCHIVE_MEMBER_DOMAIN")
                docs=[n for n in names if n.lower().endswith(".gltf")]
                _require(len(docs)==1,"GLTF_DOCUMENT_DOMAIN")
                self.root=PurePosixPath(docs[0]).parent
                self.doc=json.loads(self._member(docs[0]).decode("utf-8-sig"))
            except BaseException:
                self.close()
                raise
        try:
            _require(self.doc.get("asset",{}).get("version")=="2.0","GLTF_VERSION")
            _require(not set(self.doc.get("extensionsRequired",()))-{"KHR_texture_transform","KHR_materials_unlit"},"REQUIRED_EXTENSION_UNSUPPORTED")
            self.buffers=[]
            for row in self.doc.get("buffers",[]):
                raw=self.resource(row["uri"]) if "uri" in row else self.binary
                size=row["byteLength"]
                _require(type(size) is int and raw is not None and 0<=size<=len(raw),"BUFFER_LENGTH")
                self.buffers.append(raw[:size])
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.zip is not None:
            self.zip.close()

    def _member(self,name):
        _require(self.zip is not None,"EXTERNAL_GLB_RESOURCE_UNSUPPORTED")
        info=self.zip.getinfo(name)
        _require(not info.is_dir() and info.file_size<=MAX_BYTES-self.bytes_read,"RESOURCE_BUDGET")
        raw=self.zip.read(info)
        self.bytes_read+=len(raw)
        return raw

    def resource(self,uri):
        _require(isinstance(uri,str),"URI_DOMAIN")
        if uri.startswith("data:"):
            header,payload=uri.split(",",1)
            _require(";base64" in header and len(payload)<=2*MAX_BYTES,"DATA_URI_DOMAIN")
            raw=base64.b64decode(payload,validate=True)
            self.bytes_read+=len(raw)
            _require(self.bytes_read<=MAX_BYTES,"RESOURCE_BUDGET")
            return raw
        u=urlsplit(uri);name=unquote(u.path)
        _require(not (u.scheme or u.netloc or u.query or u.fragment or "\\" in name
                      or ":" in name or name.startswith("/"))
                 and all(x not in ("",".","..") for x in name.split("/")),"RESOURCE_PATH")
        _require(self.zip is not None,"EXTERNAL_GLB_RESOURCE_UNSUPPORTED")
        return self._member(str(self.root/name))

    def view(self,index):
        v=_at(self.doc,"bufferViews",index)
        raw=_at({"buffers":self.buffers},"buffers",v["buffer"])
        a,b=v.get("byteOffset",0),v["byteLength"]
        _require(type(a) is int and type(b) is int and 0<=a<=a+b<=len(raw),"BUFFER_VIEW_BOUNDS")
        return raw[a:a+b]

    def accessor(self,index):
        a=_at(self.doc,"accessors",index)
        _require("sparse" not in a and "bufferView" in a,"ACCESSOR_UNSUPPORTED")
        v=_at(self.doc,"bufferViews",a["bufferView"])
        size={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}.get(a["type"])
        width={5120:1,5121:1,5122:2,5123:2,5125:4,5126:4}.get(a["componentType"])
        _require(size is not None and width is not None,"ACCESSOR_TYPE")
        count,offset=a["count"],a.get("byteOffset",0)
        stride=v.get("byteStride",size*width)
        _require(type(count) is int and 0<count<=6_000_000 and type(offset) is int
                 and 0<=offset and stride>=size*width
                 and offset+(count-1)*stride+size*width<=v["byteLength"],"ACCESSOR_BOUNDS")
        self.view(a["bufferView"])
        return _accessor(self.doc,self.buffers,index)

    def image(self,index):
        if index not in self.images:
            row=_at(self.doc,"images",index)
            raw=self.resource(row["uri"]) if "uri" in row else self.view(row["bufferView"])
            with Image.open(io.BytesIO(raw)) as im:
                _require(im.format in ("PNG","JPEG") and im.width*im.height<=MAX_IMAGE_PIXELS-self.image_pixels,
                         "IMAGE_FORMAT_OR_BUDGET")
                _require(im.mode in ("RGB","RGBA","L","LA","P"),"IMAGE_CHANNEL_DOMAIN")
                self.image_pixels+=im.width*im.height
                rgba=np.asarray(im.convert("RGBA"),dtype=np.float32)/255.
            rgba[...,:3]=_linear(rgba[...,:3])
            self.images[index]=rgba
        return self.images[index]


def _at(doc,key,index):
    rows=doc.get(key,())
    _require(type(index) is int and 0<=index<len(rows),"GLTF_INDEX_DOMAIN:"+key)
    return rows[index]


def _linear(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def _srgb(x):
    return np.where(x<=.0031308,12.92*x,1.055*x**(1./2.4)-.055)


def _wrap_index(i,n,mode):
    if mode==33071:
        return np.clip(i,0,n-1)
    if mode==10497:
        return i%n
    if mode==33648:
        q=i%(2*n)
        return np.where(q<n,q,2*n-1-q)
    raise ValueError("FACTORY_APPEARANCE_WRAP_UNSUPPORTED")


def _sample(image,uv,sampler):
    # glTF image origin top-left; filter decoded linear RGB, linear alpha.
    # Explicit level-0 point or bilinear sampling. Mips are not measured.
    h,w=image.shape[:2]
    _require(np.isfinite(uv).all() and np.max(np.abs(uv))<=1.e6,"UV_NUMERIC_DOMAIN")
    sx,sy=uv[:,0]*w-.5,uv[:,1]*h-.5
    u,v=sampler.get("wrapS",10497),sampler.get("wrapT",10497)
    mode=sampler.get("magFilter",9729)
    def at(x,y):
        return image[_wrap_index(y,h,v),_wrap_index(x,w,u)]
    if mode==9728:
        return at(np.floor(sx+.5).astype(np.int64),np.floor(sy+.5).astype(np.int64))
    _require(mode==9729,"FILTER_UNSUPPORTED")
    x,y=np.floor(sx).astype(np.int64),np.floor(sy).astype(np.int64)
    a,b=(sx-x)[:,None],(sy-y)[:,None]
    return (1-a)*(1-b)*at(x,y)+a*(1-b)*at(x+1,y)+(1-a)*b*at(x,y+1)+a*b*at(x+1,y+1)


def _barycentric_grid(n):
    # n^2 equal-area microtriangle centroids, not lattice corner duplicates.
    uv=[]
    for j in range(n):
        for i in range(n-j):
            uv.append(((i+1/3)/n,(j+1/3)/n))
            if i+j<n-1:
                uv.append(((i+2/3)/n,(j+2/3)/n))
    a=np.asarray(uv,dtype=np.float64)
    return np.column_stack((1-a.sum(1),a))


def _primitive_samples(source,primitive,faces,bary,local_xyz,source_uv):
    d=source.doc
    _require(primitive.get("mode",4)==4 and not primitive.get("extensions"),"PRIMITIVE_UNSUPPORTED")
    attrs=primitive["attributes"]
    positions=source.accessor(attrs["POSITION"])
    _require(positions.shape==local_xyz.shape and np.array_equal(positions.astype(np.float32),local_xyz.astype(np.float32)),
             "POSITION_CROSSWALK_DRIFT")
    indices=source.accessor(primitive["indices"]) if "indices" in primitive else np.arange(len(positions))
    _require(np.issubdtype(indices.dtype,np.integer) and indices.size==faces.size
             and np.array_equal(indices.reshape(-1,3),faces),"FACE_CROSSWALK_DRIFT")
    if "material" in primitive:
        mat=_at(d,"materials",primitive["material"])
    else:
        mat={}
    _require(not set(mat.get("extensions",{}))-{"KHR_materials_unlit"},"MATERIAL_EXTENSION_UNSUPPORTED")
    pbr=mat.get("pbrMetallicRoughness",{})
    factor=np.asarray(pbr.get("baseColorFactor",[1.,1.,1.,1.]),dtype=np.float64)
    _require(factor.shape==(4,) and np.isfinite(factor).all() and np.all((factor>=0)&(factor<=1)),"BASE_COLOR_FACTOR")
    rgba=np.broadcast_to(factor,(len(faces),len(bary),4)).copy()
    if "COLOR_0" in attrs:
        c=source.accessor(attrs["COLOR_0"])
        _require(c.shape in ((len(positions),3),(len(positions),4)) and np.isfinite(c).all()
                 and np.all((c>=0)&(c<=1)),"VERTEX_COLOR_DOMAIN")
        if c.shape[1]==3:
            c=np.column_stack((c,np.ones(len(c))))
        rgba*=np.einsum("sk,fkc->fsc",bary,c[faces])
    info=pbr.get("baseColorTexture")
    if info is not None:
        ext=info.get("extensions",{})
        _require(not set(ext)-{"KHR_texture_transform"},"TEXTURE_EXTENSION_UNSUPPORTED")
        transform=ext.get("KHR_texture_transform",{})
        texcoord=transform.get("texCoord",info.get("texCoord",0))
        _require(texcoord==0 and "TEXCOORD_0" in attrs,"TEXCOORD_SET_UNSUPPORTED")
        uv=source.accessor(attrs["TEXCOORD_0"])
        _require(uv.shape==source_uv.shape and np.array_equal(uv.astype(np.float32),source_uv.astype(np.float32)),
                 "UV_CROSSWALK_DRIFT")
        uv=np.einsum("sk,fkc->fsc",bary,uv[faces]).reshape(-1,2)
        scale=np.asarray(transform.get("scale",[1.,1.]),dtype=np.float64)
        offset=np.asarray(transform.get("offset",[0.,0.]),dtype=np.float64)
        rotation=float(transform.get("rotation",0.))
        _require(scale.shape==offset.shape==(2,) and np.isfinite(scale).all()
                 and np.isfinite(offset).all() and np.isfinite(rotation),"TEXTURE_TRANSFORM_DOMAIN")
        c,s=np.cos(rotation),np.sin(rotation)
        uv=(uv*scale)@np.array([[c,s],[-s,c]])+offset
        tex=_at(d,"textures",info["index"])
        _require(not tex.get("extensions") and "source" in tex,"TEXTURE_SOURCE_UNSUPPORTED")
        sampler=_at(d,"samplers",tex["sampler"]) if "sampler" in tex else {}
        rgba*=_sample(source.image(tex["source"]),uv,sampler).reshape(rgba.shape)
    mode=mat.get("alphaMode","OPAQUE")
    if mode=="OPAQUE":
        rgba[...,3]=1.
    elif mode=="MASK":
        cutoff=float(mat.get("alphaCutoff",.5))
        _require(np.isfinite(cutoff) and 0<=cutoff<=1,"ALPHA_CUTOFF_DOMAIN")
        rgba[...,3]=(rgba[...,3]>=cutoff)
    else:
        _require(mode=="BLEND","ALPHA_MODE_UNSUPPORTED")
    rgba[...,:3]=_srgb(np.clip(rgba[...,:3],0.,1.))
    return np.clip(rgba,0.,1.).astype(np.float32),mode


def materialize_native_appearance_v1(*,archive,expected_archive_sha256,indexed_parts,witness,
                                      subdivision=4):
    """Consume ordered First328 indexed part records + exact native witness.

    indexed_parts: sequence of (source_address, indexed_npz_path).
    Witness source identity MUST equal original archive digest. If a corpus
    uses a different source digest, an independent crosswalk is required,
    not a guessed association. Unsupported parts HOLD the actor, no partial
    coverage silently used. Returns candidate + provenance, NOT registry row.
    """
    import torch
    _require(witness.source_asset_sha256==expected_archive_sha256,"SOURCE_IDENTITY_DRIFT")
    witness.replay()
    _require(type(subdivision) is int and 1<=subdivision<=16
             and len(witness.faces)*subdivision**2<=MAX_SAMPLES,"SAMPLE_BUDGET")
    bary=_barycentric_grid(subdivision)
    src=_Source(archive,expected_archive_sha256)
    fi=[];bc=[];rgba=[];mass=[];parts=[]
    vstart=fstart=0
    seen=set()
    try:
        for address,path in indexed_parts:
            _require(isinstance(address,dict) and all(type(address.get(k)) is int and address[k]>=0
                for k in ("node","mesh","primitive")),"PRIMITIVE_ADDRESS")
            node,mesh,prim=(address[k] for k in ("node","mesh","primitive"))
            _require((node,mesh,prim) not in seen,"DUPLICATE_PRIMITIVE_ADDRESS")
            seen.add((node,mesh,prim))
            _require(_at(src.doc,"nodes",node).get("mesh")==mesh,"NODE_MESH_ADDRESS_DRIFT")
            primitive=_at(_at(src.doc,"meshes",mesh),"primitives",prim)
            path=Path(path)
            _require(path.stat().st_size<=MAX_BYTES,"INDEXED_PART_BUDGET")
            with zipfile.ZipFile(path) as z:
                _require(sum(x.file_size for x in z.infolist())<=MAX_BYTES,"INDEXED_PART_DECODE_BUDGET")
            with np.load(path,allow_pickle=False) as z:
                local,rest,faces,uv=(z[k] for k in ("positions_local","rest_world_canonical_zup","faces","uv_0"))
            _require(local.ndim==rest.ndim==2 and local.shape==rest.shape and local.shape[1]==3
                     and faces.ndim==2 and faces.shape[1]==3 and len(faces)>0
                     and np.issubdtype(faces.dtype,np.integer) and faces.min()>=0 and faces.max()<len(rest),
                     "INDEXED_PART_DOMAIN")
            _require(np.array_equal(witness.vertices[vstart:vstart+len(rest)].detach().cpu().numpy(),rest)
                and np.array_equal(witness.faces[fstart:fstart+len(faces)].detach().cpu().numpy(),faces+vstart),
                "NATIVE_WITNESS_CROSSWALK_DRIFT")
            # Actor-wide sample cap bounds temporary color/UV arrays.
            # Validate source geometry/UV once per primitive, then sample.
            colors,mode=_primitive_samples(src,primitive,faces,bary,local,uv)
            tri=rest.astype(np.float64)[faces]
            area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
            _require(np.isfinite(area).all() and np.all(area>0),"SOURCE_FACE_AREA")
            fi.append(np.repeat(np.arange(fstart,fstart+len(faces)),len(bary)))
            bc.append(np.tile(bary,(len(faces),1)).astype(np.float32))
            rgba.append(colors.reshape(-1,4))
            mass.append(np.repeat(area/len(bary),len(bary)))
            parts.append(dict(address=address,indexed_part_sha256=sha256(path),face_start=fstart,
                face_count=len(faces),alpha_mode=mode))
            vstart+=len(rest);fstart+=len(faces)
        _require(vstart==len(witness.vertices) and fstart==len(witness.faces),"NATIVE_WITNESS_COVERAGE_DRIFT")
        dev=witness.vertices.device
        tensors=[torch.as_tensor(np.concatenate(a),device=dev) for a in (fi,bc,rgba,mass)]
        tensors[0]=tensors[0].long()
        report=dict(policy=POLICY,status="NATIVE_APPEARANCE_CANDIDATE_INDEPENDENT_REVIEW_REQUIRED",
            source_archive_sha256=expected_archive_sha256,source_face_witness_sha256=witness.receipt_sha256(),
            subdivision=subdivision,sample_count=len(tensors[0]),face_count=fstart,parts=parts,
            tensor_sha256={k:tensor_sha256_v1(t) for k,t in zip(("face_ids","barycentric","rgba","mass"),tensors)},
            base_level_only=True,source_lit_rgb_claimed=False,teacher_admitted=False)
        a=NativeMaterialAppearanceV1(*tensors,_digest(report))
        return a,report
    finally:
        src.close()


def replay_native_appearance_candidate_v1(*,candidate,report,archive,expected_archive_sha256,
                                         indexed_parts,witness):
    """Recompute from original bytes; no automatic independent admission."""
    expected,measured=materialize_native_appearance_v1(archive=archive,
        expected_archive_sha256=expected_archive_sha256,indexed_parts=indexed_parts,
        witness=witness,subdivision=report["subdivision"])
    _require(measured==report and expected.source_appearance_sha256==candidate.source_appearance_sha256
        and all(tensor_sha256_v1(getattr(expected,k))==tensor_sha256_v1(getattr(candidate,k))
                for k in ("face_ids","barycentric","rgba","mass")),"CANDIDATE_REPLAY_DRIFT")
    return measured


def first328_indexed_parts_v1(source_dir,*,expected_part_index_sha256):
    """Reopen First328 exact ordered indexed rows, no directory guessing."""
    import re
    root=Path(source_dir).resolve()
    index=root/"geometry"/"PART_INDEX.json"
    _require(index.stat().st_size<=16*1024*1024 and sha256(index)==expected_part_index_sha256,
             "PART_INDEX_SHA_DRIFT")
    doc=json.loads(index.read_text("utf-8"))
    rows=doc.get("parts")
    _require(isinstance(rows,list) and 0<len(rows)<=10000,"PART_INDEX_DOMAIN")
    out=[]
    for i,row in enumerate(rows):
        name=row.get("source_part")
        _require(isinstance(name,str) and re.fullmatch(r"n[0-9]+_p[0-9]+",name)
                 and row.get("part_index")==i,"PART_INDEX_ORDER")
        part=(root/"geometry"/"indexed"/(name+".npz")).resolve()
        _require(part.is_relative_to(root) and part.stat().st_size<=MAX_BYTES
                 and sha256(part)==row.get("indexed_truth_sha256"),"INDEXED_PART_SHA_DRIFT")
        out.append((row.get("source_address"),part))
    return out


def write_native_appearance_candidate_v1(candidate,report,destination):
    """Write candidate bytes and commit manifest last, never a registry entry."""
    import os
    import tempfile
    dest=Path(destination)
    dest.mkdir(parents=True,exist_ok=True)
    fields=("face_ids","barycentric","rgba","mass")
    _require(report.get("policy")==POLICY and report.get("teacher_admitted") is False
        and candidate.source_appearance_sha256==_digest(report)
        and report.get("tensor_sha256")=={k:tensor_sha256_v1(getattr(candidate,k)) for k in fields},
        "CANDIDATE_EXPORT_DRIFT")
    # Content-address the payload file by candidate identity. A new candidate
    # cannot overwrite a previous manifest's payload.
    name="NATIVE_APPEARANCE_"+candidate.source_appearance_sha256+".npz"
    def atomic(name,writer):
        with tempfile.NamedTemporaryFile(dir=dest,prefix=".appearance_",delete=False) as f:
            tmp=Path(f.name)
            try:
                writer(f)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.replace(tmp,dest/name)
        finally:
            tmp.unlink(missing_ok=True)
    atomic(name,lambda f:np.savez_compressed(f,**{
        k:getattr(candidate,k).detach().cpu().numpy() for k in fields}))
    manifest=dict(schema="BUSTED.NativeMaterialAppearanceCandidateArtifact.v1",
        report=report,source_appearance_sha256=candidate.source_appearance_sha256,
        payload=name,payload_sha256=sha256(dest/name),teacher_admitted=False)
    atomic("NATIVE_APPEARANCE_CANDIDATE.json",lambda f:f.write(
        json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False).encode()))
    return manifest


def read_native_appearance_candidate_v1(destination,*,device="cpu"):
    """Validate byte and tensor hashes, not independent source admission."""
    import torch
    root=Path(destination).resolve()
    p=root/"NATIVE_APPEARANCE_CANDIDATE.json"
    _require(p.stat().st_size<=16*1024*1024,"CANDIDATE_MANIFEST_BUDGET")
    m=json.loads(p.read_text("utf-8"))
    report=m["report"]
    digest=_digest(report)
    _require(m.get("schema")=="BUSTED.NativeMaterialAppearanceCandidateArtifact.v1"
        and m.get("teacher_admitted") is False and report.get("teacher_admitted") is False
        and report.get("policy")==POLICY and m.get("source_appearance_sha256")==digest
        and m.get("payload")=="NATIVE_APPEARANCE_"+digest+".npz","CANDIDATE_MANIFEST_DRIFT")
    path=(root/m["payload"]).resolve()
    _require(path.is_relative_to(root) and path.stat().st_size<=MAX_BYTES
        and sha256(path)==m.get("payload_sha256"),"CANDIDATE_FILE_SHA_DRIFT")
    with zipfile.ZipFile(path) as z:
        _require(sum(x.file_size for x in z.infolist())<=MAX_BYTES,"CANDIDATE_DECODE_BUDGET")
    fields=("face_ids","barycentric","rgba","mass")
    with np.load(path,allow_pickle=False) as z:
        _require(set(z.files)==set(fields),"CANDIDATE_TENSOR_DOMAIN")
        tensors=[torch.as_tensor(z[k],device=device) for k in fields]
    _require(report["tensor_sha256"]=={k:tensor_sha256_v1(t) for k,t in zip(fields,tensors)},
             "CANDIDATE_TENSOR_SHA_DRIFT")
    return NativeMaterialAppearanceV1(*tensors,digest),report


def materialize_first328_appearance_candidate_v1(*,source_dir,expected_part_index_sha256,
        destination,witness,manifest,source_key,registry,archive,expected_archive_sha256,
        subdivision=4):
    from .material_native_payload_v1 import prepare_native_material_appearance_candidate_v1
    parts=first328_indexed_parts_v1(source_dir,expected_part_index_sha256=expected_part_index_sha256)
    a,r=prepare_native_material_appearance_candidate_v1(witness=witness,manifest=manifest,
        source_key=source_key,registry=registry,archive=archive,
        expected_archive_sha256=expected_archive_sha256,indexed_parts=parts,subdivision=subdivision)
    return write_native_appearance_candidate_v1(a,r,destination)
