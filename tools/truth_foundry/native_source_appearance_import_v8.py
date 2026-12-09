"""F12 measured importer corner addresses and independent source parameter replay.

Initial capability: named unique materials, explicit TEXCOORD_0, external PNG8
RGB/RGBA, direct base-color links, no COLOR_0 or UV transforms. The existing
primary sampler still handles its broader supported subset. No admission.
"""
from __future__ import annotations
import io,json,zipfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_source_address_v8 import audit_corner_uv
from .native_source_appearance_independent_v8 import (
    need, decode_png8, parameter_rgba, BASE_COLOR_ONLY_EXTENSIONS)
from .native_source_scene_v8 import _read, _sha, _resource, pinned_native_source_address_snapshot_v8
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def ordered_import_uv(a, identity, report, arrays):
    """Exact native corner and material addresses; no coordinate matching."""
    mats=identity['materials']; names=[m.get('name') for m in mats]
    need(all(isinstance(x,str) and x for x in names) and len(set(names))==len(names),'MATERIAL_NAME_HOLD')
    need(report.get('tagged') is True and report.get('teacher_admission') is False
         and report.get('blender_version')=='4.0.2','REPORT_POLICY_HOLD')
    n=len(a['bind_vertices']); mid={name:j for j,name in enumerate(names)}
    rows=[];faces=[];uv=[];slots=[];off=0; seen=set()
    for o in report['objects']:
        k=o['key'];need(k not in seen,'DUPLICATE_OBJECT');seen.add(k)
        r,f,u,m=(np.asarray(arrays[k+s]) for s in ('_rows','_faces','_triangle_uv','_triangle_material_slot'))
        sn=o['material_names']
        need(r.shape==(o['vertices'],) and f.shape==(o['faces'],3) and f.dtype.kind in 'iu'
             and np.all((f>=0)&(f<len(r))) and u.shape==(len(f),3,2)
             and np.isfinite(u).all() and m.shape==(len(f),) and m.dtype.kind in 'iu'
             and all(x in mid for x in sn) and np.all((m>=0)&(m<len(sn)))
             and o.get('uv_layer_index')==0 and bool(o.get('uv_layer_name')),'CORNER_ARRAY_HOLD')
        rows.append(r);faces.append(f+off);off+=len(r);uv.append(u)
        slots.append(np.array([mid[x] for x in sn],dtype=np.int64)[m])
    need(bool(rows),'EMPTY_IMPORT')
    r,f,u,ms=map(np.concatenate,(rows,faces,uv,slots));u=u.astype(np.float64);u[:,:,1]=1-u[:,:,1]
    audit,face,corners=audit_corner_uv(r,f,a['faces'],a['corner_ids'],a['triangle_uv_gltf'],a['triangle_uv_valid'],u,n)
    need(audit['uv_within_tolerance'] and a['triangle_uv_valid'].all()
         and np.array_equal(ms,a['material_ids'][face]),'UV_OR_MATERIAL_HOLD')
    flat=a['corner_ids'].ravel();order=np.argsort(flat);index=order[np.searchsorted(flat[order],corners.ravel())]
    ordered=np.empty((len(flat),2),np.float64);ordered[index]=u.reshape(-1,2)
    return ordered.reshape(a['triangle_uv_gltf'].shape),audit


def evaluate_imported_gltf_rgba_v8(source, *, raw_candidate, face_ids, barycentric,
        evidence_paths, evidence_pins, max_bytes=512*1024**2, max_evidence_bytes=512*1024**2):
    """Byte-pinned default importer evidence, separate OpenCV decoder/sampler.

    Caller supplies externally reviewed execution lineage. The source snapshot,
    worker and evidence bytes are checked; a digest is not independent approval.
    No shader/render parity or teacher admission is claimed.
    """
    from .native_source_appearance_v8 import evaluate_native_gltf_appearance_v8
    names=('tag_report','tag_npz','control_report','control_npz')
    fields={'source_candidate_sha256','source_scene_sha256','control_snapshot_sha256',
        'tagged_snapshot_sha256','row_buffer_sha256','appearance_worker_sha256',
        *[k+'_sha256' for k in names]}
    need(set(evidence_paths)==set(names) and set(evidence_pins)==fields
         and all(_sha(x) for x in evidence_pins.values())
         and type(max_evidence_bytes) is int and 0<max_evidence_bytes<=2*1024**3,'PIN_DOMAIN')
    here=Path(__file__).resolve().parent
    need(sha256((here/'blender_source_appearance_probe_v8.py').read_bytes()).hexdigest()==evidence_pins['appearance_worker_sha256'],'WORKER_DRIFT')
    a=raw_candidate['arrays'];i=raw_candidate['identity']; ids=np.asarray(face_ids);b=np.asarray(barycentric,dtype=np.float64)
    # Primary source owner checks target sample and immutable source domains.
    primary=evaluate_native_gltf_appearance_v8(source,raw_candidate=raw_candidate,face_ids=ids,barycentric=b,max_bytes=max_bytes)
    remaining=max_evidence_bytes; blobs={}
    for key in names:
        data=_read(evidence_paths[key],evidence_pins[key+'_sha256'],remaining);remaining-=len(data);blobs[key]=data
    def load_npz(key):
        nonlocal remaining
        with zipfile.ZipFile(io.BytesIO(blobs[key])) as z:
            e=z.infolist();size=sum(x.file_size for x in e)
            need(size<=remaining and len({x.filename for x in e})==len(e)
                 and all(x.filename.endswith('.npy') and '/' not in x.filename for x in e),'NPZ_BUDGET')
            remaining-=size
        with np.load(io.BytesIO(blobs[key]),allow_pickle=False) as z:return {k:z[k] for k in z.files}
    tr=json.loads(blobs['tag_report']);cr=json.loads(blobs['control_report']);tz=load_npz('tag_npz');cz=load_npz('control_npz')
    need(cr.get('tagged') is False and cr.get('teacher_admission') is False and cr.get('blender_version')=='4.0.2'
         and tr['objects']==cr['objects'] and tr['materials']==cr['materials'] and tr['graph']==cr['graph'],'CONTROL_REPORT_DRIFT')
    need(set(cz)=={k for k in tz if not k.endswith('_rows')} and all(np.array_equal(cz[k],tz[k]) for k in cz),'CONTROL_ARRAY_DRIFT')
    uv,audit=ordered_import_uv(a,i,tr,tz)
    measured_uv=np.einsum('na,nad->nd',b,uv[ids]);rgba=np.empty((len(ids),4),np.float64)
    cache={};pixels=0;owner=a['primitive_owner'][ids];mids=a['material_ids'][ids]
    with pinned_native_source_address_snapshot_v8(source,candidate=raw_candidate,max_bytes=max_bytes) as snap:
        for k in fields-{'appearance_worker_sha256',*[x+'_sha256' for x in names]}:
            need(evidence_pins[k]==snap[k],'SNAPSHOT_DRIFT')
        doc=json.loads(snap['control_path'].read_bytes());root=snap['control_path'].parent
        need(not doc.get('extensionsRequired'),'REQUIRED_EXTENSION_HOLD')
        for o in np.unique(owner):
            rec=i['primitive_records'][int(o)];sel=np.flatnonzero(owner==o);mid=rec['material']
            need(mid>=0 and np.all(mids[sel]==mid) and 'COLOR_0' not in rec['attributes']
                 and 'TEXCOORD_0' in rec['attributes'],'PRIMITIVE_CAPABILITY_HOLD')
            mat=doc['materials'][mid];pbr=mat.get('pbrMetallicRoughness',{});info=pbr.get('baseColorTexture')
            need(set(mat.get('extensions',{}))<=BASE_COLOR_ONLY_EXTENSIONS and info is not None
                 and info.get('texCoord',0)==0 and not info.get('extensions'),'MATERIAL_CAPABILITY_HOLD')
            tex=doc['textures'][info['index']];im=doc['images'][tex['source']]
            need(not tex.get('extensions') and not im.get('extensions') and 'uri' in im
                 and not im['uri'].startswith('data:'),'IMAGE_CAPABILITY_HOLD')
            uri=_resource(im['uri']);pin=i['dependencies'][uri];g=tr['materials'][mat['name']]
            si=tex.get('sampler');s={} if si is None else doc['samplers'][si]
            mode=mat.get('alphaMode','OPAQUE')
            # V6 graph capability is intentionally narrower than raw sampling.
            need(g.get('direct_base_color_image_sha256')==pin and g.get('base_image_colorspace')=='sRGB'
                 and not g.get('base_vector_links') and g.get('blender_blend_method',g.get('blend_method'))==mode
                 and s.get('wrapS',10497)==s.get('wrapT',10497)==10497
                 and s.get('magFilter',9729)==9729 and g.get('base_image_interpolation')=='Linear'
                 and g.get('base_image_extension')=='REPEAT'
                 and pbr.get('baseColorFactor',[1,1,1,1])==[1,1,1,1]
                 and mode in ('OPAQUE','BLEND'),'IMPORTED_GRAPH_CAPABILITY_HOLD')
            links=g.get('Base Color_links',[]); al=g.get('Alpha_links',[])
            need(len(links)==1 and links[0]['socket']=='Color'
                 and (al==[] if mode=='OPAQUE' else al==[dict(node=links[0]['node'],socket='Alpha')]),'ALPHA_LINK_HOLD')
            if uri not in cache:
                data=_read(root/uri,pin,max_bytes);image=decode_png8(data);pixels+=image.shape[0]*image.shape[1]
                need(pixels<=32_000_000,'TOTAL_DECODE_BUDGET');cache[uri]=image
            rgba[sel]=parameter_rgba(cache[uri],measured_uv[sel],factor=[1,1,1,1],alpha_mode=mode)
    error=float(np.max(abs(rgba-primary['rgba'])))
    need(error<=2e-5,'RGBA_PARITY_HOLD')
    lineage=dict(schema='BUSTED.ImportedSourceAppearanceEvidence.v8',pins=dict(evidence_pins),
        source_measurement_sha256=primary['measurement_sha256'],face_ids_sha256=array_digest_v1(ids),
        barycentric_sha256=array_digest_v1(b),measured_uv_sha256=array_digest_v1(measured_uv),
        rgba_sha256=array_digest_v1(rgba),sampler_sha256=sha256((here/'native_source_appearance_independent_v8.py').read_bytes()).hexdigest(),
        join_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),max_abs_error=error,
        policy='DEFAULT_IMPORT_UV_PNG8_DIRECT_PARAMETER_LOD0',teacher_admission=False)
    return dict(rgba=rgba,audit=audit,lineage=lineage,independent_sampler_sha256=digest_json(lineage),
        shader_render_parity_qualified=False,teacher_admission=False)


def prepare_imported_gltf_appearance_candidate_v8(source, *, raw_candidate, teacher,
        face_ids,barycentric,area_fractions,evidence_paths,evidence_pins):
    """Use the existing F12 candidate binder, not a second admission court."""
    import torch
    from .native_source_appearance_v8 import prepare_gltf_corner_appearance_candidate_v8
    measured=evaluate_imported_gltf_rgba_v8(source,raw_candidate=raw_candidate,
        face_ids=face_ids.detach().cpu().numpy(),barycentric=barycentric.detach().cpu().numpy(),
        evidence_paths=evidence_paths,evidence_pins=evidence_pins)
    return prepare_gltf_corner_appearance_candidate_v8(source,raw_candidate=raw_candidate,teacher=teacher,
        face_ids=face_ids,barycentric=barycentric,area_fractions=area_fractions,
        independent_rgba=torch.from_numpy(measured['rgba']).to(teacher.source_face_witness.vertices.device),
        independent_sampler_sha256=measured['independent_sampler_sha256'])
