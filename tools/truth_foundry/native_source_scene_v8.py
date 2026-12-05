"""F00/F01/F02/F09: reopen immutable glTF and derive a native LBS candidate.

Uses the existing independent raw SourceGLTF reader, not the Blender import.
No dataset writing, role inference, geometry repair, or qualification.
A common bind coordinate gauge is required for a single native teacher.
Unsupported primitives/scene features HOLD the entire candidate; never drop
geometry to make the model's assumptions fit. The independent evaluator is
still required for default/reference posed vertices and world transforms.
"""
from __future__ import annotations
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path,PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlparse,unquote
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from tools.observation.source_scene_contract_v2 import _json_and_chunks
from tools.corpus.gltf_bind_scene_v1 import SourceGLTF,DTYPES,WIDTHS
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

SCHEMA="BUSTED.NativeSourceSceneCandidate.v8"


def _need(ok,why):
    if not ok: raise ValueError("FACTORY_NATIVE_SOURCE_"+why)


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def _read(path,pin,limit):
    _need(_sha(pin) and limit>0,"BYTE_POLICY")
    with Path(path).open("rb") as s: data=s.read(limit+1)
    _need(len(data)<=limit and sha256(data).hexdigest()==pin,"BYTE_DRIFT")
    return data


def _resource(uri):
    parsed=urlparse(uri);name=unquote(parsed.path)
    _need(not any((parsed.scheme,parsed.netloc,parsed.query,parsed.fragment))
          and not PurePosixPath(name).is_absolute() and "\\" not in name and ":" not in name
          and all(p not in ("",".","..") for p in name.split("/")),"RESOURCE_ESCAPE")
    return name


@contextmanager
def pinned_native_gltf_snapshot_v8(source,*,source_sha256,dependencies,max_bytes):
    """The parser sees only verified immutable copies, including texture files."""
    source=Path(source).resolve(strict=True)
    _need(source.suffix.lower() in (".glb",".gltf") and type(max_bytes) is int
          and 1<=max_bytes<=2*1024**3 and type(dependencies) is dict,"INPUT_POLICY")
    data=_read(source,source_sha256,max_bytes)
    with TemporaryDirectory(prefix="busted-source-v8-") as tmp:
        root=Path(tmp);target=root/source.name;target.write_bytes(data)
        doc,_=_json_and_chunks(target)
        _need(doc.get("asset",{}).get("version")=="2.0","GLTF_VERSION")
        uris={_resource(r["uri"]) for r in (*doc.get("buffers",()),*doc.get("images",()))
              if r.get("uri") is not None and not r["uri"].startswith("data:")}
        _need(uris==set(dependencies) and source.name not in uris,"DEPENDENCY_SET_DRIFT")
        remaining=max_bytes-len(data)
        for name in sorted(uris):
            p=(source.parent/name).resolve(strict=True)
            _need(p.is_relative_to(source.parent),"RESOURCE_ESCAPE")
            blob=_read(p,dependencies[name],remaining);remaining-=len(blob)
            dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob)
        yield target,doc


def _local(n):
    if "matrix" in n:
        _need(not any(k in n for k in ("translation","rotation","scale")),"NODE_TRS_AMBIGUOUS")
        a=np.asarray(n["matrix"],dtype=np.float64).reshape(4,4).T
    else:
        q=np.asarray(n.get("rotation",[0,0,0,1]),dtype=np.float64)
        _need(q.shape==(4,) and abs(np.linalg.norm(q)-1)<1e-5,"NODE_QUATERNION")
        a=np.eye(4);a[:3,:3]=Rotation.from_quat(q).as_matrix()@np.diag(n.get("scale",[1,1,1]))
        a[:3,3]=n.get("translation",[0,0,0])
    _need(np.isfinite(a).all() and np.array_equal(a[3],[0,0,0,1]) and abs(np.linalg.det(a[:3,:3]))>1e-12,"NODE_AFFINE")
    return a


def _checked_accessor(g,i,limit):
    # SourceGLTF implements interleaved/normalized/sparse accessors. Guard
    # its bufferView boundary and allocation before asking it to decode.
    _need(type(i) is int and 0<=i<len(g.doc.get("accessors",())),"ACCESSOR_ADDRESS")
    r=g.doc["accessors"][i];count=r["count"];width=WIDTHS[r["type"]];dtype=np.dtype(DTYPES[r["componentType"]])
    _need(type(count) is int and 0<count<=limit and (r["type"]!="MAT4" or r["componentType"]==5126),"ACCESSOR_BUDGET")
    def view(idx,n,w,d,offset):
        _need(type(idx) is int and 0<=idx<len(g.doc["bufferViews"]),"VIEW_ADDRESS")
        a=g.doc["bufferViews"][idx];stride=a.get("byteStride",w*d.itemsize);start=a.get("byteOffset",0)
        _need(type(stride) is int and stride>=w*d.itemsize and type(offset) is int and offset>=0
            and type(start) is int and start>=0 and 0<=a["buffer"]<len(g.buffers)
            and start+a["byteLength"]<=len(g.buffers[a["buffer"]])
            and offset+(n-1)*stride+w*d.itemsize<=a["byteLength"],"VIEW_BOUNDS")
    if "bufferView" in r: view(r["bufferView"],count,width,dtype,r.get("byteOffset",0))
    if "sparse" in r:
        s=r["sparse"];n=s["count"];ix=s["indices"];val=s["values"]
        _need(type(n) is int and 0<n<=count and ix["componentType"] in (5121,5123,5125),"SPARSE_DOMAIN")
        d=np.dtype(DTYPES[ix["componentType"]]);view(ix["bufferView"],n,1,d,ix.get("byteOffset",0))
        view(val["bufferView"],n,width,dtype,val.get("byteOffset",0))
        indices=g.view_array(ix["bufferView"],n,1,d,ix.get("byteOffset",0)).ravel()
        _need(np.all(indices<count) and np.all(indices[1:]>indices[:-1]),"SPARSE_INDEX")
    x=g.accessor(i)
    _need(x.shape==(count,width) and np.isfinite(x).all(),"ACCESSOR_DOMAIN")
    return x


def read_native_source_scene_v8(source,*,source_sha256,dependencies,manifest_sha256,
        actor_key,family_key,split,rights_review_sha256,scene_index,max_bytes=512*1024**2,
        max_vertices=262144,max_faces=524288):
    """Produce exact raw bind/scene/CSR/corner candidates from source bytes.

    glTF RH Y-up metres; raw mesh-local coordinates are the common skin input
    gauge, not node default-world vertices. For this first binder we require
    all selected mesh primitives to share ONE source skin and explicit IBM.
    Different skin gauges, rigid unskinned objects, active morphs, compressed
    geometry and unsupported required extensions are explicit holds.
    """
    _need(all(_sha(x) for x in (manifest_sha256,source_sha256,rights_review_sha256))
          and all(type(x) is str and x for x in (actor_key,family_key))
          and split in ("TRAIN","VAL","UNSEEN_TEST")
          and type(max_vertices) is int and 3<=max_vertices<=262144
          and type(max_faces) is int and 1<=max_faces<=524288,"IDENTITY_OR_BUDGET")
    with pinned_native_gltf_snapshot_v8(source,source_sha256=source_sha256,dependencies=dependencies,max_bytes=max_bytes) as (p,d):
        _need(not d.get("extensionsRequired"),"REQUIRED_EXTENSION_HOLD")
        _need(type(scene_index) is int and 0<=scene_index<len(d.get("scenes",())),"SCENE_INDEX")
        g=SourceGLTF(p);nodes=d["nodes"];n=len(nodes)
        _need(0<n<=16384 and all(type(c) is int and 0<=c<n for c in g.parents),"SCENE_NODE_DOMAIN")
        ids=list(range(n));parents=[g.parents.get(i,-1) for i in ids]
        local=np.stack([_local(a) for a in nodes])
        world=np.stack([g.world(i) for i in ids])
        _need(np.isfinite(world).all(),"WORLD_NONFINITE")
        active=set();queue=list(d["scenes"][scene_index].get("nodes",()))
        while queue:
            i=queue.pop()
            _need(type(i) is int and 0<=i<n and i not in active,"ACTIVE_SCENE_GRAPH")
            active.add(i);queue.extend(nodes[i].get("children",()))
        mesh_nodes=[i for i in sorted(active) if "mesh" in nodes[i]]
        _need(mesh_nodes and all("skin" in nodes[i] for i in mesh_nodes),"UNSKINNED_OR_EMPTY_GEOMETRY_HOLD")
        skin_ids={nodes[i]["skin"] for i in mesh_nodes}
        _need(len(skin_ids)==1,"MULTIPLE_BIND_GAUGES_HOLD")
        skin_id=next(iter(skin_ids));skin=d["skins"][skin_id];palette=skin["joints"];j=len(palette)
        _need(0<j<=4096 and len(set(palette))==j and all(k in active for k in palette)
            and "inverseBindMatrices" in skin,"PALETTE_OR_INVERSE_BIND_HOLD")
        ib=_checked_accessor(g,skin["inverseBindMatrices"],4096)
        _need(ib.shape==(j,16),"INVERSE_BIND_DOMAIN")
        ib=ib.reshape(j,4,4).transpose(0,2,1).astype(np.float64)
        _need(np.all(ib[:,3]==[0,0,0,1]) and np.all(abs(np.linalg.det(ib[:,:3,:3]))>1e-12),"INVERSE_BIND_DOMAIN")
        vs=[];fs=[];uvs=[];uv_known=[];mat=[];owner=[];rows=[];cols=[];values=[];records=[]
        nv=nf=0
        for i in mesh_nodes:
            node=nodes[i];mesh=d["meshes"][node["mesh"]]
            _need(not any(node.get("weights",mesh.get("weights",()))),"ACTIVE_MORPH_HOLD")
            _need(not node.get("extensions"),"MESH_NODE_EXTENSION_HOLD")
            for pi,prim in enumerate(mesh["primitives"]):
                attrs=prim["attributes"]
                _need(prim.get("mode",4)==4 and not prim.get("extensions")
                      and not prim.get("targets"),"PRIMITIVE_OR_MORPH_HOLD")
                x=_checked_accessor(g,attrs["POSITION"],max_vertices)
                _need(x.dtype==np.float32 and x.shape[1]==3 and nv+len(x)<=max_vertices,"POSITION_DOMAIN")
                f=(_checked_accessor(g,prim["indices"],max_faces*3).reshape(-1) if "indices" in prim
                   else np.arange(len(x),dtype=np.int64))
                _need(f.dtype.kind in "iu" and len(f)%3==0 and len(f)>0 and np.all(f<len(x))
                    and np.all(f>=0) and nf+len(f)//3<=max_faces,"FACE_DOMAIN")
                f=f.astype(np.int64).reshape(-1,3)
                _need(np.all(f[:,0]!=f[:,1]) and np.all(f[:,0]!=f[:,2]) and np.all(f[:,1]!=f[:,2]),"FACE_DEGENERATE")
                sets=sorted(int(k.split("_")[1]) for k in attrs if k.startswith("JOINTS_"))
                _need(sets and sets==list(range(len(sets))) and len(sets)<=8
                    and {"WEIGHTS_"+str(k) for k in sets}=={k for k in attrs if k.startswith("WEIGHTS_")},"SKIN_SETS")
                for k in sets:
                    ix=_checked_accessor(g,attrs["JOINTS_"+str(k)],max_vertices)
                    w=_checked_accessor(g,attrs["WEIGHTS_"+str(k)],max_vertices)
                    _need(ix.shape==w.shape==(len(x),4) and ix.dtype.kind in "iu" and np.all(ix<j)
                        and np.all(ix>=0) and w.dtype.kind=="f" and np.all(w>=0),"WEIGHT_DOMAIN")
                    a,b=np.where(w>0);rows.append(a+nv);cols.append(ix[a,b]);values.append(w[a,b].astype(np.float64))
                # UV is kept in glTF convention. Blender V-flip and owner-local
                # material slots need a separately checked render adapter.
                uv=np.zeros((len(f),3,2),np.float32);valid=np.zeros(len(f),bool)
                if "TEXCOORD_0" in attrs:
                    q=_checked_accessor(g,attrs["TEXCOORD_0"],max_vertices)
                    _need(q.shape==(len(x),2),"UV_DOMAIN")
                    uv=q[f].copy();valid[:]=True
                material=prim.get("material",-1)
                _need(type(material) is int and -1<=material<len(d.get("materials",())),"MATERIAL_ADDRESS")
                records.append(dict(node=i,mesh=node["mesh"],primitive=pi,skin=skin_id,vertex_start=nv,
                    vertex_count=len(x),face_start=nf,face_count=len(f),material=material,attributes=dict(attrs)))
                vs.append(x);fs.append(f+nv);uvs.append(uv);uv_known.append(valid)
                owner.append(np.full(len(f),len(records)-1,np.int64));mat.append(np.full(len(f),material,np.int64))
                nv+=len(x);nf+=len(f)
        x=np.concatenate(vs);f=np.concatenate(fs)
        csr=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(nv,j)).tocsr()
        csr.sum_duplicates();csr.eliminate_zeros();csr.sort_indices()
        support=np.diff(csr.indptr)>0
        _need(np.allclose(np.asarray(csr.sum(1)).ravel()[support],1,atol=1e-5,rtol=0),"SKIN_SIMPLEX_HOLD")
        # Keep float64 source coefficients. A later explicit FP32 conversion
        # policy must compare the actual cast; do not silently renormalize.
        arrays=dict(bind_vertices=x,faces=f,corner_ids=np.arange(f.size,dtype=np.int64).reshape(f.shape),
            native_vertex_rows=np.arange(nv,dtype=np.int64),native_face_ids=np.arange(nf,dtype=np.int64),
            primitive_owner=np.concatenate(owner),material_ids=np.concatenate(mat),
            triangle_uv_gltf=np.concatenate(uvs),triangle_uv_valid=np.concatenate(uv_known),
            source_local=local,default_world_raw=world,inverse_bind=ib,
            palette_node_ids=np.asarray(palette,np.int64),parent_ids=np.asarray(parents,np.int64),
            indptr=csr.indptr.astype(np.int64),columns=csr.indices.astype(np.int64),weights=csr.data,support=support)
        ident=dict(schema=SCHEMA,source_asset_sha256=source_sha256,dependencies=dict(dependencies),
            manifest_sha256=manifest_sha256,actor_key=actor_key,family_key=family_key,split=split,
            rights_review_sha256=rights_review_sha256,scene_index=scene_index,
            source_units="GLTF_METRES",source_axes="RH_Y_UP",skin_input_gauge="COMMON_RAW_MESH_LOCAL_LBS",
            primitive_records=records,materials=d.get("materials",[]),textures=d.get("textures",[]),
            images=d.get("images",[]),arrays={k:array_digest_v1(v) for k,v in arrays.items()})
        return dict(identity=ident,candidate_sha256=digest_json(ident),arrays=arrays,
            source_rights_qualified=False,family_split_approved=False,default_pose_independently_replayed=False,
            teacher_admission=False,unsupported_vertices=int((~support).sum()))


def bind_native_source_scene_v8(candidate,*,independent_default_world,independent_default_xyz,
        independent_evaluator_sha256,tolerance=2e-5):
    """Join independent same-address source evaluation to current F07 scene."""
    a=candidate["arrays"];i=candidate["identity"]
    _need(i["schema"]==SCHEMA and candidate["candidate_sha256"]==digest_json(i)
        and i["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
        and _sha(independent_evaluator_sha256) and 0<tolerance<=2e-5,"CANDIDATE_DRIFT")
    w=np.asarray(independent_default_world,dtype=np.float64);y=np.asarray(independent_default_xyz,dtype=np.float64)
    _need(w.shape==a["default_world_raw"].shape and y.shape==a["bind_vertices"].shape
        and np.isfinite(w).all() and np.isfinite(y).all()
        and np.max(abs(w-a["default_world_raw"]))<=tolerance and a["support"].all(),"INDEPENDENT_DEFAULT_WORLD_OR_SUPPORT_HOLD")
    g=w[a["palette_node_ids"]]@a["inverse_bind"]
    x=a["bind_vertices"].astype(np.float64);pred=np.zeros_like(x)
    rows=np.repeat(np.arange(len(x)),np.diff(a["indptr"]))
    for lo in range(0,len(rows),16384):
        r=rows[lo:lo+16384];m=g[a["columns"][lo:lo+16384]]
        q=np.einsum("nij,nj->ni",m[:,:3,:3],x[r])+m[:,:3,3]
        np.add.at(pred,r,q*a["weights"][lo:lo+16384,None])
    error=float(np.max(np.linalg.norm(pred-y,axis=1)))
    _need(error<=tolerance,"INDEPENDENT_DEFAULT_LBS_HOLD")
    scene=dict(node_ids=list(range(len(w))),parent_ids=a["parent_ids"].tolist(),source_local=a["source_local"],
        independent_default_world=w,palette_node_ids=a["palette_node_ids"].tolist(),
        source_asset_sha256=i["source_asset_sha256"],tolerance=1e-8)
    # F07's stricter default FK tolerance must agree before returning.
    _need(np.max(abs(w-a["default_world_raw"]))<=scene["tolerance"],"F07_DEFAULT_WORLD_TOLERANCE_HOLD")
    return dict(scene=scene,independent_default_xyz=y.copy(),comparison_tolerance=float(tolerance),
        source_candidate_sha256=candidate["candidate_sha256"],
        evaluator_sha256=independent_evaluator_sha256,default_xyz_sha256=array_digest_v1(y),
        independent_default_world_sha256=array_digest_v1(w),default_lbs_max_l2=error,
        independent_receipt_required=True,teacher_admission=False)


def prepare_native_source_teacher_v8(candidate,*,sequence,axis_config,axis_nodes,source_key,
        carrier_layer_ids,carrier_component_ids,carrier_layer_namespace_sha256,
        sample_face_ids,sample_barycentric,sample_mask):
    """Actual model teacher type, on explicitly reviewed native addresses.

    FP32 conversion is a recorded derivation from the complete FP64 CSR.
    The raw source bytes and coefficient identity remain in the candidate.
    No normalization, support fill or independent admission.
    """
    import torch
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    from models.rss_vnext.native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
    from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    from .native_mechanical_teacher_binding_v1 import verify_native_skin_palette_v1
    a=candidate["arrays"];ident=candidate["identity"]
    _need(ident["schema"]==SCHEMA and candidate["candidate_sha256"]==digest_json(ident)
        and ident["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
        and candidate["teacher_admission"] is False,"CANDIDATE_DRIFT")
    sequence.validate(axis_config)
    _need(sequence.kind_ids.device.type=="cpu" and sequence.kind_ids.shape[0]==1
        and type(source_key) is str and source_key,"TEACHER_CPU_OR_KEY")
    n=len(a["bind_vertices"]);m=len(a["faces"]);pal=a["palette_node_ids"].tolist();j=len(pal)
    axis_nodes=list(axis_nodes)
    _need(len(axis_nodes)==j and set(axis_nodes)==set(pal)
        and all(type(k) is int for k in axis_nodes) and a["support"].all(),"TEACHER_PALETTE_SUPPORT_HOLD")
    qualify_humanoid_skin_capacity_v1(vertex_count=n,joint_count=j)
    l=np.asarray(carrier_layer_ids);c=np.asarray(carrier_component_ids)
    sf=np.asarray(sample_face_ids);b=np.asarray(sample_barycentric);mask=np.asarray(sample_mask)
    _need(_sha(carrier_layer_namespace_sha256) and l.shape==c.shape==(m,)
        and l.dtype.kind in "iu" and c.dtype.kind in "iu" and np.all(l>=0) and np.all(c>=0)
        and sf.ndim==1 and sf.dtype.kind in "iu" and len(sf)>0 and np.all((sf>=0)&(sf<m))
        and b.shape==(len(sf),3) and b.dtype.kind=="f" and np.isfinite(b).all()
        and mask.shape==sf.shape and mask.dtype==np.bool_ and mask.any(),"TEACHER_REVIEW_DOMAIN")
    w=a["weights"].astype(np.float32)
    err=float(np.max(abs(w.astype(np.float64)-a["weights"]),initial=0))
    _need(err<=1e-7 and np.all(w>0),"TEACHER_FP32_SKIN_CAST_HOLD")
    ip=torch.from_numpy(a["indptr"].copy());cols=torch.from_numpy(a["columns"].copy())
    weight=torch.from_numpy(w)
    perm=torch.tensor([axis_nodes.index(k) for k in pal],dtype=torch.long)
    rows=torch.repeat_interleave(torch.arange(n),ip[1:]-ip[:-1],output_size=len(w))
    dense=weight.new_zeros(n,j);dense[rows,perm[cols]]=weight
    verify_native_skin_palette_v1(source_palette=pal,axis_nodes=axis_nodes,indptr=ip,
        columns=cols,weights=weight,native_skin=dense)
    witness=NativeFaceLayerSamplesV1(
        torch.from_numpy(a["bind_vertices"].copy()),torch.from_numpy(a["faces"].copy()),
        torch.from_numpy(l.astype(np.int64)),torch.from_numpy(c.astype(np.int64)),
        torch.from_numpy(sf.astype(np.int64)),torch.from_numpy(b.astype(np.float32)),
        ident["source_asset_sha256"],carrier_layer_namespace_sha256)
    witness.replay()
    teacher=SourceNativeR3SkinFieldTeacherV1(witness,dense,source_key,
        axis_teacher_sequence_sha256_v6(sequence),digest_json(axis_nodes),torch.from_numpy(mask.copy()))
    # Reconstruct nearest native palette ancestor from the full source graph.
    parents=a["parent_ids"];lookup=set(pal);source_parents=[]
    for k in pal:
        p=int(parents[k])
        while p!=-1 and p not in lookup:p=int(parents[p])
        source_parents.append(p)
    receipt=dict(schema="BUSTED.RawNativeTeacherCandidate.v8",source_candidate_sha256=candidate["candidate_sha256"],
        teacher_sha256=teacher.receipt_sha256(),raw_csr_weights_sha256=array_digest_v1(a["weights"]),
        fp32_csr_weights_sha256=array_digest_v1(w),max_fp32_cast_abs_error=err,
        source_palette=pal,axis_nodes=axis_nodes,source_parent_nodes=source_parents,
        source_review_required=True)
    return dict(teacher=teacher,receipt=receipt,candidate_sha256=digest_json(receipt),
        mechanics_inputs=dict(source_palette=pal,axis_nodes=axis_nodes,source_parent_nodes=source_parents,
            indptr=ip,columns=cols,weights=weight),inverse_bind_axis=a["inverse_bind"][
                [pal.index(k) for k in axis_nodes]].copy(),teacher_admission=False)


def verify_native_source_review_v8(candidate,*,registry):
    """Check external F00 source/family decisions, never create them.

    Registry is manifest-scoped and includes all actor assignments, not
    just the currently selected actor. An incomplete registry cannot
    establish corpus-wide leakage freedom; this checks the supplied scope.
    """
    ident=candidate["identity"];arrays=candidate["arrays"]
    _need(ident.get("schema")==SCHEMA and candidate["candidate_sha256"]==digest_json(ident)
        and ident["arrays"]=={k:array_digest_v1(v) for k,v in arrays.items()},"CANDIDATE_DRIFT")
    expected={k:ident[k] for k in ("source_asset_sha256","dependencies","manifest_sha256","actor_key",
        "family_key","split","rights_review_sha256")}
    expected.update(source_rights_independently_verified=True,noai_exclusion_independently_verified=True,
        family_split_independently_reviewed=True)
    row=registry.get(ident["actor_key"],{})
    _need(all(row.get(k)==v for k,v in expected.items()),"EXTERNAL_F00_REVIEW_REQUIRED")
    families={};assets={}
    for key,item in registry.items():
        _need(item.get("manifest_sha256")==ident["manifest_sha256"] and item.get("actor_key")==key
            and type(item.get("family_key")) is str and item["family_key"]
            and item.get("split") in ("TRAIN","VAL","UNSEEN_TEST") and _sha(item.get("source_asset_sha256")),
            "F00_REGISTRY_SCOPE")
        f=item["family_key"];sp=item["split"];asset=item["source_asset_sha256"]
        _need(families.setdefault(f,sp)==sp and assets.setdefault(asset,(f,sp))==(f,sp),"F00_FAMILY_SPLIT_LEAK")
    return dict(source_candidate_sha256=candidate["candidate_sha256"],external_review_sha256=digest_json(row),
        reviewed_scope_sha256=digest_json(registry),teacher_admission=False)


def replay_raw_actor_parents_v8(raw_candidate,teacher_candidate,scene_binding):
    """Reopen the raw candidate, actual default evaluator arrays and CSR join.

    Candidate dictionaries are mutable transport containers. Their claimed
    digests alone do not pin a substituted scene or inverse-bind array.
    Recompute all derived palette/parent identities at the actor boundary.
    """
    import torch
    from .native_mechanical_teacher_binding_v1 import verify_native_skin_palette_v1
    a=raw_candidate["arrays"];ident=raw_candidate["identity"];r=teacher_candidate["receipt"]
    t=teacher_candidate["teacher"];w=t.source_face_witness
    _need(ident.get("schema")==SCHEMA and raw_candidate["candidate_sha256"]==digest_json(ident)
        and ident["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
        and raw_candidate.get("teacher_admission") is False
        and r.get("schema")=="BUSTED.RawNativeTeacherCandidate.v8"
        and r.get("source_candidate_sha256")==raw_candidate["candidate_sha256"]
        and teacher_candidate["candidate_sha256"]==digest_json(r)
        and r["teacher_sha256"]==t.receipt_sha256()
        and teacher_candidate.get("teacher_admission") is False
        and w.source_asset_sha256==ident["source_asset_sha256"]
        and np.array_equal(w.vertices.detach().cpu().numpy(),a["bind_vertices"])
        and np.array_equal(w.faces.detach().cpu().numpy(),a["faces"]),"RAW_ACTOR_PARENT_DRIFT")
    scene=scene_binding["scene"]
    replay=bind_native_source_scene_v8(raw_candidate,
        independent_default_world=scene["independent_default_world"],
        independent_default_xyz=scene_binding["independent_default_xyz"],
        independent_evaluator_sha256=scene_binding["evaluator_sha256"],
        tolerance=scene_binding["comparison_tolerance"])
    for k,val in replay.items():
        if k in ("scene","independent_default_xyz"):continue
        _need(scene_binding.get(k)==val,"RAW_ACTOR_DEFAULT_REPLAY_DRIFT")
    _need(set(scene)==set(replay["scene"]),"RAW_ACTOR_SCENE_FIELDS")
    for k,val in replay["scene"].items():
        actual=scene[k]
        _need(np.array_equal(actual,val) if isinstance(val,np.ndarray) else actual==val,
            "RAW_ACTOR_SCENE_DRIFT:"+k)
    pal=a["palette_node_ids"].tolist();axis=r["axis_nodes"];j=len(pal)
    _need(len(axis)==j and set(axis)==set(pal) and r["source_palette"]==pal
        and t.native_skin_joint_order_sha256==digest_json(axis),"RAW_ACTOR_PALETTE_DRIFT")
    parents=a["parent_ids"];parent_nodes=[]
    for k in pal:
        p=int(parents[k])
        while p!=-1 and p not in pal:p=int(parents[p])
        parent_nodes.append(p)
    _need(r["source_parent_nodes"]==parent_nodes,"RAW_ACTOR_PARENT_NODE_DRIFT")
    expected_ib=a["inverse_bind"][[pal.index(k) for k in axis]]
    _need(np.array_equal(expected_ib,teacher_candidate["inverse_bind_axis"]),"RAW_ACTOR_INVERSE_BIND_DRIFT")
    m=teacher_candidate["mechanics_inputs"]
    _need(set(m)=={"source_palette","axis_nodes","source_parent_nodes","indptr","columns","weights"}
        and m["source_palette"]==pal and m["axis_nodes"]==axis and m["source_parent_nodes"]==parent_nodes,
        "RAW_ACTOR_MECHANICS_ADDRESS_DRIFT")
    weights=a["weights"].astype(np.float32)
    _need(r["raw_csr_weights_sha256"]==array_digest_v1(a["weights"])
        and r["fp32_csr_weights_sha256"]==array_digest_v1(weights)
        and all(isinstance(m[k],torch.Tensor) and torch.equal(m[k].detach().cpu(),torch.from_numpy(x))
            for k,x in (("indptr",a["indptr"]),("columns",a["columns"]),("weights",weights))),
        "RAW_ACTOR_CSR_DRIFT")
    verify_native_skin_palette_v1(source_palette=pal,axis_nodes=axis,indptr=m["indptr"],
        columns=m["columns"],weights=m["weights"],native_skin=t.native_skin)
    return dict(default_world_sha256=replay["independent_default_world_sha256"],
        default_xyz_sha256=replay["default_xyz_sha256"],inverse_bind_axis_sha256=array_digest_v1(expected_ib))
