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


def _local(n, *, allow_finite_singular=False):
    if "matrix" in n:
        _need(not any(k in n for k in ("translation","rotation","scale")),"NODE_TRS_AMBIGUOUS")
        a=np.asarray(n["matrix"],dtype=np.float64).reshape(4,4).T
    else:
        q=np.asarray(n.get("rotation",[0,0,0,1]),dtype=np.float64)
        _need(q.shape==(4,) and abs(np.linalg.norm(q)-1)<1e-5,"NODE_QUATERNION")
        a=np.eye(4);a[:3,:3]=Rotation.from_quat(q).as_matrix()@np.diag(n.get("scale",[1,1,1]))
        a[:3,3]=n.get("translation",[0,0,0])
    _need(np.isfinite(a).all() and np.array_equal(a[3],[0,0,0,1]) and (allow_finite_singular is True or abs(np.linalg.det(a[:3,:3]))>1e-12),"NODE_AFFINE")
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


def _proper_gauge_v8(a):
    """No reflection, shear, singular or anisotropic gauge migration."""
    s=np.linalg.svd(a[:3,:3],compute_uv=False)
    _need(np.isfinite(a).all() and np.allclose(a[3],[0,0,0,1],atol=1e-8,rtol=0)
          and np.linalg.det(a[:3,:3])>0 and s[-1]>1e-12
          and s[0]/s[-1]<=1+1e-6,"COMMON_GAUGE_NOT_PROPER_SIMILARITY")
    return a


def _join_native_palettes_v8(g,d,nodes,mesh_nodes,active,*,bind_world_review=None):
    """Solve I_common[j] C_skin = I_source[skin,j] for every shared joint."""
    skin_ids=sorted({nodes[i]["skin"] for i in mesh_nodes if "skin" in nodes[i]})
    _need(skin_ids,"UNSKINNED_OR_EMPTY_GEOMETRY_HOLD")
    source={}
    for sid in skin_ids:
        _need(type(sid) is int and 0<=sid<len(d.get("skins",())),"SKIN_ADDRESS")
        skin=d["skins"][sid];pal=skin["joints"];j=len(pal)
        _need(0<j<=4096 and len(set(pal))==j and all(k in active for k in pal)
              and "inverseBindMatrices" in skin,"PALETTE_OR_INVERSE_BIND_HOLD")
        raw=_checked_accessor(g,skin["inverseBindMatrices"],4096)
        _need(raw.shape==(j,16),"INVERSE_BIND_DOMAIN")
        ib=raw.reshape(j,4,4).transpose(0,2,1).astype(np.float64)
        _need(np.all(ib[:,3]==[0,0,0,1]) and np.all(abs(np.linalg.det(ib[:,:3,:3]))>1e-12),
              "INVERSE_BIND_DOMAIN")
        source[sid]=(pal,ib)
    if bind_world_review is not None:
        # B_j is independently measured bind-world, not default pose,
        # inverse-bind inversion or a guessed mesh node transform.
        _need(isinstance(bind_world_review,dict) and set(bind_world_review)=={
            "node_ids","bind_world","evidence_sha256"} and _sha(bind_world_review["evidence_sha256"]),
            "INDEPENDENT_BIND_WORLD_REVIEW_DOMAIN")
        ids=bind_world_review["node_ids"];b=np.asarray(bind_world_review["bind_world"])
        required={k for pal,_ in source.values() for k in pal}
        _need(type(ids) in (list,tuple) and all(type(k) is int for k in ids)
            and len(ids)==len(required) and set(ids)==required and b.shape==(len(ids),4,4)
            and b.dtype.kind=="f" and np.isfinite(b).all()
            and np.allclose(b[:,3],[0,0,0,1],atol=1e-8,rtol=0),
            "INDEPENDENT_BIND_WORLD_ADDRESS_HOLD")
        b=b.astype(np.float64);r=b[:,:3,:3]
        _need(np.allclose(r.transpose(0,2,1)@r,np.eye(3),atol=1e-5,rtol=0)
              and np.all(np.linalg.det(r)>0),"INDEPENDENT_BIND_WORLD_NONRIGID_HOLD")
        by_node=dict(zip(ids,b));palette=[];common={};gauges={}
        for sid in skin_ids:
            pal,ib=source[sid]
            # B_j I_sj must equal the SAME mesh-input gauge C_s for
            # every joint in that skin. Then G_j I_sj x =
            # G_j B_j^-1 (C_s x) for ANY posed world matrices G_j.
            c=_proper_gauge_v8(by_node[pal[0]]@ib[0])
            for k,m in zip(pal,ib):
                _need(np.allclose(by_node[k]@m,c,atol=1e-7,rtol=1e-6),
                    "INDEPENDENT_BIND_WORLD_GAUGE_INCONSISTENT_HOLD")
                if k not in common:
                    palette.append(k);common[k]=np.linalg.inv(by_node[k])
            gauges[sid]=c
        _need(len(palette)<=4096,"UNION_PALETTE_BUDGET")
        return palette,np.stack([common[k] for k in palette]),source,gauges
    palette=[];common={};gauges={};remaining=list(skin_ids)
    while remaining:
        candidates=[sid for sid in remaining if not common or any(k in common for k in source[sid][0])]
        _need(candidates,"DISCONNECTED_SKIN_GAUGES_HOLD")
        sid=candidates[0];remaining.remove(sid);pal,ib=source[sid]
        shared=[i for i,k in enumerate(pal) if k in common]
        c=_proper_gauge_v8(np.linalg.solve(common[pal[shared[0]]],ib[shared[0]])) if shared else np.eye(4)
        ci=np.linalg.inv(c)
        for k,m in zip(pal,ib):
            if k in common:
                _need(np.allclose(common[k]@c,m,atol=1e-7,rtol=1e-6),
                      "INCONSISTENT_SHARED_INVERSE_BIND_HOLD")
            else:
                palette.append(k);common[k]=m@ci
        gauges[sid]=c
    _need(len(palette)<=4096,"UNION_PALETTE_BUDGET")
    return palette,np.stack([common[k] for k in palette]),source,gauges


def _rigid_input_gauge_v8(d,node,parents,local,palette,ib):
    """G_node(q)=G_host(q)L => x_common=I_host^-1 L x_source."""
    path=[];k=node
    while k!=-1 and k not in palette:
        path.append(k);k=parents[k]
    _need(k!=-1,"UNSKINNED_OR_EMPTY_GEOMETRY_HOLD")
    animated={ch.get("target",{}).get("node") for clip in d.get("animations",())
              for ch in clip.get("channels",())}
    _need(not any(i in animated or d["nodes"][i].get("extensions") for i in path),
          "RIGID_HOST_LOCAL_ANIMATION_OR_EXTENSION_HOLD")
    l=np.eye(4)
    for i in reversed(path):l=l@local[i]
    h=palette.index(k)
    return h,_proper_gauge_v8(np.linalg.solve(ib[h],l)),path


def _review_actor_mesh_scope_v8(d,mesh_nodes,parents,review):
    """Only explicit reviewed scene geometry exclusions; never drop hosted parts."""
    if review is None:return mesh_nodes,None
    _need(type(review) is dict and set(review)=={"included_mesh_nodes","excluded_scene_mesh_nodes","evidence_sha256"}
        and _sha(review["evidence_sha256"]),"ACTOR_SCOPE_REVIEW_DOMAIN")
    included=review["included_mesh_nodes"];excluded=review["excluded_scene_mesh_nodes"]
    _need(type(included) is list and type(excluded) is list and included and excluded
        and all(type(k) is int for k in included+excluded)
        and len(set(included+excluded))==len(included+excluded)
        and set(included+excluded)==set(mesh_nodes),"ACTOR_SCOPE_PARTITION_HOLD")
    nodes=d["nodes"];palette={j for skin in d.get("skins",()) for j in skin["joints"]}
    records=[]
    for k in sorted(excluded):
        path=[];p=k
        while p!=-1:
            path.append(p);p=parents[p]
        _need("skin" not in nodes[k] and not palette.intersection(path)
            and not any(k in _ancestor_path_v8(v,parents) for v in included),
            "ACTOR_SCOPE_EXCLUDED_HOSTED_OR_ANCESTOR_HOLD")
        records.append(dict(node=k,mesh=nodes[k]["mesh"],ancestor_path=path,
            primitives=[dict(primitive=i,attributes=dict(q["attributes"]),
                indices=q.get("indices"),material=q.get("material",-1),
                targets=q.get("targets",[])) for i,q in enumerate(d["meshes"][nodes[k]["mesh"]]["primitives"])]))
    return sorted(included),dict(policy="REVIEWED_NON_ACTOR_SCENE_GEOMETRY_V8",
        evidence_sha256=review["evidence_sha256"],included_mesh_nodes=sorted(included),
        excluded_scene_mesh_nodes=sorted(excluded),excluded_source_records=records)


def _ancestor_path_v8(k,parents):
    path=[]
    while k!=-1:
        path.append(k);k=parents[k]
    return path


def _zero_default_morph_record_v8(g,node,mesh,prim,x,max_vertices,enabled):
    targets=prim.get("targets",())
    if not targets:return None
    _need(enabled,"PRIMITIVE_OR_MORPH_HOLD")
    weights=node.get("weights",mesh.get("weights",[0.]*len(targets)))
    _need(len(weights)==len(targets) and all(type(w) in (int,float) and w==0 for w in weights),
          "ACTIVE_MORPH_HOLD")
    records=[]
    for target in targets:
        _need(type(target) is dict and target and set(target)<={"POSITION","NORMAL","TANGENT"},
              "MORPH_TARGET_DOMAIN")
        channels={}
        for kind,idx in sorted(target.items()):
            a=_checked_accessor(g,idx,max_vertices)
            _need(a.dtype==np.float32 and a.shape==x.shape,"MORPH_TARGET_DOMAIN")
            channels[kind]=dict(accessor=idx,array_sha256=array_digest_v1(a))
        records.append(channels)
    return dict(default_weights=list(weights),targets=records,
        policy="ZERO_DEFAULT_BASE_ONLY_V8",nonzero_morph_replay_qualified=False)


def read_native_source_scene_v8(source,*,source_sha256,dependencies,manifest_sha256,
        actor_key,family_key,split,rights_review_sha256,scene_index,max_bytes=512*1024**2,
        max_vertices=262144,max_faces=524288,bind_world_review=None,
        actor_scope_review=None,allow_zero_default_morphs=False,normalize_reference_gauge=False,
        rigid_palette_review=None,dynamic_rigid_node_candidate=False,material_workflow_candidate=False,
        preserve_shared_accessor_rows=False):
    """Produce exact raw bind/scene/CSR/corner candidates from source bytes.

    glTF RH Y-up metres; raw mesh-local coordinates are the common skin input
    gauge, not node default-world vertices. Connected source palettes can
    share a verified common gauge; static rigid descendants use exact host
    actions. Independent default/reference/pose replay still required.
    Disconnected gauges require an explicit independent common bind-world
    review for every source palette joint. No synthetic root or silent
    identity alignment. Inconsistent gauges/unsupported geometry HOLD.
    """
    _need(all(_sha(x) for x in (manifest_sha256,source_sha256,rights_review_sha256))
          and all(type(x) is str and x for x in (actor_key,family_key))
          and split in ("TRAIN","VAL","UNSEEN_TEST")
          and type(max_vertices) is int and 3<=max_vertices<=262144
          and type(max_faces) is int and 1<=max_faces<=524288,"IDENTITY_OR_BUDGET")
    with pinned_native_gltf_snapshot_v8(source,source_sha256=source_sha256,dependencies=dependencies,max_bytes=max_bytes) as (p,d):
        _need(type(material_workflow_candidate) is bool,"MATERIAL_WORKFLOW_PROFILE_DOMAIN")
        _need(type(preserve_shared_accessor_rows) is bool,"SHARED_ACCESSOR_PROFILE_DOMAIN")
        if preserve_shared_accessor_rows:
            _need(bind_world_review is None and actor_scope_review is None
                  and not normalize_reference_gauge and rigid_palette_review is None
                  and not dynamic_rigid_node_candidate and not material_workflow_candidate,
                  "SHARED_ACCESSOR_PROFILE_COMBINATION_HOLD")
            from .native_source_shared_rows_v1 import claim_shared_source_rows_v1
        material_review=None
        if d.get("extensionsRequired") and material_workflow_candidate:
            _need(not normalize_reference_gauge,"MATERIAL_WORKFLOW_CANDIDATE_ONLY")
            from .native_material_workflow_candidate_v1 import validate_required_material_candidate_v1
            material_review=validate_required_material_candidate_v1(d)
        else:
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
        _need(mesh_nodes,"UNSKINNED_OR_EMPTY_GEOMETRY_HOLD")
        if preserve_shared_accessor_rows:
            _need(all("skin" in nodes[i] for i in mesh_nodes),"SHARED_ACCESSOR_RIGID_NODE_HOLD")
        _need(type(allow_zero_default_morphs) is bool and type(normalize_reference_gauge) is bool,"SOURCE_PROFILE_DOMAIN")
        _need(rigid_palette_review is None or normalize_reference_gauge,"PALETTE_REVIEW_REQUIRES_GAUGE")
        _need(type(dynamic_rigid_node_candidate) is bool and not (dynamic_rigid_node_candidate and normalize_reference_gauge),"DYNAMIC_RIGID_NODE_CANDIDATE_ONLY")
        mesh_nodes,scope_record=_review_actor_mesh_scope_v8(d,mesh_nodes,parents,actor_scope_review)
        palette,ib,source_skins,gauges=_join_native_palettes_v8(g,d,nodes,mesh_nodes,active,
            bind_world_review=bind_world_review)
        dynamic_plan=None
        if dynamic_rigid_node_candidate:
            from .native_rigid_node_chart_v1 import plan_native_rigid_node_charts_v1
            rigid_nodes=[i for i in mesh_nodes if "skin" not in nodes[i]]
            _need(bool(rigid_nodes),"DYNAMIC_RIGID_NODE_EMPTY")
            dynamic_plan=plan_native_rigid_node_charts_v1(palette,ib,parents,local,rigid_nodes)
            _need(not any(nodes[k].get("extensions") for rec in dynamic_plan["records"].values()
                          for k in rec["path"]),"RIGID_NODE_EXTENSION_HOLD")
            palette=dynamic_plan["palette"].tolist();ib=dynamic_plan["inverse_bind"]
        j=len(palette);lookup={node:i for i,node in enumerate(palette)}
        expanded=bind_world_review is not None or len(source_skins)>1 or any("skin" not in nodes[i] for i in mesh_nodes)
        vs=[];raw_vs=[];primitive_gauges=[];fs=[];uvs=[];uv_known=[];mat=[];owner=[];rows=[];cols=[];values=[];records=[]
        nv=nf=0; shared_domains={}
        for i in mesh_nodes:
            node=nodes[i];mesh=d["meshes"][node["mesh"]];skin_id=node.get("skin")
            rigid_host=None;rigid_path=None
            if skin_id is None:
                if dynamic_plan is None:
                    rigid_host,c,rigid_path=_rigid_input_gauge_v8(d,i,parents,local,palette,ib)
                else:
                    rec=dynamic_plan["records"][i]
                    rigid_host,c,rigid_path=rec["palette_column"],rec["chart"],rec["path"]
            else:
                sp,_=source_skins[skin_id];c=gauges[skin_id]
                remap=np.asarray([lookup[k] for k in sp],np.int64)
            _need(not any(node.get("weights",mesh.get("weights",()))),"ACTIVE_MORPH_HOLD")
            _need(not node.get("extensions"),"MESH_NODE_EXTENSION_HOLD")
            for pi,prim in enumerate(mesh["primitives"]):
                attrs=prim["attributes"]
                _need(prim.get("mode",4)==4 and not prim.get("extensions"),"PRIMITIVE_OR_MORPH_HOLD")
                x=_checked_accessor(g,attrs["POSITION"],max_vertices)
                morph_record=_zero_default_morph_record_v8(g,node,mesh,prim,x,max_vertices,allow_zero_default_morphs)
                vertex_start,allocate=nv,True
                if preserve_shared_accessor_rows:
                    vertex_start,allocate=claim_shared_source_rows_v1(shared_domains,
                        node=i,mesh=node["mesh"],skin=skin_id,primitive=prim,count=len(x),next_row=nv)
                _need(x.dtype==np.float32 and x.shape[1]==3 and
                      nv+(len(x) if allocate else 0)<=max_vertices,"POSITION_DOMAIN")
                f=(_checked_accessor(g,prim["indices"],max_faces*3).reshape(-1) if "indices" in prim
                   else np.arange(len(x),dtype=np.int64))
                _need(f.dtype.kind in "iu" and len(f)%3==0 and len(f)>0 and np.all(f<len(x))
                    and np.all(f>=0) and nf+len(f)//3<=max_faces,"FACE_DOMAIN")
                f=f.astype(np.int64).reshape(-1,3)
                _need(np.all(f[:,0]!=f[:,1]) and np.all(f[:,0]!=f[:,2]) and np.all(f[:,1]!=f[:,2]),"FACE_DEGENERATE")
                if allocate:
                    sets=sorted(int(k.split("_")[1]) for k in attrs if k.startswith("JOINTS_"))
                    if rigid_host is not None:
                        _need(not sets and not any(k.startswith("WEIGHTS_") for k in attrs),"RIGID_SKIN_ATTRIBUTE_AMBIGUITY")
                        rows.append(np.arange(nv,nv+len(x)));cols.append(np.full(len(x),rigid_host,np.int64))
                        values.append(np.ones(len(x),np.float64))
                    else:
                        _need(sets and sets==list(range(len(sets))) and len(sets)<=8
                            and {"WEIGHTS_"+str(k) for k in sets}=={k for k in attrs if k.startswith("WEIGHTS_")},"SKIN_SETS")
                        for k in sets:
                            ix=_checked_accessor(g,attrs["JOINTS_"+str(k)],max_vertices)
                            w=_checked_accessor(g,attrs["WEIGHTS_"+str(k)],max_vertices)
                            _need(ix.shape==w.shape==(len(x),4) and ix.dtype.kind in "iu" and np.all(ix<len(remap))
                                and np.all(ix>=0) and w.dtype.kind=="f" and np.all(w>=0),"WEIGHT_DOMAIN")
                            a,b=np.where(w>0);rows.append(a+nv);cols.append(remap[ix[a,b]]);values.append(w[a,b].astype(np.float64))
                # UV is kept in glTF convention. Blender V-flip and owner-local
                # material slots need a separately checked render adapter.
                uv=np.zeros((len(f),3,2),np.float32);valid=np.zeros(len(f),bool)
                if "TEXCOORD_0" in attrs:
                    q=_checked_accessor(g,attrs["TEXCOORD_0"],max_vertices)
                    _need(q.shape==(len(x),2),"UV_DOMAIN")
                    uv=q[f].copy();valid[:]=True
                material=prim.get("material",-1)
                _need(type(material) is int and -1<=material<len(d.get("materials",())),"MATERIAL_ADDRESS")
                records.append(dict(node=i,mesh=node["mesh"],primitive=pi,skin=skin_id,vertex_start=vertex_start,
                    vertex_count=len(x),face_start=nf,face_count=len(f),material=material,attributes=dict(attrs)))
                if morph_record is not None:records[-1]["morph_base_profile"]=morph_record
                if expanded:
                    if allocate:raw_vs.append(x.copy())
                    primitive_gauges.append(c.copy())
                    transformed=x.astype(np.float64)@c[:3,:3].T+c[:3,3]
                    if dynamic_plan is None:
                        y=transformed.astype(np.float32)
                        _need(np.isfinite(y).all() and np.max(abs(y.astype(np.float64)-transformed),initial=0)<=1e-6,
                              "COMMON_GAUGE_FP32_CAST_HOLD")
                    else:
                        y=transformed
                        _need(np.isfinite(y).all(),"DYNAMIC_RIGID_NODE_FP64_DOMAIN")
                    records[-1].update(source_to_common_gauge=c.tolist(),
                        rigid_host_node=None if rigid_host is None else palette[rigid_host],
                        rigid_local_path=rigid_path)
                    if dynamic_plan is not None and rigid_host is not None:
                        rec=dynamic_plan["records"][i]
                        records[-1].update(rigid_host_node=rec["source_host"],rigid_action_node=i,
                            derived_inverse_bind=rec["derived_inverse_bind"])
                else:y=x
                if allocate:vs.append(y)
                fs.append(f+vertex_start);uvs.append(uv);uv_known.append(valid)
                owner.append(np.full(len(f),len(records)-1,np.int64));mat.append(np.full(len(f),material,np.int64))
                if allocate:nv+=len(x)
                nf+=len(f)
        x=np.concatenate(vs);f=np.concatenate(fs)
        if preserve_shared_accessor_rows:
            _need(np.array_equal(np.unique(f),np.arange(nv)),"SHARED_ACCESSOR_UNUSED_VERTEX_HOLD")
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
        if expanded:
            arrays.update(raw_primitive_vertices=np.concatenate(raw_vs),
                          primitive_source_to_common=np.stack(primitive_gauges))
        ident=dict(schema=SCHEMA,source_asset_sha256=source_sha256,dependencies=dict(dependencies),
            manifest_sha256=manifest_sha256,actor_key=actor_key,family_key=family_key,split=split,
            rights_review_sha256=rights_review_sha256,scene_index=scene_index,
            source_units="GLTF_METRES",source_axes="RH_Y_UP",
            skin_input_gauge=("VERIFIED_CONNECTED_PALETTES_AND_STATIC_RIGID_HOST_LBS_V1" if expanded
                              else "COMMON_RAW_MESH_LOCAL_LBS"),
            primitive_records=records,materials=d.get("materials",[]),textures=d.get("textures",[]),
            images=d.get("images",[]),arrays={k:array_digest_v1(v) for k,v in arrays.items()})
        if preserve_shared_accessor_rows:
            ident["shared_accessor_row_policy"]="EXACT_SAME_NODE_ATTRIBUTE_AND_MORPH_ACCESSORS_V1"
        if scope_record is not None:ident["actor_scope_review"]=scope_record
        if any("morph_base_profile" in r for r in records):
            ident["morph_base_policy"]="ZERO_DEFAULT_BASE_ONLY_V8"
            ident["morph_animation_channels"]=[dict(clip_index=i,channel_index=k,channel=ch,
                sampler=clip["samplers"][ch["sampler"]]) for i,clip in enumerate(d.get("animations",()))
                for k,ch in enumerate(clip.get("channels",())) if ch.get("target",{}).get("path")=="weights"]
        if expanded:
            ident["source_skin_palettes"]=[dict(skin=sid,joints=list(pal),inverse_bind=raw.tolist(),
                   source_to_common_gauge=gauges[sid].tolist()) for sid,(pal,raw) in sorted(source_skins.items())]
        if bind_world_review is not None:
            ident["skin_input_gauge"]="INDEPENDENT_COMMON_BIND_WORLD_LBS_V8"
            ident["common_bind_world_review"]=dict(
                evidence_sha256=bind_world_review["evidence_sha256"],
                node_ids=list(bind_world_review["node_ids"]),
                bind_world_sha256=array_digest_v1(np.asarray(bind_world_review["bind_world"],dtype=np.float64)),
                policy="B_J_I_SJ_EQUALS_C_S_ALL_JOINTS")
        if material_review is not None:
            ident["material_workflow_candidate"]=material_review
        if dynamic_plan is not None:
            ident["skin_input_gauge"]="NATIVE_OBJECT_ACTION_CHART_DIAGNOSTIC_V1"
            ident["dynamic_rigid_node_chart_candidate"]=dict(
                policy="EXACT_SOURCE_NODE_ACTION_FP64_DIAGNOSTIC_ONLY",
                records=[dict(node=int(k),source_host=v["source_host"],path=v["path"],
                    palette_column=v["palette_column"],chart=v["chart"].tolist(),
                    derived_inverse_bind=v["derived_inverse_bind"],anatomical_bind_qualified=False)
                    for k,v in sorted(dynamic_plan["records"].items())],
                source_graph_preserved=True,teacher_admission=False)
        result=dict(identity=ident,candidate_sha256=digest_json(ident),arrays=arrays,
            source_rights_qualified=False,family_split_approved=False,default_pose_independently_replayed=False,
            teacher_admission=False,unsupported_vertices=int((~support).sum()))
        if normalize_reference_gauge:
            from .native_source_gauge_v8 import normalize_native_reference_gauge_v8
            result=normalize_native_reference_gauge_v8(result,rigid_palette_review=rigid_palette_review)
        return result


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


def _prepare_native_source_payload_v8(candidate,*,axis_nodes,
        carrier_layer_ids,carrier_component_ids,carrier_layer_namespace_sha256,
        sample_face_ids,sample_barycentric,sample_mask):
    """Sequence-independent native witness and skin, on explicit addresses.

    Shared by the raw teacher and native reference structural bootstrap.
    FP32 conversion retains the original FP64 CSR evidence. No admission.
    """
    import torch
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    from .native_mechanical_teacher_binding_v1 import verify_native_skin_palette_v1
    a=candidate["arrays"];ident=candidate["identity"]
    _need(ident["schema"]==SCHEMA and candidate["candidate_sha256"]==digest_json(ident)
        and ident["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
        and candidate["teacher_admission"] is False,"CANDIDATE_DRIFT")
    _need("dynamic_rigid_node_chart_candidate" not in ident,"DYNAMIC_RIGID_NODE_TEACHER_HOLD")
    _need("shared_accessor_row_policy" not in ident,"SHARED_ACCESSOR_TEACHER_ADDRESS_REVIEW_HOLD")
    _need("material_workflow_candidate" not in ident,"MATERIAL_WORKFLOW_TEACHER_HOLD")
    n=len(a["bind_vertices"]);m=len(a["faces"]);pal=a["palette_node_ids"].tolist();j=len(pal)
    axis_nodes=list(axis_nodes)
    _need(len(axis_nodes)==j and set(axis_nodes)==set(pal)
        and all(type(k) is int for k in axis_nodes) and a["support"].all(),"TEACHER_PALETTE_SUPPORT_HOLD")
    from .native_palette_graph_v8 import project_native_palette_graph_v8
    graph=project_native_palette_graph_v8(a["parent_ids"],a["palette_node_ids"],axis_nodes)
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
    perm=torch.tensor(graph["palette_to_axis"],dtype=torch.long)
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
    return dict(witness=witness,skin=dense,graph=graph,sample_mask=torch.from_numpy(mask.copy()),
        source_candidate_sha256=candidate["candidate_sha256"],
        raw_csr_weights_sha256=array_digest_v1(a["weights"]),
        fp32_csr_weights_sha256=array_digest_v1(w),max_fp32_cast_abs_error=err,
        mechanics_inputs=dict(source_palette=pal,axis_nodes=axis_nodes,
            source_parent_nodes=graph["source_parent_nodes"],indptr=ip,columns=cols,weights=weight),
        inverse_bind_axis=a["inverse_bind"][[pal.index(k) for k in axis_nodes]].copy())


def _finish_native_source_teacher_v8(payload,*,sequence,axis_config,source_key):
    """Internal shared finalizer; public paths derive payload from raw bytes."""
    from models.axis.rig_program_model_v6 import RigTokenKindV6
    from models.rss_vnext.native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    sequence.validate(axis_config)
    _need(sequence.kind_ids.device.type=="cpu" and sequence.kind_ids.shape[0]==1
        and type(source_key) is str and source_key,"TEACHER_CPU_OR_KEY")
    graph=payload["graph"];axis_nodes=graph["axis_nodes"]
    joint_rows=sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)
    _need(sequence.pointer_a[0,joint_rows].tolist()==graph["axis_parents"],
          "TEACHER_NATIVE_PARENT_REPLAY_HOLD")
    teacher=SourceNativeR3SkinFieldTeacherV1(payload["witness"],payload["skin"],source_key,
        axis_teacher_sequence_sha256_v6(sequence),digest_json(axis_nodes),payload["sample_mask"])
    receipt=dict(schema="BUSTED.RawNativeTeacherCandidate.v8",
        source_candidate_sha256=payload["source_candidate_sha256"],
        teacher_sha256=teacher.receipt_sha256(),
        raw_csr_weights_sha256=payload["raw_csr_weights_sha256"],
        fp32_csr_weights_sha256=payload["fp32_csr_weights_sha256"],
        max_fp32_cast_abs_error=payload["max_fp32_cast_abs_error"],
        source_palette=graph["source_palette"],axis_nodes=axis_nodes,
        source_parent_nodes=graph["source_parent_nodes"],source_review_required=True)
    return dict(teacher=teacher,receipt=receipt,candidate_sha256=digest_json(receipt),
        mechanics_inputs=payload["mechanics_inputs"],inverse_bind_axis=payload["inverse_bind_axis"],
        teacher_admission=False)


def prepare_native_source_teacher_v8(candidate,*,sequence,axis_config,axis_nodes,source_key,
        carrier_layer_ids,carrier_component_ids,carrier_layer_namespace_sha256,
        sample_face_ids,sample_barycentric,sample_mask):
    """Original raw teacher API, with the same receipt ABI and shared payload."""
    payload=_prepare_native_source_payload_v8(candidate,axis_nodes=axis_nodes,
        carrier_layer_ids=carrier_layer_ids,carrier_component_ids=carrier_component_ids,
        carrier_layer_namespace_sha256=carrier_layer_namespace_sha256,
        sample_face_ids=sample_face_ids,sample_barycentric=sample_barycentric,sample_mask=sample_mask)
    return _finish_native_source_teacher_v8(payload,sequence=sequence,axis_config=axis_config,
        source_key=source_key)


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
    if "common_bind_world_review" in ident:
        expected.update(common_bind_world_review=ident["common_bind_world_review"],
            common_bind_world_independently_verified=True,
            common_bind_world_source_candidate_sha256=candidate["candidate_sha256"])
    if "reference_coordinate_gauge" in ident:
        expected.update(reference_coordinate_gauge=ident["reference_coordinate_gauge"],
            reference_coordinate_gauge_independently_verified=True,
            reference_coordinate_gauge_source_candidate_sha256=candidate["candidate_sha256"])
    if "blender_source_evidence" in ident:
        expected.update(blender_source_evidence=ident["blender_source_evidence"],
            blender_source_evidence_independently_verified=True,
            blender_source_candidate_sha256=candidate["candidate_sha256"])
    if "actor_scope_review" in ident:
        expected.update(actor_scope_review=ident["actor_scope_review"],
            actor_scope_independently_verified=True,
            actor_scope_source_candidate_sha256=candidate["candidate_sha256"])
    if "morph_base_policy" in ident:
        expected.update(morph_base_policy=ident["morph_base_policy"],
            morph_base_independently_verified=True,
            morph_base_source_candidate_sha256=candidate["candidate_sha256"])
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
    from .native_palette_graph_v8 import project_native_palette_graph_v8
    graph=project_native_palette_graph_v8(a["parent_ids"],a["palette_node_ids"],axis)
    parent_nodes=graph["source_parent_nodes"]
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


@contextmanager
def pinned_native_source_address_snapshot_v8(source, *, candidate, max_bytes):
    """F02 default-only tagged/control import inputs on the existing byte-pinned snapshot.

    This is a diagnostic producer, not the independent world join or F16.
    No caller-supplied node edits; authored/partial pose snapshots have separate policy.
    The explicit shared-accessor profile supports a single embedded GLB BIN.
    Shared mesh instances and partial actor scopes remain HOLD.
    """
    import json
    from .native_source_address_v8 import tag_scene, sha, URI
    i=candidate["identity"]; a=candidate["arrays"]
    _need(i.get("schema")==SCHEMA and candidate.get("candidate_sha256")==digest_json(i)
        and i["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
        and candidate.get("teacher_admission") is False,"ADDRESS_CANDIDATE_DRIFT")
    shared=i.get("shared_accessor_row_policy")=="EXACT_SAME_NODE_ATTRIBUTE_AND_MORPH_ACCESSORS_V1"
    suffix=Path(source).suffix.lower()
    _need(suffix==".gltf" or (shared and suffix==".glb"),"ADDRESS_GLTF_ONLY_HOLD")
    n=len(a["bind_vertices"])
    _need(np.array_equal(a["native_vertex_rows"],np.arange(n)),"ADDRESS_ROW_DOMAIN")
    with pinned_native_gltf_snapshot_v8(source,source_sha256=i["source_asset_sha256"],
            dependencies=i["dependencies"],max_bytes=max_bytes) as (src,doc):
        # The original scene and external dependency bytes remain untouched.
        if suffix==".glb":
            from .native_source_shared_rows_v1 import externalize_embedded_glb_buffer_v1,EMBEDDED_BUFFER_URI
            original,chunks=_json_and_chunks(src)
            _need(original==doc,"ADDRESS_GLB_JSON_DRIFT")
            doc,embedded=externalize_embedded_glb_buffer_v1(doc,chunks)
            embedded_path=src.parent/EMBEDDED_BUFFER_URI
            _need(not embedded_path.exists(),"ADDRESS_SNAPSHOT_COLLISION")
            used=sum(p.stat().st_size for p in src.parent.rglob("*") if p.is_file())
            _need(used+len(embedded)<=max_bytes,"ADDRESS_SNAPSHOT_BUDGET_HOLD")
            embedded_path.write_bytes(embedded)
        doc.pop("animations",None)
        tagged,blob=tag_scene(doc,i["primitive_records"],n,shared_accessor_rows=shared)
        control_path=src.parent/"busted_address_control_v8.gltf"
        tagged_path=src.parent/"busted_address_tagged_v8.gltf"
        row_path=src.parent/URI
        _need(not any(p.exists() for p in (control_path,tagged_path,row_path)),"ADDRESS_SNAPSHOT_COLLISION")
        cb=json.dumps(doc,indent=2,allow_nan=False).encode();tb=json.dumps(tagged,indent=2,allow_nan=False).encode()
        # Include original dependency bytes and all added snapshot bytes in the caller budget.
        used=sum(p.stat().st_size for p in src.parent.rglob("*") if p.is_file())
        _need(used+len(cb)+len(tb)+len(blob)<=max_bytes,"ADDRESS_SNAPSHOT_BUDGET_HOLD")
        control_path.write_bytes(cb);tagged_path.write_bytes(tb);row_path.write_bytes(blob)
        yield dict(control_path=control_path,tagged_path=tagged_path,
            source_candidate_sha256=candidate["candidate_sha256"],
            source_scene_sha256=i["source_asset_sha256"],
            control_snapshot_sha256=sha(cb),tagged_snapshot_sha256=sha(tb),
            row_buffer_sha256=sha(blob),reference_scope="DECLARED_DEFAULT_DIAGNOSTIC_ONLY",
            teacher_admission=False)


def bind_default_source_world_evidence_v8(source, *, candidate, evidence_paths,
        evidence_pins, max_bytes, max_evidence_bytes):
    """Reopen source bytes and measured V4/V5 default evidence; existing F01/F07 binder.

    Caller supplies externally pinned worker/evidence lineage; this function
    does not issue an independent review. Derived partial/animated snapshots
    are deliberately excluded. FP64 forest and Blender cross-check remain
    distinct. The returned evaluator digest pins their actual input identities.
    """
    import io,json,zipfile
    from .native_source_world_probe_v8 import evaluate_source_document
    from .native_source_world_join_v8 import audit_default_world_surface_v8
    _need(candidate["identity"]["source_axes"]=="RH_Y_UP","WORLD_SOURCE_AXIS_HOLD")
    names=("world_report","world_npz","address_report","address_npz")
    keys={"source_candidate_sha256","source_scene_sha256","control_snapshot_sha256",
        "tagged_snapshot_sha256","row_buffer_sha256","world_worker_sha256","address_worker_sha256",
        *[k+"_sha256" for k in names]}
    _need(set(evidence_paths)==set(names) and set(evidence_pins)==keys
        and all(_sha(v) for v in evidence_pins.values())
        and type(max_evidence_bytes) is int and 0<max_evidence_bytes<=2*1024**3,
        "WORLD_EVIDENCE_PIN_DOMAIN")
    here=Path(__file__).resolve().parent
    for key,name in (("world_worker_sha256","blender_source_world_probe_v8.py"),
                     ("address_worker_sha256","blender_source_address_probe_v8.py")):
        _need(sha256((here/name).read_bytes()).hexdigest()==evidence_pins[key],"WORLD_WORKER_DRIFT")
    with pinned_native_source_address_snapshot_v8(source,candidate=candidate,max_bytes=max_bytes) as snap:
        for k in ("source_candidate_sha256","source_scene_sha256","control_snapshot_sha256",
                  "tagged_snapshot_sha256","row_buffer_sha256"):
            _need(evidence_pins[k]==snap[k],"WORLD_SNAPSHOT_PIN_DRIFT")
        doc=json.loads(snap["control_path"].read_bytes())
        measured=evaluate_source_document(doc)
        remaining=max_evidence_bytes; blobs={}
        for k in names:
            data=_read(evidence_paths[k],evidence_pins[k+"_sha256"],remaining)
            remaining-=len(data);blobs[k]=data
        def arrays(key):
            nonlocal remaining
            data=blobs[key]
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                entries=z.infolist(); size=sum(e.file_size for e in entries)
                _need(size<=remaining and len({e.filename for e in entries})==len(entries)
                    and all(e.filename.endswith(".npy") and "/" not in e.filename for e in entries),
                    "WORLD_NPZ_BUDGET_HOLD")
                remaining-=size
            with np.load(io.BytesIO(data),allow_pickle=False) as z:
                return {k:z[k] for k in z.files}
        wr=json.loads(blobs["world_report"]);ar=json.loads(blobs["address_report"])
        _need(wr.get("evaluator")=="BLENDER_EMPTY_OBJECT_FOREST_RAW_GLTF_BASIS"
            and wr.get("blender_version")=="4.0.2" and wr.get("teacher_admission") is False
            and wr.get("importer_bone_frame_join") is False and wr.get("nodes")==len(measured["node_ids"])
            and ar.get("blender_version")=="4.0.2","WORLD_REPORT_POLICY_HOLD")
        audit,w,y=audit_default_world_surface_v8(candidate["arrays"],measured,
            arrays("world_npz"),ar,arrays("address_npz"))
    lineage=dict(schema="BUSTED.DefaultSourceWorldEvidence.v8",pins=dict(evidence_pins),
        fp64_evaluator_sha256=sha256((here/"native_source_world_probe_v8.py").read_bytes()).hexdigest(),
        join_sha256=sha256((here/"native_source_world_join_v8.py").read_bytes()).hexdigest(),
        surface_address_sha256=sha256((here/"native_source_address_v8.py").read_bytes()).hexdigest(),
        basis="BLENDER_Z_UP_TO_GLTF_Y_UP",state="DECLARED_DEFAULT")
    binding=bind_native_source_scene_v8(candidate,independent_default_world=w,
        independent_default_xyz=y,independent_evaluator_sha256=digest_json(lineage),tolerance=2e-5)
    return dict(binding=binding,lineage=lineage,audit=audit,teacher_admission=False,
        independent_review_required=True)
