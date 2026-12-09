"""F00/F02/F07/F09 Blender source -> existing native scene candidate ABI.

Supports the replayed single linear armature profile only. Retains native
polygon/loop addresses and raw groups. Armature object is a source scene
node, not an added deform joint. No glTF or source appearance claim.
"""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from .blender_effective_skin_v8 import effective_blender_skin_v8,_need,_matrix,_xyz
from .native_source_scene_v8 import SCHEMA,bind_native_source_scene_v8,_sha
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

def _read(path,pin,limit):
    with Path(path).open("rb") as stream:raw=stream.read(limit+1)
    _need(_sha(pin) and len(raw)<=limit and sha256(raw).hexdigest()==pin,"EVIDENCE_BYTE_DRIFT")
    return raw

def read_blender_native_scene_v8(source,*,source_sha256,manifest_sha256,
        actor_key,family_key,split,rights_review_sha256,rest_report_path,
        rest_npz_path,pose_report_path,pose_npz_path,evidence_pins,
        mesh_key,armature_key,source_extractor_sha256,max_bytes=512*1024**2):
    """Use independently extracted source bytes, not fabricated glTF conversion.

    External F00 review must verify the source->extractor->evidence lineage.
    The two numeric replay states are measured, not a full constraint proof.
    """
    import io
    _need(type(max_bytes) is int and 0<max_bytes<=2*1024**3 and
        all(_sha(v) for v in (source_sha256,manifest_sha256,rights_review_sha256,source_extractor_sha256))
        and split in ("TRAIN","VAL","UNSEEN_TEST") and all(type(k) is str and k for k in (actor_key,family_key))
        and Path(source).suffix.lower() in (".blend",".fbx"),"SOURCE_IDENTITY")
    _read(source,source_sha256,max_bytes)
    paths=dict(rest_report=rest_report_path,rest_npz=rest_npz_path,pose_report=pose_report_path,pose_npz=pose_npz_path)
    _need(type(evidence_pins) is dict and set(evidence_pins)==set(paths),"EVIDENCE_PINS")
    def load(name):
        raw=_read(paths[name],evidence_pins[name],max_bytes)
        if name.endswith("report"):return json.loads(raw)
        import zipfile
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            _need(sum(i.file_size for i in z.infolist())<=max_bytes,"EVIDENCE_EXPANSION_BUDGET")
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:return {k:a[k] for k in a.files}
    rr,ra,pr,pa=(load(k) for k in paths)
    effective=effective_blender_skin_v8(rest_report=rr,rest_arrays=ra,pose_report=pr,pose_arrays=pa,
        mesh_key=mesh_key,armature_key=armature_key)
    e=effective["arrays"];objects={o["key"]:o for o in rr["objects"]};po={o["key"]:o for o in pr["objects"]}
    m,a=objects[mesh_key],objects[armature_key];mp,ap=po[mesh_key],po[armature_key]
    # This profile is intentionally a one-mesh actor, not silent scene selection.
    _need(all(o["key"]==mesh_key or o["type"]!="MESH" for o in rr["objects"]),"MULTI_MESH_SCOPE_HOLD")
    _need(a.get("parent") is None and not a.get("constraints") and m.get("parent_type")!="BONE"
        and not m.get("constraints"),"OBJECT_PARENT_OR_CONSTRAINT_HOLD")
    _need(rr.get("axis")==pr.get("axis")=="BLENDER_Z_UP" and
        rr.get("unit_scale")==pr.get("unit_scale") and float(rr["unit_scale"])>0,"SOURCE_UNITS")
    aw,mw=_matrix(a["matrix_world"]),_matrix(m["matrix_world"])
    _need(np.allclose(np.linalg.solve(aw,mw),np.linalg.solve(_matrix(ap["matrix_world"]),_matrix(mp["matrix_world"])),
        atol=1e-8,rtol=0),"MESH_ARMATURE_GAUGE_DRIFT")
    names=effective["bone_names"];bones=a["bones"];j=len(names)
    n=len(e["bind_local_xyz"]);f=len(e["faces"])
    _need(0<j<=4096 and 3<=n<=262144 and 1<=f<=524288,"SOURCE_CAPACITY")
    by={name:i+1 for i,name in enumerate(names)};pal=np.arange(1,j+1,dtype=np.int64)
    parents=np.array([-1]+[0 if b["parent"] is None else by[b["parent"]] for b in bones],np.int64)
    rest=np.concatenate([aw[None],aw[None]@_matrix([b["rest_matrix"] for b in bones])])
    local=rest.copy()
    for i in range(1,j+1):local[i]=np.linalg.solve(rest[parents[i]],rest[i])
    rest_pose={b["name"]:b["matrix"] for b in a["pose_bones"]}
    default=np.concatenate([aw[None],aw[None]@_matrix([rest_pose[k] for k in names])])
    _need(np.max(abs(rest-default))<=1e-8,"REST_POSE_WORLD_DRIFT")
    source_xyz=_xyz(mw,e["bind_local_xyz"]);x=source_xyz.astype(np.float32)
    _need(np.max(abs(x.astype(np.float64)-source_xyz))<=1e-6,"BIND_FP32_CAST_HOLD")
    uv=np.asarray(ra[mesh_key+"_triangle_uv"])
    _need(uv.shape==(f,3,2) and np.isfinite(uv).all(),"UV_DOMAIN")
    arrays=dict(bind_vertices=x,faces=e["faces"].astype(np.int64),corner_ids=np.arange(f*3,dtype=np.int64).reshape(f,3),
        native_vertex_rows=np.arange(n,dtype=np.int64),native_face_ids=np.arange(f,dtype=np.int64),
        primitive_owner=np.zeros(f,np.int64),source_polygon_ids=e["source_polygon_ids"],
        source_loop_ids=e["source_loop_ids"],triangle_uv_blender=uv,
        source_local=local,default_world_raw=rest,inverse_bind=np.linalg.inv(rest[1:]),
        palette_node_ids=pal,parent_ids=parents,indptr=e["effective_indptr"],
        columns=e["effective_joint_indices"],weights=e["effective_weights"],support=np.ones(n,bool),
        raw_group_indptr=e["raw_group_indptr"],raw_group_indices=e["raw_group_indices"],
        raw_group_weights=e["raw_group_weights"],raw_deform_sums=e["raw_deform_sums"],
        source_mesh_local_xyz=e["bind_local_xyz"])
    provenance=dict(extractor_sha256=source_extractor_sha256,evidence_pins=dict(evidence_pins),
        mesh_key=mesh_key,armature_key=armature_key,bone_names=names,group_names=effective["group_names"],
        policy=effective["policy"],rest_replay=effective["rest_replay"],pose_replay=effective["pose_replay"],
        source_unit_scale=float(rr["unit_scale"]))
    ident=dict(schema=SCHEMA,source_format="BLENDER_INDEXED_LINEAR_ARMATURE_V8",source_asset_sha256=source_sha256,
        dependencies={},manifest_sha256=manifest_sha256,actor_key=actor_key,family_key=family_key,split=split,
        rights_review_sha256=rights_review_sha256,scene_index=0,source_units="BLENDER_SOURCE_UNITS",
        source_axes="RH_Z_UP",skin_input_gauge="BLENDER_REST_WORLD_EFFECTIVE_LBS_V8",
        primitive_records=[dict(node=0,mesh=0,primitive=0,vertex_start=0,vertex_count=n,face_start=0,face_count=f)],
        blender_source_evidence=provenance,arrays={k:array_digest_v1(v) for k,v in arrays.items()})
    candidate=dict(identity=ident,candidate_sha256=digest_json(ident),arrays=arrays,source_rights_qualified=False,
        family_split_approved=False,default_pose_independently_replayed=False,teacher_admission=False,unsupported_vertices=0)
    scene_binding=bind_native_source_scene_v8(candidate,independent_default_world=default,
        independent_default_xyz=ra[mesh_key+"_evaluated_world_xyz"],independent_evaluator_sha256=source_extractor_sha256)
    return dict(raw_candidate=candidate,scene_binding=scene_binding,teacher_admission=False)
