"""Derived positive-area indexed witness, never a rewrite of native truth.

Exclude invalid faces from the loss query graph, preserve face/vertex/sample
addresses, and do not turn incomplete geometry into complete SLR authority.
"""
from pathlib import Path
import json
import numpy as np
from .native_teacher_replay_v3 import need,sha,load
from .first97_scope_factory_v1 import _atomic_json
from .first97_qualification_worklist_v1 import surface_abi_preflight_v1

def derive_surface_view_v1(b):
    v,f=b["vertices"],b["faces"]
    tri=v[f]
    repeated=(f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0])
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)
    keep=~repeated&(area>1e-11)
    need(keep.any(),"SURFACE_VIEW_NO_POSITIVE_AREA")
    ids=b["sample_face_ids"]
    samples=keep[ids]
    need(samples.any(),"SURFACE_VIEW_NO_SAMPLES")
    face_rows=np.flatnonzero(keep);sample_rows=np.flatnonzero(samples)
    vertices,inverse=np.unique(f[keep],return_inverse=True)
    face_map=np.full(len(f),-1,np.int64);face_map[face_rows]=np.arange(len(face_rows))
    out=dict(vertices=v[vertices].copy(),faces=inverse.reshape(-1,3).astype(np.int64),
        native_vertex_rows=b["native_vertex_rows"][vertices],
        native_face_ids=b["native_face_ids"][keep],
        face_layer_ids=b["face_layer_ids"][keep],face_component_ids=b["face_component_ids"][keep],
        sample_face_ids=face_map[ids[samples]],sample_barycentric=b["sample_barycentric"][samples],
        sample_xyz=b["sample_xyz"][samples],slr_numeric_known=b["slr_numeric_known"][samples],
        trainer_mask=np.zeros(len(sample_rows),bool),
        source_vertex_rows=vertices,source_face_rows=face_rows,source_sample_rows=sample_rows)
    for k in ("native_vertex_skin_numeric_known","native_skin_palette_order"):
        if k in b:out[k]=b[k][vertices]
    if "native_palette_nodes" in b:out["native_palette_nodes"]=b["native_palette_nodes"].copy()
    if "skin_numeric_known" in b:out["skin_numeric_known"]=b["skin_numeric_known"][samples]
    # Native sample CSR is selected by original sample row, not recomputed.
    if "sample_skin_indptr" in b:
        ptr=b["sample_skin_indptr"]
        counts=np.diff(ptr)[sample_rows]
        selected=np.concatenate([np.arange(ptr[i],ptr[i+1],dtype=np.int64) for i in sample_rows])
        out.update(sample_skin_indptr=np.r_[0,np.cumsum(counts)],
            sample_skin_native_node=b["sample_skin_native_node"][selected],
            sample_skin_weight=b["sample_skin_weight"][selected])
    xyz=(out["vertices"][out["faces"][out["sample_face_ids"]]]*out["sample_barycentric"][:,:,None]).sum(1)
    need(np.allclose(xyz,out["sample_xyz"],atol=2e-6,rtol=0),"SURFACE_VIEW_SAMPLE_DRIFT")
    abi=surface_abi_preflight_v1(out)
    need(abi["geometry_witness_state"]=="NUMERIC_ABI_CANDIDATE","SURFACE_VIEW_ABI_HOLD")
    return out,dict(excluded_native_face_ids=b["native_face_ids"][~keep].tolist(),
        excluded_repeated_index_faces=int(repeated.sum()),excluded_area_faces=int((area<=1e-11).sum()),
        excluded_samples=int((~samples).sum()),excluded_vertices=len(v)-len(vertices),
        source_faces=len(f),retained_faces=len(face_rows),retained_samples=len(sample_rows),
        surface_abi=abi,complete_surface_authority=False,teacher_admission=False,model_batch_bound=False)

def materialize_surface_view_v1(surface,out):
    surface,out=map(lambda p:Path(p).resolve(),(surface,out))
    need(not out.is_relative_to(surface) and not surface.is_relative_to(out) and not out.exists(),
         "SURFACE_VIEW_OUTPUT")
    report=json.loads((surface/"REPORT.json").read_text());archive=surface/"NATIVE_SURFACE_TARGETS.npz"
    need(report["targets_sha256"]==sha(archive) and report["teacher_admission"] is False
         and report["model_batch_bound"] is False,"SURFACE_VIEW_SOURCE")
    arrays,result=derive_surface_view_v1(load(archive))
    import tempfile
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"SURFACE_WITNESS_VIEW.npz",**arrays)
        result.update(schema="BUSTED.NativeSurfaceWitnessView.v1",native_receipt_sha256=report["native_receipt_sha256"],
            source_asset_sha256=report["source_asset_sha256"],surface_report_sha256=sha(surface/"REPORT.json"),
            surface_targets_sha256=report["targets_sha256"],targets_sha256=sha(stage/"SURFACE_WITNESS_VIEW.npz"),
            operator_sha256=sha(__file__))
        _atomic_json(stage/"REPORT.json",result);stage.rename(out)
    return result
