"""Materialize native face-addressed SLR and skin targets in the model frame.

Reuse native replay as the source evidence authority. Never infer AXIS joint
order from numeric node IDs, manufacture missing skin, or promote unknown SLR.
The output is a numeric candidate archive, not an independent admission.
"""
import json
from pathlib import Path
import numpy as np
from .native_teacher_replay_v3 import replay,sha,need,load
from .native_rig_teacher_materialization_v1 import display_frame_candidate_v1


def build_native_surface_targets_v1(actor,*,max_dense_skin_pairs=32_000_000):
    actor=Path(actor).resolve()
    evidence,report=replay(actor)
    r=json.loads((actor/"RECEIPT.json").read_text())
    need(sha(actor/"CAMERAS.json")==r["files"].get("CAMERAS.json"),
         "NATIVE_TARGET_CAMERA_HASH")
    g,s=load(actor/"NATIVE_GEOMETRY.npz"),load(actor/"NATIVE_SKIN.npz")
    v,f,ids=(g[k] for k in ("vertices_reference_yup","triangles","native_face_ids"))
    selected=np.isin(ids,g["selected_face_ids"])
    sf=f[selected]
    frame=display_frame_candidate_v1(v,sf,json.loads((actor/"CAMERAS.json").read_text()))
    transform=np.asarray(frame["canonical_from_reference_yup"])
    used,inv=np.unique(sf,return_inverse=True)
    xyz=(v[used]@transform[:3,:3].T+transform[:3,3]).astype(np.float32)
    faces=inv.reshape(-1,3).astype(np.int64)
    face_ids=ids[selected]
    lookup={int(x):i for i,x in enumerate(face_ids)}
    sample_faces=np.array([lookup[int(x)] for x in evidence["sample_native_face"]],np.int64)
    b=evidence["sample_barycentric"].astype(np.float32)
    sample_xyz=(xyz[faces[sample_faces]]*b[:,:,None]).sum(1)
    want=evidence["sample_xyz_reference_yup"]@transform[:3,:3].T+transform[:3,3]
    error=float(np.abs(sample_xyz-want).max())
    need(error<=2e-6,"NATIVE_TARGET_CANONICAL_SAMPLE_DRIFT")
    layer=g["slr_candidate"][selected].astype(np.int64)
    need(np.isin(layer,[-1,0,1,2,3]).all(),"NATIVE_TARGET_SLR_NAMESPACE")
    component=g["indexed_component"][selected].astype(np.int64)
    need((component>=0).all(),"NATIVE_TARGET_COMPONENT_ADDRESS")
    arrays=dict(vertices=xyz,faces=faces,native_vertex_rows=used.astype(np.int64),
        native_face_ids=face_ids.astype(np.int64),face_layer_ids=layer,
        face_component_ids=component,sample_face_ids=sample_faces,
        sample_barycentric=b,sample_xyz=sample_xyz,
        slr_numeric_known=layer[sample_faces]>=0,
        skin_numeric_known=evidence["sample_skin_known"],
        sample_skin_indptr=evidence["sample_skin_indptr"],
        sample_skin_native_node=evidence["sample_skin_native_node"],
        sample_skin_weight=evidence["sample_skin_weight"].astype(np.float32),
        trainer_mask=np.zeros(len(b),bool))
    # Preserve source palette separately; it is NOT the teacher AXIS order.
    addresses=json.loads((actor/"ADDRESS_TABLE.json").read_text())
    palettes=[s[a["prefix"]+"_palette_native_nodes"] for a in addresses if a.get("skin") not in (None,-1)]
    palette=np.unique(np.concatenate(palettes)).astype(np.int64) if palettes else np.empty(0,np.int64)
    arrays["native_palette_nodes"]=palette
    need(type(max_dense_skin_pairs) is int and max_dense_skin_pairs>0,
         "NATIVE_TARGET_SKIN_BUDGET")
    state="NO_NATIVE_PALETTE"
    if len(palette):
        if len(used)*len(palette)>max_dense_skin_pairs:
            state="DENSE_SKIN_RESOURCE_HOLD"
        else:
            dense=np.zeros((len(used),len(palette)),np.float64)
            local=np.full(len(v),-1,np.int64);local[used]=np.arange(len(used))
            for a in addresses:
                if a.get("skin") in (None,-1):continue
                start=a["vertex_start"];count=a["vertex_count"]
                rows=local[start:start+count];keep=rows>=0
                j=s[a["prefix"]+"_joint_native_nodes"][keep]
                w=s[a["prefix"]+"_weight_normalized"][keep]
                rr=np.broadcast_to(rows[keep,None],w.shape);pos=w>0
                jj=np.searchsorted(palette,j[pos])
                need((jj<len(palette)).all() and np.array_equal(palette[jj],j[pos]),
                     "NATIVE_TARGET_PALETTE_DRIFT")
                np.add.at(dense,(rr[pos],jj),w[pos])
            known=np.isclose(dense.sum(1),1.,atol=1e-6,rtol=0)
            arrays["native_vertex_skin_numeric_known"]=known
            # Check the known subset against exact source barycentric CSR.
            # Partial rows remain raw evidence, not a trainable dense teacher.
            out=sum(dense[faces[sample_faces,k]]*b[:,k,None] for k in range(3))
            ptr=evidence["sample_skin_indptr"];node=evidence["sample_skin_native_node"]
            weight=evidence["sample_skin_weight"]
            sample_known=evidence["sample_skin_known"]
            expected_known=(known[faces[sample_faces]] | (b==0)).all(1)
            need(np.array_equal(sample_known,expected_known),"NATIVE_TARGET_SKIN_SUPPORT_DRIFT")
            ref=np.zeros_like(out)
            np.add.at(ref,(np.repeat(np.arange(len(b)),np.diff(ptr)),np.searchsorted(palette,node)),weight)
            need(np.allclose(out[sample_known],ref[sample_known],atol=2e-6,rtol=0),
                 "NATIVE_TARGET_SKIN_REPLAY_DRIFT")
            arrays["native_skin_palette_order"]=dense.astype(np.float32)
            state=("NUMERIC_READY_AXIS_ORDER_HOLD" if known.all() else
                   "INCOMPLETE_VERTEX_SKIN_HOLD")
    return arrays,dict(schema="BUSTED.NativeSurfaceTeacherMaterialization.v1",
        source_asset_sha256=r["source_sha256"],native_receipt_sha256=report["native_receipt_sha256"],frame=frame,
        selected_faces=len(faces),selected_vertices=len(used),
        omitted_source_faces=int((~selected).sum()),samples=len(b),
        slr_known_samples=int(arrays["slr_numeric_known"].sum()),
        slr_unknown_samples=int((~arrays["slr_numeric_known"]).sum()),
        native_palette_size=len(palette),skin_state=state,
        sample_canonical_max_abs=error,source_replay_report=report,
        teacher_admission=False,model_batch_bound=False)


def materialize_native_surface_targets_v1(actor,output,**policy):
    import os
    import tempfile
    actor,output=Path(actor).resolve(),Path(output).resolve()
    need(os.environ.get("GITHUB_ACTIONS")!="true","NATIVE_TARGET_PRIVATE_WORKER_ONLY")
    need(not output.is_relative_to(actor) and not output.exists(),"NATIVE_TARGET_OUTPUT_PATH")
    arrays,report=build_native_surface_targets_v1(actor,**policy)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-teacher-",dir=output.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"NATIVE_SURFACE_TARGETS.npz",**arrays)
        report.update(targets_sha256=sha(stage/"NATIVE_SURFACE_TARGETS.npz"),
            operator_sha256=sha(__file__))
        (stage/"REPORT.json").write_text(json.dumps(report,indent=2,sort_keys=True))
        stage.rename(output)
    return report
