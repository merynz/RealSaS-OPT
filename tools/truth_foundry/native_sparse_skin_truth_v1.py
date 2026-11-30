"""Lossless sparse source skin representation for native evidence only.

All source influences survive, including duplicate-node accumulation. No
top-k, normalization, semantic qualification or model batch issuance.
"""
from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
from .native_teacher_replay_v3 import need,sha,load
from .first97_scope_factory_v1 import _atomic_json

def replay_sparse_skin_v1(g,s,addresses,b):
    palette=b["native_palette_nodes"];used=b["native_vertex_rows"]
    need(palette.ndim==1 and len(palette)>0 and np.all(np.diff(palette)>0)
         and used.ndim==1 and len(used)>0 and np.all(np.diff(used)>0)
         and used.min()>=0 and used.max()<len(g["vertices_reference_yup"]),
         "SPARSE_SKIN_ADDRESS")
    local=np.full(len(g["vertices_reference_yup"]),-1,np.int64)
    local[used]=np.arange(len(used))
    rs=[];cs=[];ws=[]
    for a in addresses:
        if a.get("skin") in (None,-1):continue
        prefix=a["prefix"];start=a["vertex_start"];count=a["vertex_count"]
        dest=local[start:start+count];keep=dest>=0
        j=s[prefix+"_joint_native_nodes"][keep]
        w=s[prefix+"_weight_normalized"][keep]
        need(j.shape==w.shape and np.isfinite(w).all() and (w>=0).all(),"SPARSE_SKIN_WEIGHT_DOMAIN")
        valid=w>0
        cols=np.searchsorted(palette,j[valid])
        need((cols<len(palette)).all() and np.array_equal(palette[cols],j[valid]),"SPARSE_SKIN_PALETTE")
        rs.append(np.broadcast_to(dest[keep,None],w.shape)[valid]);cs.append(cols);ws.append(w[valid].astype(np.float64))
    need(bool(rs),"SPARSE_SKIN_NO_SOURCE_ROWS")
    skin=coo_matrix((np.concatenate(ws),(np.concatenate(rs),np.concatenate(cs))),shape=(len(used),len(palette))).tocsr()
    skin.sum_duplicates();skin.sort_indices();skin.eliminate_zeros()
    sums=np.asarray(skin.sum(axis=1)).ravel()
    support=np.isclose(sums,1,atol=1e-6,rtol=0)
    need(np.all(support|(sums==0)),"SPARSE_SKIN_SIMPLEX")
    tri=b["faces"][b["sample_face_ids"]];bary=b["sample_barycentric"]
    sample_support=(support[tri]|(bary==0)).all(1)
    need(np.array_equal(sample_support,b["skin_numeric_known"]),"SPARSE_SKIN_SAMPLE_SUPPORT")
    predicted=sum((skin[tri[:,k]].multiply(bary[:,k,None]) for k in range(3))).tocsr()
    predicted=predicted.multiply(sample_support[:,None]).tocsr()
    predicted.eliminate_zeros()
    ptr=b["sample_skin_indptr"];node=b["sample_skin_native_node"];weight=b["sample_skin_weight"]
    need(ptr.shape==(len(tri)+1,) and ptr[0]==0 and ptr[-1]==len(node)==len(weight)
         and np.all(np.diff(ptr)>=0) and np.isfinite(weight).all() and (weight>=0).all(),
         "SPARSE_SKIN_SAMPLE_CSR")
    cols=np.searchsorted(palette,node)
    need((cols<len(palette)).all() and np.array_equal(palette[cols],node),"SPARSE_SKIN_SAMPLE_PALETTE")
    ref=csr_matrix((weight.astype(np.float64),cols,ptr),shape=predicted.shape)
    ref.sum_duplicates();ref.sort_indices()
    diff=(predicted-ref).tocoo()
    error=float(np.max(np.abs(diff.data))) if diff.nnz else 0.
    need(error<=2e-6,"SPARSE_SKIN_SAMPLE_REPLAY_DRIFT")
    arrays=dict(native_vertex_rows=used.copy(),native_palette_nodes=palette.copy(),
        vertex_skin_indptr=skin.indptr.astype(np.int64),vertex_skin_palette_column=skin.indices.astype(np.int64),
        vertex_skin_weight=skin.data.astype(np.float32),native_vertex_skin_numeric_known=support,
        sample_skin_numeric_known=sample_support)
    return arrays,dict(vertex_support=support,sample_support=sample_support,nnz=int(skin.nnz),
        dense_pairs=int(len(used)*len(palette)),max_sample_weight_error=error,
        supported_vertices=int(support.sum()),supported_samples=int(sample_support.sum()))

def materialize_sparse_skin_v1(native,surface,out):
    native,surface,out=map(lambda p:Path(p).resolve(),(native,surface,out))
    need(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (native,surface)),
         "SPARSE_SKIN_OUTPUT_OVERLAP")
    receipt=json.loads((native/"RECEIPT.json").read_text())
    for name in ("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json"):
        need(sha(native/name)==receipt["files"][name],"SPARSE_SKIN_NATIVE_HASH")
    report=json.loads((surface/"REPORT.json").read_text());archive=surface/"NATIVE_SURFACE_TARGETS.npz"
    need(report["native_receipt_sha256"]==sha(native/"RECEIPT.json")
         and report["source_asset_sha256"]==receipt["source_sha256"]
         and report["targets_sha256"]==sha(archive)
         and report["skin_state"]=="DENSE_SKIN_RESOURCE_HOLD"
         and report["teacher_admission"] is False and report["model_batch_bound"] is False,
         "SPARSE_SKIN_SOURCE_REPORT")
    arrays,stats=replay_sparse_skin_v1(load(native/"NATIVE_GEOMETRY.npz"),load(native/"NATIVE_SKIN.npz"),
        json.loads((native/"ADDRESS_TABLE.json").read_text()),load(archive))
    stats.pop("vertex_support");stats.pop("sample_support")
    import tempfile
    out.parent.mkdir(parents=True,exist_ok=True)
    need(not out.exists(),"SPARSE_SKIN_OUTPUT_EXISTS")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"NATIVE_SPARSE_SKIN.npz",**arrays)
        result=dict(schema="BUSTED.NativeSparseSkinTruth.v1",native_receipt_sha256=sha(native/"RECEIPT.json"),
            source_asset_sha256=receipt["source_sha256"],surface_report_sha256=sha(surface/"REPORT.json"),
            surface_targets_sha256=report["targets_sha256"],targets_sha256=sha(stage/"NATIVE_SPARSE_SKIN.npz"),
            operator_sha256=sha(__file__),**stats,teacher_admission=False,model_batch_bound=False)
        _atomic_json(stage/"REPORT.json",result);stage.rename(out)
    return result
