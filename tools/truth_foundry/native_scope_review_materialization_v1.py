"""Apply explicitly trusted review decisions to measured sparse targets.

This operator is not a reviewer or a licence verifier. Independent review
registry rows must already exist. Never generate a positive decision from
numerical candidate counts. The input factory and replay files stay immutable.
The output is a loss-side materialized archive, not a product admission.
"""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import numpy as np
from .native_surface_scope_v4 import sha,load,need

SCHEMA="BUSTED.NativeScopeReviewDecision.v1"
REPORT_SCHEMA="BUSTED.ScopedFieldTeacherMaterialization.v1"
REVIEW_SCHEMA="RealSaS.RSSvNext.NativeScopeMaterializedInputs.v1"
ADMISSION="QUALIFIED_NATIVE_SCOPE_MATERIALIZED_INPUTS"
FIELDS=("query_xyz","scope_ids","scope_kind","query_rows","scope_rows","udf","sdf","sdf_mask","inventory_complete")


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def hex_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def apply_review_masks_v1(arrays,review,decision,unsigned_replay,signed_replay,*,diagnostic_only_scope_ids=()):
    """Keep UDF pairs; only downgrade unaccepted domain/sign/STOP labels.

    All scope addresses must be independently accepted as a geometric
    partition before this route can emit any trainer-shaped target.
    An unresolved partition needs a separate reviewed remeasurement.
    """
    need(set(arrays)==set(FIELDS),"SCOPE_REVIEW_ARRAY_FIELDS")
    a={k:np.asarray(v).copy() for k,v in arrays.items()}
    q,ids,k,qr,sr,u,s,sm=(a[n] for n in FIELDS[:-1])
    complete=a["inventory_complete"]
    need(q.dtype==np.float32 and q.ndim==2 and q.shape[1]==3 and len(q)>0
         and np.isfinite(q).all() and np.abs(q).max()<=1
         and ids.dtype==np.int64 and ids.ndim==1 and len(ids)>0
         and (ids>=0).all() and len(np.unique(ids))==len(ids)
         and k.dtype==np.int64 and k.shape==ids.shape and np.isin(k,[-1,0,1]).all()
         and qr.dtype==sr.dtype==np.int64 and qr.ndim==1 and len(qr)>0
         and qr.shape==sr.shape==u.shape==s.shape==sm.shape
         and qr.min()>=0 and qr.max()<len(q) and sr.min()>=0 and sr.max()<len(ids)
         and len(np.unique(np.stack((qr,sr),1),axis=0))==len(qr)
         and len(np.unique(sr))==len(ids)
         and u.dtype==s.dtype==np.float32 and sm.dtype==np.bool_
         and np.isfinite(u).all() and np.isfinite(s).all() and (u>=0).all()
         and (k[sr[sm]]==0).all() and np.allclose(np.abs(s[sm]),u[sm],atol=2e-6,rtol=2e-5)
         and complete.shape==() and complete.dtype==np.bool_,
         "SCOPE_REVIEW_ARRAY_DOMAIN")
    faces=review["native_face_ids"];owners=review["face_scope_ids"]
    need(isinstance(faces,list) and isinstance(owners,list)
         and len(faces)==len(owners)>0 and len(set(faces))==len(faces)
         and all(type(x) is int and x>=0 for x in faces)
         and all(type(x) is int for x in owners) and set(owners)==set(ids.tolist())
         and review["scope_ids"]==ids.tolist() and review["scope_kind"]==k.tolist()
         and review["inventory_complete"] is bool(complete),"SCOPE_REVIEW_PARTITION")
    need(decision.get("scope_partition_independently_verified") is True
         and decision.get("native_component_inventory_sha256")==digest(
            dict(native_face_ids=faces,face_scope_ids=owners,scope_ids=ids.tolist()))
         and type(decision.get("independently_complete_inventory")) is bool,
         "SCOPE_REVIEW_PARTITION_AUTHORITY")
    need(unsigned_replay.get("schema")=="BUSTED.NativeScopeUnsignedReplay.v1"
         and unsigned_replay.get("all_unsigned_pairs_replayed") is True
         and unsigned_replay.get("scope_count")==len(ids)
         and unsigned_replay.get("verified_scopes")==len(ids)
         and unsigned_replay.get("expected_query_pairs")==len(qr)
         and unsigned_replay.get("verified_query_pairs")==len(qr)
         and unsigned_replay.get("teacher_admission") is False,
         "SCOPE_REVIEW_UDF_REPLAY_REQUIRED")
    def row_index(rows):
        need(isinstance(rows,list) and all(isinstance(x,dict) and type(x.get("scope_id")) is int for x in rows),
             "SCOPE_REVIEW_ROW_DOMAIN")
        by={x["scope_id"]:x for x in rows}
        need(len(by)==len(rows),"SCOPE_REVIEW_DUPLICATE_SCOPE")
        return by
    accepted=row_index(decision.get("scope_decisions"))
    ud=row_index(unsigned_replay.get("rows"))
    need(set(accepted)==set(ud)==set(ids.tolist()),"SCOPE_REVIEW_EXACT_COVERAGE")
    signed=row_index(signed_replay.get("rows",[])) if signed_replay is not None else {}
    excluded=list(diagnostic_only_scope_ids)
    need(all(type(x) is int for x in excluded) and len(set(excluded))==len(excluded)
         and set(excluded)<=set(ids.tolist())
         and decision.get("diagnostic_only_scope_ids",[])==excluded,
         "SCOPE_REVIEW_DIAGNOSTIC_EXCLUSION_AUTHORITY")
    need(not excluded or not decision["independently_complete_inventory"],
         "SCOPE_REVIEW_DIAGNOSTIC_STOP_FORBIDDEN")
    kind=np.full_like(k,-1);mask=np.zeros_like(sm)
    for i,cid in enumerate(ids.tolist()):
        row=accepted[cid];ur=ud[cid];addr=sr==i
        need(ur.get("state")=="NUMERIC_REPLAY_PASS" and ur.get("query_pairs")==int(addr.sum()),
             "SCOPE_REVIEW_UDF_SCOPE_HOLD")
        choice=row.get("kind")
        need(type(choice) is int and choice in (-1,0,1)
             and type(row.get("signed_accepted")) is bool,
             "SCOPE_REVIEW_KIND_DECISION")
        # Known CLOSED/OPEN may only come from a matching measured/reviewed
        # topology candidate. OPEN changes require a new reviewed materialization,
        # not post-hoc relabeling of an UNKNOWN candidate.
        if cid in excluded:
            need(choice==-1 and not row["signed_accepted"] and int(k[i])==-1
                 and not sm[addr].any(),"SCOPE_REVIEW_DIAGNOSTIC_LABEL_FORBIDDEN")
            continue
        if choice!=-1:
            need(choice==int(k[i]) and hex_digest(row.get("domain_evidence_sha256")),
                 "SCOPE_REVIEW_KIND_PROMOTION_FORBIDDEN")
            kind[i]=choice
        if row["signed_accepted"]:
            pr=signed.get(cid,{})
            sel=addr&sm
            need(choice==0 and hex_digest(row.get("embedding_evidence_sha256"))
                 and pr.get("state")=="NUMERIC_SIGN_REPLAY_PASS"
                 and pr.get("pairs")==int(sel.sum())>0
                 and pr.get("verified_pairs")==int(sel.sum())
                 and (s[sel]<0).any() and (s[sel]>0).any(),
                 "SCOPE_REVIEW_SIGN_AUTHORITY")
            mask|=sel
    # Independent authority can accept a complete inventory even when the
    # numerical producer intentionally emitted inventory_complete=False.
    # It does not make unknown topology labels known.
    a["scope_kind"]=kind
    a["sdf_mask"]=mask
    a["sdf"]=np.where(mask,s,0).astype(np.float32)
    a["inventory_complete"]=np.asarray(decision["independently_complete_inventory"],dtype=bool)
    # Keep all native addresses, but remove diagnostic-only query pairs from
    # the loss-side archive. The objective unrolls only observed scope rows.
    keep=~np.isin(ids[sr],excluded)
    need(keep.any(),"SCOPE_REVIEW_NO_SURFACE_SUPERVISION")
    for name in ("query_rows","scope_rows","udf","sdf","sdf_mask"):
        a[name]=a[name][keep]
    revised={**review,"scope_kind":kind.tolist(),"inventory_complete":bool(a["inventory_complete"])}
    return a,revised


def materialize_reviewed_scope_v1(directory,output,*,review_key,review_registry,
                                  unsigned_receipt,signed_receipt=None):
    """Use a separately provisioned trusted registry; never trust a local report as review.

    The registry binds exact report/archive/replay bytes, native source identity,
    rights, canonical frame and per-domain decisions. It must be curated outside
    this operator. The returned review row is compatible with the existing
    native_scope_materialized_binding_v1 binder; live generated conditioning
    still requires its separate trusted field row.
    """
    root=Path(directory).resolve();out=Path(output).resolve()
    need(not out.exists() and not out.is_relative_to(root) and not root.is_relative_to(out),
         "SCOPE_REVIEW_OUTPUT_DOMAIN")
    row=review_registry.get(review_key)
    need(isinstance(row,dict) and row.get("schema")==SCHEMA
         and row.get("admission_status")=="INDEPENDENT_SCOPE_REVIEW_ACCEPTED"
         and all(hex_digest(row.get(k)) for k in ("dataset_manifest_sha256","source_asset_sha256",
             "scene_sha256","decision_sha256","native_receipt_sha256","canonical_frame_sha256",
             "native_component_inventory_sha256","source_rights_evidence_sha256","canonical_frame_evidence_sha256",
             "scope_partition_evidence_sha256","candidate_report_sha256","candidate_archive_sha256",
             "unsigned_replay_receipt_sha256"))
         and isinstance(row.get("source_qualification_key"),str) and bool(row["source_qualification_key"])
         and row.get("source_rights_independently_verified") is True
         and row.get("canonical_frame_independently_verified") is True
         and row.get("scope_partition_independently_verified") is True
         and row.get("source_geometry_as_encoder_input") is False,
         "SCOPE_REVIEW_EXTERNAL_AUTHORITY_REQUIRED")
    report_path=root/"REPORT.json";archive=root/"SCOPED_FIELD_TARGETS.npz"
    need(sha(report_path)==row["candidate_report_sha256"] and sha(archive)==row["candidate_archive_sha256"]
         and sha(unsigned_receipt)==row["unsigned_replay_receipt_sha256"],"SCOPE_REVIEW_INPUT_DRIFT")
    report=json.loads(report_path.read_text())
    expected=dict(schema=REPORT_SCHEMA,teacher_admission=False,model_batch_bound=False,
        native_receipt_sha256=row["native_receipt_sha256"],source_asset_sha256=row["source_asset_sha256"],
        scene_sha256=row["scene_sha256"],decision_sha256=row["decision_sha256"],
        targets_sha256=row["candidate_archive_sha256"])
    need(all(report.get(k)==v for k,v in expected.items()),"SCOPE_REVIEW_REPORT_IDENTITY")
    # Existing binder uses sorted-free compact JSON for a 4x4 float64 frame.
    review=report["review"]
    frame=np.asarray(review["canonical_from_reference_yup"],np.float64)
    need(frame.shape==(4,4) and np.isfinite(frame).all()
         and sha256(json.dumps(frame.tolist(),separators=(",",":"),allow_nan=False).encode()).hexdigest()
             ==row["canonical_frame_sha256"],"SCOPE_REVIEW_FRAME_DRIFT")
    def unpack(path):
        envelope=json.loads(Path(path).read_text())
        if "result" not in envelope:return envelope
        if "result_sha256" in envelope:
            need(envelope["result_sha256"]==digest(envelope["result"]),"SCOPE_REVIEW_REPLAY_ENVELOPE")
        else:
            # Targeted repair/union refresh wrapper. Full receipt bytes are
            # already independently pinned by the external review registry.
            need(set(envelope)=={"replay_commit","factory_receipt_sha256","result"}
                 and isinstance(envelope["replay_commit"],str)
                 and len(envelope["replay_commit"])==40
                 and all(c in "0123456789abcdef" for c in envelope["replay_commit"])
                 and hex_digest(envelope["factory_receipt_sha256"]),
                 "SCOPE_REVIEW_REPLAY_ENVELOPE")
        return envelope["result"]
    unsigned=unpack(unsigned_receipt)
    signed=None
    if signed_receipt is not None:
        need(hex_digest(row.get("signed_replay_receipt_sha256"))
             and sha(signed_receipt)==row["signed_replay_receipt_sha256"],"SCOPE_REVIEW_SIGN_RECEIPT_DRIFT")
        signed=unpack(signed_receipt)
        need(signed.get("schema")=="BUSTED.NativeScopeSignedReplay.v1"
             and signed.get("teacher_admission") is False,"SCOPE_REVIEW_SIGN_RECEIPT_DOMAIN")
    for replay in (unsigned,signed):
        if replay is None:continue
        need(replay.get("native_receipt_sha256")==row["native_receipt_sha256"]
             and replay.get("archive_sha256")==row["candidate_archive_sha256"]
             and replay.get("materialization_report_sha256")==row["candidate_report_sha256"],
             "SCOPE_REVIEW_REPLAY_LINEAGE")
    excluded=report.get("degenerate_diagnostic_scope_ids",[])
    need(isinstance(excluded,list) and excluded==[
         r["scope_id"] for r in report.get("rows",[])
         if r.get("surface_supervision_candidate") is False],
         "SCOPE_REVIEW_DIAGNOSTIC_REPORT_DRIFT")
    arrays,revised=apply_review_masks_v1(load(archive),review,row,unsigned,signed,
        diagnostic_only_scope_ids=excluded)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".review-",dir=out.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        target=stage/"SCOPED_FIELD_TARGETS.npz"
        np.savez_compressed(target,**arrays)
        final={**report,"review":revised,"targets_sha256":sha(target),
               "candidate_report_sha256":row["candidate_report_sha256"],
               "candidate_archive_sha256":row["candidate_archive_sha256"],
               "independent_review_sha256":digest(row),"teacher_admission":False,
               "model_batch_bound":False}
        # Retain candidate counts separately; update mask-derived summaries.
        final["candidate_rows"]=report.get("rows",[])
        final["diagnostic_only_scope_ids"]=excluded
        final["candidate_pairs"]=report.get("pairs",len(load(archive)["udf"]))
        final["pairs"]=len(arrays["udf"])
        final["rows"]=[dict(scope_id=int(cid),kind=int(arrays["scope_kind"][i]),
            udf_pairs=int((arrays["scope_rows"]==i).sum()),
            signed_pairs=int((arrays["sdf_mask"]&(arrays["scope_rows"]==i)).sum()))
            for i,cid in enumerate(arrays["scope_ids"])]
        rp=stage/"REPORT.json";rp.write_text(json.dumps(final,sort_keys=True,allow_nan=False))
        binding={k:row[k] for k in ("dataset_manifest_sha256","source_asset_sha256","scene_sha256",
            "decision_sha256","source_qualification_key","native_receipt_sha256","canonical_frame_sha256",
            "native_component_inventory_sha256","source_rights_independently_verified",
            "canonical_frame_independently_verified","scope_partition_independently_verified",
            "source_geometry_as_encoder_input")}
        binding.update(schema=REVIEW_SCHEMA,admission_status=ADMISSION,report_sha256=sha(rp),
            targets_archive_sha256=sha(target),exact_udf_independently_verified=True,
            diagnostic_only_scope_ids=excluded,
            independently_complete_inventory=bool(arrays["inventory_complete"]),
            known_domain_labels_independently_verified=bool((arrays["scope_kind"]>=0).any()),
            signed_distance_independently_verified=bool(arrays["sdf_mask"].any()),
            independent_review_sha256=digest(row))
        (stage/"BINDING_REVIEW.json").write_text(json.dumps(binding,sort_keys=True,allow_nan=False))
        stage.rename(out)
    return binding
