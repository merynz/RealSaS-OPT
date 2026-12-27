"""Explicit source-only B1–B5 materialization into the existing V1 readout.

This writer handles the already reviewed, entirely skinned source scope and
the exact source artifact ABI. It is not Factory admission, an image producer,
compact R training/encoding, or a native control export. Private source data
is supplied as externally pinned bytes; no private assets, fit parameters,
actor-specific policies, or source-truth arrays are bundled by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
from itertools import islice
import math
import os
import re
import shutil
import tempfile
import zipfile

import numpy as np

from .mars_source_core_v1 import (
    SOURCE_SCHEMA, WEIGHT_SCHEMA, SOURCE_PURPOSE,
    MAX_PACKET_BYTES, MAX_MANIFEST_BYTES, _hex, _npz,
)
from .mars_source_encoder_v1 import encode_material_occurrences_v1
from .mars_source_articulation_encoder_v1 import encode_source_articulation_v1
from .mars_source_weights_encoder_v1 import encode_source_weights_w32_v1
from .mars_source_motion_encoder_v1 import encode_source_skin_matrix_oracle_v1
from .mars_source_g_linkage_v1 import SourceGArtifactPins, materialize_source_g_linkage_v1
from .native_factory_source_use_v8 import read_mars_factory_source_v1

MAX_BUNDLE_ACTORS = 64
MAX_BUNDLE_INPUT_BYTES = 1024**3
MAX_BUNDLE_OUTPUT_BYTES = 512 * 1024**2
# Bounded source-scope CSR-to-dense scratch only, independent of total N*J.
_SCOPE_BLOCK_COEFFICIENTS = 262_144
_FINE = 2/1024
_SEVERE = .05
_BASE_FIELDS=("eval_native_X","joints","parent","source_node_ids","pose","pose_ids",
              "train_pose","held_pose","cell","eval_native_cell","eval_area_face",
              "eval_area_bary","eval_area_X","eval_native_W","eval_area_W")
_VERTEX_FIELDS=("faces","skin_indptr","skin_columns","skin_weights","roles")
_FRAME_FIELDS=("native_node_ids","native_reference_world","source_joint_node_ids",
               "retained_joint_parent","source_to_mars_similarity",
               "canonical_reference_world_frames_all_nodes",
               "canonical_reference_world_frames_retained","reference_index",
               "pose_ids","train_pose","held_pose")


def _require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError("MARS_BUNDLE_" + label)


def _digest(b: bytes) -> str:
    return sha256(b).hexdigest()


def _pin(b, h, limit=MAX_PACKET_BYTES):
    _require(type(b) is bytes and _hex(h) and 0<len(b)<=limit and _digest(b)==h,
             "EXTERNAL_INPUT_PIN")


def _json_bytes(d):
    return json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def _strict_json(b):
    def pairs(items):
        out={}
        for k,v in items:
            _require(k not in out,"JSON_DUPLICATE_KEY")
            out[k]=v
        return out
    def finite(x):
        v=float(x);_require(math.isfinite(v),"JSON_NONFINITE");return v
    def bad(x):
        raise ValueError("MARS_BUNDLE_JSON_NONFINITE")
    try:
        out=json.loads(b,object_pairs_hook=pairs,parse_float=finite,parse_constant=bad)
    except (UnicodeDecodeError,json.JSONDecodeError) as exc:
        raise ValueError("MARS_BUNDLE_JSON_INVALID") from exc
    _require(isinstance(out,dict),"JSON_DOMAIN")
    return out


def _subset_npz(b,h,fields):
    """Hash the entire source archive, read only bounded required NPY fields.

    Historical raw base/vertex/frame packs contain other fields, none of
    which are forwarded or serialized by this writer.
    """
    _pin(b,h)
    with zipfile.ZipFile(BytesIO(b)) as z:
        members=z.infolist()
        names={m.filename for m in members}
        _require(len(members)==len(names) and len(members)<=128 and
                 sum(m.file_size for m in members)<=MAX_PACKET_BYTES and
                 all(re.fullmatch(r"[A-Za-z0-9_]+\.npy",m.filename) for m in members) and
                 {k+".npy" for k in fields}.issubset(names),"SOURCE_NPZ_MEMBERS")
        for k in fields:
            member=z.getinfo(k+".npy")
            with z.open(member) as f:
                version=np.lib.format.read_magic(f)
                _require(version in ((1,0),(2,0)),"SOURCE_NPY_VERSION")
                reader=(np.lib.format.read_array_header_1_0 if version==(1,0)
                        else np.lib.format.read_array_header_2_0)
                shape,_,dtype=reader(f)
                _require(not dtype.hasobject and dtype.fields is None and
                         0<dtype.itemsize<=MAX_PACKET_BYTES and len(shape)<=4 and
                         all(0<=i<=MAX_PACKET_BYTES for i in shape) and
                         math.prod(shape)*dtype.itemsize==member.file_size-f.tell(),
                         "SOURCE_NPY_HEADER")
    with np.load(BytesIO(b),allow_pickle=False) as data:
        return {k:data[k] for k in fields}


def _npz_bytes(arrays):
    b=BytesIO();np.savez_compressed(b,**arrays);out=b.getvalue()
    _require(len(out)<=MAX_PACKET_BYTES,"ENCODED_PACKET_LIMIT")
    return out


def _record(b):
    return {"sha256":_digest(b),"bytes":len(b)}


def _write_verified(path: Path, b: bytes):
    # All staged files, including optional-to-reader provenance, must match
    # the exact bytes whose hashes enter the generated manifests.
    _require(path.write_bytes(b)==len(b) and path.stat().st_size==len(b) and
             _digest(path.read_bytes())==_digest(b),"STAGED_FILE_READBACK")



@dataclass(frozen=True)
class SourceActorBundlePins:
    """Independently approved source scope hashes, not generated by writer."""
    actor: str
    source_pack_sha256: str
    vertex_pack_sha256: str
    authored_frames_sha256: str
    authored_channels_sha256: str
    reviewed_patch_sha256: str
    g: SourceGArtifactPins
    material_bits: int
    articulation_bits: int


@dataclass(frozen=True)
class SourceActorBundleInput:
    pins: SourceActorBundlePins
    source_pack_bytes: bytes
    vertex_pack_bytes: bytes
    authored_frames_bytes: bytes
    authored_channels_bytes: bytes
    reviewed_patch_bytes: bytes
    g_packet_bytes: bytes
    g_receipt_bytes: bytes


@dataclass(frozen=True)
class SourceBundleWriteReceipt:
    bundle_root: Path
    source_root: Path
    weight_root: Path
    source_manifest_sha256: str
    weight_manifest_sha256: str
    verification_sha256: str
    actors: int


@dataclass
class _Prepared:
    inp: SourceActorBundleInput
    core_files: dict
    weight_bytes: bytes
    evidence_files: dict
    source_record: dict
    scope_checks: dict


def _source_arrays(inp):
    p=inp.pins
    b=_subset_npz(inp.source_pack_bytes,p.source_pack_sha256,_BASE_FIELDS)
    v=_subset_npz(inp.vertex_pack_bytes,p.vertex_pack_sha256,_VERTEX_FIELDS)
    return b,v


def _frame_evidence(inp,b):
    p=inp.pins
    q=_subset_npz(inp.authored_frames_bytes,p.authored_frames_sha256,_FRAME_FIELDS)
    _pin(inp.authored_channels_bytes,p.authored_channels_sha256,MAX_MANIFEST_BYTES)
    r=_strict_json(inp.authored_channels_bytes)
    _require(r.get("actor")==p.actor and
             r.get("frame_kind")=="ACTUAL_SOURCE_AUTHORED_REFERENCE_AFFINE" and
             r.get("both_glTF_default_and_selected_reference_saved") is True and
             r.get("exact_semantic_control_provenance")==
                 "SOURCE_ANIMATION_CHANNELS_ONLY_NO_LIMIT_OR_IK_INFERENCE" and
             r.get("sidecar_sha256")==p.authored_frames_sha256,"FRAME_RECEIPT")
    for actual,expected in ((q["source_joint_node_ids"],b["source_node_ids"]),
                            (q["retained_joint_parent"],b["parent"]),
                            (q["pose_ids"],b["pose_ids"]),
                            (q["train_pose"],b["train_pose"]),
                            (q["held_pose"],b["held_pose"])):
        _require(np.array_equal(actual,expected),"FRAME_SOURCE_GRAPH_OR_POSE_BINDING")
    ids=q["native_node_ids"];J=len(b["joints"]);P=len(b["pose_ids"])
    _require(ids.dtype.kind in "iu" and ids.ndim==1 and np.all(ids>=0) and
             np.all(ids<=np.iinfo(np.int64).max) and len(np.unique(ids))==len(ids),
             "NATIVE_FRAME_NODE_IDS")
    ref=q["reference_index"]
    _require(ref.shape==() and ref.dtype.kind in "iu" and 0<=int(ref)<P and
             type(r.get("ref_index")) is int and r["ref_index"]==int(ref) and
             r.get("ref_id")==str(b["pose_ids"][int(ref)]) and
             all(type(r.get(k)) is int and r[k]==value for k,value in
                 (("sample_states",P),("validated_joint_nodes",J),("total_native_nodes",len(ids)))),"FRAME_REFERENCE_BINDING")
    C=q["source_to_mars_similarity"]
    def affine(a,shape):
        return a.shape==shape and a.dtype.kind=="f" and np.isfinite(a).all() and                np.allclose(a[...,3,:],np.array([0,0,0,1]),atol=1e-10,rtol=0.)
    native=q["native_reference_world"];canon=q["canonical_reference_world_frames_all_nodes"]
    retained=q["canonical_reference_world_frames_retained"]
    _require(affine(C,(4,4)) and affine(native,(len(ids),4,4)) and
             affine(canon,(len(ids),4,4)) and affine(retained,(J,4,4)),"FRAME_AFFINE")
    s=np.linalg.svd(C[:3,:3],compute_uv=False)
    _require(s[-1]>0 and s[0]/s[-1]-1<=1e-5 and np.linalg.det(C[:3,:3])>0,
             "FRAME_PROPER_SIMILARITY")
    lookup={int(n):i for i,n in enumerate(ids)}
    _require(all(int(n) in lookup for n in b["source_node_ids"]),"FRAME_RETAINED_IDS")
    ix=np.array([lookup[int(n)] for n in b["source_node_ids"]],np.int64)
    frame_err=float(np.max(abs(C@native-canon)))
    retained_err=float(np.max(abs(canon[ix]-retained)))
    pivot_err=float(np.max(abs(retained[:,:3,3]-b["joints"])))
    _require(frame_err<=1e-8 and retained_err<=1e-8 and pivot_err<=1e-6,
             "FRAME_NUMERIC_BINDING")
    val=r.get("validation")
    _require(isinstance(val,dict) and val.get("w_exact") is True and
             all(type(val.get(k)) in (int,float) and 0<=val[k]<=1e-5
                 for k in ("packed_world_matrix_max_error","native_pos_maxerr","joint_pivot_maxerr")),
             "FRAME_PRIOR_QUALIFICATION")
    return int(ref),dict(frame_world_max_abs=frame_err,retained_world_max_abs=retained_err,
                         raw_pivot_max_abs=pivot_err)


def _source_scope(b,v):
    # Independent raw source geometry/skin/face-corner scope cross-check, not
    # just a matching actor string or raw row count. Never densify N*J.
    x=b["eval_native_X"];j=b["joints"];N=len(x);J=len(j)
    f=v["faces"];ids=b["eval_area_face"];bary=b["eval_area_bary"];truth=b["eval_area_X"]
    _require(isinstance(ids,np.ndarray) and ids.dtype.kind in "iu" and ids.ndim==1 and
             len(ids)>0 and np.all((ids>=0)&(ids<len(f))) and
             bary.dtype.kind=="f" and bary.shape==(len(ids),3) and np.isfinite(bary).all() and
             np.all(bary>=0) and np.allclose(bary.sum(1),1.,atol=1e-6,rtol=0.) and
             truth.dtype.kind=="f" and truth.shape==(len(ids),3) and np.isfinite(truth).all(),
             "SOURCE_P1_DOMAIN")
    # Source FP16 maps are independently matched only as a row-alignment
    # witness, not used as exact W authority. Raw V227 CSR remains authority.
    ptr=v["skin_indptr"].astype(np.int64)
    cols=v["skin_columns"];values=v["skin_weights"]
    raw_approx=b["eval_native_W"];area_approx=b["eval_area_W"]
    def shape_ok(a,shape):
        return a.dtype.kind=="f" and a.shape==shape
    _require(shape_ok(raw_approx,(N,J)) and shape_ok(area_approx,(len(ids),J)),
             "SOURCE_APPROX_WEIGHTS")
    def approx_rows(a):
        d=a.astype(np.float64)
        _require(np.isfinite(d).all() and np.all(d>=0),"SOURCE_APPROX_WEIGHTS")
        sums=d.sum(1,keepdims=True)
        _require(np.all(sums>0.) and np.all(abs(sums-1.)<=2e-3),"SOURCE_APPROX_SIMPLEX")
        return d/sums
    def exact_rows(selected):
        # B3 has already validated the positive, normalized source CSR. Build
        # only a bounded requested row set in the original source graph order.
        starts=ptr[selected];counts=ptr[selected+1]-starts
        r=np.repeat(np.arange(len(selected),dtype=np.int32),counts)
        cumul=np.r_[0,np.cumsum(counts[:-1],dtype=np.int64)]
        entry=np.arange(int(counts.sum()),dtype=np.int64)-np.repeat(cumul,counts)+np.repeat(starts,counts)
        W=np.zeros((len(selected),J),np.float64)
        np.add.at(W,(r,cols[entry]),values[entry])
        return W/W.sum(1,keepdims=True)
    native_block=max(1,min(4096,_SCOPE_BLOCK_COEFFICIENTS//J))
    area_block=max(1,min(1024,_SCOPE_BLOCK_COEFFICIENTS//(3*J)))
    werr=max_area=xyz_err=0.
    for lo in range(0,N,native_block):
        hi=min(N,lo+native_block)
        W=exact_rows(np.arange(lo,hi,dtype=np.int64))
        werr=max(werr,float(np.max(abs(W-approx_rows(raw_approx[lo:hi])))))
    for lo in range(0,len(ids),area_block):
        hi=min(len(ids),lo+area_block)
        face=f[ids[lo:hi]]
        bc=bary[lo:hi].astype(np.float64)
        pred=np.einsum("ni,nij->nj",bc,x[face].astype(np.float64))
        xyz_err=max(xyz_err,float(np.max(abs(pred-truth[lo:hi]))))
        unique,inverse=np.unique(face,return_inverse=True)
        W=exact_rows(unique.astype(np.int64))
        wa=np.einsum("ni,nij->nj",bc,W[inverse.reshape(face.shape)])
        max_area=max(max_area,float(np.max(abs(wa-approx_rows(area_approx[lo:hi])))))
    _require(xyz_err<=1e-6,"SOURCE_OCCURRENCE_FACE_BINDING")
    _require(werr<=5e-4 and max_area<=5e-4,"SOURCE_OCCURRENCE_WEIGHT_BINDING")
    return dict(source_P1_raw_xyz_max_abs=xyz_err,source_fp16_native_max_abs=werr,
                source_fp16_P1_max_abs=max_area,source_P1_rows=len(ids))


def _prepare(inp):
    p=inp.pins
    _require(isinstance(p,SourceActorBundlePins) and
             isinstance(p.g,SourceGArtifactPins) and p.actor==p.g.actor,
             "ACTOR_TRUST_SCOPE")
    b,v=_source_arrays(inp)
    ref,frame_checks=_frame_evidence(inp,b)
    M=encode_material_occurrences_v1(b["eval_native_X"],v["faces"],bits=p.material_bits)
    A=encode_source_articulation_v1(b["joints"],b["parent"],b["source_node_ids"],
                                    v["roles"],bits=p.articulation_bits)
    # No pretending rigid/absent rows have source W: an actual, nonempty
    # positive raw CSR is the source support evidence here. B3 independently
    # validates CSR and rejects mixed or zero rows.
    ptr=v["skin_indptr"]
    _require(ptr.dtype.kind in "iu" and ptr.shape==(len(b["eval_native_X"])+1,) and
             np.all((ptr>=0)&(ptr<=len(v["skin_weights"]))),"SOURCE_CSR_POINTER")
    W=encode_source_weights_w32_v1(
        ptr,v["skin_columns"],v["skin_weights"],source_palette_node_ids=b["source_node_ids"],
        material=M.material,articulation=A.articulation,
        skin_supported=np.diff(ptr.astype(np.int64))>0)
    scope=_source_scope(b,v)
    D=encode_source_skin_matrix_oracle_v1(
        b["pose"],raw_source_pivots=b["joints"],articulation=A.articulation,
        source_node_ids=b["source_node_ids"],source_parent=b["parent"],
        pose_ids=b["pose_ids"],reference_index=ref,train_pose=b["train_pose"],
        held_pose=b["held_pose"])
    _pin(inp.reviewed_patch_bytes,p.reviewed_patch_sha256)
    patch=_npz(inp.reviewed_patch_bytes,("index","G_cell"))
    G=materialize_source_g_linkage_v1(
        M.material,g_packet_bytes=inp.g_packet_bytes,source_receipt_bytes=inp.g_receipt_bytes,
        pins=p.g,source_cell_keys=b["cell"],source_material_cell_index=b["eval_native_cell"],
        reviewed_override_index=patch["index"],reviewed_override_cell=patch["G_cell"])
    core={"M.npz":_npz_bytes(M.npz_arrays()),"A.npz":_npz_bytes(A.npz_arrays()),
          "LOCAL_MOTION_QUALIFICATION.npz":_npz_bytes(D.npz_arrays()),
          "G_FLOAT.npz":G.original_packet_bytes,"G_SOURCE_RECEIPT.json":G.original_receipt_bytes,
          "G_ADDRESS_PATCH.npz":_npz_bytes(G.patch_npz_arrays())}
    evidence={"AUTHORED_REFERENCE_FRAMES.npz":inp.authored_frames_bytes,
              "AUTHORED_REFERENCE_CHANNELS.json":inp.authored_channels_bytes}
    record=dict(native=len(b["eval_native_X"]),joints=len(b["joints"]),
         source_pack_sha256=p.source_pack_sha256,vertex_pack_sha256=p.vertex_pack_sha256,
         G_source_npz_sha256=p.g.source_npz_sha256,G_count=len(G.native_coords),
         M_bits=M.bits,A_bits=A.bits,motion_states=len(b["pose_ids"]),
         files={k:_record(z) for k,z in core.items()},
         source_frame_evidence={k:_record(z) for k,z in evidence.items()},
         reviewed_patch_sha256=p.reviewed_patch_sha256,
         source_only=True,rights_admission=False,teacher_admission=False)
    return _Prepared(inp,core,_npz_bytes(W.npz_arrays()),evidence,record,
                     dict(**frame_checks,**scope,G_link=asdict(G.diagnostics)))


def _source_replay(d,inp):
    """Independent raw-source CPU native/P1 court through actual PR-A output."""
    b,v=_source_arrays(inp);x=b["eval_native_X"].astype(np.float64);N=len(x)
    ptr=v["skin_indptr"].astype(np.int64);j=v["skin_columns"].astype(np.int64)
    row=np.repeat(np.arange(N),np.diff(ptr));w=v["skin_weights"].astype(np.float64)
    sums=np.add.reduceat(w,ptr[:-1]);w/=sums[row]
    # verify actual output addresses, not just file load success.
    _require(np.array_equal(d.faces,v["faces"]) and
             np.array_equal(d.parent,b["parent"]) and
             np.array_equal(d.pose_ids,b["pose_ids"]) and
             np.array_equal(d.train_pose,b["train_pose"]) and
             np.array_equal(d.held_pose,b["held_pose"]),"READOUT_ADDRESS_BINDING")
    _require(np.array_equal(d.A_packet.source_node_ids,b["source_node_ids"]) and
             np.array_equal(d.source_role_candidate,v["roles"]), "READOUT_NATIVE_NODE_BINDING")
    g=_npz(inp.g_packet_bytes,("coords","feats"))
    _require(np.array_equal(d.G_coords,g["coords"]) and
             np.array_equal(d.G_features,g["feats"]), "READOUT_NATIVE_G_IDENTITY")
    G_keys=d.G_coords[:,1:].astype(np.int64)@np.array([4096,64,1])
    good=b["eval_native_cell"]>=0;expected=np.full(N,-1,np.int64)
    klookup={int(k):n for n,k in enumerate(G_keys)}
    expected[good]=[klookup[int(k)] for k in b["cell"][b["eval_native_cell"][good]]]
    _require(np.array_equal(d.G_link,expected),"READOUT_G_BINDING")
    # Raw CSR source authority and decoded W must agree in actual positive
    # support, independent sorted rows; verify numerical rounding only.
    order=np.lexsort((j,row))
    _require(np.array_equal(d.W.ptr,ptr) and np.array_equal(d.W.joint,j[order]),
             "READOUT_WEIGHT_SUPPORT")
    diff=abs(d.W.weight-w[order])
    tv=float(.5*np.add.reduceat(diff,ptr[:-1]).max())
    _require(tv<=2e-6,"READOUT_WEIGHT_VALUE")
    face_ids=b["eval_area_face"];face=v["faces"][face_ids];bary=b["eval_area_bary"].astype(np.float64)
    # Each posed source vertex is independently evaluated from the raw source
    # CSR and original source T, never from the materialized packet's weights.
    def true_pose(T):
        out=np.zeros_like(x)
        for lo in range(0,len(row),65536):
            sl=slice(lo,lo+65536)
            t=T[j[sl]]
            y=np.einsum("nij,nj->ni",t[:,:,:3],x[row[sl]])+t[:,:,3]
            np.add.at(out,row[sl],w[sl,None]*y)
        return out
    def st(e):return dict(rows=len(e),fine=int((e>_FINE).sum()),
                          severe=int((e>_SEVERE).sum()),max=float(e.max(initial=0)))
    splits={"train":b["train_pose"],"held":b["held_pose"],
            "unassigned":np.setdiff1d(np.arange(len(b["pose"])),
                                     np.r_[b["train_pose"],b["held_pose"]])}
    metrics={}
    for split,indices in splits.items():
        en=np.zeros(N);ea=np.zeros(len(face))
        for k in indices:
            source=true_pose(b["pose"][k].astype(np.float64))
            pred=d.posed_vertices(int(k))
            actual=d.surface_points(face_ids,bary,pose_index=int(k),
                                    face_corner_scope_sha256=d.source_binding.face_corner_scope_sha256,
                                    pose_scope_sha256=d.source_binding.pose_scope_sha256)
            target=np.einsum("ni,nij->nj",bary,source[face])
            en=np.maximum(en,np.linalg.norm(pred-source,axis=1))
            ea=np.maximum(ea,np.linalg.norm(actual-target,axis=1))
        metrics[split]={"states":len(indices),"native":st(en),"P1":st(ea)}
        _require(metrics[split]["native"]["fine"]==metrics[split]["P1"]["fine"]==0,
                 "SOURCE_MECHANICAL_REPLAY_HOLD")
    return dict(source_weight_TV_max=tv,native_rows=N,P1_rows=len(face),
                states=len(b["pose"]),splits=metrics)


def write_source_replay_bundle_v1(inputs, destination, *, source_purpose):
    """Build one new private bundle, stage and verify before publication.

    Caller supplies external source and review trust pins; no production or
    training purpose, no overwrite. First preflight *all* actors in memory.
    Then write into a new private sibling staging directory, use the existing
    public Factory source readout with newly emitted manifest hashes and run
    the independent 902-state-style source replay court. If any step fails,
    no final bundle is published. An exclusive new destination directory is
    reserved only after the entire staged bundle passes; one atomic rename
    publishes its complete 'bundle' child for portable no-overwrite behavior.
    The returned paths identify that complete bundle; no private source raw
    truth files, approximate R, fitted code, or fake evidence are written.
    """
    _require(source_purpose==SOURCE_PURPOSE,"PURPOSE_HOLD")
    inp=list(islice(iter(inputs),MAX_BUNDLE_ACTORS+1))
    _require(0<len(inp)<=MAX_BUNDLE_ACTORS and all(isinstance(z,SourceActorBundleInput) and isinstance(z.pins,SourceActorBundlePins) for z in inp),
             "BUNDLE_ACTOR_EXTENT")
    names=[z.pins.actor for z in inp]
    _require(all(isinstance(a,str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}",a)
                 and not a.endswith(".") and
                 not re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",a.split(".")[0],flags=re.IGNORECASE)
                 for a in names) and
             len({a.casefold() for a in names})==len(names),"ACTOR_SCOPE")
    _require(sum(sum(len(v) for k,v in vars(z).items() if k!="pins" and type(v) is bytes)
                 for z in inp)<=MAX_BUNDLE_INPUT_BYTES,"BUNDLE_INPUT_BUDGET")
    dest=Path(destination)
    _require(dest.parent.is_dir() and not os.path.lexists(dest),"DESTINATION_EXISTS_OR_INVALID")
    prepared=[]
    prepared_bytes=0
    for z in sorted(inp,key=lambda x:x.pins.actor):
        q=_prepare(z)
        prepared_bytes+=len(q.weight_bytes)+sum(map(len,q.core_files.values()))+sum(map(len,q.evidence_files.values()))
        _require(prepared_bytes<=MAX_BUNDLE_OUTPUT_BYTES,"BUNDLE_OUTPUT_BUDGET")
        prepared.append(q)

    cm=dict(representation=SOURCE_SCHEMA,source_only=True,admission=False,
            legal_control_claim=False,training_admission=False,teacher_admission=False,
            materialization="MARS_SOURCE_REPLAY_BUNDLE_V1",raw_source_truth_files_included=False,
            compact_R_included=False,authored_reference_frame_evidence_included=True,
            raw_full_asset_and_sampled_global_pose_truth_included=False,actors={q.inp.pins.actor:q.source_record for q in prepared})
    cbytes=_json_bytes(cm);csha=_digest(cbytes)
    wm=dict(schema=WEIGHT_SCHEMA,core_manifest_sha256=csha,source_only=True,
            training_admission=False,teacher_admission=False,production_admission=False,
            variants=["W32"],actors={})
    for q in prepared:
        a=q.inp.pins.actor;r=q.source_record
        wm["actors"][a]=dict(N=r["native"],J=r["joints"],source_vertex_sha256=r["vertex_pack_sha256"],
            core_binding={n:r["files"][n]["sha256"] for n in ("M.npz","A.npz")},
            variants={"W32":dict(file=f"actors/{a}_W32.npz",**_record(q.weight_bytes))})
    wbytes=_json_bytes(wm);wsha=_digest(wbytes)
    stage=Path(tempfile.mkdtemp(prefix=".mars_source_stage_",dir=dest.parent))
    reserved=False
    try:
        core=stage/"core";weights=stage/"weights";core.mkdir();weights.mkdir()
        (weights/"actors").mkdir()
        for q in prepared:
            a=q.inp.pins.actor;folder=core/"actors"/a;folder.mkdir(parents=True)
            ev=core/"evidence"/a;ev.mkdir(parents=True)
            for name,z in q.core_files.items():_write_verified(folder/name,z)
            for name,z in q.evidence_files.items():_write_verified(ev/name,z)
            _write_verified(weights/"actors"/f"{a}_W32.npz",q.weight_bytes)
        _write_verified(core/"MANIFEST.json",cbytes)
        _write_verified(weights/"MANIFEST.json",wbytes)
        results={}
        for q in prepared:
            actor=q.inp.pins.actor
            d=read_mars_factory_source_v1(
                core,weights,actor,source_manifest_sha256=csha,
                weight_manifest_sha256=wsha,source_purpose=SOURCE_PURPOSE)
            results[actor]=dict(input_pins=asdict(q.inp.pins),
                                occurrence_scope=q.scope_checks,
                                replay=_source_replay(d,q.inp))
        vb=_json_bytes(dict(status="SOURCE_REPLAY_BUNDLE_VERIFIED",
                  source_purpose=SOURCE_PURPOSE,source_manifest_sha256=csha,
                  weight_manifest_sha256=wsha,teacher_admission=False,
                  training_admission=False,production_admission=False,
                  legal_control_claim=False,visual_admission=False,actors=results))
        vsha=_digest(vb)
        _write_verified(stage/"VERIFICATION.json",vb)
        # No destination exists before every staged source readout/court passes.
        # mkdir reserves the previously nonexistent path, so an existing target
        # (including empty dir or symlink) is never replaced by rename.
        dest.mkdir(mode=0o700,exist_ok=False);reserved=True
        _require(not os.path.lexists(dest/"bundle"),"DESTINATION_CHILD_EXISTS")
        os.rename(stage,dest/"bundle")
    except BaseException:
        if stage.exists():shutil.rmtree(stage)
        if reserved:
            try:dest.rmdir() # never delete a preexisting/unexpected child
            except OSError:pass
        raise
    return SourceBundleWriteReceipt(dest/"bundle",dest/"bundle"/"core",
           dest/"bundle"/"weights",csha,wsha,vsha,len(prepared))
