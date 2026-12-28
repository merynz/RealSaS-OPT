"""Optional MARS graph-dependent, compact 63+1 relation chart.

This reproduces the qualified source R177/R316/R324/R365 readout. It does
not replace exact W32 authority, admit training, infer any graph/role,
claim globally injective compression, or modify V181. Fitted parameters
and source evidence are caller-pinned; none are distributed with code.

A chart is conditional on ordered graph occurrences and coordinate gauge.
The 64 output channels alone are not a graph or universal joint addresses.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.optimize import nnls, lsq_linear

from .mars_source_core_v1 import (
    _manifest, _packet, _npz, _read, _graph_order,
    decode_occurrence_coordinates, SOURCE_SCHEMA, SOURCE_PURPOSE,
    MAX_DENSE_WEIGHTS, MAX_JOINTS, MAX_VERTICES,
)
VARIANT = "AMP_CCA63_L1"
FIT_FIELDS = ("edge_mean", "edge_std", "edge_rff_O", "edge_rff_b",
              "h_mean", "h_scale", VARIANT+"_projection", VARIANT+"_center")
BASE_FIELDS = ("mean", "residual", "labels", "scale",
               "exception_index", "exception_residual")
PATCH_FIELDS = ("index", "code", "base_code_sha")
MAX_CHART_VALUES = 32_000_000  # independent bounded allocations
FEATURES = 203
RFF_DIM = 240
CHART_DIM = 64

def _check(ok, msg):
    if not ok:
        raise ValueError("MARS_R64_" + msg)

def _array(x, shape=None, kind=None, dtype=None):
    a = np.asarray(x)
    _check(not a.dtype.hasobject and a.dtype.fields is None, "ARRAY_TYPE")
    _check(shape is None or a.shape == shape, "ARRAY_SHAPE")
    _check(kind is None or a.dtype.kind in kind, "ARRAY_KIND")
    _check(dtype is None or a.dtype == np.dtype(dtype), "ARRAY_DTYPE")
    _check(a.dtype.kind != "f" or np.isfinite(a).all(), "NONFINITE")
    return a

def _immutable(x):
    a=np.asarray(x)
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)

def _shape(a, shape):
    return _array(a, shape, "f")

def _idx(a, size, unique=False):
    a=_array(a,kind="iu")
    _check(a.ndim==1 and np.all(a>=0) and np.all(a<size), "INDEX_RANGE")
    _check(not unique or np.unique(a).size==a.size, "DUPLICATE_INDEX")
    return a.astype(np.int64)

@dataclass(frozen=True)
class RelationFitV1:
    """Fitted R177 graph-only atom parameters, externally supplied."""
    edge_mean: np.ndarray
    edge_std: np.ndarray
    edge_rff_O: np.ndarray
    edge_rff_b: np.ndarray
    h_mean: float
    h_scale: float
    projection: np.ndarray
    center: np.ndarray

    @classmethod
    def from_mapping(cls, fit):
        _check(set(fit)==set(FIT_FIELDS), "FIT_FIELDS")
        # Validate the actual pinned R177 feature and RFF layout. No default
        # generated fitting; new dimensions are distinct contracts.
        shapes=((FEATURES,), (FEATURES,), (FEATURES,RFF_DIM),
                (RFF_DIM,), (), (), (RFF_DIM,63), (63,))
        vals=[_shape(fit[k],s).astype(np.float64) for k,s in zip(FIT_FIELDS,shapes)]
        _check(np.all(vals[1]>0) and vals[5]>0, "FIT_SCALE")
        return cls(*map(_immutable,vals[:4]),float(vals[4]),float(vals[5]),
                   *map(_immutable,vals[6:]))

def _forest(joints, parent):
    j=_array(joints,kind="f")
    p=_array(parent,kind="i")
    _check(p.ndim==1 and 0<len(p)<=MAX_JOINTS and j.shape==(len(p),3), "GRAPH_SHAPE")
    # Native source pivots may lie outside the geometry cube. The source
    # readout validates signed coordinate range; this does not clamp.
    p,order=_graph_order(p)
    j=j.astype(np.float32)
    _check(np.isfinite(j).all(), "GRAPH_CAST")
    return j,p,order

def graph_relation_features_v1(joints,parent):
    """Exact role-free R177 descriptors; fixed topology, no W or surface IDs."""
    j,p,order=_forest(joints,parent); J=len(p)
    depth=np.zeros(J,int)
    for i in order:
        if p[i]>=0: depth[i]=depth[p[i]]+1
    child=np.bincount(p[p>=0],minlength=J)
    head=j[np.maximum(p,0)].copy(); head[p<0]=j[p<0]
    seg=j-head
    le=np.linalg.norm(seg,axis=1)
    # The frozen codec has direction_tau=-1 and rolefree=True. The zero
    # columns are preserved rather than re-fit or interpreted as labels.
    A=np.c_[2*j,2*head,np.zeros_like(seg),4*le,depth/max(1,depth.max()),
            np.log1p(child),np.zeros(J),np.zeros((J,19),np.float32)].astype(np.float32)
    roots=np.full(J,-1,int);slot=np.full(J,-1,int)
    for i in order:
        k=p[i]
        if k<0 or child[k]>1 or slot[k]>=3: roots[i]=i;slot[i]=0
        else: roots[i]=roots[k];slot[i]=slot[k]+1
    rt=np.unique(roots);local=np.searchsorted(rt,roots)
    pf=np.where(p[rt]>=0,local[np.maximum(p[rt],0)],-1); K=len(rt)
    A=A.astype(np.float64)
    # Preserve the pinned summation order for exact source parity.
    # Each chain has <=4 nodes, but there may be many root children.
    groups=[[] for _ in range(K)]; ch_groups=[[] for _ in range(K)]
    for node,k in enumerate(local): groups[k].append(node)
    for child_family,k in enumerate(pf):
        if k>=0: ch_groups[k].append(rt[child_family])
    mean=np.stack([A[g].mean(0) for g in groups])
    pa=A[rt[np.maximum(pf,0)]]*(pf>=0)[:,None]
    ch=np.stack([A[g].mean(0) if g else np.zeros(A.shape[1]) for g in ch_groups])
    family=np.c_[A[rt],mean,pa,ch,np.log1p(np.bincount(local,minlength=K)),
                 pf>=0,np.log1p(np.bincount(pf[pf>=0],minlength=K))]
    F=np.c_[A,family[local],np.arange(J)==rt[local]]
    pa2=A[np.maximum(p,0)]*(p>=0)[:,None]
    x=j.astype(np.float64); dx=(x-x[np.maximum(p,0)])*(p>=0)[:,None]
    out=np.c_[F,A-pa2,(p>=0).astype(np.float64),depth/max(depth.max(),1.),
              np.log1p(depth),dx,np.linalg.norm(dx,axis=1)]
    _check(out.shape==(J,FEATURES) and np.isfinite(out).all(), "FEATURES")
    return out

def build_relation_atoms_v1(joints,parent,fit):
    E=graph_relation_features_v1(joints,parent)
    D=np.clip((E-fit.edge_mean)/fit.edge_std,-6,6)
    atom=np.sqrt(2/fit.edge_rff_O.shape[1])*np.cos(D@fit.edge_rff_O+fit.edge_rff_b)
    B=atom@fit.projection
    _check(np.isfinite(B).all(), "ATOMS_NONFINITE")
    return B

def _atoms(B):
    b=_array(B,kind="f").astype(np.float64)
    _check(b.ndim==2 and b.shape[1]==63 and 0<len(b)<=MAX_JOINTS,"ATOM_SHAPE")
    _check(np.isfinite(b).all(),"ATOMS_NONFINITE")
    return b

def _weights(W,J):
    w=_array(W,kind="f").astype(np.float64)
    _check(w.ndim==2 and w.shape[1]==J and 0<len(w)<=MAX_VERTICES
           and w.size<=MAX_DENSE_WEIGHTS and w.shape[0]*64<=MAX_CHART_VALUES,
           "WEIGHT_SHAPE")
    _check(np.all(w>=0) and np.max(abs(w.sum(1)-1))<=1e-6,"WEIGHT_SIMPLEX")
    return w

def encode_relation_chart_v1(W,B,fit):
    """Encode feasible W, not an inferred source authority."""
    b=_atoms(B);w=_weights(W,len(b));u=np.sqrt(w)
    z=np.c_[u@b-fit.center,(u.sum(1)-fit.h_mean)/fit.h_scale]
    _check(np.isfinite(z).all(),"CODE_NONFINITE")
    return z

def decode_relation_chart_v1(Z,B,fit):
    """Pinned positive NNLS readout. Non-injective in unrestricted dense J>64."""
    b=_atoms(B); z=_array(Z,kind="f").astype(np.float64)
    _check(z.ndim==2 and z.shape[1]==64 and 0<len(z)<=MAX_VERTICES
           and len(z)*len(b)<=MAX_DENSE_WEIGHTS and z.size<=MAX_CHART_VALUES,
           "CODE_SHAPE")
    J=len(b)
    raw_h=z[:,-1]*fit.h_scale+fit.h_mean
    _check(np.isfinite(raw_h).all(),"H_NONFINITE")
    h=np.clip(raw_h,1,np.sqrt(J))
    P=100*max(np.linalg.norm(b,axis=1).max(),1.)
    A=np.r_[b.T,np.ones((1,J))*P]
    R=np.c_[(z[:,:-1]+fit.center)/h[:,None],np.ones(len(z))*P]
    _check(np.isfinite(A).all() and np.isfinite(R).all(),"NNLS_DOMAIN")
    U=np.empty((len(z),J)); fallback=0
    for i,t in enumerate(R):
        try:
            U[i]=nnls(A,t,maxiter=1200)[0]
        except RuntimeError:
            fallback+=1
            result=lsq_linear(A,t,bounds=(0,np.inf),max_iter=200,tol=1e-10)
            _check(result.success and np.isfinite(result.x).all(),"NNLS_FALLBACK_FAILED")
            U[i]=np.maximum(result.x,0)
    s=U.sum(1)
    _check(np.isfinite(U).all() and np.all(s>1e-12),"NNLS_EMPTY")
    U=U/s[:,None]*h[:,None]
    l2=(U*U).sum(1,keepdims=True)
    _check(np.isfinite(l2).all() and np.all(l2>1e-12),"AMPLITUDE_DOMAIN")
    W=U*U/l2
    _check(np.isfinite(W).all() and np.max(abs(W.sum(1)-1))<1e-10,"READOUT_SIMPLEX")
    return W,dict(fallback=fallback,amp_norm_error=float(abs(l2-1).max()),
        L1_after_L2_error=float(abs((U/np.sqrt(l2)).sum(1)-h).max()),
        h_clipped_rows=int(np.count_nonzero(h!=raw_h)), exact_weight_authority=False)

def unpack_relation_storage_v1(base,patch,*,base_sha256,rows):
    """R316 component I8 residual + sparse residual escapes + R324 row escapes.

    Caller passes the verified original base byte SHA, not a reserialized hash.
    The production source loader below verifies bytes before this function.
    """
    _check(set(base)==set(BASE_FIELDS) and set(patch)==set(PATCH_FIELDS),"STORAGE_FIELDS")
    _check(type(rows) is int and 0<rows<=MAX_VERTICES and rows*64<=MAX_CHART_VALUES,"STORAGE_ROWS")
    m=_array(base["mean"],dtype="float16")
    _check(m.ndim==2 and m.shape[1]==64 and 0<len(m)<=rows,"MEAN_SHAPE")
    r=_array(base["residual"],(rows,64),dtype="int8")
    l=_array(base["labels"],(rows,),dtype="int32"); l=_idx(l,len(m))
    s=_array(base["scale"],(64,),dtype="float32")
    _check(np.all(s>0),"STORAGE_SCALE")
    e=_idx(_array(base["exception_index"],dtype="int32"),rows*64,True)
    u=_array(base["exception_residual"],(len(e),),dtype="float16")
    ix=_idx(_array(patch["index"],dtype="int32"),rows,True)
    zq=_array(patch["code"],(len(ix),64),dtype="float16")
    h=_array(patch["base_code_sha"],(),kind="U")
    _check(isinstance(base_sha256,str) and len(base_sha256)==64 and
           all(c in "0123456789abcdef" for c in base_sha256) and str(h)==base_sha256,
           "BASE_PIN_BINDING")
    R=r.astype(np.float64)*s
    R.ravel()[e]=u
    Z=(m[l].astype(np.float64)+R).astype(np.float16)
    Z[ix]=zq
    _check(np.isfinite(Z).all(),"STORAGE_READOUT_NONFINITE")
    return Z

@dataclass(frozen=True)
class SourceRelationReadoutV1:
    """An approximate diagnostic alongside exact source W, never a replacement."""
    code: np.ndarray
    atoms: np.ndarray
    weights: np.ndarray
    fit: RelationFitV1
    diagnostics: dict
    source_manifest_sha256: str
    material_sha256: str
    graph_sha256: str
    fit_sha256: str
    base_sha256: str
    precision_sha256: str
    exact_weight_authority: bool=False
    training_admission: bool=False
    production_admission: bool=False

def load_source_relation_chart_v1(core_root,source):
    """Use independently verified source-core object and pinned source manifest.

    Reads only named verified NPZ payloads. The packaged Python files are
    not imported or executed. R chart remains separate from source.W.
    """
    _check(source.purpose==SOURCE_PURPOSE,"PURPOSE_HOLD")
    root=Path(core_root); pin=source.source_manifest_sha256
    cm=_manifest(root,pin)
    _check(cm.get("representation")==SOURCE_SCHEMA and cm.get("source_only") is True
           and cm.get("admission") is False and cm.get("legal_control_claim") is False,"SCHEMA")
    actor=source.source_actor_key
    _check(isinstance(actor,str) and actor not in ("",".","..") and
           Path(actor).name==actor and "/" not in actor and chr(92) not in actor
           and actor in cm["actors"],"ACTOR_SCOPE")
    rec=cm["actors"][actor]; n,j=rec["native"],rec["joints"]
    _check(len(source.vertices)==n and len(source.joints)==j,"SOURCE_EXTENT")
    def packet(name,fields):
        return _npz(_packet(root,"actors/"+actor+"/"+name,rec["files"][name]),fields)
    # Verify exact material/pivot/ordered graph domain for any caller object.
    m=packet("M.npz",("cell","offset","escape_row","escape_xyz","faces"))
    a=packet("A.npz",("bits","cell","offset","escape_row","escape_xyz","parent","role","source_node_ids"))
    x=decode_occurrence_coordinates(m["cell"],m["offset"],rec["M_bits"],
                                    m["escape_row"],m["escape_xyz"],material=True)
    p=decode_occurrence_coordinates(a["cell"],a["offset"],rec["A_bits"],
                                    a["escape_row"],a["escape_xyz"],material=False)
    _check(a["bits"].shape==() and a["bits"].dtype.kind in "iu" and int(a["bits"])==rec["A_bits"]
           and np.array_equal(x,source.vertices) and np.array_equal(m["faces"],source.faces)
           and np.array_equal(p,source.joints) and np.array_equal(a["parent"],source.parent)
           and np.array_equal(a["source_node_ids"],source.source_node_ids),"SOURCE_DOMAIN")
    fs=cm["codec"]["fit_global.npz"]
    fit=RelationFitV1.from_mapping(_npz(_read(root,"codec/fit_global.npz",fs),FIT_FIELDS))
    bpin=rec["files"]["R.npz"]["sha256"];ppin=rec["files"]["R_PRECISION.npz"]["sha256"]
    Z=unpack_relation_storage_v1(packet("R.npz",BASE_FIELDS),packet("R_PRECISION.npz",PATCH_FIELDS),
                                 base_sha256=bpin,rows=n)
    B=build_relation_atoms_v1(source.joints,source.parent,fit)
    W,diag=decode_relation_chart_v1(Z,B,fit)
    return SourceRelationReadoutV1(_immutable(Z),_immutable(B),_immutable(W),fit,diag,pin,
        rec["files"]["M.npz"]["sha256"],rec["files"]["A.npz"]["sha256"],fs,bpin,ppin)

class RelationTransportAmbiguityHold(ValueError):
    """Exact effective-descriptor/atom ambiguity in an optional strict transport.

    The stage and collision diagnostics refer to chart row addresses, not
    source-native IDs. This is a HOLD, not an automatic tie repair.
    """

    def __init__(self, stage, diagnostics):
        self.stage = stage
        self.diagnostics = diagnostics
        super().__init__("MARS_R64_TRANSPORT_AMBIGUITY_HOLD:" + stage)


def _exact_equal_row_classes(rows):
    # Signed zeros compare equal under finite numerical equality. Group one
    # sort, not a quadratic pair matrix or numerical proximity threshold.
    _,inverse,counts=np.unique(rows,axis=0,return_inverse=True,return_counts=True)
    # np.unique's inverse shape changed in NumPy 2.0; flatten for parity.
    inverse=inverse.reshape(-1)
    order=np.argsort(inverse,kind="stable"); ends=np.r_[0,np.cumsum(counts)]
    return sorted((order[ends[i]:ends[i+1]].tolist() for i in np.flatnonzero(counts>1)),
                  key=lambda ids:ids[0])


def _merge_exact_collision_classes(length, projected, descriptors):
    """Conservative union of two *exact* equal-row relations."""
    if not descriptors:
        return projected
    if not projected:
        return descriptors
    parent=np.arange(length,dtype=np.int64)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    for ids in (*projected,*descriptors):
        first=find(ids[0])
        for i in ids[1:]:
            root=find(i)
            if root!=first: parent[root]=first
    groups={}
    # Only vertices in an actual exact collision need a group record.
    for i in sorted({i for ids in (*projected,*descriptors) for i in ids}):
        groups.setdefault(find(i),[]).append(i)
    return sorted(groups.values(),key=lambda ids:ids[0])


def _relation_collision_diagnostics_v1(B,W,descriptor_classes=None):
    b=_atoms(B)
    w=_array(W,kind="f")
    _check(w.ndim==2 and w.shape[1]==len(b) and 0<len(w)<=MAX_VERTICES
           and w.size<=MAX_DENSE_WEIGHTS and w.shape[0]*64<=MAX_CHART_VALUES,
           "WEIGHT_SHAPE")
    _check(np.all(w>=0) and np.max(abs(w.sum(1,dtype=np.float64)-1))<=1e-6,
           "WEIGHT_SIMPLEX")
    projected=_exact_equal_row_classes(b)
    classes=projected if descriptor_classes is None else _merge_exact_collision_classes(
        len(b),projected,descriptor_classes)
    row_mass=np.zeros(len(w),dtype=np.float64)
    active=np.zeros(len(w),dtype=bool)
    details=[]
    p_rep={i:ids[0] for ids in projected for i in ids}
    d_rep={} if descriptor_classes is None else {
        i:ids[0] for ids in descriptor_classes for i in ids}
    for ids in classes:
        mass=np.zeros(len(w),dtype=np.float64)
        present=np.zeros(len(w),dtype=bool)
        for i in ids:
            mass+=w[:,i]
            present|=w[:,i]>0
        row_mass+=mass
        active|=present
        detail=dict(atom_rows=ids,active_weight_rows=int(present.sum()),
                    total_collision_mass=float(mass.sum()),max_row_collision_mass=float(mass.max()))
        if descriptor_classes is not None:
            # The merged class can be transitive; expose the distinct exact
            # equality reasons instead of claiming every final atom is equal.
            pr={};dr={}
            for i in ids:
                if i in p_rep:pr.setdefault(p_rep[i],[]).append(i)
                if i in d_rep:dr.setdefault(d_rep[i],[]).append(i)
            detail["exact_projected_atom_groups"]=list(pr.values())
            detail["exact_effective_descriptor_groups"]=list(dr.values())
        details.append(detail)
    out=dict(equality=("EXACT_NUMERICAL_ATOM_ROWS" if descriptor_classes is None else
                       "EXACT_EFFECTIVE_DESCRIPTOR_OR_PROJECTED_ATOM_ROWS"),
                active_rule="W_STRICTLY_POSITIVE",
                weight_rows=len(w),atom_rows=len(b),collision_class_count=len(classes),
                colliding_atom_count=sum(map(len,classes)),
                active_collision_class_count=sum(d["active_weight_rows"]>0 for d in details),
                active_collision_weight_rows=int(active.sum()),
                total_collision_mass=float(row_mass.sum()),
                max_row_collision_mass=float(row_mass.max()),
                classes=details,global_injectivity_certificate=False,
                exact_weight_authority=False)
    if descriptor_classes is not None:
        out["exact_effective_descriptor_class_count"]=len(descriptor_classes)
        out["exact_projected_atom_class_count"]=len(projected)
    return out


def relation_atom_collision_diagnostics_v1(B,W):
    """Exact projected numerical atom-equality classes and assigned W mass.

    Equality is componentwise equality in the same finite float64 atom
    domain used by encode/decode. Signed zeros compare equal; no approximate
    tolerance, clustering, or nearest-neighbor equivalence is used. This
    B-only diagnostic cannot identify different rounded projections of an
    identical effective descriptor; strict graph transport also checks that
    exact preprojection equality independently.

    Active means strictly positive mass in the supplied W, even if tiny.
    For approximate decoded W a positive value can be numerical leakage;
    we conservatively flag it rather than invent a cutoff. Zero decoded
    mass is not a certificate that the true class is inactive, nor does
    absence of duplicates prove global chart injectivity.
    """
    return _relation_collision_diagnostics_v1(B,W)


def _exact_effective_descriptor_classes(joints,parent,fit):
    # Same effective finite descriptor as the pinned atom builder, but
    # equality is tested *before* any BLAS/RFF matrix arithmetic. Identical
    # input rows can round differently on different vectorized kernels.
    # Distinct raw descriptors can also become exactly equal after clipping.
    E=graph_relation_features_v1(joints,parent)
    D=np.clip((E-fit.edge_mean)/fit.edge_std,-6,6)
    _check(np.isfinite(D).all(),"DESCRIPTORS_NONFINITE")
    return _exact_equal_row_classes(D)


def _hold_active_collision(stage, diagnostics):
    if diagnostics["active_collision_weight_rows"]:
        raise RelationTransportAmbiguityHold(stage, diagnostics)


def transport_relation_chart_v1(Z,joints,parent,new_joints,new_parent,fit,*,destination_to_source=None,
                                quantize_fp16=False,strict_ambiguity=False):
    """A-dependent chart transport from the decoded current W, no target W.

    Only unchanged graph occurrence topology, or explicit exact permutation,
    is admitted. No inferred graph correspondence, insertion or deletion.
    Keep current continuous weights across repeated coordinate edits rather
    than repeatedly quantizing; FP16 is explicit for R373 historical replay.

    strict_ambiguity=True refuses active equivalence classes of exactly
    equal finite effective preprojection descriptors or exact projected
    atom rows (conservative union) in the approximate source readout,
    destination W before re-encoding, or destination readout. It does not establish unique inversion, true
    support, source authority, or safety against near-equal atoms and other
    rank deficiencies. Default approximate return remains unchanged.
    """
    _check(type(strict_ambiguity) is bool,"STRICT_AMBIGUITY_TYPE")
    B=build_relation_atoms_v1(joints,parent,fit)
    _,p,_=_forest(joints,parent);_,q,_=_forest(new_joints,new_parent)
    J=len(p);_check(len(q)==J,"TRANSPORT_TOPOLOGY")
    order=np.arange(J) if destination_to_source is None else _idx(destination_to_source,J,True)
    _check(order.shape==(J,),"TRANSPORT_PERMUTATION")
    inv=np.argsort(order)
    expected=np.where(p[order]>=0,inv[np.maximum(p[order],0)],-1)
    _check(np.array_equal(q,expected),"TRANSPORT_TOPOLOGY")
    cur,curdiag=decode_relation_chart_v1(Z,B,fit)
    if strict_ambiguity:
        source_classes=_exact_effective_descriptor_classes(joints,parent,fit)
        source_collision=_relation_collision_diagnostics_v1(B,cur,source_classes)
        _hold_active_collision("SOURCE_DECODED",source_collision)
    target_atoms=build_relation_atoms_v1(new_joints,new_parent,fit)
    current_reindexed=cur[:,order]
    if strict_ambiguity:
        destination_classes=_exact_effective_descriptor_classes(new_joints,new_parent,fit)
        destination_input_collision=_relation_collision_diagnostics_v1(target_atoms,current_reindexed,destination_classes)
        _hold_active_collision("DESTINATION_REINDEXED",destination_input_collision)
    z=encode_relation_chart_v1(current_reindexed,target_atoms,fit)
    if quantize_fp16:
        z=z.astype(np.float16)
        _check(np.isfinite(z).all(),"TRANSPORT_FP16")
    w,diag=decode_relation_chart_v1(z,target_atoms,fit)
    if strict_ambiguity:
        destination_output_collision=_relation_collision_diagnostics_v1(target_atoms,w,destination_classes)
        _hold_active_collision("DESTINATION_DECODED",destination_output_collision)
    out=dict(code=z,weights=w,current_weights=current_reindexed,
                diagnostics=diag,current_diagnostics=curdiag,
                WTV_from_current=float(.5*np.abs(w-current_reindexed).sum(1).mean()),
                exact_weight_authority=False)
    if strict_ambiguity:
        out["ambiguity_diagnostics"]=dict(source_decoded=source_collision,
            destination_reindexed=destination_input_collision,
            destination_decoded=destination_output_collision,
            exact_duplicate_active_check_passed=True,
            global_injectivity_certificate=False,exact_weight_authority=False)
    return out
