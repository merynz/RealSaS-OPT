"""Derived nearest VERIFIED ancestor partition, NOT ownership or attachment.

Raw graph row order, native occurrence IDs, edges and coordinates are
authoritative and unchanged. This optional reversible structural view
does not create a source target, train, predict an unseen graph or imply
that source truth is available at inference.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .mars_source_core_v1 import (MarsSourceCoreV1,SOURCE_PURPOSE,
    _immutable_array,_require,_hex)
from .mars_semantic_source_v1 import MarsSemanticSourceV1, PURPOSE as SEMANTIC_PURPOSE, A19

MAX_NODES=65535
ANCHOR_GROUP=0
ROOT_COMPONENT_GROUP=1
PURPOSE="DERIVED_STRUCTURAL_GRAPH_VIEW_ONLY"

def _guard(x,msg):
    _require(x,"GRAPH_PARTITION_"+msg)

def _intvec(value,n,lo,hi,msg):
    a=np.asarray(value)
    _guard(a.ndim==1 and len(a)==n and a.dtype.kind in "iu" and
           np.all(a>=lo) and np.all(a<=hi),msg)
    return a.astype(np.int64,copy=False)

def _coordinates(x):
    a=np.asarray(x)
    _guard(a.ndim==2 and a.shape[1]==3 and 0<len(a)<=MAX_NODES and
           a.dtype.kind=="f" and a.dtype.itemsize<=8 and np.isfinite(a).all(),
           "COORDINATES")
    return a

def graph_domain_sha256(coordinates,parent,native_node_ids,role_rows,verified_mask):
    """Deterministic binding for the supplied current graph/role domain.
    Not an external evidence signature. Includes exact coordinate dtype and
    row order, canonical little-endian integer pointer values and role mask.
    """
    h=sha256(b"MARS_GRAPH_PARTITION_DOMAIN_V1\0")
    for a in (np.asarray(coordinates),np.asarray(parent,dtype="<i8"),
              np.asarray(native_node_ids,dtype="<i8"),np.asarray(role_rows,dtype="<i8"),
              np.asarray(verified_mask,dtype=np.bool_)):
        a=np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"),copy=False))
        h.update(str(a.dtype).encode()+b"\0");h.update(str(a.shape).encode()+b"\0");h.update(a.tobytes())
    return h.hexdigest()

@dataclass(frozen=True)
class GraphPartitionViewV1:
    """Immutable raw graph and reversible grouped view, no semantic ownership."""
    coordinates: np.ndarray
    parent: np.ndarray
    native_node_ids: np.ndarray
    role_rows: np.ndarray         # indexed by A19 role, -1 missing
    verified_role_mask: np.ndarray
    nearest_anchor_role: np.ndarray # raw row, -1 means root-component group
    ancestor_reference_row: np.ndarray
    root_component_row: np.ndarray
    ancestor_distance: np.ndarray
    local_offset: np.ndarray     # raw row relative to its structural reference
    order: np.ndarray            # grouped row -> raw row
    inverse: np.ndarray          # raw row -> grouped row
    grouped_parent: np.ndarray   # remapped parent indices in grouped order
    group_ptr: np.ndarray        # CSR-like start/end into grouped order
    group_kind: np.ndarray       # ANCHOR_GROUP or ROOT_COMPONENT_GROUP
    group_key: np.ndarray        # anchor role ID or raw root row, disjoint kinds
    group_reference_row: np.ndarray
    domain_sha256: str
    source_scope_sha256: str|None=None
    articulation_packet_sha256: str|None=None
    frame_evidence_sha256: str|None=None
    purpose: str=PURPOSE
    training_admission: bool=False
    production_admission: bool=False
    ownership_claim: bool=False
    attachment_claim: bool=False

    def restore_parent(self):
        restored=np.full(len(self.parent),-1,np.int64)
        ok=self.grouped_parent>=0
        restored[self.order[ok]]=self.order[self.grouped_parent[ok]]
        return _immutable_array(restored)

    def reconstruct_offsets(self):
        """Numerical view only; raw coordinates remain the original authority."""
        return _immutable_array(self.coordinates[self.ancestor_reference_row].astype(np.float64)+self.local_offset)

def partition_current_graph_v1(coordinates,parent,native_node_ids,role_rows,
                               verified_role_mask,*,expected_domain_sha256=None):
    """Pure structural graph view for explicitly supplied current graph and
    selected role evidence. Unverified candidate pointers never affect group
    assignment. Missing roles are not evidence of absence. Multiple roots and
    coincident nodes remain distinct native occurrences. No raw source data
    may be implicitly supplied to an image inference model by this routine.
    """
    x=_coordinates(coordinates);n=len(x)
    p=_intvec(parent,n,-1,n-1,"PARENT_DOMAIN")
    ids=_intvec(native_node_ids,n,0,np.iinfo(np.int64).max,"NODE_ID_DOMAIN")
    _guard(len(np.unique(ids))==n,"DUPLICATE_NATIVE_NODE_ID")
    r=_intvec(role_rows,len(A19),-1,n-1,"ROLE_POINTER_DOMAIN")
    mask=np.asarray(verified_role_mask)
    _guard(mask.dtype==np.bool_ and mask.shape==(len(A19),),"VERIFIED_ROLE_MASK")
    _guard(np.all(r[mask]>=0) and len(np.unique(r[mask]))==int(mask.sum()),"VERIFIED_ROLE_POINTER")
    _guard(not np.any(p==np.arange(n)),"SELF_PARENT")
    sig=graph_domain_sha256(x,p,ids,r,mask)
    _guard(expected_domain_sha256 is None or (_hex(expected_domain_sha256) and
           expected_domain_sha256==sig),"GRAPH_DOMAIN_PIN")
    rowrole=np.full(n,-1,np.int64);rowrole[r[mask]]=np.flatnonzero(mask)
    # O(N) arbitrary order forest traversal without Python recursion.
    state=np.zeros(n,np.uint8);root=np.full(n,-1,np.int64);owner=root.copy();ref=root.copy();dist=root.copy()
    for j in range(n):
        if state[j]==2:continue
        path=[];k=j
        while k>=0 and state[k]!=2:
            _guard(state[k]==0,"PARENT_CYCLE")
            state[k]=1;path.append(k);k=int(p[k])
        for u in reversed(path):
            par=int(p[u]);root[u]=u if par<0 else root[par]
            if rowrole[u]>=0:
                owner[u]=rowrole[u];ref[u]=u;dist[u]=0
            elif par<0:
                owner[u]=-1;ref[u]=u;dist[u]=0
            else:
                owner[u]=owner[par];ref[u]=ref[par];dist[u]=dist[par]+1
            state[u]=2
    _guard(np.all((state==2)&(root>=0)&(ref>=0)&(dist>=0)),"FOREST_DOMAIN")
    kind=np.where(owner>=0,ANCHOR_GROUP,ROOT_COMPONENT_GROUP)
    key=np.where(owner>=0,owner,root)
    raw=np.arange(n,dtype=np.int64)
    # Stable R414 order: anchor groups first (role ID), then root groups (raw
    # root row), then distance from group reference, finally original raw row.
    order=np.lexsort((raw,dist,key,kind));inverse=np.empty(n,np.int64);inverse[order]=raw
    grouped=p[order];gp=np.full(n,-1,np.int64);valid=grouped>=0;gp[valid]=inverse[grouped[valid]]
    _guard(np.array_equal(order[inverse],raw) and np.array_equal(inverse[order],raw),"PERMUTATION")
    restored=np.full(n,-1,np.int64);restored[order[valid]]=order[gp[valid]]
    _guard(np.array_equal(restored,p),"PARENT_ROUNDTRIP")
    first=np.r_[0,np.flatnonzero((kind[order][1:]!=kind[order][:-1])|
                                  (key[order][1:]!=key[order][:-1]))+1]
    ptr=np.r_[first,n];group_node=order[first]
    _guard(np.array_equal(group_node,ref[group_node]),"GROUP_REFERENCE")
    # Grouped reference is always the first member (distance zero).
    with np.errstate(over="ignore",invalid="ignore"):
        xd=x.astype(np.float64);off=xd-xd[ref];rebuilt=xd[ref]+off
    _guard(np.isfinite(off).all() and np.isfinite(rebuilt).all(),"OFFSET_NONFINITE")
    _guard(np.allclose(rebuilt,xd,atol=1e-12,rtol=1e-12),"OFFSET_PRECISION")
    arrays=(x,p,ids,r,mask,owner,ref,root,dist,off,order,inverse,gp,
            ptr,kind[group_node],key[group_node],group_node)
    return GraphPartitionViewV1(*map(_immutable_array,arrays),domain_sha256=sig)

def partition_verified_source_graph_v1(source,semantics,*,source_scope_sha256,
                                        articulation_packet_sha256,
                                        frame_evidence_sha256=None):
    """Source-only adapter to exact existing M/A and Σ binding; no implicit
    role upgrade, frame transform, actor transfer or semantic admission.
    Source graph coordinates and every raw parent occurrence stay unchanged.
    """
    _guard(isinstance(source,MarsSourceCoreV1) and source.purpose==SOURCE_PURPOSE and
           source.source_binding is not None and source.A_packet is not None and
           isinstance(semantics,MarsSemanticSourceV1) and semantics.purpose==SEMANTIC_PURPOSE and
           semantics.source_only and not semantics.image_inference_allowed,"SOURCE_DOMAIN")
    binding=source.source_binding
    _guard(_hex(source_scope_sha256) and source_scope_sha256==binding.source_scope_sha256==semantics.source_scope_sha256 and
           _hex(articulation_packet_sha256) and articulation_packet_sha256==binding.articulation_packet_sha256==semantics.articulation_packet_sha256 and
           binding.face_corner_scope_sha256==semantics.face_corner_scope_sha256,"SOURCE_SCOPE")
    _guard((frame_evidence_sha256 is None or _hex(frame_evidence_sha256)) and
           frame_evidence_sha256==semantics.frame_evidence_sha256,"FRAME_BINDING")
    a=semantics.anchors.at(np.arange(len(A19),dtype=np.int64))
    # Verified pointers only, retain candidate values as provenance without
    # interpreting them as semantic truth or authoritative groups.
    packet=source.A_packet;row=a.value;valid=row>=0
    _guard(np.all(row[valid]<len(packet.parent)) and
           np.array_equal(a.source_id[valid],packet.source_node_ids[row[valid]]),"SOURCE_ROLE_POINTER")
    view=partition_current_graph_v1(packet.coordinates.decode(),packet.parent,
                packet.source_node_ids,row,a.verified_positive_mask)
    from dataclasses import replace
    return replace(view,source_scope_sha256=source_scope_sha256,
                   articulation_packet_sha256=articulation_packet_sha256,
                   frame_evidence_sha256=frame_evidence_sha256)
