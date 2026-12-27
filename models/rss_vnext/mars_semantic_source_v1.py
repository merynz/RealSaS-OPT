"""Externally pinned, source-only sparse MARS semantic evidence readback.
Verified claims and reviewed candidates differ. Neither admits training,
removal, actuation, attachment, Factory, V181 or image inference.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import numpy as np
from .mars_source_core_v1 import (MarsSourceCoreV1, SOURCE_PURPOSE, _manifest,
    _packet, _npz, _hex, _immutable_array, _int_array, _require)

SCHEMA="MARS_SOURCE_SEMANTIC_READBACK_V1"
PURPOSE="SOURCE_SEMANTIC_READBACK_ONLY"
A19=("pelvis","lumbar","chest","neck","head","clavicle_l","shoulder_l",
     "elbow_l","wrist_l","clavicle_r","shoulder_r","elbow_r","wrist_r",
     "hip_l","knee_l","ankle_l","hip_r","knee_r","ankle_r")
BODY=("root_pelvis","torso","neck_head","left_arm","right_arm","left_hand",
      "right_hand","left_leg","right_leg","left_foot","right_foot")
AUX=("skirt","cape","garment_other","hair","wing","tail","extra_limb",
     "flexible_appendage","horn","ornament","equipment","sleeve","collar","face")
MORPHOLOGY=BODY+AUX
SLR=("anatomy","garment","hair","accessory")
PREDICATES=("twist","correction","muscle")

class SemanticState(IntEnum):
    NO_SOURCE_SUPERVISION=0
    VERIFIED_POSITIVE=1
    VERIFIED_NEGATIVE=2
    WITHHELD_AMBIGUOUS=3
    NOT_APPLICABLE=4

def _guard(condition,msg):
    _require(condition,"SEMANTIC_"+msg)

def _ints(x,n,lo,hi,name):
    _guard(_int_array(x) and x.ndim==1 and len(x)==n and
           np.all(x>=lo) and np.all(x<=hi),name)
    return x.astype(np.int64,copy=False)

def _rows(x,n,extent,name):
    return _ints(x,n,0,extent-1,name)

def _length(x):
    _guard(_int_array(x) and x.ndim==1,"ROW_VECTOR")
    return len(x)

def _states(x,n,*,negative=False):
    s=_ints(x,n,0,4,"STATE_DOMAIN")
    _guard(negative or not np.any(s==SemanticState.VERIFIED_NEGATIVE),
           "NEGATIVE_CATEGORICAL")
    return s

def _candidate(value,state):
    return (value>=0)&((state==SemanticState.NO_SOURCE_SUPERVISION)|
                       (state==SemanticState.WITHHELD_AMBIGUOUS))

def _values(x,s,hi):
    v=_ints(x,len(s),-1,hi,"VALUE_DOMAIN")
    p=s==SemanticState.VERIFIED_POSITIVE;c=_candidate(v,s)
    _guard(np.all(v[p]>=0) and np.all(v[~(p|c)]==-1),"VALUE_STATE")
    _guard(np.all((s!=SemanticState.NO_SOURCE_SUPERVISION)|c),"EMPTY_RECORD")
    return v

@dataclass(frozen=True)
class EvidenceQuery:
    value: np.ndarray
    state: np.ndarray
    source_id: np.ndarray
    @property
    def verified_positive_mask(self):return self.state==SemanticState.VERIFIED_POSITIVE
    @property
    def verified_negative_mask(self):return self.state==SemanticState.VERIFIED_NEGATIVE
    @property
    def reviewed_candidate_mask(self):return _candidate(self.value,self.state)

@dataclass(frozen=True)
class SourceEvidenceReadout:
    """Immutable sparse table; source IDs are provenance, never features."""
    key: np.ndarray
    value: np.ndarray
    state: np.ndarray
    source_id: np.ndarray
    extent: int
    subextent: int=1
    def at(self,rows,subrows=None):
        q=np.asarray(rows);_guard(q.ndim==1,"QUERY_SHAPE")
        q=_rows(q,len(q),self.extent,"QUERY_ROW")
        if self.subextent!=1:
            q=q*self.subextent+_rows(np.asarray(subrows),len(q),self.subextent,"QUERY_SUBROW")
        else:_guard(subrows is None,"QUERY_SUBROW")
        at=np.searchsorted(self.key,q)
        hit=np.flatnonzero(at<len(self.key));hit=hit[self.key[at[hit]]==q[hit]]
        v=np.full(len(q),-1,np.int64);s=np.zeros(len(q),np.uint8);ids=v.copy()
        v[hit]=self.value[at[hit]];s[hit]=self.state[at[hit]];ids[hit]=self.source_id[at[hit]]
        return EvidenceQuery(*map(_immutable_array,(v,s,ids)))

def _table(key,value,state,source_id,extent,subextent=1):
    _guard(len(key)==len(value)==len(state)==len(source_id) and
           np.all(np.diff(key)>0),"KEY_ORDER_OR_DUPLICATE")
    return SourceEvidenceReadout(*map(_immutable_array,(key.astype(np.int64),
        value.astype(np.int64),state.astype(np.uint8),source_id.astype(np.int64))),extent,subextent)

def _empty(extent,subextent=1):
    a=np.empty(0,np.int64)
    return _table(a,a,a,a,extent,subextent)

def _graph_ids(z,source,row):
    ids=_ints(z["source_node_id"],len(row),0,np.iinfo(np.int64).max,"SOURCE_NODE_ID")
    _guard(np.array_equal(ids,source.A_packet.source_node_ids[row]),"GRAPH_POINTER")
    return ids

def _anchor(z,source):
    n=_length(z["role"]);role=_rows(z["role"],n,len(A19),"A19_ROLE")
    s=_states(z["state"],n,negative=True)
    row=_values(z["graph_row"],s,len(source.A_packet.parent)-1)
    ids=_ints(z["source_node_id"],n,-1,np.iinfo(np.int64).max,"A19_NODE_ID")
    has=row>=0;verified=s==SemanticState.VERIFIED_POSITIVE
    _guard(np.all(ids[~has]==-1) and
           np.array_equal(ids[has],source.A_packet.source_node_ids[row[has]]),"A19_POINTER")
    _guard(len(np.unique(row[verified]))==int(verified.sum()),"A19_POSITIVE_ALIAS")
    # Pointer evidence does not impose a universal graph topology.
    return _table(role,row,s,ids,len(A19))

def _graph_category(z,source,max_value,name):
    n=_length(z["graph_row"]);count=len(source.A_packet.parent)
    row=_rows(z["graph_row"],n,count,name+"_ROW");ids=_graph_ids(z,source,row)
    s=_states(z["state"],n);v=_values(z["value"],s,max_value)
    return _table(row,v,s,ids,count)

def _slr(z,source):
    n=_length(z["face_row"]);count=len(source.M_packet.faces)
    row=_rows(z["face_row"],n,count,"FACE_ROW")
    ids=_ints(z["source_face_id"],n,0,np.iinfo(np.int64).max,"SOURCE_FACE_ID")
    _guard(len(np.unique(ids))==n,"SOURCE_FACE_DUPLICATE")
    corners=z["ordered_corners"]
    _guard(_int_array(corners) and corners.shape==(n,3) and
           np.array_equal(corners,source.M_packet.faces[row]),"FACE_CORNER_BINDING")
    # Raw source face IDs are caller-pinned review provenance, not regenerated.
    s=_states(z["state"],n);v=_values(z["value"],s,len(SLR)-1)
    return _table(row,v,s,ids,count)

def _predicate(z,source):
    n=_length(z["graph_row"]);count=len(source.A_packet.parent)
    row=_rows(z["graph_row"],n,count,"PREDICATE_ROW");ids=_graph_ids(z,source,row)
    pred=_rows(z["predicate"],n,len(PREDICATES),"PREDICATE_ID")
    s=_states(z["state"],n,negative=True)
    _guard(np.all(s!=SemanticState.NO_SOURCE_SUPERVISION),"EMPTY_PREDICATE_RECORD")
    v=np.where(s==SemanticState.VERIFIED_POSITIVE,1,np.where(s==SemanticState.VERIFIED_NEGATIVE,0,-1))
    return _table(row*len(PREDICATES)+pred,v,s,ids,count,len(PREDICATES))

@dataclass(frozen=True)
class MarsSemanticSourceV1:
    anchors: SourceEvidenceReadout
    joint_morphology: SourceEvidenceReadout
    slr_face_role: SourceEvidenceReadout
    part_instance: SourceEvidenceReadout
    joint_function: SourceEvidenceReadout
    source_scope_sha256: str
    face_corner_scope_sha256: str
    articulation_packet_sha256: str
    evidence_manifest_sha256: str
    frame_evidence_sha256: str|None
    purpose: str=PURPOSE
    source_only: bool=True
    training_admission: bool=False
    production_admission: bool=False
    teacher_admission: bool=False
    image_inference_allowed: bool=False

FIELDS={
    "anchors":("role","graph_row","source_node_id","state"),
    "joint_morphology":("graph_row","source_node_id","value","state"),
    "slr_face_role":("face_row","source_face_id","ordered_corners","value","state"),
    "part_instance":("graph_row","source_node_id","value","state"),
    "joint_function":("graph_row","source_node_id","predicate","state"),
}

def load_mars_semantic_source_v1(evidence_root,source,*,evidence_manifest_sha256,
                                 purpose,frame_evidence_sha256=None):
    """The external pin authorizes asserted qualifications, not independent
    truth of a review. Exact actor, graph/face and source manifest binding
    is checked before packet read. Separate frame pin is optional; it does
    not rotate or relabel source physics. Omitted fields are masked.
    Surface morphology, editable instance/removal and attachment are not
    inferred from these categorical fields or source W.
    """
    _guard(purpose==PURPOSE and isinstance(source,MarsSourceCoreV1) and
           source.purpose==SOURCE_PURPOSE and source.source_binding is not None and
           source.M_packet is not None and source.A_packet is not None,"SOURCE_DOMAIN")
    actor=source.source_actor_key
    _guard(isinstance(actor,str) and actor not in ("",".","..") and Path(actor).name==actor
           and "/" not in actor and "\\" not in actor,"ACTOR_KEY")
    root=Path(evidence_root);m=_manifest(root,evidence_manifest_sha256)
    _guard(set(m)=={"schema","purpose","source_only","source_manifest_sha256",
                    "weight_manifest_sha256","admission","actors"} and
           m["schema"]==SCHEMA and m["purpose"]==PURPOSE and m["source_only"] is True and
           m["source_manifest_sha256"]==source.source_manifest_sha256 and
           m["weight_manifest_sha256"]==source.weight_manifest_sha256 and
           isinstance(m["admission"],dict) and
           set(m["admission"])=={"training","production","teacher","image_inference"} and
           all(x is False for x in m["admission"].values()),"MANIFEST_BINDING")
    _guard(isinstance(m["actors"],dict) and actor in m["actors"],"ACTOR_MISSING")
    rec=m["actors"][actor];b=source.source_binding
    expected={"source_scope_sha256":b.source_scope_sha256,
              "face_corner_scope_sha256":b.face_corner_scope_sha256,
              "articulation_packet_sha256":b.articulation_packet_sha256,
              "material_packet_sha256":b.material_packet_sha256}
    _guard(isinstance(rec,dict) and set(rec)=={"binding","frame_evidence_sha256","fields"} and
           rec["binding"]==expected,"ADDRESS_SCOPE")
    frame=rec["frame_evidence_sha256"]
    _guard((frame is None or _hex(frame)) and frame==frame_evidence_sha256,"FRAME_PIN")
    _guard(isinstance(rec["fields"],dict) and set(rec["fields"])<=set(FIELDS),"FIELD_NAMES")
    J=len(source.A_packet.parent);F=len(source.M_packet.faces)
    out=dict(anchors=_empty(len(A19)),joint_morphology=_empty(J),slr_face_role=_empty(F),
             part_instance=_empty(J),joint_function=_empty(J,len(PREDICATES)))
    for name,field in rec["fields"].items():
        _guard(isinstance(field,dict) and set(field)=={"file","evidence_pins"} and
               isinstance(field["evidence_pins"],list) and 0<len(field["evidence_pins"])<=32 and
               all(_hex(x) for x in field["evidence_pins"]) and
               len(set(field["evidence_pins"]))==len(field["evidence_pins"]),"REVIEW_PINS")
        f=field["file"]
        _guard(isinstance(f,dict) and set(f)=={"sha256","bytes"} and
               type(f["bytes"]) is int and f["bytes"]>=0,"PACKET_RECORD")
        z=_npz(_packet(root,actor+"/"+name+".npz",f),FIELDS[name])
        if name=="anchors":out[name]=_anchor(z,source)
        elif name=="joint_morphology":out[name]=_graph_category(z,source,len(MORPHOLOGY)-1,"MORPH")
        elif name=="slr_face_role":out[name]=_slr(z,source)
        elif name=="part_instance":out[name]=_graph_category(z,source,2**31-1,"PART")
        elif name=="joint_function":out[name]=_predicate(z,source)
    return MarsSemanticSourceV1(**out,source_scope_sha256=b.source_scope_sha256,
        face_corner_scope_sha256=b.face_corner_scope_sha256,
        articulation_packet_sha256=b.articulation_packet_sha256,
        evidence_manifest_sha256=evidence_manifest_sha256,frame_evidence_sha256=frame)
