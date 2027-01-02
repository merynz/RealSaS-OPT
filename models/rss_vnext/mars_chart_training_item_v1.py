"""Exact source teacher item for the opt-in chart-first MARS candidate.

Separates the single-image Flow condition from source target lanes. Does not
mint visual, source, license, family, optimizer or training admission.
"""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping
import json
import numpy as np
from .mars_source_core_v1 import _npz,MAX_PACKET_BYTES
from .mars_chart_z_v1 import read_mars_chart_packet_v1, MarsChartPacketV1
from .experts.axis.native_graph_first_candidate_v1 import native_graph_order_v1
from .material_record_structure_packet_v181 import MAX_VERTICES170,MAX_FACES170

SCHEMA="MARS_CHART_TEACHER_ITEM_V1"
SKIN,RIGID,MORPH,UNKNOWN=1,2,3,0
MANIFEST={"schema","actor","source_original_sha","split","family","rights_state","view","source_image_sha",
          "feature_extractor_sha","geometry_model_sha","geometry_encoder_sha","source_visual_reviewed","training_admission","files","distance_limit"}
FILES={"chart","mesh","physical","dino512","dino1024","dino_receipt"}
PHYSICAL_FIELDS={
 "source_face_row","source_face_id","source_barycentric","source_distance","source_geometric_known",
 "source_ambiguity_mask","source_row_kind","row_valid","support_raw","support_weight","support_count",
 "raw_interpolated_support_count","source_skin_known","source_rigid_owner_known","morph_hold",
 "vertex_component","reference_xyz","faces","component_to_source_chart","parents","bind_parameters",
 "translation","rotation6d","logscale","output_origin_offset","extent","source_native_ids",
 "source_local_basis_parity","source_bind_declared","training_admission"}
MESH_FIELDS={"vertices","faces","vertex_component"}
DINO_FIELDS={"cond","neg_cond"}

def _need(ok,why):
    if not ok:raise ValueError("MARS_TEACHER_ITEM_"+why)

def _is_sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def _array(x,shape,dtype,key):
    _need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype==np.dtype(dtype),"ARRAY_"+key)
    if x.dtype.kind=="f":_need(np.isfinite(x).all(),"NONFINITE_"+key)
    return x

def _frozen(a):return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=a.dtype).reshape(a.shape)

def _json(data):
    def pairs(items):
        d={}
        for k,v in items:
            _need(k not in d,"DUPLICATE_JSON");d[k]=v
        return d
    def fail(x):raise ValueError("MARS_TEACHER_ITEM_NONFINITE_JSON")
    return json.loads(data,object_pairs_hook=pairs,parse_constant=fail)

@dataclass(frozen=True)
class ChartTeacherItemV1:
    """Single-view conditions and explicit chart/physical targets, not trainer approval."""
    condition: Mapping[str,np.ndarray]
    chart: MarsChartPacketV1
    physical_targets: Mapping[str,np.ndarray]
    loss_masks: Mapping[str,np.ndarray]
    evaluation_addresses: Mapping[str,np.ndarray]
    provenance: Mapping
    training_admission: bool=False
    optimizer_admission: bool=False

def load_chart_teacher_item_v1(manifest_bytes:bytes,files:Mapping[str,bytes],*,expected_manifest_sha256:str,
        max_chart_rows:int,max_chart_links:int,max_components:int,max_dense_weights:int=10_000_000)->ChartTeacherItemV1:
    _need(type(manifest_bytes) is bytes and len(manifest_bytes)<=1<<20 and _is_sha(expected_manifest_sha256)
          and sha256(manifest_bytes).hexdigest()==expected_manifest_sha256,"MANIFEST_PIN")
    m=_json(manifest_bytes)
    _need(type(m) is dict and set(m)==MANIFEST and m["schema"]==SCHEMA,"MANIFEST_FIELDS")
    _need(m["training_admission"] is False and m["source_visual_reviewed"] is True,"SOURCE_GATE")
    _need(m["split"] in ("TRAIN","VAL","TEST","UNASSIGNED") and isinstance(m["actor"],str) and bool(m["actor"])
          and isinstance(m["family"],str) and bool(m["family"]) and isinstance(m["view"],str) and bool(m["view"])
          and isinstance(m["rights_state"],str) and m["rights_state"]!="REJECTED","SCOPE")
    _need(all(_is_sha(m[k]) for k in ("source_original_sha","source_image_sha","feature_extractor_sha","geometry_model_sha","geometry_encoder_sha")),"SOURCE_PINS")
    _need(type(m["distance_limit"]) in (int,float) and 0<m["distance_limit"]<=4/512,"DISTANCE_POLICY")
    _need(set(files)==FILES and type(m["files"]) is dict and set(m["files"])==FILES,"FILE_KEYS")
    for k in FILES:
        p=m["files"][k];b=files[k]
        _need(type(p) is dict and set(p)=={"sha256","bytes"} and _is_sha(p["sha256"]) and
              type(b) is bytes and 0<len(b)<=MAX_PACKET_BYTES and type(p["bytes"]) is int and p["bytes"]==len(b)
              and sha256(b).hexdigest()==p["sha256"],"FILE_PIN_"+k)
    chart=read_mars_chart_packet_v1(files["chart"],expected_sha256=m["files"]["chart"]["sha256"],
       max_rows=max_chart_rows,max_links=max_chart_links,max_components=max_components)
    g=_npz(files["mesh"],MESH_FIELDS);p=_npz(files["physical"],PHYSICAL_FIELDS)
    n=len(g["vertices"]);nf=len(g["faces"]);j=len(p["parents"])
    _need(0<n<=MAX_VERTICES170 and 0<nf<=MAX_FACES170 and 4<=j<=512 and n*j<=max_dense_weights,"CAPACITY")
    x=_array(g["vertices"],(n,3),np.float32,"XYZ");face=g["faces"];c=g["vertex_component"]
    _need(face.dtype.kind in "iu" and face.shape==(nf,3) and (face>=0).all() and (face<n).all()
          and c.dtype.kind in "iu" and c.shape==(n,) and np.array_equal(np.unique(c),np.unique(chart.labels))
          and np.all(c[face]==c[face[:,0],None]) and len(np.unique(face))==n,"MESH_INCIDENCE")
    _need(np.array_equal(x,p["reference_xyz"]) and np.array_equal(face,p["faces"]) and
          np.array_equal(c,p["vertex_component"]),"PHYSICAL_OCCURRENCE_JOIN")
    cm=p["component_to_source_chart"]
    _need(cm.dtype.kind in "iu" and cm.shape==(len(np.unique(c)),2) and (cm>=0).all() and
          np.array_equal(np.sort(cm[:,0]),np.unique(c)),"COMPONENT_ADDRESS")
    _need(p["training_admission"].shape==() and p["training_admission"].dtype==np.dtype(bool)
          and not bool(p["training_admission"]),"TARGET_ADMISSION")
    _need(p["parents"].dtype==np.int64 and p["parents"].shape==(j,) and
        native_graph_order_v1(tuple(p["parents"].tolist()),allow_forest=True) is not None,"GRAPH")
    native=_array(p["source_native_ids"],(j,),np.int64,"OCCURRENCE")
    _need((native>=0).all() and len(np.unique(native))==j,"NATIVE_OCCURRENCE")
    for k,shape in (("bind_parameters",(j,15)),("translation",(j,3)),("rotation6d",(j,6)),
                    ("logscale",(j,3)),("output_origin_offset",(3,))):_array(p[k],shape,np.float32,k)
    extent=_array(p["extent"],(),np.float64,"EXTENT")
    _need(float(extent)>1e-5,"EXTENT_RANGE")
    parity=_array(p["source_local_basis_parity"],(j,),np.float64,"PARITY")
    _need(np.isin(parity,[-1,1]).all(),"PARITY_POLICY")
    binddecl=_array(p["source_bind_declared"],(j,),bool,"BIND_DECLARED")
    kind=_array(p["source_row_kind"],(n,),np.int64,"ROW_KIND")
    _need(np.isin(kind,[UNKNOWN,SKIN,RIGID,MORPH]).all(),"ROW_KIND_RANGE")
    valid=_array(p["row_valid"],(n,),bool,"VALID")
    geom=_array(p["source_geometric_known"],(n,),bool,"GEOMETRIC")
    ambiguity=_array(p["source_ambiguity_mask"],(n,),bool,"AMBIGUITY")
    skin=_array(p["source_skin_known"],(n,),bool,"SKIN_KNOWN")
    rigid=_array(p["source_rigid_owner_known"],(n,),bool,"RIGID_KNOWN")
    morph=_array(p["morph_hold"],(n,),bool,"MORPH_HOLD")
    dist=_array(p["source_distance"],(n,),np.float64,"DISTANCE")
    count=_array(p["support_count"],(n,),np.int64,"COUNT")
    true_count=_array(p["raw_interpolated_support_count"],(n,),np.int64,"RAW_COUNT")
    raw=_array(p["support_raw"],(n,4),np.int64,"SUPPORT_RAW")
    w=_array(p["support_weight"],(n,4),np.float32,"SUPPORT_WEIGHT")
    _need(np.array_equal(geom,dist<=m["distance_limit"]) and (dist>=0).all() and
          np.array_equal(skin,valid&(kind==SKIN)) and np.array_equal(rigid,valid&(kind==RIGID)) and
          np.array_equal(morph,kind==MORPH) and np.array_equal(valid,skin|rigid) and
          np.all(~valid|(geom&~ambiguity&(true_count>0)&(true_count<=4))) and
          np.all(~rigid|(count==1)),"MASK_AUTHORITY")
    active=np.arange(4)[None]<count[:,None]
    duplicate=(raw[:,:,None]==raw[:,None,:])&active[:,:,None]&active[:,None,:]&~np.eye(4,dtype=bool)[None]
    _need((count>=0).all() and (count<=4).all() and np.array_equal(count>0,valid) and
          np.array_equal(count[valid],true_count[valid]) and np.all((raw>=0)&(raw<j)) and
          np.all((raw==0)|active) and np.array_equal(w>0,active) and (w>=0).all() and
          np.allclose(w.sum(1),valid.astype(np.float32),atol=1e-6,rtol=0) and not duplicate.any(),"MASKED_SUPPORT")
    sf=_array(p["source_face_id"],(n,),np.int64,"SOURCE_FACE")
    fr=_array(p["source_face_row"],(n,),np.int64,"SOURCE_FACE_ROW")
    bary=_array(p["source_barycentric"],(n,3),np.float64,"BARY")
    _need((sf>=0).all() and (fr>=0).all() and (bary>=-1e-10).all() and
          np.allclose(bary.sum(1),1.,atol=1e-8,rtol=0),"SOURCE_EVAL_ADDRESS")
    rec=_json(files["dino_receipt"])
    _need(rec.get("status")=="PASS_DINO512_AND_1024" and rec.get("actor")==m["actor"] and
          rec.get("view")==m["view"] and rec.get("source_image_sha")==m["source_image_sha"] and
          rec.get("feature_extractor_sha")==m["feature_extractor_sha"] and
          rec.get("pixel_adapter")=="MIRROR_HORIZONTAL_FIXED_FULL_512_FRAME_BLACK_ALPHA_COMPOSITING" and
          rec.get("training_admission") is False,"DINO_RECEIPT")
    cond={}
    for resolution,nt in [(512,1029),(1024,4101)]:
        k="dino"+str(resolution);r=rec["features"][str(resolution)]
        _need(rec["artifact_pins"]["DINO_"+str(resolution)+".npz"]==m["files"][k]["sha256"] and
              r["actual"] is True and r["shape"]==[1,nt,1024] and r["stored_dtype"]=="float32","DINO_BINDING")
        z=_npz(files[k],DINO_FIELDS);positive=_array(z["cond"],(1,nt,1024),np.float32,"DINO_COND")
        neg=_array(z["neg_cond"],(1,nt,1024),np.float32,"DINO_NEG")
        _need(np.any(positive!=0) and not np.any(neg!=0),"DINO_NEGATIVE_POLICY")
        cond.update({k:_frozen(positive),k+"_unconditional":_frozen(neg)})
    # Model sees only image conditions. Source address evaluator is separate.
    # Translation fields stored in extent units, explicit denormalization is downstream.
    targets={k:_frozen(p[k]) for k in ("reference_xyz","faces","vertex_component","parents","bind_parameters",
               "translation","rotation6d","logscale","output_origin_offset","extent","support_count","support_raw","support_weight","source_row_kind")}
    masks=dict(physical=_frozen(valid),skin=_frozen(skin),rigid=_frozen(rigid),morph_hold=_frozen(morph),
               face_physical=_frozen(valid[face].all(1)),bind_declared=_frozen(binddecl))
    ev={k:_frozen(p[k]) for k in ("source_face_id","source_face_row","source_barycentric","source_distance",
        "source_native_ids","source_local_basis_parity","source_ambiguity_mask","component_to_source_chart","raw_interpolated_support_count")}
    provenance=dict(actor=m["actor"],view=m["view"],split=m["split"],family=m["family"],rights_state=m["rights_state"],
                    manifest_sha256=expected_manifest_sha256,source_original_sha=m["source_original_sha"],
                    geometry_model_sha=m["geometry_model_sha"],geometry_encoder_sha=m["geometry_encoder_sha"],all_rows_physical=bool(valid.all()))
    return ChartTeacherItemV1(MappingProxyType(cond),chart,MappingProxyType(targets),MappingProxyType(masks),
                             MappingProxyType(ev),MappingProxyType(provenance))
