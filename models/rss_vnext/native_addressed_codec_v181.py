"""Source encoder / standalone native addressed codec candidate.

Uses the existing native TESSA, AXIS, MIRA and LBS owners; does not run
IRIS/FLOW, auto-repair, admission, or source lookup during replay.
"""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np
import torch
from .material_record_codec_v1 import MaterialRecordCodeV1
from .material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from .material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
from .material_record_structure_packet_v181 import (
    encode_native_structure_v181, decode_native_structure_v181, FIELDS172,
    MAX_VERTICES170, MAX_FACES170)
from .native_addressed_residual_v181 import (
    NativeResidualCodecV181, encode_residual_v181, decode_residual_v181,
    validate_support179, mask179, require180)
from .material_canonical_frame_v1 import CanonicalGridAdapterV1
from .factory_reference_layer_bank_v1 import digest_json
from .native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA="BUSTED.NativeAddressedCodecCandidate.v1"
MAX_PACKET_BYTES=128*1024*1024
BASE_FIELDS={"latent","structure","token_ids","vertex_latent","joint_latent"}
EXT_FIELDS={"axis_order","graph_sha256","count","r","raw","weight",
            "axis_code","origin_code","geometry_code"}

def _finite(x):return bool(torch.isfinite(x).all())

def native_addressed_codec_pins_v181(model,codec):
    """Bind actual owner state rather than trusting a packet's claimed pins."""
    from .native_material_training_v1 import frozen_material_stage_state_sha256_v1
    d=model.tessa.material_domain
    require180(d.record_codec.revision==ADDRESS_ANCHORED_REVISION and
        type(codec) is NativeResidualCodecV181 and
        getattr(model.axis,"v155_latent_parent",None) is not None and
        getattr(model.axis,"v156_latent_mechanics",None) is not None and
        model.mira.native_dual_relation is not None and
        not any(m.training for m in model.modules()) and
        not any(m.training for m in codec.modules()),"DECODER_OWNER_POLICY")
    return dict(schema=SCHEMA,revision=ADDRESS_ANCHORED_REVISION,
        config=digest_json(asdict(model.cfg)),
        native=frozen_material_stage_state_sha256_v1(model),
        residual=digest_json({k:tensor_sha256_v1(t) for k,t in codec.state_dict().items()}))

@torch.no_grad()
def native_addressed_base_from_verified_result_v181(result):
    """Encoder-only conversion of an existing exact reviewed projection result.

    Does not mint or extend F16. The raw-to-flat correspondence never enters
    the packet. Caller retains that correspondence on the evaluation side.
    """
    z=result["latent"];t=result["native_record_targets"]
    flat=t.raw_vertex_ids.long()
    require180(torch.equal(flat.sort().values,torch.arange(len(flat),device=flat.device)) and
        torch.equal(t.raw_to_flat[flat],torch.arange(len(flat),device=flat.device)) and
        torch.equal(z.surface.cells.cpu(),t.record_cells.cpu()),"ENCODER_RECORD_JOIN")
    zv,zj=result["native_dual_latents"]
    ids=result["source_fsq_ids"]
    if ids.ndim==3 and ids.shape[0]==1:ids=ids[0]
    return dict(latent=z,structure=encode_native_structure_v181(t.record_cells,t.counts,t.face_addresses),
        token_ids=ids.detach().long().clone(),vertex_latent=zv[flat].detach().float().clone(),
        joint_latent=zj.detach().float().clone())

@torch.no_grad()
def decode_native_addressed_base_v181(model,payload,*,max_candidate_slots,max_weights,max_faces,explicit_parents=None):
    """Actual source-free V172 base; typed structure is explicit D, not inferred."""
    from . import native_material_training_v1 as mt
    d=model.tessa.material_domain
    require180(set(payload)==BASE_FIELDS and d.record_codec.revision==ADDRESS_ANCHORED_REVISION and
        not any(m.training for m in model.modules()) and
        all(type(x) is int and x>0 for x in (max_candidate_slots,max_weights,max_faces)),
        "BASE_POLICY")
    z=payload["latent"]
    require180(type(z) is CoupledMaterialRecordLatentsV1 and z.articulation.ndim==3 and
        z.articulation.shape[0]==1 and z.articulation.shape[-1]==d.latent and
        z.surface.cells.ndim==2 and z.surface.cells.shape[-1]==3 and
        z.surface.cells.dtype==torch.long and
        z.surface.codes.shape==(len(z.surface.cells),d.record_codec.code_width) and
        _finite(z.surface.codes) and _finite(z.articulation),"LATENT_DOMAIN")
    j=z.articulation.shape[1]
    require180(4<=j<=min(512,d.joint_cap) and
        len(z.surface.cells)*d.record_codec.policy.max_vertices<=max_candidate_slots,
        "BASE_CAPACITY")
    # Validate exact structure, cardinality and allocation limits before opening.
    structure=decode_native_structure_v181(payload["structure"],z.surface.cells,
        slot_cap=d.record_codec.policy.max_vertices)
    n=int(structure["record_count"].sum())
    require180(n<=d.vertex_cap and n*j<=max_weights and len(structure["faces"])<=max_faces,
        "BASE_RESOURCE_HOLD")
    for key,shape,dtype in (("token_ids",(j,4),torch.long),("vertex_latent",(n,16),torch.float32),
                             ("joint_latent",(j,16),torch.float32)):
        x=payload[key]
        require180(x.shape==shape and x.dtype==dtype and x.device==z.articulation.device and _finite(x),
                   "BASE_CODE_"+key)
    opened,ah=d.decode_native_records_v1(z)
    real=opened.realize(structure["record_count"].to(opened.xyz.device))
    faces=structure["faces"].to(real.xyz.device)
    out=d.record_mechanics_view_v1(real.xyz[None],real.features[None],ah)
    support=torch.cat((out.xyz[0].double(),z.articulation[0,:,:3].double()),0)
    adapter=CanonicalGridAdapterV1.from_extent(support.amin(0),support.amax(0),fill=1.)
    semantic=mt._material_semantic_context(model,out,faces)
    memory=mt._memory(model,out,faces,semantic_context=semantic)
    core=mt.read_native_factorized_core_v1(model,out,memory,adapter,latent=z,**({} if explicit_parents is None else {"explicit_parents":explicit_parents}))
    order=list(core["material_order"]);parents=core["parents"]
    require180(sorted(order)==list(range(j)) and not core["fit_parent_addresses"],"BASE_GRAPH")
    context,_,_=mt._surface_context(model,out,faces,native_incidence_only=True)
    skin=model.mira.decode_native_dual_skin_v1(context[0].float(),out.xyz[0].float(),
        core["joint_hidden"].float(),core["joint_xyz"].float(),parents,payload["token_ids"][order],
        payload["vertex_latent"],payload["joint_latent"][order])
    require180(skin.shape==(n,j) and _finite(skin) and bool((skin>=0).all()) and
        torch.allclose(skin.sum(-1),torch.ones_like(skin[:,0]),rtol=0,atol=1e-6),"BASE_SIMPLEX")
    return dict(out=out,core=core,skin=skin,faces=faces,offsets=real.offsets,
        counts=structure["record_count"],report={"raw_parents":list(core["graph_identity"]["native_parents"])})

@torch.no_grad()
def encode_native_addressed_packet_v181(model,codec,result,source_targets,*,limits):
    """After the existing source review/binder, build an unqualified model D/Z.
    Source targets retain full skin; the K4 candidate explicitly holds >4.
    """
    pins=native_addressed_codec_pins_v181(model,codec)
    payload=native_addressed_base_from_verified_result_v181(result)
    base=decode_native_addressed_base_v181(model,payload,**limits)
    targets=align_native_addressed_targets_v181(base,result,source_targets)
    ext=encode_residual_v181(base,codec,targets)
    return payload,ext,pins

@torch.no_grad()
def align_native_addressed_targets_v181(base,result,source_targets):
    """Identical encoder-side join for packet encoding and fit-only training."""
    t=result["native_record_targets"];flat=t.raw_vertex_ids
    parents=tuple(source_targets["parents"])
    require180(tuple(base["core"]["graph_identity"]["native_parents"])==parents,"SOURCE_GRAPH_JOIN")
    order=list(base["core"]["material_order"])
    device=base["skin"].device
    tt=lambda a:a.detach().to(device=device,dtype=torch.float32)
    pose=source_targets["pose"]
    targets=dict(bind_xyz=tt(source_targets["bind_xyz"])[flat.to(device)],
        bind_parameters=tt(source_targets["bind_parameters"])[order],
        skin=tt(source_targets["skin"])[flat.to(device)][:,order],
        pose={k:tt(pose[k]) if k=="output_origin_offset" else tt(pose[k])[order]
              for k in ("translation","rotation6d","logscale","output_origin_offset")})
    return targets

@torch.no_grad()
def decode_native_addressed_packet_v181(model,codec,payload,ext,*,expected_pins,limits,explicit_parents=None):
    """No source object, source ID, targets, source topology or fit parents."""
    require180(native_addressed_codec_pins_v181(model,codec)==expected_pins,"CHECKPOINT_PIN")
    base=decode_native_addressed_base_v181(model,payload,**limits,**({} if explicit_parents is None else {"explicit_parents":explicit_parents}))
    out=decode_residual_v181(base,codec,ext)
    return {**out,"faces":base["faces"],"record_offsets":base["offsets"],
            "compiler_admission":False,"training_admission":False,"generated_from_image":False}

def _bits_pack(x,width):
    a=x.detach().cpu().numpy().astype(np.int64).reshape(-1)
    require180(1<=width<=16 and bool(((a>=0)&(a<(1<<width))).all()),"SYMBOL_RANGE")
    b=((a[:,None]>>np.arange(width)[None,:])&1).astype(np.uint8).reshape(-1)
    return torch.from_numpy(np.packbits(b,bitorder="little").copy())

def _bits_unpack(raw,n,width):
    require180(raw.dtype==torch.uint8 and raw.ndim==1 and 0<=n<=MAX_VERTICES170*4 and
        1<=width<=16 and len(raw)==(n*width+7)//8,"BIT_LANE_SHAPE")
    a=np.unpackbits(raw.cpu().numpy(),bitorder="little")
    require180(not bool(a[n*width:].any()),"NONZERO_PADDING")
    return torch.from_numpy((a[:n*width].reshape(n,width).astype(np.int64)*(1<<np.arange(width))).sum(1))

def _cpu(x):return x.detach().cpu().contiguous().clone()

KEYS={"cells","surface","articulation","fsq","vertex_code","joint_code","axis_code",
      "origin_code","geometry_code","mira_count","mira_rank","mira_raw_joint",
      "mira_weight","axis_order"}|{"structure_"+k for k in FIELDS172}

def save_native_addressed_packet_v181(path,payload,ext,*,pins):
    """Safetensors, binary support fields; explicit new candidate schema."""
    from safetensors.torch import save_file
    z=payload["latent"];j=z.articulation.shape[1];n=len(ext["count"])
    active=validate_support179(ext["count"],ext["r"],j);mask=mask179(ext["count"])
    width=math.ceil(math.log2(j))
    t=dict(cells=_cpu(z.surface.cells),surface=_cpu(z.surface.codes),articulation=_cpu(z.articulation),
        fsq=_cpu(payload["token_ids"]),vertex_code=_cpu(payload["vertex_latent"]),
        joint_code=_cpu(payload["joint_latent"]),axis_code=_cpu(ext["axis_code"]),
        origin_code=_cpu(ext["origin_code"]),geometry_code=_cpu(ext["geometry_code"]),
        axis_order=_cpu(ext["axis_order"]),mira_count=_bits_pack(ext["count"]-1,2),
        mira_rank=_bits_pack(ext["r"][active],width),mira_raw_joint=_bits_pack(ext["raw"][active],width),
        mira_weight=_cpu(ext["weight"][mask]))
    structure={}
    for k,l in payload["structure"].items():
        t["structure_"+k]=torch.from_numpy(np.frombuffer(l["raw"],dtype=np.uint8).copy())
        structure[k]={a:l[a] for a in ("rows","width","sha256")}
    meta=dict(schema=SCHEMA,pins=pins,vertices=n,joints=j,records=len(z.surface.cells),
        rankbits=width,active_ranks=int(active.sum()),active_weights=int(mask.sum()),
        structure=structure,graph_sha256=ext["graph_sha256"])
    require180(set(t)==KEYS and set(ext)==EXT_FIELDS,"FILE_FIELDS")
    path=Path(path)
    save_file(t,str(path),metadata={"packet":json.dumps(meta,sort_keys=True,separators=(",",":"))})
    require180(0<path.stat().st_size<=MAX_PACKET_BYTES,"FILE_SIZE")
    return sha256(path.read_bytes()).hexdigest()

def read_native_addressed_packet_v181(path,*,expected_sha256,expected_pins,device):
    """Strictly bounded file with exact external digest and model pins."""
    path=Path(path)
    require180(path.is_file() and 0<path.stat().st_size<=MAX_PACKET_BYTES,"FILE_SIZE")
    raw_bytes=path.read_bytes()
    require180(sha256(raw_bytes).hexdigest()==expected_sha256,"FILE_HASH")
    # Deserialize the exact bytes verified above, not a reopened mutable path.
    from safetensors.torch import load
    size=int.from_bytes(raw_bytes[:8],"little")
    require180(0<size<=1024*1024 and size+8<=len(raw_bytes),"HEADER_SIZE")
    header=json.loads(raw_bytes[8:8+size])
    require180(set(header)==KEYS|{"__metadata__"} and set(header["__metadata__"])=={"packet"},"FILE_FIELDS")
    meta=json.loads(header["__metadata__"]["packet"])
    require180(set(meta)=={"schema","pins","vertices","joints","records","rankbits","active_ranks",
        "active_weights","structure","graph_sha256"} and meta["schema"]==SCHEMA and meta["pins"]==expected_pins,
        "DECODER_VERSION")
    n,j,p=meta["vertices"],meta["joints"],meta["records"]
    require180(type(n) is int and 1<=n<=MAX_VERTICES170 and type(j) is int and 4<=j<=512 and
        type(p) is int and 1<=p<=n and meta["rankbits"]==math.ceil(math.log2(j)),"CARDINALITY")
    t=load(raw_bytes)
    expected=dict(cells=(p,3),fsq=(j,4),vertex_code=(n,16),joint_code=(j,16),
        axis_code=(j,21),origin_code=(1,3),geometry_code=(n,3),axis_order=(j,))
    for k,shape in expected.items():
        require180(t[k].shape==shape and t[k].dtype==(torch.long if k in ("cells","fsq","axis_order") else torch.float32)
                   and _finite(t[k]),"TENSOR_"+k)
    require180(t["surface"].ndim==2 and len(t["surface"])==p and 0<t["surface"].shape[-1]<=2048 and
        t["articulation"].ndim==3 and t["articulation"].shape[:2]==(1,j) and
        3<t["articulation"].shape[-1]<=2048 and all(t[k].dtype in (torch.float16,torch.bfloat16,torch.float32)
        and _finite(t[k]) for k in ("surface","articulation")),"LATENT_SHAPE")
    count=_bits_unpack(t["mira_count"],n,2)+1; nr=int(count.sum());mask=mask179(count)
    active=torch.arange(4)[None]<count[:,None]; nw=int(mask.sum())
    require180(nr==meta["active_ranks"] and nw==meta["active_weights"] and
        t["mira_weight"].shape==(nw,) and t["mira_weight"].dtype==torch.float32 and _finite(t["mira_weight"]),"WEIGHT_SHAPE")
    r=torch.zeros(n,4,dtype=torch.long);r[active]=_bits_unpack(t["mira_rank"],nr,meta["rankbits"])
    validate_support179(count,r,j)
    raw=torch.zeros_like(r);raw[active]=_bits_unpack(t["mira_raw_joint"],nr,meta["rankbits"])
    eq=(raw[:,:,None]==raw[:,None,:])&active[:,:,None]&active[:,None,:]
    require180(bool(((raw>=0)&(raw<j)).all()) and not bool((eq&~torch.eye(4,dtype=torch.bool)[None]).any()),"RAW_SUPPORT")
    order=t["axis_order"]
    require180(torch.equal(order.sort().values,torch.arange(j)),"AXIS_ORDER")
    gh=meta["graph_sha256"]
    require180(type(gh) is str and len(gh)==64 and all(c in "0123456789abcdef" for c in gh),"GRAPH_DIGEST")
    wire={}
    require180(set(meta["structure"])==set(FIELDS172),"STRUCTURE_FIELDS")
    for k in FIELDS172:
        lane=t["structure_"+k];h=meta["structure"][k]
        require180(lane.dtype==torch.uint8 and lane.ndim==1 and set(h)=={"rows","width","sha256"},"STRUCTURE_LANE")
        wire[k]={**h,"raw":lane.numpy().tobytes()}
    structure=decode_native_structure_v181(wire,t["cells"],slot_cap=63)
    require180(int(structure["record_count"].sum())==n,"STRUCTURE_CARDINALITY")
    weight=torch.zeros(n,3);weight[mask]=t["mira_weight"]
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(t["cells"].to(device),t["surface"].to(device)),t["articulation"].to(device))
    payload=dict(latent=z,structure=wire,token_ids=t["fsq"].to(device),vertex_latent=t["vertex_code"].to(device),joint_latent=t["joint_code"].to(device))
    ext={k:x.to(device) for k,x in dict(count=count,r=r,raw=raw,weight=weight,axis_order=order,
        axis_code=t["axis_code"],origin_code=t["origin_code"],geometry_code=t["geometry_code"]).items()}
    ext["graph_sha256"]=gh
    return payload,ext
