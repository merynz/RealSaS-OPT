from __future__ import annotations

"""Lossless V8 mechanical candidate transport to the existing admission worker.

This archive contains the minimal typed state consumed by that worker, NOT a
new canonical IR, topology-generation proof, full-model replay or product
capability. Consumer-owned source/release pins and independent execution
registry remain mandatory. No pickle, dtype conversion or mesh reindexing.
"""
from dataclasses import asdict
from hashlib import sha256
import json
from types import SimpleNamespace

import torch
from safetensors.torch import save, load

from compiler.realsas_compiler_core.types import QualificationError
from models.axis.rig_program_model_v6 import AXISSequenceV6, RigProgramEventV6, RigTokenKindV6
from models.rss_vnext.attachment_face_correspondence_v1 import (
    axis_sequence_digest_v1, RSSvNextSocketFaceNeuralOutputV1,
    RSSvNextNeuralSocketFaceProposalV1,
)
from models.rss_vnext.product_open_pin_vertex_head_v1 import OpenPinVertexNeuralOutputV1
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationV1
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.material_control_relation_v1 import MaterialControlRelationV1
from models.rss_vnext.material_observation_pose_v1 import MaterialObservationPoseV1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from .rss_vnext_cas_parent_v1 import read_rss_vnext_parent_cas_v1

SCHEMA="RealSaS.RSSvNext.V8MechanicalCandidate.v1"
ARTIFACT_TYPE="RealSaS.RSSvNextV8MechanicalCandidate"
MAX_BYTES=256*1024*1024
MAX_META=4*1024*1024
_AUTHORITIES=("UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
              "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION")
_BANK=("hard","joint_xyz","code_ids","context","joints","normals")
_SOCKET_TENSORS=("held_face_logits","holder_face_logits","face_component_ids",
                 "face_region_probabilities","region_relation_logits")
_PIN_TENSORS=("pin_logits","open_boundary_mask","face_component_ids","vertex_component_ids")
_BASE={"faces","bind_xyz","bind_joint_xyz","bind_joint_basis","reference_xyz",
       "reference_basis","canonical_xyz","condition_memory","grid_center",
       "control_bind_xyz","control_reference_xyz","control_reference_rotation",
       "observation_matrices","observation_xyz"}|{"mechanics_"+k for k in _BANK}
_DTYPES={torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.int64,
         torch.int32,torch.bool}


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _require_pins(*pins):
    if not all(_sha(x) for x in pins):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_PARENT_PIN")


def _tensor(name,x):
    if (not isinstance(x,torch.Tensor) or x.layout!=torch.strided
            or x.dtype not in _DTYPES or (x.is_floating_point() and not bool(torch.isfinite(x).all()))):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_TENSOR:"+name)
    # Clone on CPU: distinct names may alias a single original storage.
    return x.detach().cpu().contiguous().clone()


def _pack_readout(obj,names,prefix,tensors):
    meta={}
    for k in obj.__dataclass_fields__:
        x=getattr(obj,k)
        if k in names:
            if x is not None:
                tensors[prefix+k]=x
            meta[k]=x is not None
        else:
            meta[k]=x
    return meta


def _unpack_readout(cls,meta,names,prefix,tensors):
    if type(meta) is not dict or set(meta)!=set(cls.__dataclass_fields__):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_READOUT_FIELDS")
    values=dict(meta)
    for k in names:
        present=meta[k]
        if type(present) is not bool or present!=(prefix+k in tensors):
            raise QualificationError("V8_CANDIDATE_ARCHIVE_READOUT_TENSOR")
        values[k]=tensors[prefix+k] if present else None
    for k in ("anchor_event_indices","socket_control_indices"):
        if k in values:
            values[k]=tuple(values[k])
    return cls(**values)


def encode_v8_candidate_archive_v1(outcome,pose,*,source_binding_sha256,
        checkpoint_sha256,config_sha256):
    _require_pins(source_binding_sha256,checkpoint_sha256,config_sha256)
    if (outcome.get("authority") not in _AUTHORITIES or outcome.get("compiler_admission") is not False
            or type(pose) is not MaterialObservationPoseV1):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_AUTHORITY")
    m=outcome["mechanics"]; b=outcome["bind_relation"]; c=m["control_relation"]
    grid=outcome["axis_grid_adapter"]
    if (type(b) is not MaterialBindRelationV1 or type(c) is not MaterialControlRelationV1
            or type(grid) is not CanonicalGridAdapterV1
            or not torch.equal(outcome["bind_view"].xyz[0],b.xyz)):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_RELATION_DOMAIN")
    t=dict(faces=outcome.get("faces",outcome.get("bind_faces")),
        bind_xyz=b.xyz,bind_joint_xyz=b.joint_xyz,bind_joint_basis=b.joint_basis,
        reference_xyz=outcome["reference_view"].xyz,reference_basis=outcome["reference_basis"],
        canonical_xyz=outcome["canonical_xyz"],condition_memory=outcome["condition_memory"],
        grid_center=grid.center,control_bind_xyz=c.bind_xyz,control_reference_xyz=c.reference_xyz,
        control_reference_rotation=c.reference_rotation,observation_matrices=pose.matrices,
        observation_xyz=pose.xyz,**{"mechanics_"+k:m[k] for k in _BANK})
    seq=m["seq"]
    if axis_sequence_digest_v1(AXISSequenceV6.from_events(m["events"],device=seq.kind_ids.device))!=axis_sequence_digest_v1(seq):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_EVENT_DRIFT")
    meta=dict(schema=SCHEMA,source_binding_sha256=source_binding_sha256,
        checkpoint_sha256=checkpoint_sha256,config_sha256=config_sha256,
        authority=outcome["authority"],compiler_admission=False,
        events=[asdict(e) for e in m["events"]],parents=m["parents"],
        axis_sequence_sha256=axis_sequence_digest_v1(seq),
        grid_radius=grid.radius_inf,grid_fill=grid.fill,
        control_events=c.event_indices,control_parents=c.parent_indices,
        observation={k:getattr(pose,k) for k in pose.__dataclass_fields__ if k not in ("matrices","xyz")},
        socket=None,open_pin=None,open_pin_status=m.get("open_pin_status"))
    socket=m.get("socket_prediction")
    if socket is not None:
        read=socket["readout"]
        if type(read) is not RSSvNextSocketFaceNeuralOutputV1:
            raise QualificationError("V8_CANDIDATE_ARCHIVE_SOCKET_TYPE")
        meta["socket"]=dict(readout=_pack_readout(read,_SOCKET_TENSORS,"socket_",t),
            pairs=[asdict(p) for p in socket["pairs"]],authority=socket["authority"])
    pin=m.get("open_pin_prediction")
    if pin is not None:
        if type(pin) is not OpenPinVertexNeuralOutputV1 or socket is None:
            raise QualificationError("V8_CANDIDATE_ARCHIVE_PIN_TYPE")
        meta["open_pin"]=_pack_readout(pin,_PIN_TENSORS,"pin_",t)
    if sum(x.numel()*x.element_size() for x in t.values() if isinstance(x,torch.Tensor))>MAX_BYTES:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_BUDGET")
    t={k:_tensor(k,v) for k,v in t.items()}
    meta["tensor_sha256"]={k:tensor_sha256_v1(v) for k,v in t.items()}
    data=json.dumps(meta,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")
    if len(data)>MAX_META:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_METADATA_BUDGET")
    t["metadata"]=torch.tensor(list(data),dtype=torch.uint8)
    payload=save(t)
    if len(payload)>MAX_BYTES:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_BUDGET")
    return payload


def decode_v8_candidate_archive_v1(payload,*,source_binding_sha256,
        checkpoint_sha256,config_sha256,max_weights,device="cpu"):
    """Reopen exact typed data; semantic/geometry checks remain in admission.

    Consumer chooses replay device. Exact replay may HOLD across differing
    numerical kernels; never rewrite archived tensors to make it pass.
    """
    _require_pins(source_binding_sha256,checkpoint_sha256,config_sha256)
    if (type(payload) is not bytes or not 1<=len(payload)<=MAX_BYTES
            or type(max_weights) is not int or max_weights<1):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_BUDGET")
    try:
        t=load(payload)
        raw=t.pop("metadata")
        if raw.dtype!=torch.uint8 or raw.ndim!=1 or not 1<=len(raw)<=MAX_META:
            raise QualificationError("V8_CANDIDATE_ARCHIVE_METADATA_BUDGET")
        meta=json.loads(raw.numpy().tobytes().decode("utf8"))
    except (ValueError,TypeError,KeyError,UnicodeError) as exc:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_DECODE") from exc
    keys={"schema","source_binding_sha256","checkpoint_sha256","config_sha256",
          "authority","compiler_admission","events","parents","axis_sequence_sha256",
          "grid_radius","grid_fill","control_events","control_parents","observation",
          "socket","open_pin","open_pin_status","tensor_sha256"}
    if (type(meta) is not dict or set(meta)!=keys or meta["schema"]!=SCHEMA
            or meta["authority"] not in _AUTHORITIES or meta["compiler_admission"] is not False
            or (meta["source_binding_sha256"],meta["checkpoint_sha256"],meta["config_sha256"])
               !=(source_binding_sha256,checkpoint_sha256,config_sha256)):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_PARENT_DRIFT")
    allowed=set(_BASE)
    for read,names,prefix in ((None if meta["socket"] is None else meta["socket"]["readout"],
            _SOCKET_TENSORS,"socket_"),(meta["open_pin"],_PIN_TENSORS,"pin_")):
        if read is not None:
            if type(read) is not dict or any(type(read.get(k)) is not bool for k in names):
                raise QualificationError("V8_CANDIDATE_ARCHIVE_READOUT_FIELDS")
            allowed.update(prefix+k for k in names if read[k])
    if set(t)!=allowed or set(meta["tensor_sha256"])!=allowed:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_TENSOR_FIELDS")
    for k,v in t.items():
        if (v.dtype not in _DTYPES or (v.is_floating_point() and not bool(torch.isfinite(v).all()))
                or tensor_sha256_v1(v)!=meta["tensor_sha256"][k]):
            raise QualificationError("V8_CANDIDATE_ARCHIVE_TENSOR_DRIFT:"+k)
    x=t["bind_xyz"]; j=t["bind_joint_xyz"]; f=t["faces"]; w=t["mechanics_hard"]
    if (x.ndim!=2 or x.shape[-1]!=3 or j.ndim!=2 or j.shape[-1]!=3
            or not len(x) or not len(j) or len(x)*len(j)>max_weights
            or w.shape!=(1,len(x),len(j)) or f.dtype!=torch.long
            or f.ndim!=2 or f.shape[-1]!=3 or not len(f)
            or bool(((f<0)|(f>=len(x))).any())
            or t["reference_xyz"].shape!=(1,len(x),3)):
        raise QualificationError("V8_CANDIDATE_ARCHIVE_ADDRESS_BUDGET")
    if type(meta["events"]) is not list or not 1<=len(meta["events"])<=4096:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_EVENT_BUDGET")
    events=[]
    for row in meta["events"]:
        if type(row) is not dict or set(row)!=set(RigProgramEventV6.__dataclass_fields__):
            raise QualificationError("V8_CANDIDATE_ARCHIVE_EVENT_FIELDS")
        row=dict(row)
        row["kind"]=RigTokenKindV6(row["kind"])
        for name in ("coord_indices","dof_mask","frame_6d","scalar_params"):
            row[name]=tuple(row[name])
        events.append(RigProgramEventV6(**row))
    seq=AXISSequenceV6.from_events(events,device=device)
    if axis_sequence_digest_v1(seq)!=meta["axis_sequence_sha256"]:
        raise QualificationError("V8_CANDIDATE_ARCHIVE_EVENT_DRIFT")
    t={k:v.to(device=device) for k,v in t.items()}
    b=MaterialBindRelationV1(t["bind_xyz"],t["bind_joint_xyz"],t["bind_joint_basis"])
    c=MaterialControlRelationV1(tuple(meta["control_events"]),tuple(meta["control_parents"]),
        t["control_bind_xyz"],t["control_reference_xyz"],t["control_reference_rotation"])
    m={k:t["mechanics_"+k] for k in _BANK}
    m.update(seq=seq,events=tuple(events),parents=tuple(meta["parents"]),control_relation=c,
        socket_prediction=None,open_pin_prediction=None,open_pin_status=meta["open_pin_status"])
    if meta["socket"] is not None:
        s=meta["socket"]
        if set(s)!={"readout","pairs","authority"} or s["authority"]!="UNQUALIFIED_INDEXED_REFERENCE_SOCKET_HYPOTHESES":
            raise QualificationError("V8_CANDIDATE_ARCHIVE_SOCKET_AUTHORITY")
        read=_unpack_readout(RSSvNextSocketFaceNeuralOutputV1,s["readout"],_SOCKET_TENSORS,"socket_",t)
        m["socket_prediction"]=dict(readout=read,pairs=tuple(RSSvNextNeuralSocketFaceProposalV1(**p)
            for p in s["pairs"]),authority=s["authority"])
    if meta["open_pin"] is not None:
        if m["socket_prediction"] is None:
            raise QualificationError("V8_CANDIDATE_ARCHIVE_PIN_TYPE")
        m["open_pin_prediction"]=_unpack_readout(OpenPinVertexNeuralOutputV1,
            meta["open_pin"],_PIN_TENSORS,"pin_",t)
    outcome=dict(authority=meta["authority"],compiler_admission=False,
        faces=t["faces"],bind_relation=b,bind_view=SimpleNamespace(xyz=b.xyz[None]),
        reference_view=SimpleNamespace(xyz=t["reference_xyz"]),
        reference_basis=t["reference_basis"],canonical_xyz=t["canonical_xyz"],
        condition_memory=t["condition_memory"],mechanics=m,
        axis_grid_adapter=CanonicalGridAdapterV1(t["grid_center"],meta["grid_radius"],meta["grid_fill"]))
    pose=MaterialObservationPoseV1(t["observation_matrices"],t["observation_xyz"],**meta["observation"])
    return outcome,pose


def admit_v8_candidate_cas_v1(ref,reader,*,source,execution_key,
        trusted_execution_registry,skin_policy,solver_limits,model_provenance,device="cpu",
        **replay_kwargs):
    """CAS byte verification then existing V8 Compiler admission, no bypass."""
    from .rss_vnext_v8_observation_admission_v1 import admit_v8_bind_mesh_and_skin_v1
    if (not isinstance(ref,dict) or ref.get("artifact_type")!=ARTIFACT_TYPE
            or ref.get("schema_version")!="v1"):
        raise QualificationError("V8_CANDIDATE_CAS_ARTIFACT_TYPE")
    payload=read_rss_vnext_parent_cas_v1(ref,reader,limit=MAX_BYTES)
    outcome,pose=decode_v8_candidate_archive_v1(payload,
        source_binding_sha256=source.source_binding_sha256,
        checkpoint_sha256=replay_kwargs["trusted_checkpoint_sha256"],
        config_sha256=replay_kwargs["trusted_config_sha256"],
        max_weights=replay_kwargs["max_weights"],device=device)
    return admit_v8_bind_mesh_and_skin_v1(outcome,pose,source=source,
        scene_digest=sha256(payload).hexdigest(),execution_key=execution_key,
        trusted_execution_registry=trusted_execution_registry,skin_policy=skin_policy,
        solver_limits=solver_limits,model_provenance=model_provenance,**replay_kwargs)
