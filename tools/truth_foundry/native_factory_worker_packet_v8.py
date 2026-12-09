"""Hash-bound, data-only CPU Factory to training worker transport.

No source importer or anatomical frame calibration on the worker. The
existing actor/objective binder remains mandatory on both sides. The packet
is not an independent review and cannot grant a new source or stage scope.
The initial ABI covers the native structural reconstruction channels; other
dataclasses must be explicitly added, not silently serialized or pickled.
"""
from __future__ import annotations
from dataclasses import fields,is_dataclass
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1

SCHEMA="BUSTED.NativeFactoryWorkerPacket.v8.1"
REQUIRED=("identity","candidate_sha256","teacher","sequence","canonical","canonical_axis",
    "auxiliary_joint_owner_fields","joint_function_targets","joint_morphology_targets",
    "face_semantic_candidate","semantic_receipt_candidate_fields","auxiliary_receipt_candidate_fields",
    "pose","render","independent_reference_full_world","independent_reference_evaluator_sha256",
    "teacher_admission")

def _types():
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    from models.rss_vnext.native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
    from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
    from models.rss_vnext.native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
    from models.rss_vnext.material_canonical_frame_v1 import AnatomicalFrameV1,CanonicalGridAdapterV1
    from models.rss_vnext.native_semantic_standardization_v8 import NativeJointMorphologyTargetsV8
    from models.axis.rig_program_model_v6 import AXISSequenceV6
    from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import NativeJointFunctionTargetsV1
    return {c.__name__:c for c in (NativeFaceLayerSamplesV1,SourceNativeR3SkinFieldTeacherV1,
        NativeCanonicalRecordGeometryV1,NativeCanonicalAXISPayloadV1,AnatomicalFrameV1,
        CanonicalGridAdapterV1,NativeJointMorphologyTargetsV8,AXISSequenceV6,NativeJointFunctionTargetsV1)}

def _file_pin(p):
    h=sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def _encode_tree(obj,arrays,types):
    if type(obj) in (type(None),str,bool,int,float):
        return ["scalar",obj]
    if isinstance(obj,np.generic):return _encode_tree(obj.item(),arrays,types)
    if isinstance(obj,(torch.Tensor,np.ndarray)):
        tensor=isinstance(obj,torch.Tensor)
        if tensor:
            if obj.device.type!="cpu" or obj.requires_grad:raise ValueError("WORKER_PACKET_CPU_DATA_REQUIRED")
            obj=obj.detach().contiguous().numpy()
        if obj.dtype.kind not in "biuf" or (obj.dtype.kind=="f" and not np.isfinite(obj).all()):
            raise ValueError("WORKER_PACKET_ARRAY_DOMAIN")
        key="a"+str(len(arrays));arrays[key]=np.array(obj,copy=True,order="C")
        return ["tensor" if tensor else "array",key]
    if type(obj) in (tuple,list):
        return ["tuple" if type(obj) is tuple else "list",[_encode_tree(x,arrays,types) for x in obj]]
    if type(obj) is dict:
        if any(type(k) not in (int,str) for k in obj):raise ValueError("WORKER_PACKET_KEY_DOMAIN")
        return ["dict",[[k,_encode_tree(v,arrays,types)] for k,v in obj.items()]]
    if is_dataclass(obj) and types.get(type(obj).__name__) is type(obj):
        return ["record",type(obj).__name__,{f.name:_encode_tree(getattr(obj,f.name),arrays,types)
            for f in fields(obj) if f.init}]
    raise ValueError("WORKER_PACKET_UNSUPPORTED_TYPE:"+type(obj).__name__)

def _decode_tree(node,arrays,types,used):
    tag=node[0]
    if tag=="scalar" and len(node)==2 and type(node[1]) in (type(None),str,bool,int,float):return node[1]
    if tag in ("array","tensor") and len(node)==2:
        k=node[1]
        if k in used or k not in arrays:raise ValueError("WORKER_PACKET_ARRAY_ADDRESS")
        used.add(k);a=arrays[k].copy()
        return torch.from_numpy(a) if tag=="tensor" else a
    if tag in ("tuple","list") and len(node)==2:
        v=[_decode_tree(x,arrays,types,used) for x in node[1]]
        return tuple(v) if tag=="tuple" else v
    if tag=="dict" and len(node)==2:
        out={}
        for k,v in node[1]:
            if type(k) not in (int,str) or k in out:raise ValueError("WORKER_PACKET_KEY_DOMAIN")
            out[k]=_decode_tree(v,arrays,types,used)
        return out
    if tag=="record" and len(node)==3 and node[1] in types:
        cls=types[node[1]]
        if set(node[2])!={f.name for f in fields(cls) if f.init}:raise ValueError("WORKER_PACKET_RECORD_FIELDS")
        return cls(**{k:_decode_tree(v,arrays,types,used) for k,v in node[2].items()})
    raise ValueError("WORKER_PACKET_TREE_DOMAIN")

def export_native_worker_packet_v8(candidate,*,model,manifest,registry,directory):
    from .native_factory_objective_v8 import bind_factory_objective_v8,_require_reviewed_profile_v8
    from models.rss_vnext.native_material_training_v1 import NATIVE_STAGE
    if any(p.device.type!="cpu" for p in model.parameters()):raise ValueError("WORKER_PACKET_CPU_MODEL_REQUIRED")
    _,profile=bind_factory_objective_v8(model=model,candidate=candidate,manifest=manifest,registry=registry,stage=NATIVE_STAGE)
    pin=_require_reviewed_profile_v8(profile,registry,manifest,NATIVE_STAGE)
    # Keep every field consumed by the current native binder. Unsupported
    # dataclasses fail closed, so future channels require explicit ABI tests.
    payload={k:candidate[k] for k in REQUIRED}
    payload["pose"]={k:candidate["pose"][k] for k in ("review","replay","scene_program_inputs")}
    payload["pose"]["replay"]={k:candidate["pose"]["replay"][k] for k in ("program","program_sha256")}
    arrays={};tree=_encode_tree(payload,arrays,_types())
    root=Path(directory);root.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(root/"arrays.npz",**arrays)
    envelope=dict(schema=SCHEMA,manifest_sha256=manifest,candidate_sha256=candidate["candidate_sha256"],
        profile_sha256=pin,registry_sha256=digest_json(registry),tree=tree,
        arrays={k:array_digest_v1(v) for k,v in arrays.items()},npz_sha256=_file_pin(root/"arrays.npz"))
    (root/"packet.json").write_text(json.dumps(envelope,sort_keys=True,separators=(",",":"),allow_nan=False))
    return dict(packet_sha256=digest_json(envelope),candidate_sha256=candidate["candidate_sha256"],
        profile_sha256=pin,arrays=len(arrays),training_admission=False)

def load_native_worker_packet_v8(directory,*,expected_packet_sha256,expected_candidate_sha256,
        expected_profile_sha256,manifest,registry):
    root=Path(directory);env=json.loads((root/"packet.json").read_text())
    if (digest_json(env)!=expected_packet_sha256 or env.get("schema")!=SCHEMA
            or env.get("candidate_sha256")!=expected_candidate_sha256
            or env.get("profile_sha256")!=expected_profile_sha256
            or env.get("manifest_sha256")!=manifest or env.get("registry_sha256")!=digest_json(registry)
            or env.get("npz_sha256")!=_file_pin(root/"arrays.npz")):
        raise ValueError("WORKER_PACKET_EXTERNAL_PIN_HOLD")
    with np.load(root/"arrays.npz",allow_pickle=False) as z:
        if len(set(z.files))!=len(z.files) or set(z.files)!=set(env["arrays"]):
            raise ValueError("WORKER_PACKET_ARRAY_NAMESPACE")
        arrays={k:z[k] for k in z.files}
    if any(array_digest_v1(v)!=env["arrays"][k] for k,v in arrays.items()):
        raise ValueError("WORKER_PACKET_ARRAY_PIN_HOLD")
    used=set();c=_decode_tree(env["tree"],arrays,_types(),used)
    if (used!=set(arrays) or type(c) is not dict or set(c)!=set(REQUIRED)
            or c.get("candidate_sha256")!=expected_candidate_sha256
            or digest_json(c["identity"])!=expected_candidate_sha256 or c.get("teacher_admission") is not False):
        raise ValueError("WORKER_PACKET_CANDIDATE_DRIFT")
    # Device transfer and the actual native F16 binder are caller obligations.
    return c
