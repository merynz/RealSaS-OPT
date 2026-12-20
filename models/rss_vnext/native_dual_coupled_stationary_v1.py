"""Coupled D/Z + dual MIRA stationary *candidate*; no new FLOW or decoder.

Free topology and raw graph are decoded without target addresses. Only after
both pass the same-actor exact-address court may source-encoded MIRA codes be
reindexed to those addresses. They are oracle replay codes, NOT generated codes.
"""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import math
import zipfile

import numpy as np
import torch

from .material_record_codec_v1 import MaterialRecordCodeV1
from .material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from .material_record_replay_v1 import (
    canonical_oriented_record_faces_v1, replay_material_records_v1,
)
from .mira_native_dual_snapshot_v1 import (
    MAX_ARCHIVE_BYTES, read_native_dual_snapshot_v1,
    native_dual_decoder_state_sha256_v1, decode_native_dual_snapshot_tensors_v1,
)
from .native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA = "RealSaS.RSSvNext.NativeDualCoupledTarget.v1"
FIELDS = frozenset(("cells", "surface_codes", "articulation", "record_offsets",
                    "flat_to_native", "oriented_faces"))
LIMIT_FIELDS = frozenset(("max_vertex_error", "max_pivot_error", "max_skin_abs_error",
                          "max_skin_tv_error"))


def _json(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(x):
    return sha256(x).hexdigest()


def _frozen_pin(model):
    from .native_material_training_v1 import frozen_material_stage_state_sha256_v1
    from .unified_character_model import RSSvNextUnifiedCharacterModel
    from .factory_reference_layer_bank_v1 import digest_json
    if (type(model) is not RSSvNextUnifiedCharacterModel
            or model.cfg.material_domain_policy != "ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or not model.axis.config.factorized_native_graph
            or model.mira.native_dual_relation is None
            or any(m.training for m in model.modules())
            or any(p.requires_grad or p.device.type != "cpu" for p in model.parameters())):
        raise ValueError("MATERIAL_DUAL_COUPLED_FROZEN_CPU_MODEL_REQUIRED")
    # Excludes mutable FLOW/pose/edit owners according to existing stage
    # contract. Config is pinned separately, including non-state policies.
    return dict(frozen_native_state_sha256=frozen_material_stage_state_sha256_v1(model),
                config_sha256=digest_json(asdict(model.cfg)))


def _check_arrays(a, t):
    if set(a) != FIELDS:
        raise ValueError("MATERIAL_DUAL_COUPLED_FIELDS")
    for k in FIELDS:
        dtype = torch.float32 if k in ("surface_codes","articulation") else torch.long
        if a[k].dtype != dtype or a[k].device.type != "cpu" or not bool(torch.isfinite(a[k]).all()):
            raise ValueError("MATERIAL_DUAL_COUPLED_DTYPE")
    p,v,j=len(a["cells"]),len(t["xyz"]),len(t["pivots"])
    raw,offset=a["flat_to_native"],a["record_offsets"]
    if (not p or a["cells"].shape!=(p,3)
            or a["surface_codes"].ndim!=2 or a["surface_codes"].shape[0]!=p
            or not a["surface_codes"].shape[1]
            or a["articulation"].ndim!=3 or a["articulation"].shape[:2]!=(1,j)
            or a["articulation"].shape[-1]<=3 or raw.shape!=(v,)
            or not torch.equal(raw.sort().values,torch.arange(v))
            or offset.shape!=(p+1,) or int(offset[0])!=0 or int(offset[-1])!=v
            or bool((offset.diff()<=0).any())):
        raise ValueError("MATERIAL_DUAL_COUPLED_ADDRESS")
    inv=torch.empty_like(raw)
    inv[raw]=torch.arange(v)
    f=inv[t["faces"]]
    # Preserve winding and multiplicity, change only the cyclic owner address.
    cycle=(torch.arange(3)[None]+f.argmin(-1)[:,None])%3
    expected=canonical_oriented_record_faces_v1(f.gather(1,cycle),v)
    if not torch.equal(a["oriented_faces"],expected):
        raise ValueError("MATERIAL_DUAL_COUPLED_SOURCE_FACE_JOIN")


def audit_free_native_dual_addresses_v1(a,t,*,free_offsets,free_faces,graph_identity):
    """Exact join, no nearest/matching ambiguity, no graph repair."""
    _check_arrays(a,t)
    if free_offsets.dtype!=torch.long or not torch.equal(free_offsets.detach().cpu(),a["record_offsets"]):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_COUNT_HOLD")
    if not torch.equal(canonical_oriented_record_faces_v1(free_faces.detach().cpu(),len(t["xyz"])),
                       a["oriented_faces"]):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_FACE_HOLD")
    parents=tuple(t["parents"].tolist())
    j=len(parents)
    # Raw articulation rows already share the native fit address domain.
    # A wrong graph is not a permutation problem and must not be repaired.
    if (any(type(k) is not int for k in graph_identity["native_parents"])
            or tuple(graph_identity["native_parents"])!=parents):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_GRAPH_HOLD")
    order=tuple(graph_identity["order"])
    if sorted(order)!=list(range(j)) or any(type(k) is not int for k in order):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_JOINT_PERMUTATION")
    inv={k:i for i,k in enumerate(order)}
    causal=tuple(-1 if parents[k]<0 else inv[parents[k]] for k in order)
    if (causal!=tuple(graph_identity["causal_parents"])
            or any(not -1<=p<i for i,p in enumerate(causal))):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_PARENT_ORDER")
    return a["flat_to_native"],torch.tensor(order,dtype=torch.long),causal


def _limits(limits):
    if (type(limits) is not dict or set(limits)!=LIMIT_FIELDS or any(
            type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in limits.values())
            or limits["max_skin_abs_error"]>1 or limits["max_skin_tv_error"]>1):
        raise ValueError("MATERIAL_DUAL_COUPLED_LIMIT_POLICY")
    return dict(limits)


@torch.no_grad()
def seal_native_dual_coupled_target_v1(model,*,diagnostic_result,snapshot_bytes,
        trusted_snapshot_sha256,trusted_checkpoint_sha256,expected_identity,max_weights):
    """Persist actual native D/Z, joined to a V134.5 MIRA archive.

    Caller freezes the same checkpoint before sealing. The independent free
    court below must still pass before this is a candidate stationary endpoint.
    """
    pin=_frozen_pin(model)
    if diagnostic_result.get("native_dual_coupled_state_pin")!=pin:
        raise ValueError("MATERIAL_DUAL_COUPLED_STATIONARY_CAPTURE_PIN")
    m,t=read_native_dual_snapshot_v1(snapshot_bytes,
        trusted_snapshot_sha256=trusted_snapshot_sha256,
        trusted_checkpoint_sha256=trusted_checkpoint_sha256,
        expected_identity=expected_identity,max_weights=max_weights)
    if native_dual_decoder_state_sha256_v1(model.mira)!=m["decoder_state_sha256"]:
        raise ValueError("MATERIAL_DUAL_COUPLED_MIRA_STATE_DRIFT")
    binding=diagnostic_result["native_dual_snapshot_inputs"]
    if (binding["identity"]!=expected_identity
            or {k:tensor_sha256_v1(x) for k,x in binding["tensors"].items()}!=m["tensor_sha256"]):
        raise ValueError("MATERIAL_DUAL_COUPLED_FIT_SNAPSHOT_DRIFT")
    z=diagnostic_result["latent"]
    target=diagnostic_result["native_record_targets"]
    if (type(z) is not CoupledMaterialRecordLatentsV1
            or not torch.equal(z.surface.cells.cpu(),target.record_cells.cpu())):
        raise ValueError("MATERIAL_DUAL_COUPLED_RECORD_STRUCTURE")
    arrays=dict(cells=z.surface.cells,surface_codes=z.surface.codes,
        articulation=z.articulation,record_offsets=target.record_offsets,
        flat_to_native=target.raw_vertex_ids,oriented_faces=target.face_addresses)
    a={k:x.detach().cpu().contiguous() for k,x in arrays.items()}
    _check_arrays(a,t)
    manifest=dict(schema=SCHEMA,provenance="SOURCE_ENCODED_NATIVE_FIT",
        identity=expected_identity,checkpoint_sha256=trusted_checkpoint_sha256,
        mira_snapshot_sha256=trusted_snapshot_sha256,**pin,
        tensor_sha256={k:tensor_sha256_v1(x) for k,x in a.items()})
    buf=BytesIO()
    np.savez(buf,manifest=np.frombuffer(_json(manifest),dtype=np.uint8),
             **{k:x.numpy() for k,x in a.items()})
    b=buf.getvalue()
    if len(b)>MAX_ARCHIVE_BYTES:
        raise ValueError("MATERIAL_DUAL_COUPLED_ARCHIVE_BUDGET")
    return b


def _load_coupled(raw,*,trusted_target_sha256,expected_manifest,t):
    if type(raw) is not bytes or len(raw)>MAX_ARCHIVE_BYTES or _sha(raw)!=trusted_target_sha256:
        raise ValueError("MATERIAL_DUAL_COUPLED_ARCHIVE_PIN")
    names={k+".npy" for k in FIELDS|{"manifest"}}
    with zipfile.ZipFile(BytesIO(raw)) as z:
        entries=z.infolist()
        if (len(entries)!=len(names) or {x.filename for x in entries}!=names
                or any(x.compress_type!=zipfile.ZIP_STORED for x in entries)
                or sum(x.file_size for x in entries)>MAX_ARCHIVE_BYTES
                or z.getinfo("manifest.npy").file_size>65536):
            raise ValueError("MATERIAL_DUAL_COUPLED_ARCHIVE_MEMBERS")
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        m=z["manifest"]
        if m.dtype!=np.uint8 or m.ndim!=1:
            raise ValueError("MATERIAL_DUAL_COUPLED_MANIFEST")
        manifest=json.loads(m.tobytes())
        a={k:torch.from_numpy(z[k].copy()) for k in FIELDS}
    _check_arrays(a,t)
    if manifest!={**expected_manifest,"tensor_sha256":{k:tensor_sha256_v1(x) for k,x in a.items()}}:
        raise ValueError("MATERIAL_DUAL_COUPLED_MANIFEST_PIN")
    return a


@torch.no_grad()
def decode_free_native_dual_core_v1(model,z,*,max_weights,max_faces,max_steps_per_owner,max_candidate_slots):
    """Same source-free D/Z decode for the stationary and perturbation courts."""
    from .native_material_training_v1 import run_generated_material_mechanics_v1,_surface_context
    from .material_canonical_frame_v1 import CanonicalGridAdapterV1
    d=model.tessa.material_domain
    if (type(z) is not CoupledMaterialRecordLatentsV1
            or any(type(k) is not int or k<1 for k in (max_weights,max_faces,max_steps_per_owner,max_candidate_slots))
            or len(z.surface.cells)*d.record_codec.policy.max_vertices>max_candidate_slots
            or z.articulation.ndim!=3 or z.articulation.shape[0]!=1
            or not 1<=z.articulation.shape[1]<=d.joint_cap
            or z.surface.codes.shape!=(len(z.surface.cells),d.flow.surface_width)
            or z.articulation.shape[2]!=d.flow.articulation_width):
        raise ValueError("MATERIAL_DUAL_COUPLED_RESOURCE_HOLD")
    opened,ah=d.decode_native_records_v1(z)
    free=replay_material_records_v1(opened,d.record_pointer,max_faces=max_faces,
        max_steps_per_owner=max_steps_per_owner,max_vertices=d.vertex_cap)
    real=opened.realize()
    if not torch.equal(real.offsets.cpu(),free.realized.offsets):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_COUNT_DRIFT")
    if len(real.xyz)*z.articulation.shape[1]>max_weights:
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_PAIR_BUDGET")
    out=d.record_mechanics_view_v1(real.xyz[None],real.features[None],ah)
    faces=free.faces
    support=torch.cat((out.xyz[0].double(),z.articulation[0,:,:3].double()),0)
    adapter=CanonicalGridAdapterV1.from_extent(support.amin(0),support.amax(0),fill=1.)
    core=run_generated_material_mechanics_v1(model,out,faces,
        canonical_adapter=adapter,native_graph_core_only=True,native_latent=z)
    context,_,_=_surface_context(model,out,faces,native_incidence_only=True)
    return dict(out=out,core=core,faces=faces,offsets=real.offsets,adapter=adapter,context=context)


@torch.no_grad()
def review_native_dual_coupled_stationary_v1(model,*,target_bytes,snapshot_bytes,
        trusted_target_sha256,trusted_snapshot_sha256,trusted_checkpoint_sha256,
        expected_identity,max_weights,max_faces,max_steps_per_owner,max_candidate_slots,limits):
    """Actual frozen owners: free TESSA -> free AXIS -> oracle MIRA replay.

    Return a clean D/Z endpoint candidate, typed per-address oracle codes and
    audit receipt. Never train FLOW here or treat source codes as conditions.
    """
    limits=_limits(limits)
    pin=_frozen_pin(model)
    m,t=read_native_dual_snapshot_v1(snapshot_bytes,
        trusted_snapshot_sha256=trusted_snapshot_sha256,
        trusted_checkpoint_sha256=trusted_checkpoint_sha256,
        expected_identity=expected_identity,max_weights=max_weights)
    if native_dual_decoder_state_sha256_v1(model.mira)!=m["decoder_state_sha256"]:
        raise ValueError("MATERIAL_DUAL_COUPLED_MIRA_STATE_DRIFT")
    a=_load_coupled(target_bytes,trusted_target_sha256=trusted_target_sha256,t=t,
        expected_manifest=dict(schema=SCHEMA,provenance="SOURCE_ENCODED_NATIVE_FIT",
            identity=expected_identity,checkpoint_sha256=trusted_checkpoint_sha256,
            mira_snapshot_sha256=trusted_snapshot_sha256,**pin))
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(a["cells"],a["surface_codes"]),a["articulation"])
    free=decode_free_native_dual_core_v1(model,z,max_weights=max_weights,max_faces=max_faces,
        max_steps_per_owner=max_steps_per_owner,max_candidate_slots=max_candidate_slots)
    out,core,faces,adapter,context=(free[k] for k in ("out","core","faces","adapter","context"))
    # Address information comes into the *audit* only AFTER free prediction.
    vi,ji,parents=audit_free_native_dual_addresses_v1(a,t,free_offsets=free["offsets"],
        free_faces=faces,graph_identity=core["graph_identity"])
    if tuple(core["material_order"])!=tuple(ji.tolist()) or core["parents"]!=parents:
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_CORE_ORDER")
    fit=decode_native_dual_snapshot_tensors_v1(model.mira,t,max_weights=max_weights)
    if tensor_sha256_v1(fit>0)!=m["fit_support_sha256"]:
        raise ValueError("MATERIAL_DUAL_COUPLED_FIT_SUPPORT_DRIFT")
    expected=fit[vi][:,ji]
    codes=dict(token_ids=t["token_ids"][ji],vertex_latent=t["vertex_latent"][vi],
               joint_latent=t["joint_latent"][ji])
    actual=model.mira.decode_native_dual_skin_v1(context[0],out.xyz[0],core["joint_hidden"],
        core["joint_xyz"],parents,**codes)
    if (actual.shape!=expected.shape or not bool(torch.isfinite(actual).all())
            or bool((actual<0).any()) or bool(((actual>0).sum(-1)>12).any())
            or not bool(torch.allclose(actual.sum(-1),torch.ones_like(actual[:,0]),atol=1e-6,rtol=0))):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_SKIN_DOMAIN")
    err=(actual-expected).abs()
    metrics=dict(max_vertex_error=float((out.xyz[0]-t["xyz"][vi]).norm(dim=-1).max()),
        max_pivot_error=float((core["joint_xyz"]-t["pivots"][ji]).norm(dim=-1).max()),
        max_skin_abs_error=float(err.max()),max_skin_tv_error=float((err.sum(-1)*.5).max()))
    if not torch.equal(actual>0,expected>0) or any(
            not math.isfinite(v) or v>limits[k] for k,v in metrics.items()):
        raise ValueError("MATERIAL_DUAL_COUPLED_FREE_REPLAY_HOLD:"+str(metrics))
    receipt=dict(schema="RealSaS.RSSvNext.NativeDualCoupledStationaryCandidate.v1",
        checkpoint_sha256=trusted_checkpoint_sha256,target_sha256=trusted_target_sha256,
        snapshot_sha256=trusted_snapshot_sha256,identity=expected_identity,**pin,
        adapter_sha256=adapter.sha256(),flat_to_native_sha256=tensor_sha256_v1(vi),
        free_joint_order_sha256=tensor_sha256_v1(ji),free_faces_sha256=tensor_sha256_v1(faces),
        free_skin_sha256=tensor_sha256_v1(actual),metrics=metrics,limits=limits,
        exact_free_topology=True,exact_raw_parent_graph=True,exact_fit_support=True,
        latent_provenance="SOURCE_ENCODED_NATIVE_FIT",source_weight_input=False,
        flow_condition=False,flow_admission=False,skin_generated=False,compiler_admission=False)
    receipt["receipt_sha256"]=_sha(_json(receipt))
    return dict(clean_latent=z,oracle_codes=codes,receipt=receipt,
                oracle_skin=actual,free_core=core,free_offsets=free["offsets"],free_faces=faces)
