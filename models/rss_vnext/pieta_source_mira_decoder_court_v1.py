from __future__ import annotations

"""SK190 source-native sparse MIRA decoder gradient court.

This is an actual gradient step through the deployed MIRA V6 *dot-product
codec decoder*, not an unrelated MLP. It never calls source-native features
'canonical H(x)' nor qualifies TESSA M* reindexing, the FSQ encoder,
AXIS token predictions, GPU fit, or the product checkpoint.

Source 4-sparse targets remain sparse: no V x J ground-truth materialization.
The decoder emits only vertex chunks. Every joint remains represented, even
those that contribute no nonzero source weights in a particular chunk.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .experts.mira.skin_fsq_codec_v6 import (
    MIRASkinFSQCodecConfig, MIRASkinFSQCodecV6,
)

SCHEMA = "BUSTED.PietaRealMIRASparseDecoderCourt.v1"
SOURCE_SCHEMA = "BUSTED.PietaTeacherFileManifest.v4"
EXPECTED_SOURCE_ID = "SK190"


@dataclass(frozen=True)
class PietaSparseSourceV4:
    rest: np.ndarray
    faces: np.ndarray
    joint_indices: np.ndarray
    weights: np.ndarray
    joint_node_ids: np.ndarray
    inverse_bind_matrices: np.ndarray
    source_sha256: str
    teacher_file_sha256: str


def _read_json(path: str | Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(doc) is not dict:
        raise ValueError("PIETA_V4_MANIFEST_INVALID")
    return doc


def load_pieta_v4_sparse_source(
    teacher_npz: str | Path, manifest_json: str | Path,
    capacity_receipt_json: str | Path,
) -> PietaSparseSourceV4:
    """Bind NPZ to immutable source receipts; do not admit inferred labels."""
    path = Path(teacher_npz)
    manifest = _read_json(manifest_json)
    receipt = _read_json(capacity_receipt_json)
    content_sha256 = sha256(path.read_bytes()).hexdigest()
    entries = [x for x in manifest.get("files", ())
               if isinstance(x, dict) and x.get("path") == path.name]
    if (
        manifest.get("schema") != SOURCE_SCHEMA
        or len(entries) != 1
        or entries[0].get("sha256") != content_sha256
        or entries[0].get("bytes") != path.stat().st_size
        or manifest.get("source_sha256") != receipt.get("source_archive_sha256")
        or receipt.get("source_id") != EXPECTED_SOURCE_ID
        or receipt.get("source_geometry_skin_pose_teacher_qualified") is not True
        or manifest.get("all_v3_render_file_hashes_verified") is not True
        or receipt.get("source_to_model_mstar_correspondence_qualified") is not False
        or receipt.get("full_fit_training_allowed") is not False
    ):
        raise ValueError("PIETA_V4_SOURCE_BINDING_OR_TRAINING_GATE_INVALID")
    with np.load(path, allow_pickle=False) as f:
        names = (
            "source_rest_xyz_f32", "source_faces_i32",
            "source_joint_indices_4_i32", "source_skin_weights_4_f32",
            "source_skin_joint_node_ids_i32", "source_inverse_bind_matrices_f64",
        )
        if not all(k in f for k in names):
            raise ValueError("PIETA_V4_SPARSE_SOURCE_FIELDS_MISSING")
        rest, faces, indices, weights, nodes, ibm = (f[k].copy() for k in names)
    v, j = len(rest), len(nodes)
    if (
        rest.shape != (v, 3) or rest.dtype != np.float32
        or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != np.int32
        or indices.shape != (v, 4) or indices.dtype != np.int32
        or weights.shape != (v, 4) or weights.dtype != np.float32
        or nodes.ndim != 1 or nodes.dtype != np.int32
        or ibm.shape != (j, 4, 4) or ibm.dtype != np.float64
        or v != receipt.get("source_vertex_count")
        or j != receipt.get("source_skin_joint_slot_count")
        or len(faces) != receipt.get("source_face_count")
        or not np.isfinite(rest).all() or not np.isfinite(weights).all()
        or not np.isfinite(ibm).all()
        or (faces < 0).any() or (faces >= v).any()
        or (indices < 0).any() or (indices >= j).any()
        or (weights < 0).any() or (weights > 1).any()
        or not np.allclose(weights.sum(axis=1), 1., rtol=0., atol=1e-6)
        or int(np.count_nonzero(weights > 0)) != receipt.get("source_nonzero_weight_entries")
        or len(set(nodes.tolist())) != j
    ):
        raise ValueError("PIETA_V4_SPARSE_SOURCE_NUMERIC_DRIFT")
    return PietaSparseSourceV4(rest, faces, indices, weights, nodes, ibm,
                               manifest["source_sha256"], content_sha256)


def source_native_features_v1(
    source: PietaSparseSourceV4,
    *, joint_world_temporal_npz: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """7D/25D native diagnostic features, never substituted for product H(x)."""
    rest = source.rest.astype(np.float64)
    center = (rest.min(axis=0) + rest.max(axis=0)) / 2
    scale = float(np.ptp(rest, axis=0).max())
    if not math.isfinite(scale) or scale <= 1e-12:
        raise ValueError("PIETA_V4_SOURCE_SCALE_DEGENERATE")
    xyz = ((rest - center) / scale).astype(np.float32)
    normals = np.zeros_like(rest)
    f = source.faces
    cross = np.cross(rest[f[:, 1]] - rest[f[:, 0]],
                     rest[f[:, 2]] - rest[f[:, 0]])
    for c in range(3):
        np.add.at(normals, f[:, c], cross)
    norm = np.linalg.norm(normals, axis=1)
    valid = norm > 1e-12
    normals[valid] /= norm[valid, None]
    normals[~valid] = 0
    vf = np.concatenate((xyz, normals.astype(np.float32),
                         valid[:, None].astype(np.float32)), axis=1)

    with np.load(joint_world_temporal_npz, allow_pickle=False) as z:
        nodes = z["source_skin_joint_source_node_i32"]
        parents = z["source_skin_nearest_joint_parent_node_i32"]
        world = z["source_joint_world_xyz_7x495x3_f32"]
    count = len(source.joint_node_ids)
    if (
        nodes.dtype != np.int32 or not np.array_equal(nodes, source.joint_node_ids)
        or parents.shape != (count,) or parents.dtype != np.int32
        or world.shape != (7, count, 3) or world.dtype != np.float32
        or not np.isfinite(world).all()
    ):
        raise ValueError("PIETA_V4_SOURCE_JOINT_ADDRESS_DRIFT")
    index_by_node = {int(node): i for i, node in enumerate(nodes)}
    parent_slot = np.asarray([index_by_node.get(int(p), -1) for p in parents], dtype=np.int32)
    points = world[0].astype(np.float64)
    parent_delta = np.zeros((count, 3), dtype=np.float64)
    exists = parent_slot >= 0
    parent_delta[exists] = points[exists] - points[parent_slot[exists]]
    # Inverse bind orientation is SOURCE geometry evidence, not authored DOF.
    bind = np.linalg.inv(source.inverse_bind_matrices)
    orient = bind[:, :3, :3].reshape(count, 9)
    if not np.isfinite(orient).all():
        raise ValueError("PIETA_V4_SOURCE_BIND_FRAME_INVALID")
    jf = np.concatenate((
        (points - center) / scale, parent_delta / scale,
        orient, np.zeros((count, 9), dtype=np.float64),
        (~exists)[:, None].astype(np.float64),
    ), axis=1).astype(np.float32)
    assert vf.shape == (len(rest), 7) and jf.shape == (count, 25)
    return vf, jf


def sparse_teacher_cross_entropy_v1(
    logits: Tensor, source_joint_ids_4: Tensor, source_weights_4: Tensor,
) -> Tensor:
    """Exact soft-label CE over all joints; target stays four-sparse.

    Unlike K-class-only normalization, log_softmax includes all J outputs.
    Source zero-influence joints are *negative* for an admitted complete
    source skin row. Identical to CE against a materialized dense simplex.
    """
    if (
        not isinstance(logits, Tensor) or logits.ndim != 2
        or not logits.is_floating_point() or logits.shape[1] < 2
        or not isinstance(source_joint_ids_4, Tensor)
        or source_joint_ids_4.dtype != torch.long
        or source_joint_ids_4.shape != (logits.shape[0], 4)
        or not isinstance(source_weights_4, Tensor)
        or source_weights_4.shape != source_joint_ids_4.shape
        or not source_weights_4.is_floating_point()
        or source_weights_4.device != logits.device
        or source_joint_ids_4.device != logits.device
        or not bool(torch.isfinite(logits).all())
        or not bool(torch.isfinite(source_weights_4).all())
        or bool((source_joint_ids_4 < 0).any())
        or bool((source_joint_ids_4 >= logits.shape[1]).any())
        or bool((source_weights_4 < 0).any())
        or not bool(torch.allclose(source_weights_4.sum(-1),
                                   torch.ones_like(source_weights_4[:, 0]),
                                   atol=1e-6, rtol=0.))
    ):
        raise ValueError("PIETA_V4_SPARSE_SKIN_CROSS_ENTROPY_DOMAIN")
    return -(source_weights_4 * F.log_softmax(logits.float(), dim=-1).gather(
        -1, source_joint_ids_4)).sum(-1).mean()


def run_pieta_source_mira_decoder_court_v1(
    source: PietaSparseSourceV4,
    *, joint_world_temporal_npz: str | Path,
    device: str = "cpu", chunk_vertices: int = 1024,
    hidden_dim: int = 64, seed: int = 190,
) -> dict:
    """Measured actual MIRA V6 decoder step; full model FIT is NOT granted."""
    if (
        type(chunk_vertices) is not int or not 1 <= chunk_vertices <= 4096
        or type(hidden_dim) is not int or not 8 <= hidden_dim <= 384
        or type(seed) is not int
    ):
        raise ValueError("PIETA_V4_MIRA_COURT_POLICY_INVALID")
    torch.manual_seed(seed)
    d = torch.device(device)
    vertex_np, joint_np = source_native_features_v1(
        source, joint_world_temporal_npz=joint_world_temporal_npz,
    )
    codec = MIRASkinFSQCodecV6(MIRASkinFSQCodecConfig(
        vertex_feature_dim=7, joint_feature_dim=25, hidden_dim=hidden_dim,
    )).to(d)
    codec.train()
    decoder_names = ("vertex_decode.", "joint_decode.", "code_decode.", "bias_head.")
    for name, p in codec.named_parameters():
        p.requires_grad_(name.startswith(decoder_names))
    optimizer = torch.optim.AdamW(
        (p for p in codec.parameters() if p.requires_grad), lr=1e-4,
    )
    v = len(vertex_np)
    j = len(joint_np)
    jf = torch.as_tensor(joint_np, device=d, dtype=torch.float32)[None]
    # Token IDs deliberately fixed to the same legal FSQ bin for every joint.
    # These are NOT source teacher codes. This tests decoder mechanics only.
    ids = torch.zeros((1, j, codec.config.tokens_per_joint),
                      device=d, dtype=torch.long)
    codes = codec.quantizer.token_ids_to_codes(ids).to(device=d, dtype=jf.dtype)
    xi = source.joint_indices
    xw = source.weights
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    count = 0
    for start in range(0, v, chunk_vertices):
        stop = min(v, start + chunk_vertices)
        vf = torch.as_tensor(vertex_np[start:stop],device=d,dtype=torch.float32)[None]
        logits = codec.decode_code_logits_v1(codes, vf, jf)[0]
        labels = torch.as_tensor(xi[start:stop], device=d, dtype=torch.long)
        targets = torch.as_tensor(xw[start:stop],device=d,dtype=torch.float32)
        loss = sparse_teacher_cross_entropy_v1(logits, labels, targets)
        scaled_loss = loss * ((stop - start) / v)
        scaled_loss.backward()
        running_loss += float(scaled_loss.detach())
        count += 1
    gradients = {name: p.grad for name,p in codec.named_parameters() if p.requires_grad}
    if (
        not gradients or any(g is None for g in gradients.values())
        or any(not bool(torch.isfinite(g).all()) for g in gradients.values())
        or not any(bool((g != 0).any()) for g in gradients.values())
    ):
        raise RuntimeError("PIETA_V4_REAL_MIRA_DECODER_GRADIENT_FAILED")
    before = {name: p.detach().clone() for name,p in codec.named_parameters()
              if p.requires_grad}
    optimizer.step()
    updated = any(not torch.equal(before[name], p.detach()) for name,p in
                  codec.named_parameters() if p.requires_grad)
    if not updated:
        raise RuntimeError("PIETA_V4_REAL_MIRA_DECODER_STEP_MISSING")
    return {
        "schema": SCHEMA,
        "source_sha256": source.source_sha256,
        "source_teacher_file_sha256": source.teacher_file_sha256,
        "source_vertices": v,
        "source_skin_slots": j,
        "nonzero_source_skin_influences": int(np.count_nonzero(xw)),
        "vertex_chunks": count,
        "chunk_vertices": chunk_vertices,
        "codec_architecture_id": codec.architecture_id,
        "real_mira_v6_decoder_forward_backward": True,
        "real_mira_decoder_optimizer_step": True,
        "finite_decoder_gradients": True,
        "nonzero_decoder_gradients": True,
        "source_dense_ground_truth_materialized": False,
        "teacher_loss_kind": "SPARSE_EXACT_CE_ALL_JOINTS",
        "diagnostic_loss_before_step": running_loss,
        "fixed_untrained_fsq_ids_used": True,
        "true_fsq_source_encoder_trained": False,
        "canonical_tessa_mstar_transport_qualified": False,
        "axis_causal_joint_conditioning_used": False,
        "native_7d25d_features_are_product_H": False,
        "gpu_fit_qualified": False,
        "product_training_admitted": False,
        "trained_checkpoint_export_allowed": False,
    }


__all__ = [
    "PietaSparseSourceV4", "load_pieta_v4_sparse_source",
    "source_native_features_v1", "sparse_teacher_cross_entropy_v1",
    "run_pieta_source_mira_decoder_court_v1",
]


def run_pieta_source_mira_sparse_fsq_court_v1(
    source: PietaSparseSourceV4,
    *, joint_world_temporal_npz: str | Path,
    device: str = "cpu", chunk_vertices: int = 1024,
    hidden_dim: int = 64, seed: int = 190,
    rank_window: int = 32,
) -> dict:
    """One real MIRA FSQ encoder+decoder source-native optimization step.

    Source M* transport and causal AXIS features are still absent. This proves
    that original 4-sparse source data can update the actual codec parameters
    without the legacy [J,V,H] encoder allocation. An untrained source-native
    diagnostic does not qualify a production checkpoint or a FIT admission.
    """
    from .mira_sparse_source_fsq_v1 import sparse_source_ste_fsq_tokens_v1

    if (
        type(chunk_vertices) is not int or not 1 <= chunk_vertices <= 4096
        or type(hidden_dim) is not int or not 8 <= hidden_dim <= 384
        or type(seed) is not int or type(rank_window) is not int
        or not 1 <= rank_window <= 512
    ):
        raise ValueError("PIETA_V4_MIRA_SPARSE_FSQ_COURT_POLICY_INVALID")
    torch.manual_seed(seed)
    d=torch.device(device)
    vf_np,jf_np=source_native_features_v1(
        source,joint_world_temporal_npz=joint_world_temporal_npz,
    )
    codec=MIRASkinFSQCodecV6(MIRASkinFSQCodecConfig(
        vertex_feature_dim=7,joint_feature_dim=25,hidden_dim=hidden_dim,
    )).to(d)
    codec.train()
    optim=torch.optim.AdamW(codec.parameters(),lr=1e-4)
    v,j=len(vf_np),len(jf_np)
    vf=torch.as_tensor(vf_np,device=d,dtype=torch.float32)[None]
    jf=torch.as_tensor(jf_np,device=d,dtype=torch.float32)[None]
    idx=torch.as_tensor(source.joint_indices,device=d,dtype=torch.long)[None]
    w=torch.as_tensor(source.weights,device=d,dtype=torch.float32)[None]
    faces=source.faces.astype(np.int64,copy=False)
    xyz=source.rest.astype(np.float64)
    areas=np.linalg.norm(np.cross(
        xyz[faces[:,1]]-xyz[faces[:,0]],
        xyz[faces[:,2]]-xyz[faces[:,0]],
    ),axis=-1)*0.5/3.
    mass_np=np.zeros(v,dtype=np.float64)
    for c in range(3):
        np.add.at(mass_np,faces[:,c],areas)
    if (not np.isfinite(mass_np).all() or mass_np.sum()<=0):
        raise ValueError("PIETA_V4_MIRA_SPARSE_FSQ_SURFACE_MASS_INVALID")
    mass=torch.as_tensor(mass_np,device=d,dtype=torch.float32)[None]
    optim.zero_grad(set_to_none=True)
    tokens,codes,commitment=sparse_source_ste_fsq_tokens_v1(
        codec,idx,w,vf,jf,surface_vertex_mass=mass,
        rank_window=rank_window,
    )
    total=commitment*0.05
    ce_total=0.0
    max_hard_replay_difference=0.0
    chunks=0
    for start in range(0,v,chunk_vertices):
        stop=min(v,start+chunk_vertices)
        logits=codec.decode_code_logits_v1(codes,vf[:,start:stop],jf)[0]
        ce=sparse_teacher_cross_entropy_v1(
            logits,idx[0,start:stop],w[0,start:stop],
        )
        fraction=(stop-start)/v
        total=total+ce*fraction
        ce_total+=float(ce.detach())*fraction
        if chunks==0:
            with torch.no_grad():
                hard=codec.decode_tokens(tokens,vf[:,start:stop],jf)[0]
                soft=torch.softmax(logits,dim=-1)
                max_hard_replay_difference=float((hard-soft).abs().max())
        chunks+=1
    if max_hard_replay_difference>1e-5:
        raise RuntimeError("PIETA_V4_MIRA_SPARSE_FSQ_HARD_TOKEN_REPLAY_DRIFT")
    if not bool(torch.isfinite(total)):
        raise RuntimeError("PIETA_V4_MIRA_SPARSE_FSQ_LOSS_NONFINITE")
    total.backward()
    names=["vertex_encode.","joint_encode.","latent_head.",
           "vertex_decode.","joint_decode.","code_decode.","bias_head."]
    grads={name:p.grad for name,p in codec.named_parameters()
           if any(name.startswith(prefix) for prefix in names)}
    if (
        not grads
        or any(g is None for g in grads.values())
        or any(not bool(torch.isfinite(g).all()) for g in grads.values())
        or any(not any(bool((g != 0).any()) for n,g in grads.items()
                    if n.startswith(prefix)) for prefix in
               ("vertex_encode.","joint_encode.","latent_head.",
                "vertex_decode.","joint_decode.","code_decode."))
    ):
        raise RuntimeError("PIETA_V4_MIRA_SPARSE_FSQ_GRADIENT_MISSING")
    before={name:p.detach().clone() for name,p in codec.named_parameters()}
    optim.step()
    mutated=[name for name,p in codec.named_parameters()
             if not torch.equal(p.detach(),before[name])]
    if not any(name.startswith("vertex_encode.") for name in mutated) or not any(
        name.startswith("vertex_decode.") for name in mutated
    ):
        raise RuntimeError("PIETA_V4_MIRA_SPARSE_FSQ_OPTIMIZER_STEP_MISSING")
    return {
        "schema":"BUSTED.PietaRealMIRASparseFSQGradientCourt.v1",
        "source_teacher_sha256":source.teacher_file_sha256,
        "source_sha256":source.source_sha256,
        "source_vertices":v,"source_joint_slots":j,
        "source_positive_influences":int(np.count_nonzero(source.weights>0)),
        "vertex_chunks":chunks,"surface_nonzero_mass_vertices":int(np.count_nonzero(mass_np>0)),
        "source_surface_area":float(mass_np.sum()),
        "codec_architecture_id":codec.architecture_id,
        "hard_token_replay_max_abs_error":max_hard_replay_difference,
        "loss_sparse_exact_cross_entropy":ce_total,
        "loss_fsq_commitment":float(commitment.detach()),
        "real_mira_fsq_encoder_gradient":True,
        "real_mira_fsq_decoder_gradient":True,
        "real_mira_encoder_decoder_optimizer_step":True,
        "source_dense_ground_truth_materialized":False,
        "source_dense_jvh_encoder_activation_materialized":False,
        "source_native_features_only_not_product_H":True,
        "trained_model_checkpoint_admitted":False,
        "canonical_mstar_correspondence_qualified":False,
        "causal_axis_joint_memory_qualified":False,
        "gpu_model_fit_qualified":False,
        "full_productproof_qualified":False,
    }

__all__.append("run_pieta_source_mira_sparse_fsq_court_v1")