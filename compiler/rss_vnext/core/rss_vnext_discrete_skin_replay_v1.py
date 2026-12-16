from __future__ import annotations

"""Executable product Compiler audit: hard FSQ skin replay, without promotion.

SkinTokens motivates keeping *discrete* code identity plus decoder weights.
AniGen motivates the same mesh/joint spatial domain. The Compiler independently
replays the candidate dense weights and validates their declared discrepancy
without hallucinating an executable CanonicalRig, a motion pose, or a drawable.

All inputs are sourced from source/checkpoint-sealed CAS children by the caller;
this function never replaces source evidence or performs model inference.
"""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.rss_vnext_inference_evidence_v1 import _dynamic
from compiler.realsas_compiler_core.types import QualificationError
from models.axis.rig_program_model_v6 import RigTokenKindV6
from models.rss_vnext.contracts import RSSvNextConfig
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.hierarchical_skin_field_v1 import (
    axis_joint_group_ids_from_cas_events_v1,
)
from models.rss_vnext.humanoid_reciprocal_skin_v1 import (
    axis_joint_rest_from_cas_events_v1,
)

SCHEMA = "RealSaS.RSSvNext.DiscreteSkinReplayReceipt.v1"
from models.rss_vnext.humanoid_skin_capacity_v1 import (
    MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS as _MAX_REPLAY_WEIGHTS,
    qualify_humanoid_skin_capacity_v1,
)
_REPLAY_ATOL = 5.e-5


@dataclass(frozen=True)
class RSSvNextDiscreteSkinReplayReceiptV1:
    checkpoint_sha256: str
    inference_evidence_hash: str
    embedded_decoder_sha256: str
    candidate_mesh_sha256: str
    vertex_count: int
    joint_count: int
    skin_code_count: int
    dense_weight_max_abs_replay_error: float
    soft_to_discrete_max_abs_difference: float
    soft_to_discrete_mean_abs_difference: float
    state: str = "REPLAYED_UNQUALIFIED_DISCRETE_SKIN_CANDIDATE"
    schema: str = SCHEMA
    canonical_mesh_authority: bool = False
    canonical_rig_authority: bool = False
    canonical_skin_authority: bool = False
    deform_motion_parity_qualified: bool = False
    coordinate_space: str = "LEGACY_NORMALIZED_REST_V1"
    canonical_grid_adapter_sha256: str | None = None


@torch.no_grad()
def replay_rss_vnext_discrete_skin_tensors_v1(*,decoder,features,xyz,joint_hidden,
        token_ids,normals,group_ids,faces,joint_xyz,joint_parents,candidate_weights,
        require_exact_support=False):
    """One tensor-native replay owner shared by legacy and final record courts.

    Inputs are transported student tensors, not recomputed IRIS/AXIS features.
    The caller must resolve the frozen decoder from the trusted checkpoint.
    Avoid Python V*J lists at the V8 boundary.
    """
    if (type(decoder) is not RSSvNextSkinCoupler or decoder.training
            or any(p.requires_grad for p in decoder.parameters())
            or type(require_exact_support) is not bool):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_PINNED_DECODER_REQUIRED")
    if (not isinstance(xyz,torch.Tensor) or xyz.ndim!=3 or xyz.shape[0]!=1
            or xyz.shape[-1]!=3 or not isinstance(joint_hidden,torch.Tensor)
            or joint_hidden.ndim!=3 or joint_hidden.shape[0]!=1):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_TENSOR_ADDRESS_DRIFT")
    n,j=xyz.shape[1],joint_hidden.shape[1]
    if (not 1<=n or not 1<=j<=decoder.cfg.control_max_seq
            or n*j>_MAX_REPLAY_WEIGHTS):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_WEIGHT_BUDGET")
    expected=((features,(1,n,decoder.cfg.iris.local_feature_dim)),
        (xyz,(1,n,3)),(joint_hidden,(1,j,decoder.cfg.control_hidden_dim)),
        (normals,(1,n,3)),(candidate_weights,(1,n,j)))
    if any(not isinstance(t,torch.Tensor) or t.shape!=shape or t.device.type!="cpu"
            or t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()) for t,shape in expected):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_TENSOR_ADDRESS_DRIFT")
    if (bool((candidate_weights<0).any()) or
            not bool(torch.allclose(candidate_weights.sum(-1),torch.ones_like(candidate_weights[...,0]),atol=1.e-5,rtol=0.))):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_CANDIDATE_SIMPLEX_DRIFT")
    replay=decoder.decode_discrete_skin_v1(
        features,xyz,joint_hidden,token_ids,vertex_normals=normals,
        joint_group_ids=group_ids,faces=faces,joint_xyz=joint_xyz,joint_parents=joint_parents)
    if (replay.shape!=candidate_weights.shape or not replay.is_floating_point()
        or not bool(torch.isfinite(replay).all()) or bool((replay<0).any())
        or not bool(torch.allclose(replay.sum(-1),torch.ones_like(replay[...,0]),atol=1.e-5,rtol=0.))):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_OUTPUT_DOMAIN_DRIFT")
    maximum=float((replay-candidate_weights).abs().max())
    if (maximum>_REPLAY_ATOL or (require_exact_support and
            not torch.equal(replay>0,candidate_weights>0))):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_DISCRETE_WEIGHT_MISMATCH")
    return maximum


@torch.no_grad()
def replay_rss_vnext_discrete_skin_candidate_v1(
    *, mesh: Mapping[str, Any],
    dynamic: Mapping[str, Any],
    control_events: Sequence[Mapping[str, Any]],
    model_config: RSSvNextConfig,
    decoder: RSSvNextSkinCoupler,
    checkpoint_sha256: str,
    inference_evidence_hash: str,
    embedded_decoder_sha256: str,
    canonical_adapter=None,
) -> RSSvNextDiscreteSkinReplayReceiptV1:
    """Recompute stored hard weights from actual AXIS token IDs and joint H.

    A successful equality proves producer/consumer replay only; it does NOT
    prove skeleton geometry, skin plausibility, IK, or 2D composition.
    """
    for field in (checkpoint_sha256, inference_evidence_hash, embedded_decoder_sha256):
        if (
            type(field) is not str or len(field) != 64
            or any(ch not in "0123456789abcdef" for ch in field)
        ):
            raise QualificationError("RSS_VNEXT_SKIN_REPLAY_LINEAGE_REQUIRED")
    if (
        type(model_config) is not RSSvNextConfig
        or type(decoder) is not RSSvNextSkinCoupler
        or decoder.cfg != model_config
        or decoder.training
        or any(p.requires_grad for p in decoder.parameters())
    ):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_PINNED_DECODER_REQUIRED")
    canonical=model_config.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
    if canonical != (canonical_adapter is not None):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_COORDINATE_AUTHORITY")
    if canonical:
        from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
        if (type(canonical_adapter) is not CanonicalGridAdapterV1 or not model_config.uses_reciprocal_skin):
            raise QualificationError("RSS_VNEXT_SKIN_REPLAY_ANATOMICAL_ADAPTER_REQUIRED")
    if not isinstance(mesh, Mapping) or not isinstance(dynamic, Mapping):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_BOUND_MESH_AND_SKIN_REQUIRED")
    for field in ("local_features", "rest_xyz", "normals_xyz"):
        if field not in mesh:
            raise QualificationError("RSS_VNEXT_SKIN_REPLAY_VERTEX_FIELDS_MISSING")
    n = len(mesh["rest_xyz"])
    if not 1 <= n <= _MAX_REPLAY_WEIGHTS:
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_VERTEX_BUDGET")
    # Preflight dense cardinality before walking every probability.
    raw_weights=dynamic.get("weights")
    if (not isinstance(raw_weights,(list,tuple)) or len(raw_weights)!=n
        or not isinstance(raw_weights[0],(list,tuple)) or not raw_weights[0]):
        raise QualificationError("RSS_VNEXT_EVIDENCE_SKIN_SHAPE")
    j=len(raw_weights[0])
    if not 1 <= j <= model_config.control_max_seq or n * j > _MAX_REPLAY_WEIGHTS:
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_WEIGHT_BUDGET")
    if any(not isinstance(row,(list,tuple)) or len(row)!=j for row in raw_weights):
        raise QualificationError("RSS_VNEXT_EVIDENCE_SKIN_JOINT_ORDER_DRIFT")
    if "discrete_skin_weights" in dynamic:
        hard=dynamic["discrete_skin_weights"]
        if (not isinstance(hard,(list,tuple)) or len(hard)!=n
            or any(not isinstance(row,(list,tuple)) or len(row)!=j for row in hard)):
            raise QualificationError("RSS_VNEXT_EVIDENCE_DISCRETE_SKIN_SHAPE")
        hidden=dynamic.get("skin_joint_hidden_states")
        if (not isinstance(hidden,(list,tuple)) or len(hidden)!=j
            or any(not isinstance(row,(list,tuple)) or len(row)!=model_config.control_hidden_dim for row in hidden)):
            raise QualificationError("RSS_VNEXT_SKIN_REPLAY_JOINT_HIDDEN_ADDRESS_DRIFT")
    _dynamic(dynamic,n)
    if "discrete_skin_weights" not in dynamic:
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_SOFT_ONLY_ABSTAIN")
    if model_config.uses_reciprocal_skin:
        try:
            qualify_humanoid_skin_capacity_v1(
                vertex_count=n,joint_count=j,
            )
        except ValueError as exc:
            raise QualificationError(
                "RSS_VNEXT_SKIN_REPLAY_HUMANOID_CAPACITY_DRIFT"
            ) from exc
    if not isinstance(control_events, (tuple, list)):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_CAUSAL_EVENTS_REQUIRED")
    if sum(e.get("kind") == int(RigTokenKindV6.JOINT) for e in control_events) != j:
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_JOINT_ORDER_DRIFT")
    codes = [
        e.get("skin_code_id") for e in control_events
        if e.get("kind") == int(RigTokenKindV6.SKIN_CODE)
    ]
    if len(codes) != j * model_config.skin_tokens_per_joint:
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_CODE_CARDINALITY_DRIFT")
    if any(type(c) is not int for c in codes):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_CODE_TYPE_DRIFT")
    t = model_config.skin_tokens_per_joint
    token_ids = torch.tensor(codes, dtype=torch.long).reshape(1, j, t)
    features = torch.as_tensor(np.asarray(mesh["local_features"], dtype=np.float32))[None]
    xyz = torch.as_tensor(np.asarray(mesh["rest_xyz"], dtype=np.float32))[None]
    normals = torch.as_tensor(np.asarray(mesh["normals_xyz"], dtype=np.float32))[None]
    joint_hidden = torch.as_tensor(np.asarray(
        dynamic["skin_joint_hidden_states"], dtype=np.float32,
    ))[None]
    candidate_weights = torch.as_tensor(np.asarray(
        dynamic["discrete_skin_weights"], dtype=np.float32,
    ))[None]
    # The independent Compiler must replay the SAME group identities from
    # exact persisted AXIS CHAIN/JOINT events, not a source teacher partition.
    group_ids=axis_joint_group_ids_from_cas_events_v1(control_events)
    if group_ids.shape != (j,):
        raise QualificationError("RSS_VNEXT_SKIN_REPLAY_GROUP_JOINT_ADDRESS_DRIFT")
    geodesic_joint_xyz=None
    geodesic_joint_parents=None
    faces=None
    if model_config.uses_reciprocal_skin:
        if "faces" not in mesh:
            raise QualificationError("RSS_VNEXT_RECIPROCAL_COMPILER_FACES_REQUIRED")
        if any(
            type(face) not in (list,tuple) or len(face)!=3
            or any(type(i) is not int or not 0<=i<n for i in face)
            for face in mesh["faces"]
        ):
            raise QualificationError("RSS_VNEXT_RECIPROCAL_COMPILER_FACE_INDEX_DRIFT")
        faces=torch.tensor(mesh["faces"],dtype=torch.long)
        geodesic_joint_xyz,parents=axis_joint_rest_from_cas_events_v1(
            control_events,model_config.axis_config(),
        )
        if geodesic_joint_xyz.shape!=(j,3):
            raise QualificationError("RSS_VNEXT_RECIPROCAL_COMPILER_JOINT_ORDER")
        if canonical:
            # The vertices/features are already anatomical reference rows.
            # Only the emitted coordinate bins need the inverse grid map.
            if bool((geodesic_joint_xyz.abs()>1+1e-9).any()):
                raise QualificationError("RSS_VNEXT_SKIN_REPLAY_ANATOMICAL_GRID_HOLD")
            geodesic_joint_xyz=canonical_adapter.to_anatomical(geodesic_joint_xyz).to(xyz)
        geodesic_joint_xyz=geodesic_joint_xyz[None]
        geodesic_joint_parents=torch.tensor(
            parents,dtype=torch.long,
        )[None]
    maximum=replay_rss_vnext_discrete_skin_tensors_v1(decoder=decoder,features=features,
        xyz=xyz,joint_hidden=joint_hidden,token_ids=token_ids,normals=normals,
        group_ids=group_ids[None],faces=faces,joint_xyz=geodesic_joint_xyz,
        joint_parents=geodesic_joint_parents,candidate_weights=candidate_weights)
    return RSSvNextDiscreteSkinReplayReceiptV1(
        checkpoint_sha256=checkpoint_sha256,
        inference_evidence_hash=inference_evidence_hash,
        embedded_decoder_sha256=embedded_decoder_sha256,
        candidate_mesh_sha256=content_sha256(mesh),
        vertex_count=n, joint_count=j, skin_code_count=len(codes),
        dense_weight_max_abs_replay_error=maximum,
        soft_to_discrete_max_abs_difference=float(
            dynamic["soft_to_discrete_max_abs_difference"],
        ),
        soft_to_discrete_mean_abs_difference=float(
            dynamic["soft_to_discrete_mean_abs_difference"],
        ),
        coordinate_space="ANATOMICAL_REFERENCE_V1" if canonical else "LEGACY_NORMALIZED_REST_V1",
        canonical_grid_adapter_sha256=canonical_adapter.sha256() if canonical else None,
    )


__all__ = [
    "SCHEMA", "RSSvNextDiscreteSkinReplayReceiptV1",
    "replay_rss_vnext_discrete_skin_candidate_v1","replay_rss_vnext_discrete_skin_tensors_v1",
]



@torch.no_grad()
def replay_rss_vnext_native_dual_skin_snapshot_v1(*, decoder, snapshot_bytes,
        trusted_snapshot_sha256, trusted_checkpoint_sha256, expected_identity, max_weights):
    """Opt-in Compiler candidate audit of the native dual wire.

    Use the exact loaded, frozen MIRA owner from the consumer's trusted
    checkpoint. This separate schema cannot be dispatched as a legacy FSQ
    receipt; no source W or source encoder enters the replay.
    """
    from zipfile import BadZipFile
    from models.rss_vnext.mira_native_dual_snapshot_v1 import (
        read_native_dual_snapshot_v1, native_dual_decoder_state_sha256_v1,
        decode_native_dual_snapshot_tensors_v1,
    )
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    if (type(decoder) is not RSSvNextSkinCoupler or any(m.training for m in decoder.modules())
            or any(p.requires_grad for p in decoder.parameters())
            or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in decoder.parameters())):
        raise QualificationError("MIRA_NATIVE_SNAPSHOT_FROZEN_CPU_DECODER_REQUIRED")
    try:
        manifest,t = read_native_dual_snapshot_v1(snapshot_bytes,
            trusted_snapshot_sha256=trusted_snapshot_sha256,
            trusted_checkpoint_sha256=trusted_checkpoint_sha256,
            expected_identity=expected_identity,max_weights=min(max_weights,_MAX_REPLAY_WEIGHTS)
            if type(max_weights) is int else max_weights)
        if native_dual_decoder_state_sha256_v1(decoder) != manifest["decoder_state_sha256"]:
            raise ValueError("MIRA_NATIVE_SNAPSHOT_DECODER_STATE_DRIFT")
        actual = decode_native_dual_snapshot_tensors_v1(decoder,t,max_weights=min(max_weights,_MAX_REPLAY_WEIGHTS))
        if tensor_sha256_v1(actual > 0) != manifest["fit_support_sha256"]:
            raise ValueError("MIRA_NATIVE_SNAPSHOT_REPLAY_SUPPORT_DRIFT")
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, BadZipFile) as exc:
        raise QualificationError(str(exc)) from exc
    receipt=dict(schema="RealSaS.RSSvNext.NativeDualSkinReplayCandidate.v1",
        snapshot_sha256=trusted_snapshot_sha256,checkpoint_sha256=trusted_checkpoint_sha256,
        decoder_state_sha256=manifest["decoder_state_sha256"],identity=manifest["identity"],
        tensor_sha256=manifest["tensor_sha256"],replayed_skin_sha256=tensor_sha256_v1(actual),
        exact_fit_support=True,source_weight_input=False,latent_provenance=manifest["provenance"],
        vertex_count=actual.shape[0],joint_count=actual.shape[1],generated_latents=False,
        full_model_replayed=False,compiler_admission=False,skin_admission=False)
    receipt["replay_sha256"]=content_sha256(receipt)
    return receipt,actual


@torch.no_grad()
def replay_rss_vnext_native_dual_free_chart_proposal_v1(*,decoder,chart,proposal,
        trusted_proposal_sha256,trusted_checkpoint_sha256,claimed_skin,max_weights):
    """Independent candidate comparison; no source or canonical skin mint."""
    from models.rss_vnext.mira_native_dual_proposal_v1 import (
        NativeDualFreeChartProposalV1, decode_native_dual_free_chart_proposal_v1,
    )
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    if (type(decoder) is not RSSvNextSkinCoupler or any(m.training for m in decoder.modules())
            or any(p.requires_grad or p.device.type!="cpu" or p.dtype!=torch.float32 for p in decoder.parameters())
            or type(proposal) is not NativeDualFreeChartProposalV1
            or proposal.sha256()!=trusted_proposal_sha256 or type(max_weights) is not int
            or max_weights<1):
        raise QualificationError("MIRA_FREE_PROPOSAL_REPLAY_PIN")
    try:
        # Transport exact FP32/int64 bytes to the frozen CPU decoder; never
        # requantize, reorder or use source skin as conditioning.
        from dataclasses import replace
        cpu_chart={k:(x.detach().cpu().contiguous() if isinstance(x,torch.Tensor) else x)
                   for k,x in chart.items()}
        cpu_prop=replace(proposal,**{k:getattr(proposal,k).detach().cpu().contiguous()
                                    for k in ("token_ids","vertex_latent","joint_latent")})
        actual=decode_native_dual_free_chart_proposal_v1(decoder,cpu_chart,cpu_prop,
            trusted_checkpoint_sha256=trusted_checkpoint_sha256,max_weights=min(max_weights,_MAX_REPLAY_WEIGHTS))
        claim=claimed_skin.detach().cpu()
        if (claim.dtype!=torch.float32 or claim.shape!=actual.shape or not bool(torch.isfinite(claim).all())
                or not torch.equal(actual>0,claim>0) or not bool(torch.allclose(actual,claim,atol=5e-5,rtol=0))):
            raise ValueError("MIRA_FREE_PROPOSAL_REPLAY_DRIFT")
    except (ValueError,TypeError,RuntimeError,KeyError,AttributeError) as exc:
        raise QualificationError(str(exc)) from exc
    receipt=dict(schema="RealSaS.RSSvNext.NativeDualFreeChartReplayCandidate.v1",
        proposal_sha256=trusted_proposal_sha256,checkpoint_sha256=trusted_checkpoint_sha256,
        chart_sha256=proposal.chart_sha256,decoder_state_sha256=proposal.decoder_state_sha256,
        replayed_skin_sha256=tensor_sha256_v1(actual),max_abs_error=float((actual-claim).abs().max()),
        exact_nonzero_support=True,source_weight_input=False,generated_latents=False,
        skin_admission=False,compiler_admission=False,full_model_replayed=False)
    receipt["replay_sha256"]=content_sha256(receipt)
    return receipt,actual
