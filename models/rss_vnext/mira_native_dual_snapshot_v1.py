"""Persistent native MIRA replay candidate; not a generated latent or admission.

The wire preserves the actual predicted chart and fit action addresses.
No source weights, source skin encoder invocation or learned replacement owner
are needed to decode it. Transport authorities are supplied by the consumer.
"""
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import torch

from .native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA = "RealSaS.RSSvNext.NativeDualSkinSnapshot.v1"
IDENTITY_FIELDS = frozenset(("source_asset_sha256", "record_sha256",
    "projected_binding_sha256", "projection_sha256", "sequence_sha256",
    "adapter_sha256", "actor_domain_sha256"))
FLOAT_FIELDS = ("context", "xyz", "joint_hidden", "pivots", "vertex_latent", "joint_latent")
INDEX_FIELDS = ("faces", "vertex_rows", "face_rows", "joint_rows", "parents", "token_ids")
FIELDS = frozenset(FLOAT_FIELDS + INDEX_FIELDS)
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _identity(identity):
    if (type(identity) is not dict or set(identity) != IDENTITY_FIELDS
            or any(not _hash(v) for k, v in identity.items()
                   if k != "actor_domain_sha256" or v is not None)):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_IDENTITY")
    return dict(identity)


def native_dual_decoder_state_sha256_v1(mira):
    """Actual parameter/buffer identity, not a self-asserted checkpoint name."""
    from .unified_character_model import RSSvNextSkinCoupler
    if (type(mira) is not RSSvNextSkinCoupler or mira.native_dual_relation is None
            or mira.cfg.skin_decoder_mode != "NATIVE_DUAL_RELATION_V1"):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_DECODER_POLICY")
    state = {k: tensor_sha256_v1(v) for k, v in mira.state_dict().items()}
    state["__nonpersistent_codebook__"] = tensor_sha256_v1(mira.codebook)
    return sha256(_json(state)).hexdigest()


def _check_tensors(t, *, max_weights):
    if (type(max_weights) is not int or max_weights < 1 or set(t) != FIELDS
            or any(not isinstance(v, torch.Tensor) for v in t.values())):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_FIELDS")
    if any(t[k].dtype != torch.float32 for k in FLOAT_FIELDS) or any(
            t[k].dtype != torch.int64 for k in INDEX_FIELDS):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_DTYPE")
    if any(t[k].ndim != 2 for k in FLOAT_FIELDS):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_SHAPE")
    v, j = len(t["xyz"]), len(t["pivots"])
    if not v or not j or v*j > max_weights:
        raise ValueError("MIRA_NATIVE_SNAPSHOT_PAIR_BUDGET")
    shapes = dict(xyz=(v,3), pivots=(j,3), vertex_latent=(v,16),
        joint_latent=(j,16), token_ids=(j,4), parents=(j,),
        vertex_rows=(v,), joint_rows=(j,))
    if (any(tuple(t[k].shape) != s for k,s in shapes.items())
            or len(t["context"]) != v or len(t["joint_hidden"]) != j
            or not t["context"].shape[1] or not t["joint_hidden"].shape[1]
            or t["faces"].ndim != 2 or t["faces"].shape[1] != 3 or not len(t["faces"])
            or t["face_rows"].shape != (len(t["faces"]),)):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_SHAPE")
    if any(not bool(torch.isfinite(t[k]).all()) for k in FLOAT_FIELDS):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_NONFINITE")
    for key in ("vertex_rows", "joint_rows", "face_rows"):
        if bool((t[key] < 0).any()) or len(torch.unique(t[key])) != len(t[key]):
            raise ValueError("MIRA_NATIVE_SNAPSHOT_DUPLICATE_ADDRESS")
    # Joint addresses are the native action order, not a newly sorted graph.
    if t["joint_rows"].tolist() != list(range(j)):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_JOINT_ORDER")
    if (bool(((t["faces"] < 0) | (t["faces"] >= v)).any())
            or any(not -1 <= p < i for i,p in enumerate(t["parents"].tolist()))
            or bool((t["token_ids"] < 0).any())):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_INCIDENCE")


@torch.no_grad()
def decode_native_dual_snapshot_tensors_v1(mira, t, *, max_weights):
    """The existing MIRA decoder only; no encoder, graph repair or W input."""
    _check_tensors(t, max_weights=max_weights)
    if mira.native_dual_relation is None or t["context"].shape[1] != mira.cfg.iris.local_feature_dim             or t["joint_hidden"].shape[1] != mira.cfg.control_hidden_dim:
        raise ValueError("MIRA_NATIVE_SNAPSHOT_DECODER_DOMAIN")
    d = next(mira.parameters()).device
    a = {k: x.to(device=d) for k,x in t.items()}
    skin = mira.decode_native_dual_skin_v1(a["context"], a["xyz"], a["joint_hidden"],
        a["pivots"], tuple(t["parents"].tolist()), a["token_ids"],
        a["vertex_latent"], a["joint_latent"])
    if (skin.shape != (len(t["xyz"]),len(t["pivots"])) or not bool(torch.isfinite(skin).all())
            or bool((skin < 0).any()) or bool(((skin > 0).sum(-1) > 12).any())
            or not bool(torch.allclose(skin.sum(-1), torch.ones_like(skin[:,0]), atol=1e-6, rtol=0))):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_SKIN_DOMAIN")
    return skin


@torch.no_grad()
def seal_native_dual_snapshot_v1(mira, *, diagnostic_result, checkpoint_sha256, max_weights):
    """Seal the projected native forward BEFORE the optimizer changes its weights.

    The caller owns the actual parent checkpoint byte pin. The claimed fit
    prediction is checked but NEVER stored as an array (nor is source W).
    """
    if not _hash(checkpoint_sha256):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_CHECKPOINT")
    binding = diagnostic_result["native_dual_snapshot_inputs"]
    identity = _identity(binding["identity"])
    if set(binding["tensors"]) != FIELDS:
        raise ValueError("MIRA_NATIVE_SNAPSHOT_FIELDS")
    t = {k: x.detach().cpu().contiguous() for k,x in binding["tensors"].items()}
    actual = decode_native_dual_snapshot_tensors_v1(mira,t,max_weights=max_weights)
    claimed = diagnostic_result["skin"].detach()
    if claimed.shape != actual.shape and claimed.shape != (1,*actual.shape):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_FIT_SHAPE")
    claimed = claimed.reshape_as(actual).to(actual.device)
    if (claimed.dtype != torch.float32 or not bool(torch.isfinite(claimed).all())
            or not torch.equal(actual > 0, claimed > 0)
            or not bool(torch.allclose(actual, claimed, atol=5e-5, rtol=0))):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_FIT_REPLAY_DRIFT")
    manifest = dict(schema=SCHEMA, provenance="SOURCE_ENCODED_NATIVE_FIT",
        identity=identity, checkpoint_sha256=checkpoint_sha256,
        decoder_state_sha256=native_dual_decoder_state_sha256_v1(mira),
        tensor_sha256={k:tensor_sha256_v1(x) for k,x in t.items()},
        fit_support_sha256=tensor_sha256_v1(actual > 0))
    # Uncompressed, typed arrays; no pickle or object arrays.
    buf = BytesIO()
    np.savez(buf, manifest=np.frombuffer(_json(manifest),dtype=np.uint8),
             **{k:x.numpy() for k,x in t.items()})
    raw = buf.getvalue()
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise ValueError("MIRA_NATIVE_SNAPSHOT_ARCHIVE_BUDGET")
    return raw


def read_native_dual_snapshot_v1(raw, *, trusted_snapshot_sha256, trusted_checkpoint_sha256,
                                 expected_identity, max_weights):
    """Consumer-pinned bytes, strict schema and types; never permissive load."""
    expected_identity = _identity(expected_identity)
    if (type(raw) is not bytes or len(raw) > MAX_ARCHIVE_BYTES
            or not _hash(trusted_snapshot_sha256) or sha256(raw).hexdigest() != trusted_snapshot_sha256
            or not _hash(trusted_checkpoint_sha256)):
        raise ValueError("MIRA_NATIVE_SNAPSHOT_ARCHIVE_PIN")
    names = {k+".npy" for k in FIELDS | {"manifest"}}
    with zipfile.ZipFile(BytesIO(raw)) as z:
        entries = z.infolist()
        if (len(entries) != len(names) or {x.filename for x in entries} != names
                or any(x.compress_type != zipfile.ZIP_STORED for x in entries)
                or sum(x.file_size for x in entries) > MAX_ARCHIVE_BYTES
                or z.getinfo("manifest.npy").file_size > 65536):
            raise ValueError("MIRA_NATIVE_SNAPSHOT_ARCHIVE_MEMBERS")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        m = archive["manifest"]
        if m.dtype != np.uint8 or m.ndim != 1:
            raise ValueError("MIRA_NATIVE_SNAPSHOT_MANIFEST")
        manifest = json.loads(m.tobytes())
        if (type(manifest) is not dict or set(manifest) != {"schema","provenance","identity",
                "checkpoint_sha256","decoder_state_sha256","tensor_sha256","fit_support_sha256"}
                or manifest["schema"] != SCHEMA or manifest["provenance"] != "SOURCE_ENCODED_NATIVE_FIT"
                or manifest["identity"] != expected_identity
                or manifest["checkpoint_sha256"] != trusted_checkpoint_sha256
                or not _hash(manifest["decoder_state_sha256"]) or not _hash(manifest["fit_support_sha256"])):
            raise ValueError("MIRA_NATIVE_SNAPSHOT_MANIFEST_PIN")
        t = {k:torch.from_numpy(archive[k].copy()) for k in FIELDS}
    _check_tensors(t,max_weights=max_weights)
    if manifest["tensor_sha256"] != {k:tensor_sha256_v1(x) for k,x in t.items()}:
        raise ValueError("MIRA_NATIVE_SNAPSHOT_TENSOR_DRIFT")
    return manifest,t
