"""Compose already verified source modules and document the V181 ABI HOLD.

Not an image producer or a V181 payload adapter. Preserve exact source
authority and separate optional evidence/readbacks; no inferred learned
latent, rank, record-coordinate frame or decoder graph identity.
"""
from dataclasses import dataclass
import numpy as np

from .native_factory_source_use_v8 import read_mars_factory_source_v1
from .mars_source_core_v1 import SOURCE_PURPOSE,_immutable_array,_manifest
from .mars_source_frame_v1 import SourceCoordinateViewV1
from .mars_semantic_source_v1 import (PURPOSE as SEMANTIC_PURPOSE,
                                      load_mars_semantic_source_v1)
from .mars_graph_partition_v1 import partition_verified_source_graph_v1
from .mars_relation_chart_v1 import load_source_relation_chart_v1
from .mars_source_attachment_readout_v1 import (
    PURPOSE as RESPONSE_PURPOSE,load_source_directed_response_v1)
 
PURPOSE="SOURCE_V181_COMPATIBILITY_AUDIT_ONLY"
HISTORICAL_ABI="BUSTED.NativeDiagnosticAddressAnchoredPacket.v181"


def _need(ok,msg):
    if not ok:raise ValueError("MARS_V181_SOURCE_GAP_"+msg)


@dataclass(frozen=True)
class V181CompatibilityLaneV1:
    name:str
    historical_shape_or_meaning:str
    status:str


# The historical decode172 five arguments and decode_anchored181 eight
# extension fields (n and j are cardinality metadata). Descriptive only.
BASE_LANES=(
    V181CompatibilityLaneV1("latent","cells[P,3], surface[P,256], articulation[1,J,67]",
        "HOLD_ANATOMICAL_RECORD_DOMAIN_LEARNED_SURFACE_AND_ARTICULATION"),
    V181CompatibilityLaneV1("structure","record_count,owner_count,v,w,multiplicity",
        "SOURCE_INCIDENCE_AVAILABLE_HOLD_HISTORICAL_RECORD_BINDING"),
    V181CompatibilityLaneV1("token_ids","FSQ[J,4]","HOLD_NATIVE_FSQ"),
    V181CompatibilityLaneV1("vertex_latent","native dual vertex[N,16]","HOLD_NATIVE_VERTEX_CODE"),
    V181CompatibilityLaneV1("joint_latent","native dual joint[J,16]","HOLD_NATIVE_JOINT_CODE"),
)
EXTENSION_LANES=(
    V181CompatibilityLaneV1("axis","axis[J,21] and origin[1,3]","HOLD_DECODED_AXIS_CHART"),
    V181CompatibilityLaneV1("geometry","ACTION geometry[N,3]","HOLD_DECODED_ACTION_CHART"),
    V181CompatibilityLaneV1("count","active MIRA 1..4 support","SOURCE_SUPPORT_COUNTS_ONLY"),
    V181CompatibilityLaneV1("r","original dynamic rank conditioning","HOLD_DECODED_BASE_RANK"),
    V181CompatibilityLaneV1("weight","active K-1 continuous spherical code","HOLD_TRAINED_WEIGHT_CHART"),
    V181CompatibilityLaneV1("raw","decoded actor-local raw latent row IDs","SOURCE_GRAPH_IDS_NOT_DECODER_IDS"),
    V181CompatibilityLaneV1("axis_order","decoded causal articulation order","HOLD_DECODED_ORDER"),
    V181CompatibilityLaneV1("graph_sha256","decoded order/parents/raw-parent hash","HOLD_DECODED_GRAPH_HASH"),
)


@dataclass(frozen=True)
class SourceV181GapReadoutV1:
    """Read-only composition; existing source owners remain authoritative."""
    source:object
    coordinate_view:object|None
    semantics:object|None
    graph_partition:object|None
    compact_relation:object|None
    directed_response:object|None
    source_support_count:np.ndarray
    old_k4_shape_compatible_source_only:bool
    source_scope_sha256:str
    historical_abi:str=HISTORICAL_ABI
    base_lanes:tuple=BASE_LANES
    extension_lanes:tuple=EXTENSION_LANES
    decoder_payload_ready:bool=False
    purpose:str=PURPOSE
    training_admission:bool=False
    teacher_admission:bool=False
    production_admission:bool=False
    image_inference_allowed:bool=False

    def require_decoder_payload(self):
        raise ValueError("MARS_V181_SOURCE_GAP_HOLD_MISSING_COMPATIBLE_LEARNED_BASE_AND_EXTENSION")


def read_mars_v181_source_gap_v1(core_root,weight_root,actor,*,
          source_manifest_sha256,weight_manifest_sha256,purpose,
          semantic_root=None,semantic_manifest_sha256=None,semantic_frame_evidence_sha256=None,
          coordinate_witness_bytes=None,coordinate_witness_sha256=None,
          include_compact_relation=False,directed_response_manifest_sha256=None):
    """Explicit source-only composition. Optional evidence means optional.

    Requesting an unavailable pinned packet fails closed; nothing is inferred
    from missing roles, W, coordinates, or a reference actor checkpoint.
    """
    _need(purpose==PURPOSE and type(include_compact_relation) is bool,"PURPOSE")
    _need((semantic_root is None)==(semantic_manifest_sha256 is None) and
          (semantic_root is not None or semantic_frame_evidence_sha256 is None),"SEMANTIC_BINDING")
    _need((coordinate_witness_bytes is None)==(coordinate_witness_sha256 is None),"FRAME_BINDING")
    src=read_mars_factory_source_v1(core_root,weight_root,actor,
          source_manifest_sha256=source_manifest_sha256,weight_manifest_sha256=weight_manifest_sha256,
          source_purpose=SOURCE_PURPOSE)
    binding=src.source_binding
    view=None;sem=None;graph=None;relation=None;response=None
    if coordinate_witness_bytes is not None:
        view=SourceCoordinateViewV1(src,witness_bytes=coordinate_witness_bytes,
                                    witness_sha256=coordinate_witness_sha256)
    if semantic_root is not None:
        sem=load_mars_semantic_source_v1(semantic_root,src,evidence_manifest_sha256=semantic_manifest_sha256,
                purpose=SEMANTIC_PURPOSE,frame_evidence_sha256=semantic_frame_evidence_sha256)
        graph=partition_verified_source_graph_v1(src,sem,source_scope_sha256=binding.source_scope_sha256,
                articulation_packet_sha256=binding.articulation_packet_sha256,frame_evidence_sha256=semantic_frame_evidence_sha256)
    if include_compact_relation:
        manifest=_manifest(core_root,src.source_manifest_sha256)
        codec=manifest.get("codec")
        files=manifest["actors"][actor].get("files",{})
        _need(isinstance(codec,dict) and "fit_global.npz" in codec and
              {"R.npz","R_PRECISION.npz"}.issubset(files),"COMPACT_RELATION_HOLD")
        relation=load_source_relation_chart_v1(core_root,src)
    if directed_response_manifest_sha256 is not None:
        response=load_source_directed_response_v1(core_root,src,
                evidence_manifest_sha256=directed_response_manifest_sha256,purpose=RESPONSE_PURPOSE)
    count=_immutable_array(np.diff(src.W.ptr))
    return SourceV181GapReadoutV1(src,view,sem,graph,relation,response,count,
                             bool(np.all(count<=4)),binding.source_scope_sha256)
