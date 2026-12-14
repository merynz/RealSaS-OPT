from __future__ import annotations

"""Shipping-target AXIS V6 causal rig-program model.

The model emits a typed mechanical program, not merely a skeleton. Explicit
section and relation events keep the language generic: controls may target any
number of joints and constraints may consume/drive any number of controls/joints.
MIRA discrete skin codes share the same causal state.

Grammar enforcement belongs here at generation time. Compiler never completes,
reparents, repairs, searches, or executes the generated program.
"""

from dataclasses import dataclass, replace
from enum import IntEnum
import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


AXIS_V6_PRODUCT_ARCHITECTURE_ID = "RealSaS.AXIS.RigProgram.TypedCausal.ControlSkin.v6_0"
AXIS_CONDITIONING_POLICY_V1 = "LAYERWISE_SURFACE_ARTICULATION_CAUSAL_MASS_PRESERVING_V2"
AXIS_V6_COORD_BINS = 256
AXIS_V6_SCALAR_COUNT = 4

CONTROL_KINDS_V6 = (
    "GLOBAL",
    "ROOT",
    "FK",
    "IK_EFFECTOR",
    "IK_POLE",
    "SPLINE",
    "AIM_TARGET",
    "SOCKET_CONTROL",
)
CONSTRAINT_OPERATORS_V6 = (
    "IK",
    "AIM",
    "LIMIT_ROTATION",
    "LIMIT_TRANSLATION",
    "FOLLOW",
    "COPY_TRANSFORM",
    "PATH",
    "STRETCH",
)
DOF_LABELS_V6 = ("TX", "TY", "TZ", "RX", "RY", "RZ", "SX", "SY", "SZ")


class RigTokenKindV6(IntEnum):
    PAD = 0
    BOS = 1
    JOINT = 2
    FRAMES_START = 3
    FRAME = 4
    CONTROLS_START = 5
    CONTROL = 6
    CONTROL_TARGET = 7
    CHAINS_START = 8
    CHAIN = 9
    CONSTRAINTS_START = 10
    CONSTRAINT = 11
    CONSTRAINT_INPUT = 12
    CONSTRAINT_OUTPUT = 13
    ANCHORS_START = 14
    ANCHOR = 15
    SKIN_START = 16
    SKIN_CODE = 17
    EOS = 18


class RigSectionV6(IntEnum):
    START = 0
    JOINTS = 1
    FRAMES = 2
    CONTROLS = 3
    CHAINS = 4
    CONSTRAINTS = 5
    ANCHORS = 6
    SKIN = 7
    DONE = 8


@dataclass(frozen=True)
class AXISRigProgramConfigV6:
    scene_dim: int
    hidden_dim: int = 384
    layers: int = 8
    heads: int = 8
    ff_mult: int = 4
    max_sequence_length: int = 4096
    max_pointer_entities: int = 256
    coord_bins: int = AXIS_V6_COORD_BINS
    coord_min: float = -1.0
    coord_max: float = 1.0
    skin_vocab_size: int = 625
    dropout: float = 0.0
    conditioning_policy: str = AXIS_CONDITIONING_POLICY_V1
    surface_bank_tokens: int = 0
    articulation_input_dim: int = 0
    # Historical standalone checkpoints use an additive null embedding.
    # Unified material checkpoints select typed payload-only conditioning.
    skin_payload_only: bool = False
    material_joint_readout: bool = False
    allow_deform_forest: bool = False
    native_local_trs_readout: bool = False
    factorized_native_graph: bool = False
    native_graph_structure_categories: int = 0
    # Opt-in V87 owner ABI. Historical checkpoints retain preceding-token readout.
    neutral_chain_part_readout: bool = False

    def to_dict(self) -> dict:
        return {
            "scene_dim": self.scene_dim,
            "hidden_dim": self.hidden_dim,
            "layers": self.layers,
            "heads": self.heads,
            "ff_mult": self.ff_mult,
            "max_sequence_length": self.max_sequence_length,
            "max_pointer_entities": self.max_pointer_entities,
            "coord_bins": self.coord_bins,
            "coord_min": self.coord_min,
            "coord_max": self.coord_max,
            "skin_vocab_size": self.skin_vocab_size,
            "dropout": self.dropout,
            "conditioning_policy": self.conditioning_policy,
            "surface_bank_tokens": self.surface_bank_tokens,
            "articulation_input_dim": self.articulation_input_dim,
            **({"skin_payload_only":True} if self.skin_payload_only else {}),
            **({"material_joint_readout":True} if self.material_joint_readout else {}),
            **({"allow_deform_forest":True} if self.allow_deform_forest else {}),
            **({"native_local_trs_readout":True} if self.native_local_trs_readout else {}),
            **({"factorized_native_graph":True} if self.factorized_native_graph else {}),
            **({"native_graph_structure_categories":self.native_graph_structure_categories}
               if self.native_graph_structure_categories else {}),
            **({"neutral_chain_part_readout":True} if self.neutral_chain_part_readout else {}),
        }

    @classmethod
    def from_dict(cls, value: dict) -> "AXISRigProgramConfigV6":
        if value.get("conditioning_policy")!=AXIS_CONDITIONING_POLICY_V1:
            raise ValueError("AXIS_V6_RETIRED_CONDITIONING_CHECKPOINT")
        return cls(**{k: value[k] for k in cls.__dataclass_fields__ if k in value})


@dataclass(frozen=True)
class RigProgramEventV6:
    kind: RigTokenKindV6
    coord_indices: tuple[int, int, int] = (-1, -1, -1)
    pointer_a: int = -1
    pointer_b: int = -1
    pointer_c: int = -1
    aux_type_id: int = -1
    dof_mask: tuple[float, ...] = (0.0,) * len(DOF_LABELS_V6)
    frame_6d: tuple[float, ...] = (0.0,) * 6
    scalar_params: tuple[float, ...] = (0.0,) * AXIS_V6_SCALAR_COUNT
    skin_code_id: int = -1
    anchor_parent_kind: int = -1  # 0=joint, 1=control


@dataclass(frozen=True)
class RigGrammarStateV6:
    section: RigSectionV6 = RigSectionV6.START
    joint_count: int = 0
    frame_count: int = 0
    control_count: int = 0
    control_target_count: int = 0
    chain_count: int = 0
    constraint_count: int = 0
    constraint_input_count: int = 0
    constraint_output_count: int = 0
    anchor_count: int = 0
    skin_code_count: int = 0


class AXISRigProgramGrammarV6Product:
    @staticmethod
    def allowed_kinds(state: RigGrammarStateV6, *, tokens_per_joint: int) -> tuple[RigTokenKindV6, ...]:
        s = state.section
        if s == RigSectionV6.START:
            return (RigTokenKindV6.BOS,)
        if s == RigSectionV6.JOINTS:
            return ((RigTokenKindV6.JOINT,) if state.joint_count == 0 else
                    (RigTokenKindV6.JOINT, RigTokenKindV6.FRAMES_START))
        if s == RigSectionV6.FRAMES:
            # Every deform joint must receive EXACTLY one source-addressed
            # joint frame. Compiler cannot mint the missing local axes.
            if state.frame_count > state.joint_count:
                raise ValueError("AXIS_V6_FRAMES_OUTNUMBER_JOINTS")
            return ((RigTokenKindV6.FRAME,) if state.frame_count < state.joint_count
                    else (RigTokenKindV6.CONTROLS_START,))
        if s == RigSectionV6.CONTROLS:
            kinds = [RigTokenKindV6.CONTROL, RigTokenKindV6.CHAINS_START]
            if state.control_count > 0:
                kinds.insert(1, RigTokenKindV6.CONTROL_TARGET)
            return tuple(kinds)
        if s == RigSectionV6.CHAINS:
            return (RigTokenKindV6.CHAIN, RigTokenKindV6.CONSTRAINTS_START)
        if s == RigSectionV6.CONSTRAINTS:
            kinds = [RigTokenKindV6.CONSTRAINT, RigTokenKindV6.ANCHORS_START]
            if state.constraint_count > 0:
                kinds[1:1] = [RigTokenKindV6.CONSTRAINT_INPUT, RigTokenKindV6.CONSTRAINT_OUTPUT]
            return tuple(kinds)
        if s == RigSectionV6.ANCHORS:
            return (RigTokenKindV6.ANCHOR, RigTokenKindV6.SKIN_START)
        if s == RigSectionV6.SKIN:
            required = state.joint_count * int(tokens_per_joint)
            if state.skin_code_count < required:
                return (RigTokenKindV6.SKIN_CODE,)
            return (RigTokenKindV6.EOS,)
        return ()

    @staticmethod
    def advance(state: RigGrammarStateV6, kind: RigTokenKindV6, *, tokens_per_joint: int) -> RigGrammarStateV6:
        if kind not in AXISRigProgramGrammarV6Product.allowed_kinds(state, tokens_per_joint=tokens_per_joint):
            raise ValueError(f"AXIS_V6_PRODUCT_GRAMMAR_ILLEGAL:{state.section.name}->{kind.name}")
        d = dict(state.__dict__)
        if kind == RigTokenKindV6.BOS:
            d["section"] = RigSectionV6.JOINTS
        elif kind == RigTokenKindV6.JOINT:
            d["joint_count"] += 1
        elif kind == RigTokenKindV6.FRAMES_START:
            d["section"] = RigSectionV6.FRAMES
        elif kind == RigTokenKindV6.FRAME:
            d["frame_count"] += 1
        elif kind == RigTokenKindV6.CONTROLS_START:
            d["section"] = RigSectionV6.CONTROLS
        elif kind == RigTokenKindV6.CONTROL:
            d["control_count"] += 1
        elif kind == RigTokenKindV6.CONTROL_TARGET:
            d["control_target_count"] += 1
        elif kind == RigTokenKindV6.CHAINS_START:
            d["section"] = RigSectionV6.CHAINS
        elif kind == RigTokenKindV6.CHAIN:
            d["chain_count"] += 1
        elif kind == RigTokenKindV6.CONSTRAINTS_START:
            d["section"] = RigSectionV6.CONSTRAINTS
        elif kind == RigTokenKindV6.CONSTRAINT:
            d["constraint_count"] += 1
        elif kind == RigTokenKindV6.CONSTRAINT_INPUT:
            d["constraint_input_count"] += 1
        elif kind == RigTokenKindV6.CONSTRAINT_OUTPUT:
            d["constraint_output_count"] += 1
        elif kind == RigTokenKindV6.ANCHORS_START:
            d["section"] = RigSectionV6.ANCHORS
        elif kind == RigTokenKindV6.ANCHOR:
            d["anchor_count"] += 1
        elif kind == RigTokenKindV6.SKIN_START:
            d["section"] = RigSectionV6.SKIN
        elif kind == RigTokenKindV6.SKIN_CODE:
            d["skin_code_count"] += 1
        elif kind == RigTokenKindV6.EOS:
            d["section"] = RigSectionV6.DONE
        return RigGrammarStateV6(**d)

    @staticmethod
    def mask(logits: Tensor, state: RigGrammarStateV6, *, tokens_per_joint: int) -> Tensor:
        if logits.shape[-1] != len(RigTokenKindV6):
            raise ValueError("AXIS_V6_PRODUCT_KIND_VOCAB_DRIFT")
        mask = torch.full_like(logits, float("-inf"))
        for kind in AXISRigProgramGrammarV6Product.allowed_kinds(state, tokens_per_joint=tokens_per_joint):
            mask[..., int(kind)] = 0.0
        return logits + mask


@dataclass
class AXISSequenceV6:
    kind_ids: Tensor
    coord_indices: Tensor
    pointer_a: Tensor
    pointer_b: Tensor
    pointer_c: Tensor
    aux_type_ids: Tensor
    dof_masks: Tensor
    frame_6d: Tensor
    scalar_params: Tensor
    skin_code_ids: Tensor
    anchor_parent_kind: Tensor
    attention_mask: Tensor

    def validate(self, config: AXISRigProgramConfigV6) -> None:
        if self.kind_ids.ndim != 2:
            raise ValueError("AXIS_V6_SEQUENCE_KIND_RANK")
        b, s = self.kind_ids.shape
        if s > config.max_sequence_length:
            raise ValueError("AXIS_V6_SEQUENCE_RESOURCE_GUARD")
        for value in (self.pointer_a, self.pointer_b, self.pointer_c, self.aux_type_ids,
                      self.skin_code_ids, self.anchor_parent_kind, self.attention_mask):
            if value.shape != (b, s):
                raise ValueError("AXIS_V6_SEQUENCE_FIELD_SHAPE")
        if self.coord_indices.shape != (b, s, 3):
            raise ValueError("AXIS_V6_SEQUENCE_COORD_SHAPE")
        if self.dof_masks.shape != (b, s, len(DOF_LABELS_V6)):
            raise ValueError("AXIS_V6_SEQUENCE_DOF_SHAPE")
        if self.frame_6d.shape != (b, s, 6):
            raise ValueError("AXIS_V6_SEQUENCE_FRAME_SHAPE")
        if self.scalar_params.shape != (b, s, AXIS_V6_SCALAR_COUNT):
            raise ValueError("AXIS_V6_SEQUENCE_SCALAR_SHAPE")

    @classmethod
    def from_events(cls, events: Sequence[RigProgramEventV6], *, device: torch.device) -> "AXISSequenceV6":
        if not events:
            raise ValueError("AXIS_V6_EMPTY_EVENT_PREFIX")
        def row(name):
            return [getattr(e, name) for e in events]
        return cls(
            kind_ids=torch.tensor([[int(e.kind) for e in events]], device=device, dtype=torch.long),
            coord_indices=torch.tensor([[e.coord_indices for e in events]], device=device, dtype=torch.long),
            pointer_a=torch.tensor([row("pointer_a")], device=device, dtype=torch.long),
            pointer_b=torch.tensor([row("pointer_b")], device=device, dtype=torch.long),
            pointer_c=torch.tensor([row("pointer_c")], device=device, dtype=torch.long),
            aux_type_ids=torch.tensor([row("aux_type_id")], device=device, dtype=torch.long),
            dof_masks=torch.tensor([[e.dof_mask for e in events]], device=device, dtype=torch.float32),
            frame_6d=torch.tensor([[e.frame_6d for e in events]], device=device, dtype=torch.float32),
            scalar_params=torch.tensor([[e.scalar_params for e in events]], device=device, dtype=torch.float32),
            skin_code_ids=torch.tensor([row("skin_code_id")], device=device, dtype=torch.long),
            anchor_parent_kind=torch.tensor([row("anchor_parent_kind")], device=device, dtype=torch.long),
            attention_mask=torch.ones((1, len(events)), device=device, dtype=torch.bool),
        )


def causal_chain_descendants_v6(
    parents: tuple[int, ...], start_joint_index: int,
) -> tuple[int, ...]:
    """All joints which form a legal parent-contiguous chain from start.

    This is deterministic constrained decoding of an *already predicted*
    joint-parent graph, never a learned semantic role or repaired Compiler
    topology. Every parent must precede its child.
    """
    count=len(parents)
    if not 0 <= start_joint_index < count:
        raise ValueError("AXIS_V6_CHAIN_START_OUT_OF_RANGE")
    for i,p in enumerate(parents):
        if type(p) is not int or not -1 <= p < i:
            raise ValueError("AXIS_V6_CHAIN_PARENT_GRAPH_INVALID")
    eligible=[]
    for i in range(start_joint_index,count):
        current=i
        while current >= 0 and current != start_joint_index:
            current=parents[current]
        if current==start_joint_index:
            eligible.append(i)
    return tuple(eligible)


class AXISRigProgramModelV6(nn.Module):
    architecture_id = AXIS_V6_PRODUCT_ARCHITECTURE_ID

    def __init__(self, config: AXISRigProgramConfigV6):
        super().__init__()
        if type(config.neutral_chain_part_readout) is not bool:
            raise ValueError("AXIS_V6_NEUTRAL_PART_POLICY_DOMAIN")
        self.config = config
        h = config.hidden_dim
        if h % config.heads:
            raise ValueError("AXIS_V6_HIDDEN_HEAD_DIVISIBILITY")
        self.kind_embedding = nn.Embedding(len(RigTokenKindV6), h)
        self.coord_embedding = nn.Embedding(config.coord_bins + 1, h)
        self.pointer_embedding = nn.Embedding(config.max_pointer_entities + 1, h)
        self.aux_embedding = nn.Embedding(max(len(CONTROL_KINDS_V6), len(CONSTRAINT_OPERATORS_V6)) + 1, h)
        self.skin_embedding = nn.Embedding(config.skin_vocab_size + 1, h)
        self.anchor_parent_embedding = nn.Embedding(3, h)
        self.position_embedding = nn.Embedding(config.max_sequence_length, h)
        self.dof_projection = nn.Linear(len(DOF_LABELS_V6), h, bias=False)
        self.frame_projection = nn.Linear(6, h, bias=False)
        self.scalar_projection = nn.Linear(AXIS_V6_SCALAR_COUNT, h, bias=False)

        layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=config.heads, dim_feedforward=h * config.ff_mult,
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.causal = nn.TransformerEncoder(layer, num_layers=config.layers, norm=nn.LayerNorm(h))
        self.scene_projection = nn.Linear(config.scene_dim, h)
        self.scene_cross_attention = nn.MultiheadAttention(h, config.heads, dropout=config.dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(h)
        if (config.conditioning_policy!=AXIS_CONDITIONING_POLICY_V1
            or type(config.skin_payload_only) is not bool
            or type(config.native_local_trs_readout) is not bool
            or type(config.factorized_native_graph) is not bool
            or (config.factorized_native_graph and not config.native_local_trs_readout)
            or type(config.native_graph_structure_categories) is not int
            or not 0<=config.native_graph_structure_categories<=65
            or (config.native_graph_structure_categories and not config.factorized_native_graph)
            or (config.native_local_trs_readout and not config.material_joint_readout)
            or type(config.material_joint_readout) is not bool
            or (config.material_joint_readout and not config.surface_bank_tokens)
            or type(config.surface_bank_tokens) is not int or config.surface_bank_tokens<0
            or type(config.articulation_input_dim) is not int or config.articulation_input_dim<0
            or bool(config.surface_bank_tokens)!=bool(config.articulation_input_dim)):
            raise ValueError("AXIS_V6_CONDITIONING_POLICY")
        # Standalone measured-surface adapters have a single observed bank.
        # Unified inference/training have two separately projected banks.
        self.scene_layer_cross=nn.ModuleList([
            nn.MultiheadAttention(h,config.heads,dropout=config.dropout,batch_first=True)
            for _ in range(config.layers-1)])
        self.scene_layer_norm=nn.ModuleList([nn.LayerNorm(h) for _ in range(config.layers-1)])
        self.surface_projection=(nn.Linear(config.scene_dim,h) if config.surface_bank_tokens else None)
        # Category/instance contexts already carry predicted support mass.
        # Per-token LayerNorm would erase positive scalar amplitude; a bias
        # would turn zero evidence into a nonzero projected token.
        self.articulation_input_projection=(nn.Linear(
            config.articulation_input_dim,config.scene_dim,bias=False,
        ) if config.surface_bank_tokens else None)
        self.surface_layer_cross=nn.ModuleList([
            nn.MultiheadAttention(h,config.heads,dropout=config.dropout,batch_first=True)
            for _ in range(config.layers if config.surface_bank_tokens else 0)])
        self.surface_layer_norm=nn.ModuleList([
            nn.LayerNorm(h) for _ in range(config.layers if config.surface_bank_tokens else 0)])
        # The encoder container owns the causal SA/FFN weights, not its
        # stock forward: cross attention precedes each layer FFN.

        self.kind_head = nn.Linear(h, len(RigTokenKindV6))
        self.coord_head = nn.Linear(h, 3 * config.coord_bins)
        self.pointer_a_head = nn.Linear(h, config.max_pointer_entities + 1)
        self.pointer_b_head = nn.Linear(h, config.max_pointer_entities + 1)
        self.pointer_c_head = nn.Linear(h, config.max_pointer_entities + 1)
        self.control_kind_head = nn.Linear(h, len(CONTROL_KINDS_V6))
        self.constraint_operator_head = nn.Linear(h, len(CONSTRAINT_OPERATORS_V6))
        self.dof_head = nn.Linear(h, len(DOF_LABELS_V6))
        self.frame_6d_head = nn.Linear(h, 6)
        self.scalar_head = nn.Linear(h, AXIS_V6_SCALAR_COUNT)
        self.skin_code_head = nn.Linear(h, config.skin_vocab_size)
        self.anchor_parent_head = nn.Linear(h, 2)
        # Content-addressed local material row, never an ordinal embedding.
        self.material_joint_query=nn.Linear(h,h,bias=False) if config.material_joint_readout else None
        self.material_joint_key=nn.Linear(h,h,bias=False) if config.material_joint_readout else None
        self.material_joint_value=nn.Linear(h,h,bias=False) if config.material_joint_readout else None
        # Native reference local TRS is not the anatomical FRAME event.
        # Explicit capability until the native teacher and compiler are migrated.
        self.native_local_trs_head=nn.Linear(h,12) if config.native_local_trs_readout else None
        self.native_origin_head=nn.Linear(h,3) if config.native_local_trs_readout else None
        # Separate parent-local control gauge; never reinterpret FRAME tokens.
        self.native_parent_control_head=nn.Linear(h,6) if config.native_local_trs_readout else None
        if self.native_local_trs_head is not None:
            with torch.no_grad():
                self.native_local_trs_head.weight.mul_(.01)
                self.native_local_trs_head.bias.copy_(torch.tensor([0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,0.]))
                self.native_origin_head.weight.mul_(.01)
                self.native_origin_head.bias.zero_()
                self.native_parent_control_head.weight.mul_(.01)
                self.native_parent_control_head.bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))
        if config.factorized_native_graph:
            self.enable_factorized_native_graph_v1()
        if config.native_graph_structure_categories:
            self.enable_native_chain_boundary_v1(config.native_graph_structure_categories)
            self.enable_native_graph_part_relations_v1(config.native_graph_structure_categories)

    def enable_factorized_native_graph_v1(self):
        """Explicit research owner activation, before optimizer/checkpoint load.

        Legacy checkpoint/config ABI remains unchanged when not activated.
        The registered module is part of this AXIS instance's parameters and
        state_dict, not a second unified model. Production dispatch is still
        held until native mechanics and downstream owners pass parity.
        """
        if not self.config.native_local_trs_readout:
            raise ValueError("AXIS_FACTORIZED_NATIVE_TRS_REQUIRED")
        if getattr(self,"factorized_native_graph",None) is not None:
            raise ValueError("AXIS_FACTORIZED_GRAPH_ALREADY_ENABLED")
        from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import NativeFactorizedGraphReadoutV1
        self.factorized_native_graph=NativeFactorizedGraphReadoutV1(
            self.config.hidden_dim,self.config.coord_bins,self.config.heads).to(
                device=self.kind_embedding.weight.device,dtype=self.kind_embedding.weight.dtype)
        self.factorized_native_graph.train(self.training)
        return self.factorized_native_graph

    def enable_native_graph_part_relations_v1(self,category_count:int):
        """Explicit candidate registered before optimizer or checkpoint load."""
        if getattr(self,"native_graph_part_relations",None) is not None:
            raise ValueError("AXIS_GRAPH_PART_ALREADY_ENABLED")
        from models.rss_vnext.experts.axis.native_graph_part_relations_v1 import NativeGraphPartRelationsV1
        self.native_graph_part_relations=NativeGraphPartRelationsV1(
            self.config.hidden_dim,category_count).to(
            device=self.kind_embedding.weight.device,dtype=self.kind_embedding.weight.dtype)
        return self.native_graph_part_relations

    def enable_native_chain_boundary_v1(self,category_count:int):
        """Explicit graph-first CHAIN research owner, before optimizer/load."""
        if getattr(self,"native_chain_boundary",None) is not None:
            raise ValueError("AXIS_CHAIN_BOUNDARY_ALREADY_ENABLED")
        from models.rss_vnext.experts.axis.native_graph_chain_boundary_v1 import NativeGraphChainBoundaryV1
        self.native_chain_boundary=NativeGraphChainBoundaryV1(self.config.hidden_dim,category_count).to(
            device=self.kind_embedding.weight.device,dtype=self.kind_embedding.weight.dtype)
        return self.native_chain_boundary

    @torch.no_grad()
    def read_graph_first_chain_parts_v1(self, graph_output, morphology_logits:Tensor,
                                       *, skin_tokens_per_joint:int):
        """Structural AXIS proposal from predicted graph + predicted morphology.

        Existing CHAIN/PART ABI; no source graph or reviewed labels accepted.
        FRAME/control/anchor/skin fields are neutral diagnostic placeholders,
        not learned or executable authority. Consumers must hold full rig
        admission until those owners have supplied qualified values.
        """
        if self.training:
            raise ValueError("AXIS_GRAPH_FIRST_STRUCTURAL_OWNER_DOMAIN")
        return self._serialize_graph_first_structure_v1(graph_output,morphology_logits,
            skin_tokens_per_joint=skin_tokens_per_joint)

    @torch.no_grad()
    def _serialize_graph_first_structure_v1(self, graph_output, morphology_logits:Tensor,
            *,skin_tokens_per_joint:int,fit_parents=None):
        """Discrete shared transport; fit graph is explicit and never a free proposal."""
        from models.axis.rig_program_model_v6 import AXISSequenceV6 as Seq, RigProgramEventV6 as Ev, RigTokenKindV6 as K
        from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import native_graph_order_v1
        from models.rss_vnext.skeleton_topological_chains_v1 import skeleton_topological_chains_v1
        from models.rss_vnext.experts.axis.native_graph_chain_boundary_v1 import chain_boundary_sites_v1, split_chain_boundaries_v1
        from models.rss_vnext.experts.axis.native_graph_part_relations_v1 import propose_graph_parts_v1
        from models.rss_vnext.axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1, declared_joint_part_ids_v1
        from collections import Counter
        boundary=getattr(self,"native_chain_boundary",None)
        relation=getattr(self,"native_graph_part_relations",None)
        if boundary is None or relation is None or type(skin_tokens_per_joint) is not int or skin_tokens_per_joint<1:
            raise ValueError("AXIS_GRAPH_FIRST_STRUCTURAL_OWNER_DOMAIN")
        c,p,h=(graph_output[k] for k in ("coord_logits","parent_logits","hidden"))
        n=len(h)
        if c.shape!=(n,3,self.config.coord_bins) or p.shape!=(n,n+1) or n>self.config.max_pointer_entities:
            raise ValueError("AXIS_GRAPH_FIRST_STRUCTURAL_GRAPH_DOMAIN")
        if fit_parents is None:
            q=p.argmax(-1);native_parents=tuple(torch.where(q==n,-1,q).tolist())
            order=native_graph_order_v1(native_parents,allow_forest=self.config.allow_deform_forest)
            if order is None:
                raise ValueError("AXIS_GRAPH_FIRST_STRUCTURAL_RAW_GRAPH_HOLD")
        else:
            if (type(fit_parents) is not tuple or len(fit_parents)!=n
                    or any(type(v) is not int or v< -1 or v>=i for i,v in enumerate(fit_parents))):
                raise ValueError("AXIS_GRAPH_FIRST_STRUCTURAL_FIT_ADDRESS")
            native_parents=fit_parents;order=tuple(range(n))
        inverse={v:i for i,v in enumerate(order)}
        parents=tuple(-1 if native_parents[v]<0 else inverse[native_parents[v]] for v in order)
        # Isolated forest roots have no edge, hence no relation path.
        # Retain their native joint address with UNKNOWN MIRA membership.
        topology=skeleton_topological_chains_v1(parents,allow_forest=self.config.allow_deform_forest)
        maximal=tuple(tuple(order[k] for k in path) for path in topology.paths if len(path)>1)
        sites=chain_boundary_sites_v1(maximal)
        cuts=tuple((boundary(h,morphology_logits,sites)>=0).tolist())
        paths=split_chain_boundaries_v1(maximal,cuts)
        if paths:
            indices,parts=propose_graph_parts_v1(paths,relation(h,morphology_logits,paths))
        else:
            indices,parts=(),()
        native_paths=tuple(paths[i] for i in indices)
        local=tuple(tuple(inverse[v] for v in path) for path in native_paths)
        coords=c.argmax(-1).tolist()
        ev=[Ev(K.BOS)]+[Ev(K.JOINT,pointer_a=parents[i],coord_indices=tuple(coords[v])) for i,v in enumerate(order)]
        ev += [Ev(K.FRAMES_START)]+[Ev(K.FRAME,pointer_a=i) for i in range(n)]+[Ev(K.CONTROLS_START),Ev(K.CHAINS_START)]
        ev += [Ev(K.CHAIN,pointer_a=path[0],pointer_b=path[-1],pointer_c=part) for path,part in zip(local,parts)]
        ev += [Ev(K.CONSTRAINTS_START),Ev(K.ANCHORS_START),Ev(K.SKIN_START)]+[Ev(K.SKIN_CODE,skin_code_id=0) for _ in range(n*skin_tokens_per_joint)]+[Ev(K.EOS)]
        seq=Seq.from_events(ev,device=h.device)
        seq.validate(self.config)
        decoded=decode_axis_mechanical_part_graph_v1(seq)
        expected=Counter((v,i) for i,v in enumerate(native_parents) if v>=0)
        actual=Counter((order[x],order[y]) for path in decoded.chain_paths for x,y in zip(path,path[1:]))
        if decoded.chain_paths!=local or decoded.part_by_chain!=parts or expected!=actual:
            raise ValueError("AXIS_GRAPH_FIRST_STRUCTURAL_SERIALIZATION_DRIFT")
        ids=declared_joint_part_ids_v1(decoded)[torch.tensor(order,device=h.device).argsort()]
        return dict(sequence=seq,native_order=order,native_parents=native_parents,
                    maximal_paths=maximal,boundary_sites=sites,boundary_cuts=cuts,
                    paths=paths,native_paths=native_paths,part_by_chain=parts,
                    native_declared_part_ids=ids,
                    native_joint_group_ids=decoded.joint_group_ids[torch.tensor(order,device=h.device).argsort()],
                    fit_parent_addresses=fit_parents is not None,
                    typed_part_count=decoded.declared_part_count,
                    exclusive_joint_part_count=int(ids[ids>=0].unique().numel()),
                    full_program_free=False,executable_authority=False)

    def read_factorized_native_graph_v1(self,scene_memory:Tensor,*,joint_count:int):
        """Read the existing projected articulation rows; count is bank extent.

        No teacher JOINT prefix or source ordinal is consumed. Additional
        semantic/component rows in memory are not joint addresses.
        """
        m=getattr(self,"factorized_native_graph",None)
        if (m is None or scene_memory.ndim!=3 or scene_memory.shape[0]!=1
            or type(joint_count) is not int or not 1<=joint_count<=self.config.max_pointer_entities):
            raise ValueError("AXIS_FACTORIZED_GRAPH_OWNER_DOMAIN")
        _,art=self.project_conditioning_banks_v1(scene_memory,self.kind_embedding.weight.dtype)
        if art.shape[1]<joint_count:
            raise ValueError("AXIS_FACTORIZED_GRAPH_BANK_EXTENT")
        return m(art[0,:joint_count].to(m.coord_norm.weight.dtype))

    def read_factorized_native_mechanics_v1(self,graph_output):
        """Existing native TRS owner on graph-first contextual rows.

        Parent-first execution order is derived from raw predicted graph;
        explicit native addresses are retained for skin and material remap.
        No repair or source graph fallback. Frame/control/part supervision
        is deliberately not claimed by this method.
        """
        m=getattr(self,"factorized_native_graph",None)
        if m is None:
            raise ValueError("AXIS_FACTORIZED_GRAPH_OWNER_DOMAIN")
        g=m.serialize_graph(graph_output,allow_forest=self.config.allow_deform_forest)
        h=graph_output["hidden"][list(g["order"])]
        p=self.read_native_reference_trs_v1(h,g["causal_parents"])
        return g,p

    def read_native_reference_trs_v1(self, hidden:Tensor, parents:tuple[int,...]):
        """Read emitted JOINT features in parent-first action order.

        No source matrix, native target pose, source node ID or skin enters.
        The shared causal AXIS trunk remains the owner. Offset is a single
        actor-chart quantity, applied after LBS, never a per-joint motion DOF.
        """
        if (self.native_local_trs_head is None or self.native_origin_head is None
                or hidden.ndim!=2 or hidden.shape!=(len(parents),self.config.hidden_dim)
                or not len(parents) or type(parents) is not tuple
                or any(type(p) is not int or p < -1 or p>=i for i,p in enumerate(parents))
                or not hidden.is_floating_point() or not bool(torch.isfinite(hidden).all())):
            raise ValueError("AXIS_NATIVE_REFERENCE_TRS_DOMAIN")
        y=self.native_local_trs_head(hidden).float()
        offset=self.native_origin_head(hidden.mean(0)).float()
        return dict(translation=y[:,:3],rotation6d=y[:,3:9],logscale=y[:,9:12],
                    output_origin_offset=offset)

    def read_native_reference_sequence_v1(self, sequence, control, parents):
        """Teacher-forced causal readout; the JOINT payload is not consumed."""
        pos=torch.where(sequence.attention_mask[0].bool() &
            (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
        h=control["hidden"]
        if (sequence.kind_ids.shape[0]!=1 or h.shape[:2]!=sequence.kind_ids.shape
                or len(pos)!=len(parents) or bool((pos==0).any())
                or tuple(sequence.pointer_a[0,pos].tolist())!=parents):
            raise ValueError("AXIS_NATIVE_REFERENCE_TRS_ADDRESS")
        return self.read_native_reference_trs_v1(h[0,pos-1],parents)

    def read_native_parent_control_v1(self, hidden:Tensor, parents:tuple[int,...]):
        """Typed parent-local frame prediction, not a DOF/availability decision."""
        if (self.native_parent_control_head is None or type(parents) is not tuple
                or not parents or any(type(p) is not int or p < -1 or p>=i for i,p in enumerate(parents))
                or hidden.shape!=(len(parents),self.config.hidden_dim)
                or not hidden.is_floating_point() or not bool(torch.isfinite(hidden).all())):
            raise ValueError("AXIS_NATIVE_PARENT_CONTROL_DOMAIN")
        return self.native_parent_control_head(hidden).float()

    def read_native_parent_control_sequence_v1(self, sequence, control, parents):
        """Same causal pre-JOINT address used by native local TRS."""
        pos=torch.where(sequence.attention_mask[0].bool() &
            (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
        h=control["hidden"]
        if (sequence.kind_ids.shape[0]!=1 or h.shape[:2]!=sequence.kind_ids.shape
                or len(pos)!=len(parents) or bool((pos==0).any())
                or tuple(sequence.pointer_a[0,pos].tolist())!=parents):
            raise ValueError("AXIS_NATIVE_PARENT_CONTROL_ADDRESS")
        return self.read_native_parent_control_v1(h[0,pos-1],parents)

    def read_material_joint_v1(self,query:Tensor,rows:Tensor,available:Tensor,*,selected:Tensor|None=None,
                               reject_ties:bool=False):
        """Shared full-prefix/KV JOINT readout. Native previous addresses
        are teacher-forced; generated replay uses actual emitted addresses.
        """
        if (self.material_joint_query is None or self.material_joint_key is None
            or self.material_joint_value is None or query.ndim!=2 or rows.ndim!=2
            or query.shape[-1]!=self.config.hidden_dim or rows.shape[-1]!=self.config.hidden_dim
            or available.shape!=(len(query),len(rows)) or available.dtype!=torch.bool
            or not bool(available.any(-1).all()) or query.device!=rows.device
            or available.device!=query.device):
            raise ValueError("AXIS_MATERIAL_JOINT_READOUT_DOMAIN")
        with torch.autocast(device_type=query.device.type,enabled=False):
            q=F.linear(query.float(),self.material_joint_query.weight.float())
            k=F.linear(rows.float(),self.material_joint_key.weight.float())
            logits=(q@k.T)/math.sqrt(self.config.hidden_dim)
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("AXIS_MATERIAL_JOINT_READOUT_NONFINITE")
        logits=logits.masked_fill(~available,float("-inf"))
        if selected is None:
            selected=logits.argmax(-1)
            if reject_ties:
                # A bitwise score comparison is not invariant to GEMM
                # accumulation order (even duplicate input rows may differ).
                # Conservative numerical indistinguishability guard, not
                # a learned confidence threshold. No arbitrary ordinal tie.
                with torch.autocast(device_type=query.device.type,enabled=False):
                    scale=(q.abs()@k.abs().T)/math.sqrt(self.config.hidden_dim)
                    guard=32*torch.finfo(torch.float32).eps*scale.clamp_min(1.)
                    best=logits.gather(1,selected[:,None])
                    uncertainty=guard+guard.gather(1,selected[:,None])
                    ambiguous=available & ((best-logits)<=uncertainty)
                if bool(ambiguous.sum(-1).gt(1).any()):
                    raise ValueError("AXIS_MATERIAL_JOINT_ADDRESS_TIE_HOLD")
        if (selected.shape!=(len(query),) or selected.dtype!=torch.long
            or selected.device!=query.device or bool(((selected<0)|(selected>=len(rows))).any())
            or not bool(available.gather(1,selected[:,None]).all())):
            raise ValueError("AXIS_MATERIAL_JOINT_ADDRESS_UNAVAILABLE")
        probability=logits.softmax(-1)
        hard=F.one_hot(selected,len(rows)).to(probability.dtype)
        weights=hard+(probability-probability.detach())
        hidden=query+self.material_joint_value(weights.to(rows.dtype)@rows)
        return hidden,logits,selected

    @staticmethod
    def _shift(values: Tensor, cap: int) -> Tensor:
        return (values.to(torch.long) + 1).clamp(min=0, max=cap)

    def _embed(
        self, seq: AXISSequenceV6, *, position_offset: int = 0,
    ) -> Tensor:
        cfg = self.config
        seq.validate(cfg)
        b, s = seq.kind_ids.shape
        if (
            type(position_offset) is not int or position_offset<0
            or position_offset+s>cfg.max_sequence_length
        ):
            raise ValueError("AXIS_V6_POSITION_EMBEDDING_RESOURCE_BOUND")
        pos = torch.arange(
            position_offset, position_offset+s, device=seq.kind_ids.device,
        )[None].expand(b, -1)
        x = self.kind_embedding(seq.kind_ids) + self.position_embedding(pos)
        x = x + self.coord_embedding(self._shift(seq.coord_indices, cfg.coord_bins)).sum(dim=2)
        # PART membership is a prediction on the current CHAIN, not an input
        # to the neutral causal representation. Full forward and streaming KV
        # use this same embedding contract; the emitted program keeps pointer_c.
        part_payload=seq.pointer_c
        if cfg.neutral_chain_part_readout:
            part_payload=torch.where(seq.kind_ids==int(RigTokenKindV6.CHAIN),
                                     -torch.ones_like(part_payload),part_payload)
        for ptr in (seq.pointer_a, seq.pointer_b, part_payload):
            # Never clamp distinct source parent/chain pointers onto one slot.
            # Pieta's native joint 494 must remain distinguishable from 256.
            if bool(((ptr < -1) | (ptr >= cfg.max_pointer_entities)).any()):
                raise ValueError("AXIS_V6_POINTER_ADDRESS_OUT_OF_RANGE")
            x = x + self.pointer_embedding(self._shift(ptr, cfg.max_pointer_entities))
        x = x + self.aux_embedding(self._shift(seq.aux_type_ids, self.aux_embedding.num_embeddings - 1))
        skin = self.skin_embedding(self._shift(seq.skin_code_ids, cfg.skin_vocab_size))
        if cfg.skin_payload_only:
            # Non-SKIN events consume no trainable skin embedding, including
            # the null row. Gradient masks alone cannot protect against
            # optimizer weight decay. This value-level mask also applies in
            # single-event KV decode because that path calls _embed.
            skin=torch.where((seq.kind_ids==int(RigTokenKindV6.SKIN_CODE))[...,None],
                             skin,torch.zeros_like(skin))
        x = x + skin
        x = x + self.anchor_parent_embedding(self._shift(seq.anchor_parent_kind, 2))
        x = x + self.dof_projection(seq.dof_masks.to(dtype=x.dtype))
        x = x + self.frame_projection(seq.frame_6d.to(dtype=x.dtype))
        x = x + self.scalar_projection(seq.scalar_params.to(dtype=x.dtype))
        return x

    def project_articulation_v1(self, value:Tensor)->Tensor:
        if self.articulation_input_projection is None:
            raise ValueError("AXIS_V6_ARTICULATION_BANK_NOT_CONFIGURED")
        return self.articulation_input_projection(value)

    def component_memory_v1(self, scene_memory:Tensor)->Tensor:
        n=self.config.surface_bank_tokens
        if scene_memory.ndim!=3 or scene_memory.shape[-1]!=self.config.scene_dim or scene_memory.shape[1]<=n:
            raise ValueError("AXIS_V6_CONDITIONING_BANK_DOMAIN")
        return scene_memory[:,n:]

    def project_conditioning_banks_v1(self,scene_memory:Tensor,dtype):
        art=self.scene_projection(self.component_memory_v1(scene_memory).to(dtype=dtype))
        surf=(self.surface_projection(scene_memory[:,:self.config.surface_bank_tokens].to(dtype=dtype))
              if self.surface_projection is not None else None)
        return surf,art

    def condition_layer_v1(self,x:Tensor,li:int,surface:Tensor|None,articulation:Tensor):
        if surface is not None:
            z,_=self.surface_layer_cross[li](x,surface,surface,need_weights=False)
            x=self.surface_layer_norm[li](x+z)
        # Exact final query before component-address attention.
        query=x
        if li==len(self.causal.layers)-1:
            attn,norm=self.scene_cross_attention,self.cross_norm
        else:
            attn,norm=self.scene_layer_cross[li],self.scene_layer_norm[li]
        from models.rss_vnext.material_component_bank_v1 import axis_full_bank_attention_v1
        z=axis_full_bank_attention_v1(attn,x,articulation)
        return norm(x+z),query

    def forward(
        self, scene_memory: Tensor, seq: AXISSequenceV6,
        *, return_causal_hidden: bool = False,
        material_joint_order: tuple[int,...]|None=None,
        material_joint_replay: bool=False,
    ) -> dict[str, Tensor]:
        if scene_memory.ndim != 3 or scene_memory.shape[-1] != self.config.scene_dim:
            raise ValueError("AXIS_V6_SCENE_MEMORY_SHAPE_DRIFT")
        if scene_memory.shape[0] != seq.kind_ids.shape[0]:
            raise ValueError("AXIS_V6_SCENE_BATCH_DRIFT")
        x = self._embed(seq)
        s = x.shape[1]
        mask = torch.full((s, s), float("-inf"), device=x.device, dtype=x.dtype)
        mask = torch.triu(mask, diagonal=1)
        surface,articulation=self.project_conditioning_banks_v1(scene_memory,x.dtype)
        padding=~seq.attention_mask.to(torch.bool)
        # SA -> surface CA -> articulation CA -> FFN. Earlier cross
        # outputs affect later causal K/V; final-only CA is not equivalent.
        from models.rss_vnext.native_execution_v1 import native_execution_mode_v1
        compact = (self.training and torch.is_grad_enabled() and self.config.dropout == 0.
                   and native_execution_mode_v1() == "compact")
        def causal_step(state, surf, art, index):
            layer = self.causal.layers[index]
            state = state + layer._sa_block(layer.norm1(state), mask, padding, False)
            state, before_read = self.condition_layer_v1(state, index, surf, art)
            return state + layer._ff_block(layer.norm2(state)), before_read

        for li in range(len(self.causal.layers)):
            if compact:
                from torch.utils.checkpoint import checkpoint
                x, causal_hidden = checkpoint(causal_step, x, surface, articulation,
                                              li, use_reentrant=False)
            else:
                x, causal_hidden = causal_step(x, surface, articulation, li)
        if self.causal.norm is not None:
            x=self.causal.norm(x)
        address_logits=None
        structural_kind_logits=None
        if material_joint_order is not None:
            # Generation chooses the event kind BEFORE reading an unused row.
            # Do not train kind CE on a feature only available after that choice.
            structural_kind_logits=self.kind_head(x)
            j=len(material_joint_order)
            pos=torch.where(seq.attention_mask[0].bool()&
                (seq.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
            if (seq.kind_ids.shape[0]!=1 or not j or len(pos)!=j
                or bool((pos==0).any()) or sorted(material_joint_order)!=list(range(j))
                or articulation.shape[1]<j):
                raise ValueError("AXIS_MATERIAL_JOINT_ORDER_DOMAIN")
            order=torch.tensor(material_joint_order,device=x.device,dtype=torch.long)
            available=order.argsort()[None,:]>=torch.arange(j,device=x.device)[:,None]
            fused,address_logits,_=self.read_material_joint_v1(
                x[0,pos-1],articulation[0,:j],available,
                selected=order if material_joint_replay else None)
            x=x.index_copy(1,pos-1,fused[None].to(x.dtype))
        elif material_joint_replay:
            raise ValueError("AXIS_MATERIAL_JOINT_REPLAY_REQUIRES_ORDER")
        out=self._prediction_heads(x)
        if address_logits is not None:
            out["material_joint_address_logits"]=address_logits
            out["kind_logits"]=structural_kind_logits
        if return_causal_hidden:
            out["causal_hidden"]=causal_hidden
        return out

    def select_mechanical_part_pointer_v1(
        self, scores: Tensor, *, parents: Sequence[int],
        previous: Sequence[tuple[int,int,int]], start_joint: int, end_joint: int,
    ) -> int:
        """Single inference authority shared by streaming and addressed CHAIN replay."""
        from models.rss_vnext.axis_mechanical_part_graph_v1 import candidate_axis_part_pointer_choices_v1
        if scores.ndim!=1 or scores.numel()!=self.config.max_pointer_entities+1 or not bool(torch.isfinite(scores).all()):
            raise ValueError("AXIS_V6_PART_SCORE_DOMAIN")
        choices=candidate_axis_part_pointer_choices_v1(
            parents=parents,existing_chains=previous,start_joint=start_joint,end_joint=end_joint)
        choices=tuple(c for c in choices if c+1<scores.numel())
        indices=torch.tensor([c+1 for c in choices],device=scores.device)
        return choices[int(scores[indices].argmax())]

    @torch.no_grad()
    def replay_addressed_neutral_parts_v1(
        self, scene_memory: Tensor, sequence: AXISSequenceV6,
        *, material_joint_order: tuple[int,...] | None = None,
    ) -> AXISSequenceV6:
        """Choose PART on supplied CHAIN endpoints, not a full rig generator.

        The endpoints and pre-CHAIN fields may come from generated events or
        a diagnostic teacher. No source PART IDs can enter the neural features
        or the legal choice state. Return a real typed sequence for MIRA/compiler.
        """
        if not self.config.neutral_chain_part_readout or self.training or sequence.kind_ids.shape[0]!=1:
            raise ValueError("AXIS_V6_NEUTRAL_PART_REPLAY_POLICY")
        valid=sequence.attention_mask[0].bool()
        chain_pos=torch.where(valid & (sequence.kind_ids[0]==int(RigTokenKindV6.CHAIN)))[0]
        parents=tuple(sequence.pointer_a[0,valid & (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))].tolist())
        s=replace(sequence,pointer_c=sequence.pointer_c.clone())
        s.pointer_c[0,chain_pos]=-1
        z=self(scene_memory,s,material_joint_order=material_joint_order)["pointer_c_logits"][0]
        previous=[]
        for i in chain_pos.tolist():
            a=int(s.pointer_a[0,i]); e=int(s.pointer_b[0,i])
            p=self.select_mechanical_part_pointer_v1(z[i],parents=parents,previous=previous,
                                                    start_joint=a,end_joint=e)
            s.pointer_c[0,i]=p; previous.append((a,e,p))
        return s

    @torch.no_grad()
    def neutral_part_head_basis_v1(self, reviewed_hidden: Tensor) -> tuple[Tensor,Tensor]:
        """V87 fixed-bank head-fit geometry; no labels or source targets."""
        if (not self.config.neutral_chain_part_readout or reviewed_hidden.ndim!=2
            or reviewed_hidden.shape[1]!=self.pointer_c_head.in_features
            or reviewed_hidden.shape[0]<1 or not bool(torch.isfinite(reviewed_hidden).all())):
            raise ValueError("AXIS_V6_PART_PRECONDITIONER_FEATURE_DOMAIN")
        x=reviewed_hidden.detach().double()
        x=torch.cat((x,torch.ones_like(x[:,:1])),dim=1)
        _,s,vh=torch.linalg.svd(x,full_matrices=False)
        if not bool(torch.isfinite(s).all()) or not bool(s[0]>0):
            raise ValueError("AXIS_V6_PART_PRECONDITIONER_SPECTRUM")
        return s,vh

    @torch.no_grad()
    def step_neutral_part_head_v1(self, basis: tuple[Tensor,Tensor], *, eta: float=.25, damping: float=1e-6) -> None:
        """Apply actual CE gradient to the existing affine head, fixed-bank stage.

        Do not also pass this head to AdamW for the same update. Recompute the
        basis if conditioning features change. General joint shared training
        still uses its separately selected optimizer policy.
        """
        if not self.config.neutral_chain_part_readout or not (math.isfinite(eta) and eta>0 and math.isfinite(damping) and damping>0):
            raise ValueError("AXIS_V6_PART_PRECONDITIONER_POLICY")
        head=self.pointer_c_head; s,vh=basis
        if (head.weight.grad is None or head.bias.grad is None
            or vh.ndim!=2 or vh.shape!=(s.numel(),head.in_features+1)
            or s.numel()==0 or s.ndim!=1 or not bool(s[0]>0)
            or not bool(torch.isfinite(s).all() and torch.isfinite(vh).all())):
            raise ValueError("AXIS_V6_PART_PRECONDITIONER_GRADIENT_DOMAIN")
        g=torch.cat((head.weight.grad.T.double(),head.bias.grad[None].double()),dim=0)
        delta=vh.T@((vh@g)/(s.square()+damping*s[0].square())[:,None])
        if not bool(torch.isfinite(delta).all()):
            raise ValueError("AXIS_V6_PART_PRECONDITIONER_NONFINITE")
        head.weight.sub_(eta*delta[:-1].T.to(head.weight))
        head.bias.sub_(eta*delta[-1].to(head.bias))
        if not all(bool(torch.isfinite(p).all()) for p in head.parameters()):
            raise ValueError("AXIS_V6_PART_PRECONDITIONER_PARAMETER_NONFINITE")

    def qualified_neutral_chain_part_loss_v1(
        self, logits: dict[str, Tensor], teacher: AXISSequenceV6,
        *, body_exclusion_mask: Tensor | None = None,
    ) -> Tensor:
        """Current CHAIN CE with causal legal addresses, positive or reviewed BODY.
        
        Caller owns source qualification. -1 on an unreviewed path is UNKNOWN,
        not a negative. Prior source membership affects ONLY the legal choice mask,
        never neural features. Both terms are equally weighted when present (V87).
        """
        if not self.config.neutral_chain_part_readout:
            raise ValueError("AXIS_V6_NEUTRAL_PART_POLICY_REQUIRED")
        from models.rss_vnext.axis_mechanical_part_graph_v1 import candidate_axis_part_pointer_choices_v1
        z=logits["pointer_c_logits"]
        valid=teacher.attention_mask.bool()
        chain=valid & (teacher.kind_ids==int(RigTokenKindV6.CHAIN))
        if body_exclusion_mask is not None and (
            body_exclusion_mask.dtype!=torch.bool or body_exclusion_mask.shape!=chain.shape
            or body_exclusion_mask.device!=chain.device
            or bool((body_exclusion_mask & (~chain | (teacher.pointer_c>=0))).any())
        ):
            raise ValueError("AXIS_V6_PART_BODY_EXCLUSION_AUTHORITY_INVALID")
        positive_rows=[]; positive_targets=[]; body_rows=[]
        for b in range(chain.shape[0]):
            parents=tuple(teacher.pointer_a[b,valid[b] & (teacher.kind_ids[b]==int(RigTokenKindV6.JOINT))].tolist())
            previous=[]
            for i in torch.where(chain[b])[0].tolist():
                a=int(teacher.pointer_a[b,i]); e=int(teacher.pointer_b[b,i]); p=int(teacher.pointer_c[b,i])
                choices=candidate_axis_part_pointer_choices_v1(parents=parents,existing_chains=previous,start_joint=a,end_joint=e)
                if p not in choices or p+1>=z.shape[-1]:
                    raise ValueError("AXIS_V6_PART_ILLEGAL_SOURCE_POINTER")
                permitted=torch.zeros_like(z[b,i],dtype=torch.bool)
                for q in choices:
                    if q+1<permitted.numel():
                        permitted[q+1]=True
                row=z[b,i].masked_fill(~permitted,-1e4)
                if p>=0:
                    positive_rows.append(row);positive_targets.append(p+1)
                elif body_exclusion_mask is not None and bool(body_exclusion_mask[b,i]):
                    body_rows.append(row)
                previous.append((a,e,p))
        terms=[]
        if positive_rows:
            terms.append(F.cross_entropy(torch.stack(positive_rows),torch.tensor(positive_targets,device=z.device)))
        if body_rows:
            terms.append(F.cross_entropy(torch.stack(body_rows),torch.zeros(len(body_rows),device=z.device,dtype=torch.long)))
        return torch.stack(terms).mean() if terms else z.sum()*0.

    def _prediction_heads(self, x: Tensor) -> dict[str, Tensor]:
        """One projection ABI shared by full-prefix training and KV inference."""
        return {
            "kind_logits": self.kind_head(x),
            "coord_logits": self.coord_head(x).view(*x.shape[:2], 3, self.config.coord_bins),
            "pointer_a_logits": self.pointer_a_head(x),
            "pointer_b_logits": self.pointer_b_head(x),
            "pointer_c_logits": self.pointer_c_head(x),
            "control_kind_logits": self.control_kind_head(x),
            "constraint_operator_logits": self.constraint_operator_head(x),
            "dof_logits": self.dof_head(x),
            "frame_6d": self.frame_6d_head(x),
            "scalar_params": self.scalar_head(x),
            "skin_code_logits": self.skin_code_head(x),
            "anchor_parent_logits": self.anchor_parent_head(x),
            "hidden": x,
        }

    @staticmethod
    def _pointer(logits: Tensor, count: int, *, allow_null: bool) -> int:
        if count < 0:
            raise ValueError("AXIS_V6_POINTER_COUNT_INVALID")
        available = count + 1
        if available > logits.shape[-1]:
            raise RuntimeError("AXIS_V6_POINTER_RESOURCE_GUARD")
        values = logits[..., :available].clone()
        if not allow_null:
            if count < 1:
                raise RuntimeError("AXIS_V6_REQUIRED_POINTER_EMPTY_DOMAIN")
            values[..., 0] = float("-inf")
        raw = int(torch.argmax(values, dim=-1).item())
        return raw - 1

    @staticmethod
    def capability_masked_constraint_logits(
        logits: Tensor,
        *,
        allowed_constraint_operators: Sequence[str],
    ) -> Tensor:
        """Typed runtime capability gate, *not* evidence of source semantics.

        The model may learn a wider research vocabulary, but its product
        proposal must not name an operator the active Compiler cannot execute.
        Caller provides the genuine executable operator registry; this neural
        module never imports Compiler or quietly maps unsupported operators
        to supported ones.
        """
        allowed = tuple(allowed_constraint_operators)
        if not allowed or len(set(allowed)) != len(allowed):
            raise ValueError("AXIS_V6_EXECUTABLE_OPERATOR_SET_INVALID")
        unknown = set(allowed) - set(CONSTRAINT_OPERATORS_V6)
        if unknown:
            raise ValueError("AXIS_V6_EXECUTABLE_OPERATOR_UNKNOWN")
        if logits.shape[-1] != len(CONSTRAINT_OPERATORS_V6):
            raise ValueError("AXIS_V6_CONSTRAINT_LOGIT_WIDTH")
        mask = torch.full_like(logits, float("-inf"))
        for i, operator in enumerate(CONSTRAINT_OPERATORS_V6):
            if operator in allowed:
                mask[..., i] = 0
        return logits + mask

    @torch.no_grad()
    def generate_events(
        self,
        scene_memory: Tensor,
        *,
        tokens_per_joint: int,
        max_steps: int | None = None,
        allowed_constraint_operators: Sequence[str] | None = None,
        emit_mechanical_parts: bool = False,
        aligned_body_joint_xyz: Tensor | None = None,
        body_template_parents: tuple[int,...] | None = None,
        allow_additional_joints: bool = True,
        body_role_count: int = 0,
        dynamic_body_role_parents: tuple[int,...] | None = None,
        required_joint_count: int | None = None,
        material_joint_addressing: bool=False,
    ) -> tuple[RigProgramEventV6, ...] | tuple[tuple[RigProgramEventV6,...],tuple[int,...]]:
        self.eval()
        if scene_memory.ndim != 3 or scene_memory.shape[0] != 1:
            raise ValueError("AXIS_V6_GENERATION_REQUIRES_BATCH_ONE")
        if required_joint_count is not None and (
            type(required_joint_count) is not int
            or not 1<=required_joint_count<=self.config.max_pointer_entities):
            raise ValueError("AXIS_V6_REQUIRED_JOINT_COUNT_DOMAIN")
        if (type(material_joint_addressing) is not bool or
            (material_joint_addressing and (required_joint_count is None
             or self.material_joint_query is None or
             scene_memory.shape[1]<self.config.surface_bank_tokens+required_joint_count
             or aligned_body_joint_xyz is not None))):
            raise ValueError("AXIS_MATERIAL_JOINT_GENERATION_DOMAIN")
        material_order=[]
        if tokens_per_joint < 1:
            raise ValueError("AXIS_V6_TOKENS_PER_JOINT_INVALID")
        if type(emit_mechanical_parts) is not bool:
            raise ValueError("AXIS_V6_MECHANICAL_PART_EMISSION_POLICY_INVALID")
        if allowed_constraint_operators is not None:
            # Fail before any expensive causal decode rather than producing
            # unsupported product constraints and discarding the whole mesh.
            self.capability_masked_constraint_logits(
                torch.zeros(len(CONSTRAINT_OPERATORS_V6), device=scene_memory.device),
                allowed_constraint_operators=allowed_constraint_operators,
            )
        # Product body template is an explicit artist/production choice.
        # Every emitted prefix joint retains its exact parent topology; the
        # learned aligner chooses positions. Extra auxiliary joints may
        # still be generated after this immutable body prefix.
        if type(allow_additional_joints) is not bool:
            raise ValueError("AXIS_V6_AUXILIARY_GENERATION_POLICY_INVALID")
        if (
            type(body_role_count) is not int
            or not 0 <= body_role_count <= self.config.max_pointer_entities
            or (body_role_count > 0 and (aligned_body_joint_xyz is not None
                                          or body_template_parents is not None))
            or (body_role_count > 0 and not allow_additional_joints)
        ):
            raise ValueError("AXIS_V6_DYNAMIC_BODY_ROLE_POLICY_INVALID")
        if dynamic_body_role_parents is not None:
            from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import (
                validate_body_role_template_v2,
            )
            validate_body_role_template_v2(dynamic_body_role_parents)
            if len(dynamic_body_role_parents)!=body_role_count:
                raise ValueError("AXIS_V6_DYNAMIC_BODY_ROLE_TEMPLATE_COUNT")
        has_template=aligned_body_joint_xyz is not None
        if not has_template and not allow_additional_joints:
            raise ValueError("AXIS_V6_NO_AUX_REQUIRES_BODY_TEMPLATE")
        if has_template != (body_template_parents is not None):
            raise ValueError("AXIS_V6_BODY_TEMPLATE_PARTIAL_INPUT")
        required_body_joints=0
        if has_template:
            assert aligned_body_joint_xyz is not None
            assert body_template_parents is not None
            if (
                aligned_body_joint_xyz.ndim!=3
                or aligned_body_joint_xyz.shape[0]!=1
                or aligned_body_joint_xyz.shape[-1]!=3
                or aligned_body_joint_xyz.shape[1]<1
                or aligned_body_joint_xyz.device!=scene_memory.device
                or len(body_template_parents)!=aligned_body_joint_xyz.shape[1]
                or not bool(torch.isfinite(aligned_body_joint_xyz).all())
                or bool((
                    aligned_body_joint_xyz < self.config.coord_min
                ).any() or (
                    aligned_body_joint_xyz > self.config.coord_max
                ).any())
                or any(
                    type(p) is not int or p < -1 or p >= i
                    or (i==0 and p!=-1) or (i>0 and p<0)
                    for i,p in enumerate(body_template_parents)
                )
            ):
                raise ValueError("AXIS_V6_BODY_TEMPLATE_DOMAIN_INVALID")
            required_body_joints=aligned_body_joint_xyz.shape[1]
        limit = min(int(max_steps or self.config.max_sequence_length), self.config.max_sequence_length)
        if limit < 2:
            raise ValueError("AXIS_V6_GENERATION_LIMIT_INVALID")

        device = scene_memory.device
        # Fast exact-weight streaming decode; no full-prefix recomputation.
        from models.rss_vnext.axis_causal_kv_cache_v1 import AXISV6CausalKVCacheV1
        cache=AXISV6CausalKVCacheV1(self,scene_memory)
        events: list[RigProgramEventV6] = [RigProgramEventV6(RigTokenKindV6.BOS)]
        state = AXISRigProgramGrammarV6Product.advance(
            RigGrammarStateV6(), RigTokenKindV6.BOS, tokens_per_joint=tokens_per_joint
        )

        from models.rss_vnext.axis_executable_constraint_grammar_v1 import (
            mask_axis_v6_executable_constraint_kinds_v1,
            mask_axis_v6_executable_constraint_operators_v1,
        )
        from compiler.realsas_compiler_core.rig_constraint_schema_v1 import (
            RIG_CONSTRAINT_OPERATOR_IDS_V1,
        )
        admitted_operators=(
            tuple(allowed_constraint_operators) if allowed_constraint_operators is not None
            else RIG_CONSTRAINT_OPERATOR_IDS_V1
        )
        pending_chain_output=None
        for _ in range(limit - 1):
            # Current neutral CHAIN was already consumed for PART selection.
            # Reuse its output rather than advancing the KV position twice.
            out=(cache.consume(events[-1]) if pending_chain_output is None
                 else pending_chain_output)
            pending_chain_output=None
            kind_logits = AXISRigProgramGrammarV6Product.mask(
                out["kind_logits"][0, -1], state, tokens_per_joint=tokens_per_joint
            )
            kind_logits=mask_axis_v6_executable_constraint_kinds_v1(
                kind_logits,events=events,state=state,
                executable_operators=admitted_operators,
            )
            if (
                required_body_joints
                and state.section==RigSectionV6.JOINTS
                and state.joint_count<required_body_joints
            ):
                # Never leave JOINTS before placing every template bone.
                # Grammar still controls all later auxiliary events.
                kind_logits[int(RigTokenKindV6.FRAMES_START)]=float("-inf")
            if (
                required_body_joints
                and not allow_additional_joints
                and state.section==RigSectionV6.JOINTS
                and state.joint_count>=required_body_joints
            ):
                # Explicit artist request "no auxiliary rig" must not be
                # defeated by AXIS's learned generic JOINT logits.
                kind_logits[int(RigTokenKindV6.JOINT)]=float("-inf")
            if required_joint_count is not None and state.section==RigSectionV6.JOINTS:
                if state.joint_count<required_joint_count:
                    kind_logits[int(RigTokenKindV6.FRAMES_START)]=float("-inf")
                else:
                    kind_logits[int(RigTokenKindV6.JOINT)]=float("-inf")
            if dynamic_body_role_parents is not None and state.section==RigSectionV6.JOINTS:
                # The independent Compiler requires pelvis grounding, but
                # other role anchors may remain absent. Do not force a
                # fixed nineteen-joint topology or template coordinates.
                if not any(e.kind==RigTokenKindV6.JOINT and e.pointer_b==0 for e in events):
                    kind_logits[int(RigTokenKindV6.FRAMES_START)]=float("-inf")
            if not bool(torch.isfinite(kind_logits).any()):
                raise RuntimeError("AXIS_V6_NO_LEGAL_CAUSAL_KIND_ABSTAIN")
            kind = RigTokenKindV6(int(torch.argmax(kind_logits).item()))
            if material_joint_addressing and kind==RigTokenKindV6.JOINT:
                assert required_joint_count is not None and cache.scene is not None
                available=torch.ones(1,required_joint_count,device=device,dtype=torch.bool)
                if material_order:
                    available[0,material_order]=False
                fused,_,selected=self.read_material_joint_v1(
                    out["hidden"][0,-1:],cache.scene[0,:required_joint_count],
                    available,reject_ties=True)
                material_order.append(int(selected[0]))
                out=self._prediction_heads(fused[None].to(out["hidden"].dtype))
            last = {key: value[0, -1] for key, value in out.items() if key != "hidden"}

            coord = (-1, -1, -1)
            pa = pb = pc = aux = code_id = anchor_kind = -1
            dof = (0.0,) * len(DOF_LABELS_V6)
            frame = (0.0,) * 6
            scalars = (0.0,) * AXIS_V6_SCALAR_COUNT

            if kind in (RigTokenKindV6.JOINT, RigTokenKindV6.CONTROL, RigTokenKindV6.ANCHOR):
                coord = tuple(int(v) for v in torch.argmax(last["coord_logits"], dim=-1).tolist())  # type: ignore[assignment]
            if kind == RigTokenKindV6.JOINT:
                if required_body_joints and state.joint_count<required_body_joints:
                    assert aligned_body_joint_xyz is not None
                    assert body_template_parents is not None
                    target=aligned_body_joint_xyz[0,state.joint_count]
                    normalized=(target-self.config.coord_min)/(
                        self.config.coord_max-self.config.coord_min
                    )
                    quantized=torch.round(
                        normalized*(self.config.coord_bins-1)
                    ).to(dtype=torch.long)
                    if bool(((quantized<0)|(quantized>=self.config.coord_bins)).any()):
                        raise ValueError("AXIS_V6_BODY_ALIGN_QUANTIZATION_DOMAIN")
                    coord=tuple(int(x) for x in quantized.tolist())
                    pa=body_template_parents[state.joint_count]
                else:
                    pa = -1 if state.joint_count == 0 else self._pointer(
                        last["pointer_a_logits"],state.joint_count,
                        # A second physical root is not a socket. Explicit
                        # V8 permits learned NULL, not invented graph edges.
                        allow_null=(self.config.allow_deform_forest and not required_body_joints)
                            or not bool(required_body_joints or body_role_count or required_joint_count),
                    )
                if body_role_count:
                    # A role ordinal is not a physical joint index. Role names
                    # come from the checkpoint's reviewed anatomical catalog.
                    # Unknown (-1) remains possible for twist/helper joints.
                    existing_roles={
                        e.pointer_b for e in events
                        if e.kind==RigTokenKindV6.JOINT and e.pointer_b>=0
                    }
                    permitted=torch.full_like(
                        last["pointer_b_logits"],float("-inf"),
                    )
                    permitted[0]=0.
                    if dynamic_body_role_parents is not None:
                        from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import (
                            candidate_dynamic_body_roles_v2,
                        )
                        prior=[e for e in events if e.kind==RigTokenKindV6.JOINT]
                        roles=candidate_dynamic_body_roles_v2(
                            role_parents=dynamic_body_role_parents,
                            joint_parents=tuple(e.pointer_a for e in prior),
                            joint_roles=tuple(e.pointer_b for e in prior),
                            new_parent=pa,allow_forest=self.config.allow_deform_forest,
                        )
                    else:
                        roles=tuple(role for role in range(body_role_count)
                                    if role not in existing_roles)
                    for role in roles:
                        if role>=0:
                            permitted[role+1]=0.
                    pb=self._pointer(
                        last["pointer_b_logits"]+permitted,
                        body_role_count,allow_null=True,
                    )
            elif kind == RigTokenKindV6.FRAME:
                # Exactly one frame for each of the emitted deform joints.
                # Do not let a generic pointer head choose the same joint
                # twice and subsequently fail the Compiler frame-coverage gate.
                used={
                    e.pointer_a for e in events if e.kind==RigTokenKindV6.FRAME
                }
                permitted=torch.full_like(
                    last["pointer_a_logits"],float("-inf"),
                )
                for joint_index in range(state.joint_count):
                    if joint_index not in used:
                        permitted[joint_index+1]=0.
                pa = self._pointer(
                    last["pointer_a_logits"]+permitted,
                    state.joint_count,allow_null=False,
                )
                frame = tuple(float(v) for v in last["frame_6d"].tolist())
                dof = tuple(float(v) for v in (torch.sigmoid(last["dof_logits"]) >= 0.5).to(torch.float32).tolist())
            elif kind == RigTokenKindV6.CONTROL:
                aux = int(torch.argmax(last["control_kind_logits"]).item())
                pa = self._pointer(last["pointer_a_logits"], state.control_count, allow_null=True)
            elif kind == RigTokenKindV6.CONTROL_TARGET:
                pa = self._pointer(last["pointer_a_logits"], state.joint_count, allow_null=False)
            elif kind == RigTokenKindV6.CHAIN:
                pa = self._pointer(
                    last["pointer_a_logits"], state.joint_count, allow_null=False,
                )
                parents=tuple(
                    int(e.pointer_a) for e in events if e.kind==RigTokenKindV6.JOINT
                )
                if len(parents)!=state.joint_count:
                    raise RuntimeError("AXIS_V6_CHAIN_CAUSAL_PARENT_COUNT_DRIFT")
                eligible=causal_chain_descendants_v6(parents,pa)
                allowed=torch.full_like(last["pointer_b_logits"],float("-inf"))
                for joint_id in eligible:
                    allowed[joint_id+1]=0.
                pb = self._pointer(
                    last["pointer_b_logits"]+allowed,
                    state.joint_count,allow_null=False,
                )
                if emit_mechanical_parts:
                    previous=tuple((
                        e.pointer_a,e.pointer_b,e.pointer_c
                    ) for e in events if e.kind==RigTokenKindV6.CHAIN)
                    scores=last["pointer_c_logits"]
                    if self.config.neutral_chain_part_readout:
                        pending_chain_output=cache.consume(RigProgramEventV6(
                            kind=RigTokenKindV6.CHAIN,pointer_a=pa,pointer_b=pb))
                        scores=pending_chain_output["pointer_c_logits"][0,-1]
                    pc=self.select_mechanical_part_pointer_v1(
                        scores,parents=parents,previous=previous,
                        start_joint=pa,end_joint=pb)
            elif kind == RigTokenKindV6.CONSTRAINT:
                from compiler.realsas_compiler_core.rig_constraint_schema_v1 import (
                    rig_constraint_operator_schema_v1,
                )
                proposal_logits=mask_axis_v6_executable_constraint_operators_v1(
                    last["constraint_operator_logits"],
                    control_count=state.control_count,
                    chain_count=state.chain_count,
                    executable_operators=admitted_operators,
                )
                aux = int(torch.argmax(proposal_logits).item())
                schema=rig_constraint_operator_schema_v1(
                    CONSTRAINT_OPERATORS_V6[aux],
                )
                pa = (
                    -1 if schema.chain_requirement=="FORBIDDEN"
                    else self._pointer(
                        last["pointer_a_logits"],state.chain_count,
                        allow_null=schema.chain_requirement!="REQUIRED",
                    )
                )
                scalars = tuple(float(v) for v in last["scalar_params"].tolist())
            elif kind == RigTokenKindV6.CONSTRAINT_INPUT:
                pa = self._pointer(last["pointer_a_logits"], state.control_count, allow_null=False)
            elif kind == RigTokenKindV6.CONSTRAINT_OUTPUT:
                pa = self._pointer(last["pointer_a_logits"], state.joint_count, allow_null=False)
            elif kind == RigTokenKindV6.ANCHOR:
                anchor_kind = int(torch.argmax(last["anchor_parent_logits"]).item())
                if anchor_kind == 0:
                    pa = self._pointer(last["pointer_a_logits"], state.joint_count, allow_null=False)
                else:
                    pb = self._pointer(last["pointer_b_logits"], state.control_count, allow_null=False)
            elif kind == RigTokenKindV6.SKIN_CODE:
                code_id = int(torch.argmax(last["skin_code_logits"]).item())

            event = RigProgramEventV6(
                kind=kind, coord_indices=coord, pointer_a=pa, pointer_b=pb, pointer_c=pc,
                aux_type_id=aux, dof_mask=dof, frame_6d=frame, scalar_params=scalars,
                skin_code_id=code_id, anchor_parent_kind=anchor_kind,
            )
            events.append(event)
            state = AXISRigProgramGrammarV6Product.advance(state, kind, tokens_per_joint=tokens_per_joint)
            if state.section == RigSectionV6.DONE:
                if material_joint_addressing:
                    if len(material_order)!=required_joint_count:
                        raise RuntimeError("AXIS_MATERIAL_JOINT_CONSUMPTION_HOLD")
                    return tuple(events),tuple(material_order)
                return tuple(events)
        raise RuntimeError("AXIS_V6_GENERATION_RESOURCE_LIMIT_EXHAUSTED")


def qualified_axis_v6_kind_mask_v1(
    teacher: AXISSequenceV6,
    *,
    control_consequences_qualified: bool,
    control_absence_qualified: bool = False,
    structural_chains_qualified: bool = False,
    chain_absence_qualified: bool = False,
) -> Tensor:
    """Mask absent *observations*, not absent structure, in causal kind CE.

    Missing control/chain fields in a native FBX are UNKNOWN, not a
    ground-truth request to generate no controls or no auxiliary chains.
    An explicitly independently verified empty authored section MAY act
    as a negative. Positive control events require source consequences.
    """
    if (
        type(control_consequences_qualified) is not bool
        or type(control_absence_qualified) is not bool
        or type(structural_chains_qualified) is not bool
        or type(chain_absence_qualified) is not bool
        or (control_consequences_qualified and control_absence_qualified)
        or (structural_chains_qualified and chain_absence_qualified)
        or teacher.kind_ids.ndim != 2
        or teacher.kind_ids.shape[1] < 2
    ):
        raise ValueError("AXIS_V6_SOURCE_SECTION_AUTHORITY_INVALID")
    previous=teacher.kind_ids[:,:-1]
    target=teacher.kind_ids[:,1:]
    eligible=teacher.attention_mask[:,1:].bool().clone()
    if not (control_consequences_qualified or control_absence_qualified):
        eligible &= ~(
            (previous==int(RigTokenKindV6.CONTROLS_START))
            & (target==int(RigTokenKindV6.CHAINS_START))
        )
        eligible &= ~(
            (previous==int(RigTokenKindV6.CONSTRAINTS_START))
            & (target==int(RigTokenKindV6.ANCHORS_START))
        )
        eligible &= ~(
            (previous==int(RigTokenKindV6.ANCHORS_START))
            & (target==int(RigTokenKindV6.SKIN_START))
        )
    if not (structural_chains_qualified or chain_absence_qualified):
        eligible &= ~(
            (previous==int(RigTokenKindV6.CHAINS_START))
            & (target==int(RigTokenKindV6.CONSTRAINTS_START))
        )
    return eligible


def conditioned_axis_body_prefix_v1(
    teacher: AXISSequenceV6, *, aligned_body_joint_xyz: Tensor,
    template_parents: tuple[int,...], config: AXISRigProgramConfigV6,
) -> AXISSequenceV6:
    """Replace only teacher-forced BODY JOINT input coords with predictions.

    Source/native joint coordinates remain targets for the separate source-
    verified body-alignment loss, but must NEVER be autoregressive teacher
    inputs for auxiliary continuation. Inference likewise emits the aligned
    prefix. This prevents source-body coordinate leakage and checkpoint
    train/free-run mismatch in the *same* AXIS causal decoder.

    The typed parent graph/order is controlled by the checkpoint template.
    """
    if (
        not isinstance(teacher,AXISSequenceV6)
        or not isinstance(aligned_body_joint_xyz,Tensor)
        or aligned_body_joint_xyz.ndim!=3
        or aligned_body_joint_xyz.shape[0]!=teacher.kind_ids.shape[0]
        or aligned_body_joint_xyz.shape[-1]!=3
        or aligned_body_joint_xyz.shape[1]!=len(template_parents)
        or aligned_body_joint_xyz.shape[1]<1
        or aligned_body_joint_xyz.device!=teacher.kind_ids.device
        or not bool(torch.isfinite(aligned_body_joint_xyz).all())
        or bool((aligned_body_joint_xyz<config.coord_min).any())
        or bool((aligned_body_joint_xyz>config.coord_max).any())
        or any(
            type(p) is not int or p< -1 or p>=i or (
                i==0 and p!=-1
            ) or (i>0 and p<0)
            for i,p in enumerate(template_parents)
        )
    ):
        raise ValueError("AXIS_V6_BODY_CONTEXT_SOURCE_OR_TEMPLATE_INVALID")
    updated=teacher.coord_indices.clone()
    for bi in range(teacher.kind_ids.shape[0]):
        joint_positions=torch.where(
            teacher.kind_ids[bi]==int(RigTokenKindV6.JOINT)
        )[0]
        if (
            joint_positions.numel()<len(template_parents)
            or tuple(
                int(x) for x in teacher.pointer_a[
                    bi,joint_positions[:len(template_parents)]
                ].tolist()
            )!=template_parents
        ):
            raise ValueError("AXIS_V6_BODY_CONTEXT_PARENT_ORDER_DRIFT")
        predicted=aligned_body_joint_xyz[bi]
        bins=torch.round(
            (predicted-config.coord_min)/
            (config.coord_max-config.coord_min) * (config.coord_bins-1)
        ).to(torch.long)
        if bool(((bins<0)|(bins>=config.coord_bins)).any()):
            raise ValueError("AXIS_V6_BODY_CONTEXT_QUANTIZATION_DRIFT")
        updated[bi,joint_positions[:len(template_parents)]]=bins
    return replace(teacher,coord_indices=updated)


def qualified_axis_rig_skin_sequence_loss_v6(
    model: AXISRigProgramModelV6,
    scene_memory: Tensor,
    teacher: AXISSequenceV6,
    *,
    tokens_per_joint: int,
    executable_constraint_operators: Sequence[str],
    control_intervention_qualified: bool,
    structural_chains_qualified: bool = False,
    control_absence_qualified: bool = False,
    chain_absence_qualified: bool = False,
    frame_dof_qualified: bool = True,
    mechanical_part_graph_qualified: bool = False,
    mechanical_part_body_exclusion_mask: Tensor | None = None,
    locked_body_template_parents: tuple[int,...] | None = None,
    body_conditioning_sequence: AXISSequenceV6 | None = None,
    dense_joint_structure_boost: float = 0.,
    dense_joint_threshold: int = 64,
    source_body_roles_qualified: bool = False,
    source_body_role_count: int = 0,
    source_body_role_positive_only: bool = False,
    student_coordinate_prefix_mix: float = 0.,
    skin_codes_qualified: bool = True,
    material_joint_order: tuple[int,...]|None=None,
    frame_supervision_mask: Tensor | None = None,
    return_conditioning_logits: bool = False,
) -> tuple[Tensor, dict[str, Tensor]] | tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
    """Source-admitted teacher-forced AXIS V6 autoregressive objective.

    The training launcher, NOT this function, must independently qualify source
    joints/frames, source skin weights encoded with its pinned MIRA FSQ codec,
    and observed control/constraint consequences. Labels are never derived
    from an unqualified student proposal or compiler heuristics.
    """
    teacher.validate(model.config)
    # The caller can consume the exact forward used by this objective.
    # The mixed-prefix objective has two distinct forwards, so there is
    # no single conditioning output with that authority.
    if (type(return_conditioning_logits) is not bool or
            (return_conditioning_logits and student_coordinate_prefix_mix != 0.)):
        raise ValueError("AXIS_V6_RETURN_CONDITIONING_LOGITS_POLICY")
    if type(skin_codes_qualified) is not bool:
        raise ValueError("AXIS_V6_SKIN_CODE_TEACHER_POLICY")
    if not skin_codes_qualified and bool((teacher.skin_code_ids[
            teacher.kind_ids==int(RigTokenKindV6.SKIN_CODE)]!=0).any()):
        raise ValueError("AXIS_V6_BOOTSTRAP_REQUIRES_NEUTRAL_SKIN_SLOTS")
    if (type(student_coordinate_prefix_mix) not in (float,int)
            or not math.isfinite(student_coordinate_prefix_mix)
            or not 0. <= student_coordinate_prefix_mix <= 1.):
        raise ValueError("AXIS_V6_STUDENT_COORDINATE_PREFIX_POLICY_INVALID")
    if (
        type(dense_joint_structure_boost) not in (float,int)
        or not math.isfinite(float(dense_joint_structure_boost))
        or not 0 <= dense_joint_structure_boost <= 3.
        or type(dense_joint_threshold) is not int
        or not 2 <= dense_joint_threshold <= 4096
    ):
        raise ValueError("AXIS_V6_DENSE_TEACHER_BOOST_POLICY_INVALID")
    if (
        type(source_body_roles_qualified) is not bool
        or type(source_body_role_positive_only) is not bool
        or (source_body_role_positive_only and not source_body_roles_qualified)
        or type(source_body_role_count) is not int
        or not 0 <= source_body_role_count <= model.config.max_pointer_entities
        or (source_body_roles_qualified and source_body_role_count < 1)
    ):
        raise ValueError("AXIS_V6_BODY_ROLE_TEACHER_POLICY_INVALID")
    joint_role_positions=(teacher.kind_ids == int(RigTokenKindV6.JOINT))
    all_role_ids=teacher.pointer_b[joint_role_positions]
    if (
        (not source_body_roles_qualified and bool((all_role_ids>=0).any()))
        or (source_body_roles_qualified and
            bool(((all_role_ids < -1) |
                  (all_role_ids >= source_body_role_count)).any()))
    ):
        raise ValueError("AXIS_V6_BODY_ROLE_TEACHER_PROVENANCE_REQUIRED")
    if source_body_roles_qualified:
        for bi in range(teacher.kind_ids.shape[0]):
            known=teacher.pointer_b[bi][joint_role_positions[bi]]
            known=known[known>=0]
            if known.numel()!=torch.unique(known).numel():
                raise ValueError("AXIS_V6_DUPLICATE_SOURCE_BODY_ROLE")
    if type(mechanical_part_graph_qualified) is not bool:
        raise ValueError("AXIS_V6_TRAIN_PART_AUTHORITY_INVALID")
    chain_members=teacher.kind_ids==int(RigTokenKindV6.CHAIN)
    if (
        not mechanical_part_graph_qualified
        and bool((teacher.pointer_c[chain_members]>=0).any())
    ):
        raise ValueError("AXIS_V6_TRAIN_PART_TEACHER_PROVENANCE_REQUIRED")
    if mechanical_part_graph_qualified:
        if not structural_chains_qualified:
            raise ValueError("AXIS_V6_TRAIN_PART_REQUIRES_QUALIFIED_CHAINS")
        from models.rss_vnext.axis_mechanical_part_graph_v1 import (
            decode_axis_mechanical_part_graph_v1,
        )
        for batch_index in range(teacher.kind_ids.shape[0]):
            decode_axis_mechanical_part_graph_v1(
                teacher,batch_index=batch_index,
            )
    if mechanical_part_body_exclusion_mask is not None:
        m=mechanical_part_body_exclusion_mask
        if (not model.config.neutral_chain_part_readout or not mechanical_part_graph_qualified
            or not isinstance(m,Tensor) or m.dtype!=torch.bool
            or m.shape!=teacher.kind_ids.shape or m.device!=teacher.kind_ids.device
            or bool((m & (~chain_members | ~teacher.attention_mask.bool() | (teacher.pointer_c>=0))).any())):
            raise ValueError("AXIS_V6_PART_BODY_EXCLUSION_AUTHORITY_INVALID")
    if type(frame_dof_qualified) is not bool:
        raise ValueError("AXIS_V6_TRAIN_FRAME_DOF_PROVENANCE_INVALID")
    # FRAME event coverage is structural; its numeric axes and legal DOF
    # are independent authorities. An explicit unknown frame must not enter
    # conditioning as an invented proper rotation.
    if frame_supervision_mask is not None:
        is_frame=teacher.kind_ids==int(RigTokenKindV6.FRAME)
        if (not isinstance(frame_supervision_mask,Tensor)
                or frame_supervision_mask.dtype!=torch.bool
                or frame_supervision_mask.shape!=teacher.kind_ids.shape
                or frame_supervision_mask.device!=teacher.kind_ids.device
                or bool((frame_supervision_mask & ~is_frame).any())
                or bool((teacher.frame_6d[~frame_supervision_mask]!=0).any())):
            raise ValueError("AXIS_V6_UNKNOWN_FRAME_SUPERVISION_DOMAIN")
    known_kind_mask=qualified_axis_v6_kind_mask_v1(
        teacher,
        control_consequences_qualified=control_intervention_qualified,
        control_absence_qualified=control_absence_qualified,
        structural_chains_qualified=structural_chains_qualified,
        chain_absence_qualified=chain_absence_qualified,
    )
    if teacher.kind_ids.shape[1] < 3 or not bool(teacher.attention_mask.all()):
        raise ValueError("AXIS_V6_TRAIN_COMPLETE_UNPADDED_TEACHER_REQUIRED")
    if tokens_per_joint < 1:
        raise ValueError("AXIS_V6_TRAIN_TOKEN_COUNT_INVALID")
    if teacher.kind_ids.device != scene_memory.device:
        raise ValueError("AXIS_V6_TRAIN_TEACHER_DEVICE_DRIFT")
    invalid_operators = set(executable_constraint_operators) - set(CONSTRAINT_OPERATORS_V6)
    if not executable_constraint_operators or invalid_operators:
        raise ValueError("AXIS_V6_TRAIN_EXECUTABLE_OPERATORS_INVALID")
    b, steps = teacher.kind_ids.shape
    from models.rss_vnext.axis_executable_constraint_grammar_v1 import (
        inspect_axis_v6_constraint_events_v1,
    )
    for bi in range(b):
        state = RigGrammarStateV6()
        parents: list[int] = []
        seen_frames: set[int] = set()
        source_event_contract: list[RigProgramEventV6] = []
        for step in range(steps):
            try:
                kind = RigTokenKindV6(int(teacher.kind_ids[bi, step]))
                state = AXISRigProgramGrammarV6Product.advance(
                    state, kind, tokens_per_joint=tokens_per_joint,
                )
            except (ValueError, TypeError):
                raise ValueError("AXIS_V6_TRAIN_TEACHER_GRAMMAR_INVALID") from None
            source_event_contract.append(RigProgramEventV6(
                kind=kind,
                pointer_a=int(teacher.pointer_a[bi,step]),
                aux_type_id=int(teacher.aux_type_ids[bi,step]),
            ))
            # A causal CHAIN is mechanically observable from a source-native
            # joint-parent graph. It needs its own admitted structural receipt,
            # but not an invented IK/control intervention or animation clip.
            if kind == RigTokenKindV6.JOINT:
                parent=int(teacher.pointer_a[bi,step])
                if parent < -1 or parent >= len(parents):
                    raise ValueError("AXIS_V6_TRAIN_NONCAUSAL_JOINT_PARENT")
                parents.append(parent)
            if kind == RigTokenKindV6.FRAME:
                joint=int(teacher.pointer_a[bi,step])
                if joint < 0 or joint >= len(parents) or joint in seen_frames:
                    raise ValueError("AXIS_V6_TRAIN_JOINT_FRAME_DUPLICATE_OR_UNKNOWN")
                seen_frames.add(joint)
            if kind == RigTokenKindV6.CHAIN:
                start=int(teacher.pointer_a[bi,step])
                end=int(teacher.pointer_b[bi,step])
                if (
                    not 0 <= start < len(parents)
                    or end not in causal_chain_descendants_v6(tuple(parents),start)
                ):
                    raise ValueError("AXIS_V6_TRAIN_NONANCESTRAL_CHAIN")
                if not (control_intervention_qualified or structural_chains_qualified):
                    raise ValueError("AXIS_V6_TRAIN_STRUCTURAL_CHAIN_PROOF_REQUIRED")
            if kind in (
                RigTokenKindV6.CONTROL, RigTokenKindV6.CONTROL_TARGET,
                RigTokenKindV6.CONSTRAINT,
                RigTokenKindV6.CONSTRAINT_INPUT, RigTokenKindV6.CONSTRAINT_OUTPUT,
                RigTokenKindV6.ANCHOR,
            ) and not control_intervention_qualified:
                raise ValueError("AXIS_V6_TRAIN_CONTROL_INTERVENTION_PROOF_REQUIRED")
            if kind == RigTokenKindV6.CONSTRAINT:
                op = int(teacher.aux_type_ids[bi, step])
                if not 0 <= op < len(CONSTRAINT_OPERATORS_V6) or (
                    CONSTRAINT_OPERATORS_V6[op] not in executable_constraint_operators
                ):
                    raise ValueError("AXIS_V6_TRAIN_UNEXECUTABLE_CONSTRAINT_LABEL")
        if state.section != RigSectionV6.DONE:
            raise ValueError("AXIS_V6_TRAIN_TEACHER_NOT_TERMINATED")
        if len(seen_frames) != len(parents):
            raise ValueError("AXIS_V6_TRAIN_JOINT_FRAME_COVERAGE_DRIFT")
        inspect_axis_v6_constraint_events_v1(
            source_event_contract,
            executable_operators=executable_constraint_operators,
        )

    # A locked body template is generated by the TAMB-style aligner, not
    # by AXIS JOINT kind/coord/parent logits. Mask those forced token targets
    # rather than pretending that a never-used coordinate head is the
    # source of body placement. Native joints still supply source truth to
    # the independently qualified body aligner objective.
    body_forced_mask=torch.zeros(
        teacher.kind_ids.shape[0],teacher.kind_ids.shape[1]-1,
        dtype=torch.bool,device=teacher.kind_ids.device,
    )
    if locked_body_template_parents is not None:
        count=len(locked_body_template_parents)
        if count < 1 or any(
            type(p) is not int or p < -1 or p >= i
            or (i==0 and p!=-1) or (i>0 and p<0)
            for i,p in enumerate(locked_body_template_parents)
        ):
            raise ValueError("AXIS_V6_BODY_TEMPLATE_TRAIN_GRAPH_INVALID")
        for bi in range(teacher.kind_ids.shape[0]):
            joints=torch.where(
                teacher.kind_ids[bi]==int(RigTokenKindV6.JOINT)
            )[0]
            if (
                joints.numel()<count
                or tuple(teacher.pointer_a[bi,joints[:count]].tolist())
                   !=locked_body_template_parents
            ):
                raise ValueError("AXIS_V6_BODY_TEMPLATE_TRAIN_SOURCE_MISMATCH")
            if bool((teacher.pointer_a[bi,joints[count:]]<0).any()):
                raise ValueError("AXIS_V6_HUMANOID_AUXILIARY_SECOND_ROOT_FORBIDDEN")
            body_forced_mask[bi,joints[:count]-1]=True
        known_kind_mask &= ~body_forced_mask
    if body_conditioning_sequence is not None:
        if locked_body_template_parents is None:
            raise ValueError("AXIS_V6_BODY_CONDITIONING_TEMPLATE_REQUIRED")
        body_conditioning_sequence.validate(model.config)
        for field in (
            "kind_ids","pointer_a","pointer_b","pointer_c",
            "aux_type_ids","dof_masks","frame_6d","scalar_params",
            "skin_code_ids","anchor_parent_kind","attention_mask",
        ):
            if not torch.equal(
                getattr(teacher,field),getattr(body_conditioning_sequence,field)
            ):
                raise ValueError("AXIS_V6_BODY_CONDITIONING_NONCOORD_DRIFT")
        offset=(teacher.coord_indices!=body_conditioning_sequence.coord_indices).any(dim=-1)
        allowed=torch.zeros_like(offset)
        for bi in range(teacher.kind_ids.shape[0]):
            positions=torch.where(
                teacher.kind_ids[bi]==int(RigTokenKindV6.JOINT)
            )[0][:len(locked_body_template_parents)]
            allowed[bi,positions]=True
        if bool((offset & ~allowed).any()):
            raise ValueError("AXIS_V6_BODY_CONDITIONING_NONBODY_COORD_DRIFT")
    conditioning = body_conditioning_sequence if body_conditioning_sequence is not None else teacher
    material_kwargs=({"material_joint_order":material_joint_order}
                     if material_joint_order is not None else {})
    logits = model(scene_memory, conditioning,**material_kwargs)

    def loss_from_logits(logits):
        kinds = teacher.kind_ids[:, 1:]
        logits_by_target = {key: value[:, :-1] for key, value in logits.items()
                            if key not in ("hidden","material_joint_address_logits")}
        losses: dict[str, Tensor] = {}
        if material_joint_order is not None:
            target=torch.tensor(material_joint_order,device=scene_memory.device,dtype=torch.long)
            losses["material_joint_address"]=F.cross_entropy(logits["material_joint_address_logits"],target)
        if not bool(known_kind_mask.any()):
            raise ValueError("AXIS_V6_TRAIN_NO_KNOWN_KIND_SUPERVISION")
        losses["token_kind"] = F.cross_entropy(
            logits_by_target["kind_logits"][known_kind_mask],
            kinds[known_kind_mask],
        )

        def positions(*types: RigTokenKindV6) -> Tensor:
            out = torch.zeros_like(kinds, dtype=torch.bool)
            for kind in types:
                out |= kinds == int(kind)
            return out

        # Dense joint evidence is source-authoritative only. Do not train on
        # body-template indices already fixed by conditioned_axis_body_prefix.
        dense_boost_enabled = (
            dense_joint_structure_boost > 0
            and bool(((teacher.kind_ids == int(RigTokenKindV6.JOINT))
                      .sum(dim=1) >= dense_joint_threshold).all())
        )
        if dense_boost_enabled:
            continue_mask = known_kind_mask & (
                (kinds == int(RigTokenKindV6.JOINT)) |
                (kinds == int(RigTokenKindV6.FRAMES_START))
            )
            parent_mask = positions(RigTokenKindV6.JOINT) & ~body_forced_mask
            if not bool(continue_mask.any()):
                raise ValueError("AXIS_V6_DENSE_TEACHER_STRUCTURE_MISSING")
            losses["dense_joint_continuation"] = (
                dense_joint_structure_boost * F.cross_entropy(
                    logits_by_target["kind_logits"][continue_mask],
                    kinds[continue_mask],
                )
            )
            if bool(parent_mask.any()):
                parents = teacher.pointer_a[:, 1:][parent_mask].long() + 1
                logits_parents = logits_by_target["pointer_a_logits"][parent_mask]
                if bool(((parents < 0) | (parents >= logits_parents.shape[-1])).any()):
                    raise ValueError("AXIS_V6_DENSE_PARENT_POINTER_EXCEEDS_CAPACITY")
                losses["dense_joint_parent"] = (
                    dense_joint_structure_boost * F.cross_entropy(
                        logits_parents, parents,
                    )
                )

        if source_body_roles_qualified:
            # Legacy exhaustive reviews can supervise explicit non-role -1.
            # Partial/native-reference reviews supervise only positive mapped
            # roles: a calibration-only or unreviewed -1 is not a negative.
            role_mask=positions(RigTokenKindV6.JOINT)
            if source_body_role_positive_only:
                role_mask &= teacher.pointer_b[:,1:]>=0
            if not bool(role_mask.any()):
                raise ValueError("AXIS_V6_NO_QUALIFIED_BODY_ROLE_TARGET")
            logits_roles=logits_by_target["pointer_b_logits"][role_mask]
            ids=teacher.pointer_b[:,1:][role_mask].long()+1
            if bool((ids>=logits_roles.shape[-1]).any()):
                raise ValueError("AXIS_V6_BODY_ROLE_ADDRESS_OVER_CAPACITY")
            losses["anatomical_joint_role"] = F.cross_entropy(logits_roles,ids)

        def supervised_ce(name: str, targets: Tensor, mask: Tensor, *, offset: int = 0) -> None:
            if not bool(mask.any()):
                return
            selected = targets[:, 1:][mask].long() + offset
            distribution = logits_by_target[name][mask]
            if bool(((selected < 0) | (selected >= distribution.shape[-1])).any()):
                raise ValueError("AXIS_V6_TRAIN_LABEL_OUT_OF_VOCAB:" + name)
            losses[name] = F.cross_entropy(distribution, selected)

        coord_mask = positions(RigTokenKindV6.JOINT, RigTokenKindV6.CONTROL, RigTokenKindV6.ANCHOR)
        coord_mask &= ~body_forced_mask
        if bool(coord_mask.any()):
            coords = teacher.coord_indices[:, 1:][coord_mask]
            if bool(((coords < 0) | (coords >= model.config.coord_bins)).any()):
                raise ValueError("AXIS_V6_TRAIN_COORDINATE_LABEL_INVALID")
            losses["coordinate"] = F.cross_entropy(
                logits_by_target["coord_logits"][coord_mask].reshape(-1, model.config.coord_bins),
                coords.reshape(-1),
            )

        pointer_a = positions(
            RigTokenKindV6.JOINT, RigTokenKindV6.FRAME,
            RigTokenKindV6.CONTROL, RigTokenKindV6.CONTROL_TARGET,
            RigTokenKindV6.CHAIN, RigTokenKindV6.CONSTRAINT,
            RigTokenKindV6.CONSTRAINT_INPUT, RigTokenKindV6.CONSTRAINT_OUTPUT,
        )
        pointer_a &= ~body_forced_mask
        anchor_joint = positions(RigTokenKindV6.ANCHOR) & (
            teacher.anchor_parent_kind[:, 1:] == 0
        )
        anchor_control = positions(RigTokenKindV6.ANCHOR) & (
            teacher.anchor_parent_kind[:, 1:] == 1
        )
        supervised_ce("pointer_a_logits", teacher.pointer_a, pointer_a | anchor_joint, offset=1)
        supervised_ce(
            "pointer_b_logits", teacher.pointer_b,
            positions(RigTokenKindV6.CHAIN) | anchor_control, offset=1,
        )
        if mechanical_part_graph_qualified:
            # The pointer-c distribution is the EXISTING trainable AXIS head.
            # Part ordinals are learned only from independently admitted source
            # group programs, never inferred from names or missing chain labels.
            if model.config.neutral_chain_part_readout:
                losses["pointer_c_logits"]=model.qualified_neutral_chain_part_loss_v1(
                    logits,teacher,body_exclusion_mask=mechanical_part_body_exclusion_mask)
            else:
                supervised_ce(
                    "pointer_c_logits",teacher.pointer_c,
                    positions(RigTokenKindV6.CHAIN),offset=1,
                )
        supervised_ce(
            "control_kind_logits", teacher.aux_type_ids,
            positions(RigTokenKindV6.CONTROL),
        )
        supervised_ce(
            "constraint_operator_logits", teacher.aux_type_ids,
            positions(RigTokenKindV6.CONSTRAINT),
        )
        supervised_ce("anchor_parent_logits", teacher.anchor_parent_kind, positions(RigTokenKindV6.ANCHOR))
        if skin_codes_qualified:
            supervised_ce("skin_code_logits", teacher.skin_code_ids, positions(RigTokenKindV6.SKIN_CODE))
        frame_events = positions(RigTokenKindV6.FRAME)
        frame_mask = (frame_events if frame_supervision_mask is None else
                      frame_events & frame_supervision_mask[:,1:])
        if bool(frame_mask.any()):
            truth_frame = teacher.frame_6d[:, 1:][frame_mask]
            if not bool(torch.isfinite(truth_frame).all()):
                raise ValueError("AXIS_V6_TRAIN_FRAME_DOF_LABEL_INVALID")
            losses["frame"] = F.smooth_l1_loss(logits_by_target["frame_6d"][frame_mask], truth_frame)
        if bool(frame_events.any()):
            truth_dof = teacher.dof_masks[:, 1:][frame_events]
            if (not bool(torch.isfinite(truth_dof).all())
                    or bool(((truth_dof != 0) & (truth_dof != 1)).any())):
                raise ValueError("AXIS_V6_TRAIN_FRAME_DOF_LABEL_INVALID")
            if frame_dof_qualified:
                losses["dof"] = F.binary_cross_entropy_with_logits(
                    logits_by_target["dof_logits"][frame_events], truth_dof,
                )
        param_mask = positions(RigTokenKindV6.CONSTRAINT)
        if bool(param_mask.any()):
            truth = teacher.scalar_params[:, 1:][param_mask]
            if not bool(torch.isfinite(truth).all()):
                raise ValueError("AXIS_V6_TRAIN_CONSTRAINT_SCALAR_NONFINITE")
            losses["constraint_scalars"] = F.smooth_l1_loss(
                logits_by_target["scalar_params"][param_mask], truth,
            )
        total = sum(losses.values())
        if not bool(torch.isfinite(total)):
            raise ValueError("AXIS_V6_TRAIN_NONFINITE_OBJECTIVE")
        return total, losses

    clean_total, clean_parts = loss_from_logits(logits)
    if student_coordinate_prefix_mix == 0.:
        if return_conditioning_logits:
            return clean_total, clean_parts, logits
        return clean_total, clean_parts

    # Replace only coordinate payloads on already addressed JOINT events.
    # Predicted kinds, parent/role pointers and PART ordinals cannot be used
    # with these GT-indexed targets without a separate graph correspondence.
    # One parallel prediction pass, not a genuine autoregressive rollout.
    from dataclasses import replace
    eligible = (
        (teacher.kind_ids[:, 1:] == int(RigTokenKindV6.JOINT))
        & teacher.attention_mask[:, 1:].bool()
        & teacher.attention_mask[:, :-1].bool()
        & ~body_forced_mask
    )
    if not bool(eligible.any()):
        return clean_total, clean_parts
    with torch.no_grad():
        coords = conditioning.coord_indices.clone()
        predicted = logits["coord_logits"][:, :-1].detach().argmax(dim=-1)
        coords[:, 1:] = torch.where(eligible[..., None], predicted, coords[:, 1:])
    student_conditioning = replace(conditioning, coord_indices=coords)
    robust_total, robust_parts = loss_from_logits(model(scene_memory, student_conditioning,**material_kwargs))
    mix = student_coordinate_prefix_mix
    total = (1. - mix) * clean_total + mix * robust_total
    parts = {key: (1. - mix) * value + mix * robust_parts[key]
             for key, value in clean_parts.items()}
    return total, parts


def rotation_6d_to_basis_v6(value: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    if len(value) != 6 or not all(math.isfinite(float(v)) for v in value):
        raise ValueError("AXIS_V6_FRAME6D_INVALID")
    a = torch.tensor(value[:3], dtype=torch.float64)
    b = torch.tensor(value[3:], dtype=torch.float64)
    na = torch.linalg.norm(a)
    if float(na) <= 1e-10:
        raise ValueError("AXIS_V6_FRAME6D_FIRST_AXIS_DEGENERATE")
    x = a / na
    b_ortho = b - torch.dot(x, b) * x
    nb = torch.linalg.norm(b_ortho)
    if float(nb) <= 1e-10:
        raise ValueError("AXIS_V6_FRAME6D_SECOND_AXIS_DEGENERATE")
    y = b_ortho / nb
    z = torch.linalg.cross(x, y)
    rows = torch.stack((x, y, z), dim=0).tolist()
    return tuple(tuple(float(v) for v in row) for row in rows)


__all__ = [
    "AXISRigProgramConfigV6", "AXISRigProgramGrammarV6Product", "AXISRigProgramModelV6",
    "AXISSequenceV6", "AXIS_V6_PRODUCT_ARCHITECTURE_ID", "CONTROL_KINDS_V6",
    "CONSTRAINT_OPERATORS_V6", "DOF_LABELS_V6", "RigGrammarStateV6", "RigProgramEventV6",
    "RigSectionV6", "RigTokenKindV6", "rotation_6d_to_basis_v6",
    "qualified_axis_rig_skin_sequence_loss_v6",
    "qualified_axis_v6_kind_mask_v1",
    "causal_chain_descendants_v6",
    "conditioned_axis_body_prefix_v1",
]
