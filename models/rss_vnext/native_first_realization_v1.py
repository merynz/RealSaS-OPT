from __future__ import annotations

"""Native-first research execution contract.

Only known candidate-side geometric abstentions can defer indexed objectives.
Malformed receipts, unexpected errors and nonfinite losses must fail closed.
The native forward runs once before this function; all live losses use its
exact causal AXIS state. This module issues no product qualification.
"""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

POLICY="NATIVE_FIRST_CONDITIONAL_REALIZATION_V1"
CANDIDATE_ABSTENTIONS=frozenset({
    "RSS_VNEXT_AUTO_COMPONENT_INVENTORY_UNCERTAIN",
    "RSS_VNEXT_AUTO_COMPONENT_INVENTORY_EMPTY",
    "RSS_VNEXT_AUTO_COMPONENT_INVENTORY_CAPACITY",
    "RSS_VNEXT_AUTO_COMPONENT_ASSEMBLY_CAPACITY",
    "RSS_VNEXT_AUTO_COMPONENT_SOURCE_SLOT_DISAGREEMENT",
    "RSS_VNEXT_AUTO_COMPONENT_SOURCE_KIND_DISAGREEMENT",
    "RSS_VNEXT_AUTO_COMPONENT_OPEN_DUPLICATE",
    "RSS_VNEXT_AUTO_COMPONENT_OPEN_MULTI_SHELL_OR_SCENE",
    "RSS_VNEXT_FC_NO_SIGN_CHANGE_ABSTAIN",
    "RSS_VNEXT_COMPONENT_CLOSED_BOUNDARY_ABSTAIN",
    "RSS_VNEXT_COMPONENT_CLOSED_GRID_BOUNDARY_ABSTAIN",
    "RSS_VNEXT_COMPONENT_CLOSED_MULTI_SHELL_ABSTAIN",
    "RSS_VNEXT_COMPONENT_CLOSED_DUPLICATE_FIELD_ABSTAIN",
    "RSS_VNEXT_UDF_NO_OPEN_SURFACE_CANDIDATE",
    "RSS_VNEXT_UDF_ONLY_DEGENERATE_FACES",
    "RSS_VNEXT_UDF_OUTPUT_RESIDUAL_TOO_HIGH",
    "RSS_VNEXT_NATIVE_COMPONENT_SAMPLE_COVERAGE_ABSTAIN",
    "RSS_VNEXT_TESSA_COMPONENT_HEM_INVALID",
    "RSS_VNEXT_TESSA_COMPONENT_CLOSED_HOLE",
})

@dataclass(frozen=True)
class NativeFirstRealizationV1:
    total: Tensor
    status: str
    reason: str=""
    geometry: dict | None=None
    live: dict | None=None


def _scalar(x):
    return isinstance(x,Tensor) and x.ndim==0 and bool(torch.isfinite(x.detach()))


def combine_native_first_v1(*,native_total:Tensor,realize:Callable,
                            native_skin_weight:float) -> NativeFirstRealizationV1:
    """Conditional sum, not two passes over the native teacher.

    realize returns the existing qualified TESSA loss dictionary and R3 live
    observation diagnostics. Only the latter's coverage-weighted skin term
    is an objective; zero coverage is not a zero target.
    """
    if (not _scalar(native_total) or not callable(realize)
        or not 0<native_skin_weight<=8):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_NATIVE_DOMAIN")
    try:
        geometry,live=realize()
    except ValueError as exc:
        if str(exc) not in CANDIDATE_ABSTENTIONS:
            raise
        return NativeFirstRealizationV1(native_total,"EXTRACTION_ABSTAINED",str(exc))
    if (not isinstance(geometry,dict) or not _scalar(geometry.get("total"))
        or not isinstance(live,dict) or not _scalar(live.get("live_mstar_observation_coverage"))):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_REALIZATION_DOMAIN")
    coverage=live["live_mstar_observation_coverage"]
    observation=live.get("live_mstar_skin_observation")
    if (not bool((coverage>=0)&(coverage<=1.00001))
        or (observation is not None and (not _scalar(observation) or not bool(coverage>0)))):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_OBSERVATION_DOMAIN")
    total=native_total+geometry["total"]
    if observation is not None:
        # Same coefficient as the production R3 auxiliary QMAS objective.
        total=total+(.25*native_skin_weight)*observation
    if not _scalar(total):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_NONFINITE")
    status="INDEXED_OBSERVED" if observation is not None else "INDEXED_NO_SKIN_OBSERVATION"
    return NativeFirstRealizationV1(total,status,geometry=geometry,live=live)
