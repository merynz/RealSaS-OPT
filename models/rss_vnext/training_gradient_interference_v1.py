from __future__ import annotations

"""Read-only, source-neutral gradient interference court for RSS.vNext.

This module reports *observed gradients*, not optimization advice or quality.
It never changes .grad, model parameters, optimizer state, source evidence,
loss weights, or the actual backward pass. Defaults are intentionally off:
separate reverse passes are expensive on large H(x) graphs.

The policy deliberately samples named parameters within each module family.
It reports denominators/coverage so sampled cosine is NEVER represented as
the exact full-model cosine. Unknown/zero gradients have no defined cosine,
rather than an invented zero-conflict verdict.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn


SCHEMA = "RealSaS.RSSvNext.TrainingGradientInterferenceCourt.v1"
_OWNER_PREFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SOURCE_VISION", ("vision.",)),
    ("SOURCE_SEMANTIC_PRIOR", (
        "early_semantics.", "normal_condition_proj.",
        "semantic_evidence_to_memory.",
    )),
    ("SHARED_IRIS_SCENE", ("iris.scene.",)),
    ("SHARED_IRIS_FIELD", ("iris.",)),
    ("CROSS_EXPERT_BRIDGES", (
        "presentation_roles_to_memory.", "semantic_to_memory.",
        "region_graph_to_memory.", "articulation_prior.",
        "affordance_to_memory.", "graphics_to_memory.",
        "control_cross.", "control_norm.", "fc_surface_position.",
        "surface_mechanics_context.","mesh_face_to_control.",
    )),
    ("SEMANTIC_HEAD", (
        "presentation_role_head.", "semantic.", "semantic_structure.",
        "relation.", "affordance.",
    )),
    ("GRAPHICS_HEAD", (
        "graphics.", "graphics_material_opacity.", "presentation.", "surface_refine.",
        "constructed_view_renderer.",
    )),
    ("TESSA_HEAD", ("tessa.", "mesh_bridge.", "tessa_seeded_head.")),
    ("AXIS_HEAD", ("axis.",)),
    ("AXIS_BODY_ALIGNMENT", ("humanoid_body_aligner.",)),
    ("AXIS_BODY_CONTROL_BRIDGE", ("body_aligned_xyz_to_control.",)),
    ("AXIS_AUX_SEMANTIC", ("humanoid_semantic_auxiliary.",)),
    ("AXIS_AUX_JOINT_OWNER", ("humanoid_auxiliary_joint_owner.",)),
    ("AXIS_LABEL_GROUNDING", ("humanoid_label_aware_grounding.",)),
    # Keep specific owner prefixes ahead of the generic MIRA fallback.
    ("MIRA_SPATIAL_DECODER", ("mira.spatial_decoder.",)),
    ("MIRA_FSQ_CODEC", ("mira.codec.",)),
    ("MIRA_HIERARCHICAL_SKIN", ("mira.reciprocal_skin.", "mira.tailorrig_hierarchical.")),
    ("MIRA_SKELETON_CONTEXT", ("mira.skeleton_context.",)),
    ("MIRA_CHAIN_MIXTURE", ("mira.chain_mixture.",)),
    ("MIRA_HEAD", ("mira.",)),
    ("SOCKET_HEAD", ("anchor_face_correspondence.",)),
    ("OPEN_PIN_HEAD", ("open_pin_vertex.",)),
    ("COMPONENT_UDF_HEAD", ("component_udf.",)),
    ("DYNAMIC_HEAD", ("dynamic_refine.", "deformation_quality.")),
)


@dataclass(frozen=True)
class RSSvNextGradientCourtPolicyV1:
    """Sampling and cadence are checkpoint-pinned trainer behavior.

    max_parameters_per_owner limits the number of *named tensors*, not layer
    count. max_elements_per_owner bounds selected scalar coordinates. A
    skipped larger tensor is never treated as a measured zero gradient.
    """

    every_n_steps: int = 0
    max_parameters_per_owner: int = 5
    max_elements_per_owner: int = 65536
    report_individual_parameters: bool = True

    def validate(self) -> None:
        if (
            type(self.every_n_steps) is not int or self.every_n_steps < 0
            or type(self.max_parameters_per_owner) is not int
            or not 1 <= self.max_parameters_per_owner <= 128
            or type(self.max_elements_per_owner) is not int
            or not 128 <= self.max_elements_per_owner <= 8_388_608
            or type(self.report_individual_parameters) is not bool
        ):
            raise ValueError("RSS_VNEXT_GRADIENT_COURT_POLICY_INVALID")


def _owner(name: str) -> str | None:
    for owner, prefixes in _OWNER_PREFIXES:
        if name.startswith(prefixes):
            return owner
    return None


def _selected_owners(
    parameters: Sequence[tuple[str, nn.Parameter]],
    policy: RSSvNextGradientCourtPolicyV1,
) -> dict[str, tuple[list[tuple[str, nn.Parameter]], int, int]]:
    domains: dict[str, list[tuple[str, nn.Parameter]]] = {}
    for name, param in parameters:
        owner = _owner(name)
        if owner is not None and param.requires_grad:
            domains.setdefault(owner, []).append((name, param))
    selected: dict[str, tuple[list[tuple[str, nn.Parameter]], int, int]] = {}
    for owner, candidates in domains.items():
        kept: list[tuple[str, nn.Parameter]] = []
        n_elements = 0
        for name, param in candidates:
            count = param.numel()
            if (
                len(kept) >= policy.max_parameters_per_owner
                or count > policy.max_elements_per_owner - n_elements
            ):
                continue
            kept.append((name, param))
            n_elements += count
        if kept:
            selected[owner] = (kept, len(candidates), sum(p.numel() for _, p in candidates))
    return selected


def _cosine(a: Tensor, b: Tensor, na: float, nb: float) -> float | None:
    if na <= 0. or nb <= 0.:
        return None
    value = float(torch.dot(a, b).item()) / (na * nb)
    # Rounding close to +/-1 is harmless; far-out values are not.
    if value < -1.000001 or value > 1.000001 or not isfinite(value):
        raise RuntimeError("RSS_VNEXT_GRADIENT_COURT_COSINE_NUMERICS")
    return max(-1., min(1., value))


def audit_rss_vnext_gradient_interference_v1(
    *,
    named_parameters: Sequence[tuple[str, nn.Parameter]],
    loss_terms: Mapping[str, tuple[Tensor, float]],
    policy: RSSvNextGradientCourtPolicyV1,
) -> dict:
    """Take isolated task gradients on sampled owners without perturbing step.

    loss_terms holds ALREADY admitted and nonempty objective terms. All
    weights must be finite and strictly positive. Zero/absent terms are not
    made up by this court. Retain the graph so the caller's regular
    weighted-sum backward still runs exactly as before.
    """
    policy.validate()
    if policy.every_n_steps == 0:
        raise ValueError("RSS_VNEXT_GRADIENT_COURT_DISABLED")
    if not isinstance(loss_terms, Mapping) or not loss_terms:
        raise ValueError("RSS_VNEXT_GRADIENT_COURT_NO_ADMITTED_LOSSES")
    terms = sorted(loss_terms.items())
    for name, pair in terms:
        if (
            type(name) is not str or not name
            or type(pair) is not tuple or len(pair) != 2
            or not isinstance(pair[0], Tensor)
            or pair[0].numel() != 1 or not pair[0].requires_grad
            or type(pair[1]) not in (int, float)
            or not isfinite(pair[1]) or pair[1] <= 0.
        ):
            raise ValueError("RSS_VNEXT_GRADIENT_COURT_LOSS_DOMAIN")
    all_named = tuple(named_parameters)
    selected = _selected_owners(all_named, policy)
    if not selected:
        raise ValueError("RSS_VNEXT_GRADIENT_COURT_NO_AUDITABLE_PARAMETERS")
    trainable_named = tuple((name, param) for name, param in all_named
                            if param.requires_grad)
    unmapped = tuple((name, param) for name, param in trainable_named
                     if _owner(name) is None)
    selected_parameter_count = sum(
        len(params) for params, _, _ in selected.values()
    )
    selected_elements = sum(
        p.numel() for params, _, _ in selected.values() for _, p in params
    )

    result: dict = {
        "schema": SCHEMA,
        "authority": "OBSERVED_SAMPLED_GRADIENTS_NOT_FULL_MODEL_OR_QUALITY",
        "modifies_gradient": False,
        "uses_task_projection": False,
        "optimizer_step_performed": False,
        "loss_families": [name for name, _ in terms],
        "policy": asdict(policy),
        "all_trainable_parameter_tensors": len(trainable_named),
        "all_trainable_scalar_elements": sum(p.numel() for _, p in trainable_named),
        "sampled_parameter_tensors": selected_parameter_count,
        "sampled_scalar_elements": selected_elements,
        "unmapped_trainable_parameter_tensors": len(unmapped),
        "unmapped_trainable_scalar_elements": sum(p.numel() for _, p in unmapped),
        "unmapped_trainable_parameter_name_examples": [
            name for name, _ in unmapped[:20]
        ],
        "full_model_coverage": (
            selected_parameter_count == len(trainable_named)
            and len(unmapped) == 0
        ),
        "owners": {},
        "global_pairwise_conflict_estimate": None,
    }
    # ONE autograd pass per task across all sampled owner groups. A pass
    # per (task, owner) would unnecessarily replay the same large IRIS
    # graph many times and create prohibitive R&D overhead.
    global_parameters = [
        p for params, _, _ in selected.values() for _, p in params
    ]
    global_gradients: dict[str, list[Tensor]] = {}
    for name, (loss, _) in terms:
        raw = torch.autograd.grad(
            loss, tuple(global_parameters), retain_graph=True,
            create_graph=False, allow_unused=True,
            materialize_grads=False,
        )
        detached = [
            (
                g.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
                if g is not None
                else torch.zeros(p.numel(), dtype=torch.float64)
            )
            for p, g in zip(global_parameters, raw)
        ]
        if any(not bool(torch.isfinite(g).all()) for g in detached):
            raise RuntimeError("RSS_VNEXT_GRADIENT_COURT_NONFINITE_GRADIENT")
        global_gradients[name] = detached

    offset = 0
    for owner, (params, eligible_n, eligible_elements) in selected.items():
        length = len(params)
        by_term: dict[str, Tensor] = {}
        norms: dict[str, float] = {}
        weighted_norms: dict[str, float] = {}
        parameter_grads: dict[str, list[Tensor]] = {}
        for name, (_, weight) in terms:
            per_param = global_gradients[name][offset:offset+length]
            vector = torch.cat(per_param)
            by_term[name] = vector
            parameter_grads[name] = per_param
            norm = float(torch.linalg.vector_norm(vector).item())
            norms[name] = norm
            weighted_norms[name] = norm * float(weight)
        offset += length

        pairs = []
        worst_parameters = []
        for i, (left, _) in enumerate(terms):
            for right, _ in terms[i+1:]:
                cos = _cosine(by_term[left], by_term[right], norms[left], norms[right])
                pairs.append({
                    "left": left, "right": right, "cosine": cos,
                    "negative_interference": cos is not None and cos < -1.e-6,
                })
                if policy.report_individual_parameters:
                    for index, (param_name, _) in enumerate(params):
                        a = parameter_grads[left][index]
                        b = parameter_grads[right][index]
                        param_cos = _cosine(
                            a, b,
                            float(torch.linalg.vector_norm(a).item()),
                            float(torch.linalg.vector_norm(b).item()),
                        )
                        if param_cos is not None and param_cos < -1.e-6:
                            worst_parameters.append({
                                "name": param_name, "left": left,
                                "right": right, "cosine": param_cos,
                            })
        usable = [p for p in pairs if p["cosine"] is not None]
        weighted = sum(
            (by_term[name] * float(weight)
             for name, (_, weight) in terms),
            torch.zeros_like(next(iter(by_term.values()))),
        )
        weighted_total = sum(weighted_norms.values())
        weighted_result = float(torch.linalg.vector_norm(weighted).item())
        cancellation_ratio = (
            weighted_result / weighted_total if weighted_total > 0. else None
        )
        if (
            cancellation_ratio is not None
            and (not isfinite(cancellation_ratio)
                 or cancellation_ratio > 1.000001)
        ):
            raise RuntimeError("RSS_VNEXT_GRADIENT_COURT_CANCELLATION_NUMERICS")
        nonzero = [v for v in weighted_norms.values() if v > 0.]
        # In plain SGD, a proposed update -eta * weighted_sum locally
        # reduces task i iff dot(g_i, weighted_sum) > 0. Negative values
        # are first-order harm signals; do not call them actual AdamW
        # deterioration (adaptive preconditioning/curvature may differ).
        descent_by_family = {}
        for name, _ in terms:
            if norms[name] == 0. or weighted_result == 0.:
                descent_by_family[name] = {
                    "first_order_dot": None,
                    "cosine_with_weighted_sum": None,
                    "adverse_plain_gradient_descent": None,
                }
                continue
            derivative = float(torch.dot(by_term[name], weighted).item())
            cosine_update = _cosine(
                by_term[name], weighted, norms[name], weighted_result,
            )
            descent_by_family[name] = {
                "first_order_dot": derivative,
                "cosine_with_weighted_sum": cosine_update,
                "adverse_plain_gradient_descent": derivative < -1.e-10,
            }
        result["owners"][owner] = {
            "sampled_parameter_names": [name for name, _ in params],
            "sampled_parameter_count": len(params),
            "eligible_parameter_count": eligible_n,
            "sampled_scalar_elements": sum(p.numel() for _, p in params),
            "eligible_scalar_elements": eligible_elements,
            "coverage_is_complete": len(params) == eligible_n,
            "per_family_gradient_norms": norms,
            "weighted_gradient_norms": weighted_norms,
            "pairwise": pairs,
            "pairwise_defined_count": len(usable),
            "pairwise_negative_count": sum(
                1 for p in usable if p["negative_interference"]
            ),
            "worst_pair_cosine": (
                min(p["cosine"] for p in usable) if usable else None
            ),
            "cancellation_ratio": (
                min(1., max(0., cancellation_ratio))
                if cancellation_ratio is not None else None
            ),
            "weighted_dominance_ratio": (
                max(nonzero) / min(nonzero) if len(nonzero) >= 2 else None
            ),
            "first_order_plain_gradient_descent_alignment": descent_by_family,
            "adverse_first_order_family_count": sum(
                int(value["adverse_plain_gradient_descent"])
                for value in descent_by_family.values()
                if value["adverse_plain_gradient_descent"] is not None
            ),
            "worst_sampled_parameters": sorted(
                worst_parameters,
                key=lambda entry: (entry["cosine"], entry["name"]),
            )[:20],
        }
    return result


__all__ = [
    "SCHEMA", "RSSvNextGradientCourtPolicyV1",
    "audit_rss_vnext_gradient_interference_v1",
]


# Exact reachability complements (does not replace) the sampled interference
# estimator. Store scalar observations, not task x parameter gradient banks.
_EXACT_MATERIAL_PREFIXES=(
    ("NATIVE_SURFACE_ENCODER",("tessa.material_domain.surface_in.",
        "tessa.material_domain.surface_graph.")),
    ("NATIVE_ARTICULATION_ENCODER",("tessa.material_domain.joint_in.",
        "tessa.material_domain.joint_graph.","tessa.material_domain.articulation_code.")),
    ("MATERIAL_RECORD_CODEC",("tessa.material_domain.record_codec.",)),
    ("MATERIAL_RECORD_POINTER",("tessa.material_domain.record_pointer.",)),
    ("MATERIAL_RECORD_EXCHANGE",("tessa.material_domain.record_coupler.",)),
    ("MATERIAL_BIND_RELATION",("tessa.material_domain.record_bind_relation.",)),
    ("MATERIAL_SLR",("tessa.material_domain.record_slr.",)),
    ("MATERIAL_CONTROL_RELATION",("tessa.material_domain.record_control_relation.",)),
    ("MATERIAL_OBSERVATION_BRIDGE",("tessa.material_domain.record_pose_bridge.",)),
    ("MATERIAL_EDIT_POLICY",("tessa.material_domain.record_edit_policy.",)),
    ("MATERIAL_FLOW",("tessa.material_domain.flow.",)),
    ("AXIS_FSQ_TOKEN",("axis.skin_embedding.","axis.skin_code_head.")),
    ("MATERIAL_OTHER",("tessa.material_domain.",)),
)


def _exact_owner(name):
    for owner,prefixes in _EXACT_MATERIAL_PREFIXES:
        if name.startswith(prefixes):
            return owner
    return _owner(name) or "UNMAPPED"


def audit_exact_material_gradient_reachability_v1(*,named_parameters,loss_terms,
        total_loss,max_trainable_elements,required_routes=None):
    """All trainable named tensors, each admitted weighted objective once.

    Distinguish disconnected, connected zero, and observed nonzero. Frozen
    parameters are counted separately. No optimizer or .grad mutation, no
    sampled proxy, no automatic weight changes. Resource budget is explicit.
    required_routes maps active term names to nonempty parameter prefixes;
    connected-zero is reported, not asserted to demonstrate learning.
    """
    if (type(max_trainable_elements) is not int or max_trainable_elements<1
            or not isinstance(loss_terms,Mapping) or not loss_terms):
        raise ValueError("MATERIAL_EXACT_GRADIENT_POLICY")
    all_named=tuple(named_parameters)
    if (not all(type(n) is str and isinstance(p,nn.Parameter) for n,p in all_named)
            or len({n for n,_ in all_named})!=len(all_named)
            or len({id(p) for _,p in all_named})!=len(all_named)):
        raise ValueError("MATERIAL_EXACT_GRADIENT_PARAMETER_DOMAIN")
    trainable=tuple((n,p) for n,p in all_named if p.requires_grad)
    elements=sum(p.numel() for _,p in trainable)
    if not trainable or elements>max_trainable_elements:
        raise ValueError("MATERIAL_EXACT_GRADIENT_BUDGET_HOLD")
    terms=tuple(sorted(loss_terms.items()))
    for name,pair in terms:
        if (type(name) is not str or type(pair) is not tuple or len(pair)!=2
                or not isinstance(pair[0],Tensor) or pair[0].numel()!=1
                or not bool(torch.isfinite(pair[0]).all())
                or type(pair[1]) not in (int,float)
                or not isfinite(pair[1]) or pair[1]<=0):
            raise ValueError("MATERIAL_EXACT_GRADIENT_LOSS_DOMAIN")
    if (not isinstance(total_loss,Tensor) or total_loss.numel()!=1
            or not total_loss.requires_grad or not bool(torch.isfinite(total_loss).all())):
        raise ValueError("MATERIAL_EXACT_GRADIENT_TOTAL_DOMAIN")
    expected=sum(v.detach()*w for _,(v,w) in terms)
    if not torch.allclose(expected.to(total_loss),total_loss.detach(),rtol=1e-5,atol=1e-7):
        raise ValueError("MATERIAL_EXACT_GRADIENT_TOTAL_DRIFT")
    if required_routes is None:
        required_routes={}
    if (not isinstance(required_routes,Mapping)
            or any(k not in loss_terms or not isinstance(v,(tuple,list)) or not v
                   or any(type(p) is not str or not p for p in v)
                   for k,v in required_routes.items())):
        raise ValueError("MATERIAL_EXACT_GRADIENT_ROUTE_DOMAIN")
    frozen={}
    for name,p in all_named:
        if not p.requires_grad:
            owner=_exact_owner(name)
            frozen[owner]=frozen.get(owner,0)+1
    report=dict(schema="RSSvNext.ExactMaterialGradientReachability.v1",
        authority="OBSERVED_FULL_TRAINABLE_TENSOR_REACHABILITY_NOT_LEARNING_QUALITY",
        full_trainable_tensor_coverage=True,trainable_tensors=len(trainable),
        trainable_elements=elements,frozen_tensor_counts=frozen,
        optimizer_step_performed=False,modifies_gradient=False,
        terms={},route_failures=[])
    params=tuple(p for _,p in trainable)
    for name,(loss,weight) in terms:
        raw=(torch.autograd.grad(loss,params,retain_graph=True,create_graph=False,
             allow_unused=True,materialize_grads=False) if loss.requires_grad
             else (None,)*len(params))
        rows={}
        for (key,p),g in zip(trainable,raw):
            if g is None:
                state,norm="DISCONNECTED",None
            else:
                if not bool(torch.isfinite(g).all()):
                    raise RuntimeError("MATERIAL_EXACT_GRADIENT_NONFINITE:"+name+":"+key)
                norm=float(torch.linalg.vector_norm(g.detach().double()).item())
                state="NONZERO" if norm>0 else "CONNECTED_ZERO"
            rows[key]=dict(owner=_exact_owner(key),state=state,norm=norm,
                           elements=p.numel())
        owners={}
        for key,row in rows.items():
            o=owners.setdefault(row["owner"],dict(disconnected=0,connected_zero=0,
                        nonzero=0,weighted_norm_squared=0.))
            o[row["state"].lower()]+=1
            if row["norm"] is not None:
                o["weighted_norm_squared"]+=(weight*row["norm"])**2
        for o in owners.values():
            o["weighted_norm"]=o.pop("weighted_norm_squared")**.5
        report["terms"][name]=dict(value=float(loss.detach()),weight=weight,
            detached=not loss.requires_grad,owners=owners,parameters=rows)
        for prefix in required_routes.get(name,()):
            hits=[r for k,r in rows.items() if k.startswith(prefix)]
            if not hits or all(r["state"]=="DISCONNECTED" for r in hits):
                report["route_failures"].append(dict(term=name,prefix=prefix,
                    reason="NO_TRAINABLE_PARAMETER" if not hits else "DISCONNECTED"))
        del raw
    report["required_routes_connected"]=not report["route_failures"]
    return report


__all__.append("audit_exact_material_gradient_reachability_v1")
