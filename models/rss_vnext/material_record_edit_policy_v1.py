from __future__ import annotations

"""Bounded counterfactual action policy for the shared material edit executor.

A decision compares complete realized alternatives, not native face labels.
The evaluator must rerun mechanics for each alternative. This module does not
qualify the evaluator, candidate search, controls, or source observations.
"""
from dataclasses import dataclass
from collections.abc import Callable, Mapping
import math

import torch
from torch import Tensor, nn

from .material_record_edit_v1 import MaterialEditPlanV1, MaterialEditSurfaceV1

KINDS = ('KEEP', 'SPLIT', 'DELETE', 'ADD', 'EDIT')


@dataclass(frozen=True)
class MaterialEditChoiceV1:
    kind: str
    plan: MaterialEditPlanV1 = MaterialEditPlanV1()
    add_faces: tuple[int, ...] = ()
    edit_vertices: tuple[int, ...] = ()

    def validate(self, n):
        if self.kind not in KINDS or type(self.plan) is not MaterialEditPlanV1:
            raise ValueError('MATERIAL_EDIT_CHOICE_DOMAIN')
        if any(type(x) is not tuple for x in (self.plan.splits, self.plan.delete_faces,
                self.plan.add_records, self.add_faces, self.edit_vertices)):
            raise ValueError('MATERIAL_EDIT_CHOICE_DOMAIN')
        flags = (bool(self.plan.splits), bool(self.plan.delete_faces),
                 bool(self.plan.add_records or self.add_faces), bool(self.edit_vertices))
        if flags != tuple(self.kind == k for k in KINDS[1:]):
            raise ValueError('MATERIAL_EDIT_CHOICE_KIND_DRIFT')
        if self.kind == 'ADD' and not self.add_faces:
            raise ValueError('MATERIAL_EDIT_CHOICE_EMPTY_ADD')
        if (any(type(i) is not int or not 0 <= i < n for i in self.edit_vertices)
                or len(set(self.edit_vertices)) != len(self.edit_vertices)):
            raise ValueError('MATERIAL_EDIT_CHOICE_VERTEX_DOMAIN')


@dataclass(frozen=True)
class MaterialEditOutcomeV1:
    # None denotes an unqualified outcome, never a zero or adverse cost.
    terms: Mapping[str, Tensor | None]


@dataclass(frozen=True)
class MaterialEditDecisionV1:
    logits: Tensor
    probabilities: Tensor
    costs: Tensor
    loss: Tensor
    expected_cost: Tensor
    selected_index: int
    surfaces: tuple[MaterialEditSurfaceV1, ...]


def counterfactual_expected_cost_v1(logits: Tensor, costs: Tensor):
    if (logits.ndim != 1 or logits.shape != costs.shape or len(logits) < 2
            or logits.device != costs.device or not logits.is_floating_point()
            or not costs.is_floating_point() or not bool(torch.isfinite(logits).all() and torch.isfinite(costs).all())):
        raise ValueError('MATERIAL_EDIT_COUNTERFACTUAL_DOMAIN')
    p = logits.softmax(0)
    policy = (p * costs.detach()).sum()
    continuous = (p.detach() * costs).sum()
    # Exactly the expectation derivative, with explicit ownership. Discrete
    # realization is never differentiated; continuous outcomes retain gradients.
    return p, policy + (continuous - continuous.detach()), policy.detach()


class MaterialEditPolicyV1(nn.Module):
    def __init__(self, width: int, heads: int, *, context_layers=0):
        super().__init__()
        if type(context_layers) is not int or not 0<=context_layers<=16:
            raise ValueError("MATERIAL_EDIT_CONTEXT_CAPACITY")
        self.width = width
        self.kind = nn.Embedding(len(KINDS), width)
        self.query = nn.Linear(2*width+3, width)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.score = (nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),nn.GELU(),
                                    nn.Linear(4*width,width),nn.GELU(),nn.Linear(width,1))
                      if context_layers else nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)))
        self.delta = (nn.Sequential(nn.Linear(2*width,4*width),nn.GELU(),
                                    nn.Linear(4*width,width),nn.GELU(),nn.Linear(width,3))
                      if context_layers else nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 3)))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        from .material_observation_context_v8 import ObservationReadBlockV8
        self.action_context=nn.ModuleList(ObservationReadBlockV8(width,heads) for _ in range(context_layers))
        self.delta_context=nn.ModuleList(ObservationReadBlockV8(width,heads) for _ in range(context_layers))
        # Preserve distribution information on live indexed regions. Legacy
        # zero-context checkpoints retain their original parameter ABI.
        self.region_shape=nn.Linear(2*width,width,bias=False) if context_layers else None

    def summarize_region(self, rows):
        """Permutation-invariant local mean plus centered spread and range.

        Rows are existing live material addresses, not matched source points.
        Accept [K,W] or [B,K,W]. Never silently reduce an empty region.
        """
        if rows.ndim not in (2,3) or rows.shape[-1]!=self.width or rows.shape[-2]<1:
            raise ValueError('MATERIAL_EDIT_REGION_DOMAIN')
        mean=rows.mean(-2)
        if self.region_shape is None:return mean
        centered=rows-mean.unsqueeze(-2)
        spread=(centered.float().square().mean(-2)+1e-12).sqrt().to(rows)
        extent=rows.amax(-2)-rows.amin(-2)
        return mean+self.region_shape(torch.cat((spread,extent),-1))

    def score_queries(self, q, memory):
        """One actual observation-context owner for ranking, rollout and alternatives."""
        from .material_component_bank_v1 import axis_full_bank_attention_v1
        q=q+axis_full_bank_attention_v1(self.read,q,memory)
        for block in self.action_context:q=block(q,memory)
        return self.score(q)[...,0]

    def _check(self, choices, features, memory, max_choices, max_delta):
        if (type(max_choices) is not int or max_choices < 2 or type(choices) is not tuple
                or not 2 <= len(choices) <= max_choices or any(type(c) is not MaterialEditChoiceV1 for c in choices)
                or choices[0].kind != 'KEEP' or any(c.kind == 'KEEP' for c in choices[1:])
                or any(c in choices[:i] for i,c in enumerate(choices))):
            raise ValueError('MATERIAL_EDIT_CHOICE_BUDGET_OR_DOMAIN')
        if (features.ndim != 2 or features.shape[-1] != self.width or not len(features)
                or memory.ndim != 3 or memory.shape[0] != 1 or memory.shape[-1] != self.width
                or not memory.shape[1] or features.device != memory.device or features.dtype != memory.dtype
                or not bool(torch.isfinite(features).all() and torch.isfinite(memory).all())
                or type(max_delta) not in (int,float) or not math.isfinite(max_delta) or max_delta <= 0):
            raise ValueError('MATERIAL_EDIT_POLICY_CONTEXT_DOMAIN')
        for c in choices: c.validate(len(features))

    def _displacement(self, choice, features, memory, max_delta):
        if choice.kind != 'EDIT': return None
        ids = torch.tensor(choice.edit_vertices, device=features.device, dtype=torch.long)
        if len(self.delta_context):
            # One full observation read per selected vertex, not a global mean.
            h=features[ids][None]
            for block in self.delta_context:
                h=block(h,memory)
            condition=h[0]
        else:
            condition=memory.mean(1).expand(len(ids),-1)
        d = self.delta(torch.cat((features[ids],condition), -1)).tanh()*max_delta
        return features.new_zeros((len(features),3)).index_copy(0,ids,d)

    def alternatives(self, *, choices: tuple[MaterialEditChoiceV1,...], features: Tensor, faces: Tensor,
            memory: Tensor, realize: Callable, max_choices: int, max_delta: float):
        self._check(choices,features,memory,max_choices,max_delta)
        if (faces.ndim != 2 or faces.shape[-1]!=3 or faces.dtype!=torch.long or not len(faces)
                or faces.device!=features.device or bool(((faces<0)|(faces>=len(features))).any())):
            raise ValueError('MATERIAL_EDIT_POLICY_FACE_DOMAIN')
        surfaces=[]; queries=[]
        global_h=self.summarize_region(features)
        for c in choices:
            # Same base actor, latent and observation for every alternative.
            # The realizer must execute the existing material edit owner.
            s=realize(c,self._displacement(c,features,memory,max_delta))
            if type(s) is not MaterialEditSurfaceV1 or s.bank.features.shape[-1]!=self.width:
                raise ValueError('MATERIAL_EDIT_POLICY_REALIZATION_DOMAIN')
            if c.kind=='KEEP':
                if not torch.equal(s.retained_faces,faces) or len(s.bank.xyz)!=len(features):
                    raise ValueError('MATERIAL_EDIT_POLICY_KEEP_DRIFT')
                h=global_h
            elif c.kind=='DELETE':
                h=self.summarize_region(features[faces[list(c.plan.delete_faces)]].reshape(-1,self.width))
            elif c.kind=='SPLIT':
                h=self.summarize_region(s.bank.features[s.vertex_lineage[:,0]==1])
            elif c.kind=='ADD':
                h=self.summarize_region(s.bank.features[s.retained_faces[s.face_lineage[:,0]==1]].reshape(-1,self.width))
            else:
                h=self.summarize_region(s.bank.features[list(c.edit_vertices)])
            stats=features.new_tensor([math.log1p(abs(len(s.bank.xyz)-len(features))),
                math.log1p(abs(len(s.retained_faces)-len(faces))),math.log1p(len(c.edit_vertices))])
            q=self.query(torch.cat((h,global_h,stats)))+self.kind.weight[KINDS.index(c.kind)]
            surfaces.append(s);queries.append(q)
        q=torch.stack(queries)[None]
        logits=self.score_queries(q,memory)[0]
        if not bool(torch.isfinite(logits).all()): raise ValueError('MATERIAL_EDIT_POLICY_NONFINITE')
        return logits,tuple(surfaces)

    def objective(self, *, evaluate: Callable, cost_weights: Mapping[str,float], **kwargs):
        if (not isinstance(cost_weights,Mapping) or not cost_weights
                or any(type(k) is not str or not k or type(v) not in (int,float)
                       or not math.isfinite(v) or v<=0 for k,v in cost_weights.items())):
            raise ValueError('MATERIAL_EDIT_COST_WEIGHT_DOMAIN')
        logits,surfaces=self.alternatives(**kwargs)
        costs=[]
        for s in surfaces:
            # Re-evaluate every realized topology; never reuse KEEP mechanics.
            o=evaluate(s)
            if type(o) is not MaterialEditOutcomeV1 or set(o.terms)!=set(cost_weights):
                raise ValueError('MATERIAL_EDIT_OUTCOME_SUPPORT_HOLD')
            terms=[]
            for k,w in cost_weights.items():
                v=o.terms[k]
                if (not isinstance(v,Tensor) or v.ndim!=0 or v.device!=logits.device
                        or not v.is_floating_point() or not bool(torch.isfinite(v)) or bool(v<0)):
                    raise ValueError('MATERIAL_EDIT_OUTCOME_UNQUALIFIED_HOLD:'+k)
                terms.append(v*w)
            costs.append(torch.stack(terms).sum())
        costs=torch.stack(costs)
        p,loss,expected=counterfactual_expected_cost_v1(logits,costs)
        return MaterialEditDecisionV1(logits,p,costs,loss,expected,int(logits.detach().argmax()),surfaces)
