"""Research candidate: variable-length autoregressive geometry leaf proposals.
Consumes the same H-derived tokens, not source IDs or GT cardinality at inference.
No production checkpoint/Compiler ABI promotion is made by this module.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

STOP, OPEN, CLOSED = 0, 1, 2

class ComponentSequenceCandidateV2(nn.Module):
    def __init__(self, width, *, context_only=False):
        super().__init__()
        if type(width) is not int or width < 8 or type(context_only) is not bool:
            raise ValueError("COMPONENT_SEQUENCE_WIDTH")
        self.width = width
        self.context = nn.Linear(width, width)
        self.recurrent = nn.GRUCell(2 * width, width)
        self.query = nn.Linear(width, width)
        self.slot = nn.Linear(width, width)
        self.kind = nn.Linear(width, 3)
        self.start = nn.Parameter(torch.zeros(width))
        self.udf = None if context_only else nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width,1))
        self.sdf = None if context_only else nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width,1))
        self.domain_relation = None if context_only else nn.Sequential(nn.Linear(2 * width,width),nn.GELU(),nn.Linear(width,1))

    def initial(self, h):
        if h.ndim != 3 or h.shape[0] != 1 or not h.shape[1] or h.shape[-1] != self.width or not torch.isfinite(h).all():
            raise ValueError("COMPONENT_SEQUENCE_SHARED_H")
        return self.context(h.mean(1)), self.start[None].to(h)

    def step(self, h, state, previous):
        weight = (h * self.query(state)[:,None]).sum(-1).softmax(-1)
        context = (h * weight[:,:,None]).sum(1)
        state = self.recurrent(torch.cat((previous,context),-1),state)
        slot = self.slot(state)
        return state, slot, self.kind(slot)

    def query_leaf(self, point_h, slot, *, signed=False, chunk=1024):
        if point_h.ndim != 3 or point_h.shape[0] != 1 or point_h.shape[-1] != self.width or not point_h.shape[1] or type(chunk) is not int or chunk < 1:
            raise ValueError("COMPONENT_SEQUENCE_POINT_H")
        head = self.sdf if signed else self.udf
        if head is None:
            raise ValueError("COMPONENT_SEQUENCE_CONTEXT_ONLY_DECODER")
        pieces = []
        for p in point_h.split(chunk, dim=1):
            y = head(torch.cat((p,slot[:,None].expand_as(p)),dim=-1)).squeeze(-1)
            pieces.append(y if signed else F.softplus(y))
        return torch.cat(pieces,dim=1)

    def domain_pair_logits(self,a,b):
        if self.domain_relation is None:
            raise ValueError("COMPONENT_SEQUENCE_CONTEXT_ONLY_RELATION")
        # Symmetric, unrelated to semantic or mechanical membership.
        return self.domain_relation(torch.cat(((a-b).abs(),a*b),dim=-1)).squeeze(-1)

    def unroll(self, h, steps):
        if type(steps) is not int or steps < 1:
            raise ValueError("COMPONENT_SEQUENCE_STEPS")
        state, prev = self.initial(h)
        slots, logits = [], []
        for _ in range(steps):
            state, prev, kind = self.step(h,state,prev)
            slots.append(prev)
            logits.append(kind)
        return torch.stack(slots,1),torch.stack(logits,1)

    @torch.no_grad()
    def propose(self, h, *, step_budget, confidence=.75, margin=.2):
        if type(step_budget) is not int or step_budget < 1 or not .5 < confidence <= 1 or not 0 <= margin < 1:
            raise ValueError("COMPONENT_SEQUENCE_BUDGET")
        state, prev = self.initial(h)
        slots, kinds = [], []
        for _ in range(step_budget):
            state, prev, logits = self.step(h,state,prev)
            values, ids = logits.softmax(-1)[0].topk(2)
            if values[0] < confidence or values[0]-values[1] < margin:
                raise ValueError("COMPONENT_SEQUENCE_UNCERTAIN_ABSTAIN")
            kind = int(ids[0])
            if kind == STOP:
                if not slots:
                    raise ValueError("COMPONENT_SEQUENCE_EMPTY_ABSTAIN")
                return torch.stack(slots,1), tuple(kinds)
            slots.append(prev)
            kinds.append(kind)
        raise ValueError("COMPONENT_SEQUENCE_BUDGET_EXHAUSTED_ABSTAIN")

    @torch.no_grad()
    def propose_contexts(self,h,*,step_budget,confidence=.75,margin=.2):
        """Independent existence decision; ambiguous domain retains context.

        Returns kinds in the sequence namespace (OPEN=1,CLOSED=2,
        UNKNOWN=-1). A known existing scope may have unknown geometry kind;
        this is not a STOP, nor permission to extract an open sheet.
        """
        if type(step_budget) is not int or step_budget<1 or not .5<confidence<=1 or not 0<=margin<1:
            raise ValueError("COMPONENT_SEQUENCE_BUDGET")
        state,prev=self.initial(h)
        slots,kinds=[],[]
        for _ in range(step_budget):
            state,prev,logits=self.step(h,state,prev)
            p=logits.float().softmax(-1)[0]
            exist=p[1:].sum()
            if max(float(exist),float(p[0]))<confidence or abs(float(exist-p[0]))<margin:
                raise ValueError("COMPONENT_SEQUENCE_EXISTENCE_UNCERTAIN_ABSTAIN")
            if p[0]>exist:
                if not slots:
                    raise ValueError("COMPONENT_SEQUENCE_EMPTY_ABSTAIN")
                return torch.stack(slots,1),tuple(kinds)
            conditional=logits[0,1:].float().softmax(-1)
            values,ids=conditional.topk(2)
            kind=int(ids[0])+1 if values[0]>=confidence and values[0]-values[1]>=margin else -1
            slots.append(prev);kinds.append(kind)
        raise ValueError("COMPONENT_SEQUENCE_BUDGET_EXHAUSTED_ABSTAIN")


def stop_loss(logits, kinds, *, complete_inventory):
    """STOP is supervised only on independently complete, ordered inventory.
    Ordering and field matching are a separate source-only loss contract.
    Partial inventory cannot teach absence or sequence termination.
    """
    if complete_inventory is not True:
        raise ValueError("COMPONENT_SEQUENCE_COMPLETE_INVENTORY_REQUIRED")
    if kinds.ndim != 1 or not len(kinds) or kinds.dtype != torch.long or not ((kinds==OPEN)|(kinds==CLOSED)).all() or logits.shape != (1,len(kinds)+1,3):
        raise ValueError("COMPONENT_SEQUENCE_TARGET")
    target = torch.cat((kinds,kinds.new_tensor([STOP])))
    return F.cross_entropy(logits[0],target)
