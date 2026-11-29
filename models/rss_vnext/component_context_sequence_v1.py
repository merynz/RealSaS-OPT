from __future__ import annotations

"""Variable geometric context count, separate from semantic region slots.

This is an opt-in operator, not the production scene/extraction ABI.
Reuse the existing independent signed/UDF head. Geometry kind uncertainty
is NOT absence. A resource budget is not a learned maximum cardinality.
"""
from dataclasses import dataclass
import torch
from torch import Tensor,nn
from torch.nn import functional as F
from .component_conditioned_udf_v1 import (
    RSSvNextComponentConditionedUDFV1, KIND_CLOSED,KIND_OPEN,KIND_UNKNOWN,
)

STOP=0
EMIT=1


@dataclass(frozen=True)
class ComponentContextProposalV1:
    contexts:Tensor
    kinds:tuple[int,...]
    # This records proposal termination, not qualified geometry.
    stopped:bool


class ComponentContextSequenceV1(nn.Module):
    """Same H-derived tokens; no GT count, native ID or source feature input.

    The training unroll length only selects a loss evaluation horizon.
    Existence is a distinct head. Signed/UDF and topology kind remain
    owned by RSSvNextComponentConditionedUDFV1, not a duplicate decoder.
    """
    def __init__(self,width:int):
        super().__init__()
        if type(width) is not int or width<8:
            raise ValueError("COMPONENT_CONTEXT_WIDTH")
        self.width=width
        self.initial_state=nn.Linear(width,width)
        self.query=nn.Linear(width,width)
        self.recurrent=nn.GRUCell(2*width,width)
        self.context=nn.Linear(width,width)
        self.existence=nn.Linear(width,2)
        self.start=nn.Parameter(torch.zeros(width))

    def initial(self,h):
        if (h.ndim!=3 or h.shape[0]!=1 or h.shape[-1]!=self.width
            or not h.shape[1] or not bool(torch.isfinite(h).all())):
            raise ValueError("COMPONENT_CONTEXT_SHARED_H")
        return self.initial_state(h.mean(1)),self.start[None].to(h)

    def step(self,h,state,previous):
        attention=(h*self.query(state)[:,None]).sum(-1).float().softmax(-1).to(h.dtype)
        attended=(h*attention[:,:,None]).sum(1)
        state=self.recurrent(torch.cat((previous,attended),-1),state)
        context=self.context(state)
        return state,context,self.existence(context)

    def unroll(self,h,*,steps:int,step_budget:int):
        if (type(steps) is not int or type(step_budget) is not int
            or not 1<=steps<=step_budget):
            raise ValueError("COMPONENT_CONTEXT_TRAIN_RESOURCE_HOLD")
        state,previous=self.initial(h)
        contexts=[];logits=[]
        for _ in range(steps):
            state,previous,exists=self.step(h,state,previous)
            contexts.append(previous);logits.append(exists)
        return torch.stack(contexts,1),torch.stack(logits,1)

    @torch.no_grad()
    def propose(self,h,*,field_head:RSSvNextComponentConditionedUDFV1,
                step_budget:int,confidence:float=.75,margin:float=.2):
        if (type(step_budget) is not int or step_budget<1
            or not .5<confidence<=1 or not 0<=margin<1
            or not isinstance(field_head,RSSvNextComponentConditionedUDFV1)
            or field_head.width!=self.width):
            raise ValueError("COMPONENT_CONTEXT_PROPOSAL_POLICY")
        if self.training or field_head.training:
            raise ValueError("COMPONENT_CONTEXT_PROPOSAL_EVAL_REQUIRED")
        state,previous=self.initial(h)
        contexts=[];kinds=[]
        for _ in range(step_budget):
            state,previous,exists=self.step(h,state,previous)
            p=exists.float().softmax(-1)[0]
            value,index=p.max(0)
            if not bool(torch.isfinite(p).all()) or value<confidence or (2*value-1)<margin:
                raise ValueError("COMPONENT_CONTEXT_EXISTENCE_UNCERTAIN_ABSTAIN")
            if int(index)==STOP:
                if not contexts:
                    raise ValueError("COMPONENT_CONTEXT_EMPTY_ABSTAIN")
                return ComponentContextProposalV1(torch.stack(contexts,1),tuple(kinds),True)
            # UNKNOWN topology does not turn an existing component into STOP.
            prob=field_head.topology_kind_logits(previous[:,None]).float().softmax(-1)[0,0]
            if not bool(torch.isfinite(prob).all()):
                raise ValueError("COMPONENT_CONTEXT_KIND_NONFINITE")
            top,ids=prob.topk(2)
            kind=int(ids[0]) if top[0]>=confidence and top[0]-top[1]>=margin else KIND_UNKNOWN
            contexts.append(previous);kinds.append(kind)
        # Never return the truncated prefix as a complete proposal.
        raise ValueError("COMPONENT_CONTEXT_BUDGET_EXHAUSTED_ABSTAIN")


def context_existence_loss_v1(logits:Tensor,*,qualified_count:int,complete_inventory:bool):
    """Only independently complete existence inventory can teach STOP.

    Partial inventory has positive exposure only, not an inferred count.
    This operator does not grant qualification; callers must bind receipts.
    """
    if (type(qualified_count) is not int or qualified_count<1
        or type(complete_inventory) is not bool
        or logits.shape!=(1,qualified_count+int(complete_inventory),2)
        or not bool(torch.isfinite(logits).all())):
        raise ValueError("COMPONENT_CONTEXT_EXISTENCE_TARGET")
    target=torch.full((qualified_count+int(complete_inventory),),EMIT,
                      dtype=torch.long,device=logits.device)
    if complete_inventory:
        target[-1]=STOP
    return F.cross_entropy(logits[0],target)


def query_component_context_field_v1(field_head,point_h,contexts,*,index,signed=False):
    """Evaluate one geometric context using the same existing field weights.

    Passing the single context avoids the legacy all-slot capacity guard;
    no change to semantic membership or AXIS region memory.
    """
    if (not isinstance(field_head,RSSvNextComponentConditionedUDFV1)
        or contexts.ndim!=3 or contexts.shape[0]!=1
        or type(index) is not int or not 0<=index<contexts.shape[1]
        or type(signed) is not bool):
        raise ValueError("COMPONENT_CONTEXT_FIELD_ADDRESS")
    context=contexts[:,index:index+1]
    query=field_head.query_signed_slot if signed else field_head.query_slot
    return query(point_h,context,slot_index=0)
