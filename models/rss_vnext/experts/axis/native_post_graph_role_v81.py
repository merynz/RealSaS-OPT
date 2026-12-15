"""V81 positive-only role readout on the selected graph-first AXIS rows.

Role scores are proposals, never graph inputs or qualified role assignments.
Current native AE targets are privileged reviewed positive roles only. Unknown
rows have no role objective, including no null-class/absence supervision.
"""
import torch
from torch import nn
from torch.nn import functional as F

POLICY_V81="V81_POST_GRAPH_POSITIVE_DIRECT_DAMPED_V1"
ROLE_LOGIT_TARGET=4.
ROLE_HEAD="axis.pointer_b_head"


def _head_domain(head,rows,role_count):
    if (type(head) is not nn.Linear or head.bias is None or rows.ndim!=2
            or rows.shape[1]!=head.in_features or not len(rows)
            or type(role_count) is not int or not 0<role_count<head.out_features
            or any(t.dtype!=torch.float32 or t.device!=head.weight.device
                   or not bool(torch.isfinite(t).all()) for t in (rows,head.weight,head.bias))):
        raise ValueError("V81_POST_GRAPH_ROLE_DOMAIN")


def native_post_graph_role_fit_v81(head,rows,role_ids,role_count):
    """Same live graph hidden; direct V81 target is on reviewed positive rows.

    Return a head-only CE diagnostic/gradient connection, plus detached full
    output-width 4*onehot target for the damped direct update. A missing
    positive review has no loss and no gradient or optimizer update.
    """
    _head_domain(head,rows,role_count)
    if (role_ids.shape!=(len(rows),) or role_ids.dtype!=torch.long or role_ids.device!=rows.device
            or bool(((role_ids< -1)|(role_ids>=role_count)).any())):
        raise ValueError("V81_POST_GRAPH_ROLE_TARGET_DOMAIN")
    known=role_ids>=0
    if not bool(known.any()):
        return None,None
    labels=role_ids[known]+1
    if len(labels.unique())!=len(labels):
        raise ValueError("V81_POST_GRAPH_ROLE_DUPLICATE_REVIEW")
    h=rows.detach()[known]
    targets=ROLE_LOGIT_TARGET*F.one_hot(labels,head.out_features).float()
    # CE here is only a connected head-level diagnostic. The actual gradient
    # is replaced with the direct autograd half-SSE/SVD direction by V77/V81.
    loss=F.cross_entropy(head(h),labels)
    return loss,(h,targets)


@torch.no_grad()
def native_post_graph_role_proposals_v81(head,rows,order,role_count):
    """Score all generated rows; expose both native and execution addresses.

    No role is assigned to a JOINT token, no role uniqueness constraint, no
    threshold claimed calibrated; duplicate/tied winners are legal proposals.
    """
    _head_domain(head,rows,role_count)
    if (type(order) is not tuple or len(order)!=len(rows)
            or any(type(i) is not int for i in order) or sorted(order)!=list(range(len(rows)))):
        raise ValueError("V81_POST_GRAPH_ROLE_ADDRESS_ORDER")
    logits=head(rows).float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("V81_POST_GRAPH_ROLE_LOGIT_NONFINITE")
    scores=logits[:,1:role_count+1]
    # Ties have no unique candidate; return every tied winner instead of a
    # source-order-dependent arbitrary argmax. Native->execution is explicit.
    winner=scores==scores.amax(0,keepdim=True)
    indices=torch.as_tensor(order,device=rows.device,dtype=torch.long)
    return dict(native_role_scores=scores,execution_role_scores=scores[indices],
                native_role_winner_mask=winner,execution_role_winner_mask=winner[indices],
                native_order=order,authority="UNQUALIFIED_POST_GRAPH_ROLE_PROPOSALS_V81",
                semantic_absence_qualified=False,role_assignment_qualified=False,
                source_role_input=False,graph_feedback=False)
