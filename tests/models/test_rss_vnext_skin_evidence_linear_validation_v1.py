"""Regression of the linear-time dense skin evidence validator."""
import copy
import math
import pytest
from compiler.realsas_compiler_core.rss_vnext_inference_evidence_v1 import _dynamic
from compiler.realsas_compiler_core.types import QualificationError


def fixture(n=16,j=495):
    weights=[[1./j]*j for _ in range(n)]
    hard=[[1./8]*8+[0.]*(j-8) for _ in range(n)]
    errors=[abs(a-b) for u,v in zip(weights,hard) for a,b in zip(u,v)]
    return dict(vertices=[[0.,0.,0.] for _ in range(n)],
        weights=weights,displacement=[[0.,0.,0.] for _ in range(n)],
        readiness_logits=[[0.]*4 for _ in range(n)],
        authority="UNQUALIFIED_DYNAMIC_MESH_PROPOSAL",discrete_skin_weights=hard,
        skin_joint_hidden_states=[[0.]*32 for _ in range(j)],
        soft_to_discrete_max_abs_difference=max(errors),
        soft_to_discrete_mean_abs_difference=math.fsum(errors)/len(errors),
        soft_to_discrete_parity_qualified=False)


def test_dense_495_joint_evidence_remains_accepted():
    _dynamic(fixture(),16)


@pytest.mark.parametrize("case,error",[
    ("negative","SKIN_SIMPLEX"),("sum","SKIN_SIMPLEX"),("nan","SKIN_SHAPE"),
    ("hard","DISCRETE_SKIN_AUTHORITY_OR_SIMPLEX"),
    ("metric","PARITY_METRIC_DRIFT"),("authority","DISCRETE_SKIN_AUTHORITY_OR_SIMPLEX"),
    ("ragged","JOINT_ORDER_DRIFT"),
])
def test_linear_validation_preserves_rejection(case,error):
    d=fixture()
    if case=="negative":
        d["weights"][0][0]=-.1
    elif case=="sum":
        d["weights"][0][0]=.9
    elif case=="nan":
        d["weights"][0][0]=float("nan")
    elif case=="hard":
        d["discrete_skin_weights"][0][0]=2.
    elif case=="metric":
        d["soft_to_discrete_mean_abs_difference"]=.9
    elif case=="authority":
        d["soft_to_discrete_parity_qualified"]=True
    elif case=="ragged":
        d["weights"][0].pop()
    with pytest.raises(QualificationError,match=error):
        _dynamic(d,16)
