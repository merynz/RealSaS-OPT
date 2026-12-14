"""Measured sampled native TRS relations; never legal DOF or contact labels."""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_record_v1 import NativeTRSRecordV1

SCHEMA = "BUSTED.NativeTRSObservedRelationCandidate.v1"


def _need(ok, why):
    if not ok:
        raise ValueError("FACTORY_NATIVE_TRS_OBSERVED_" + why)


def _rotation6d(x):
    a,b=x.split(3,-1)
    u=torch.nn.functional.normalize(a,dim=-1)
    v=torch.nn.functional.normalize(b-(u*b).sum(-1,keepdim=True)*u,dim=-1)
    return torch.stack((u,v,torch.cross(u,v,dim=-1)),-1)


@torch.no_grad()
def measure_native_trs_observed_relations_v1(record, *, review, expected_review_sha256):
    """Replay exact retained action addresses; compare against selected state.

    Review is external candidate-only evidence with named source node pairs,
    not a semantic or constraint receipt. A relative translation is expressed
    in the anchor's local chart; do not interpret as world/contact distance.
    Source default is retained for audit, excluded from authored statistics
    when it is not the selected reference. Same-action is tautological.
    """
    _need(type(record) is NativeTRSRecordV1, "RECORD_TYPE")
    fields={"schema","binder_sha256","source_candidate_sha256","pairs","teacher_admission"}
    _need(type(review) is dict and set(review)==fields and review["schema"]==SCHEMA
          and review["teacher_admission"] is False and digest_json(review)==expected_review_sha256
          and review["binder_sha256"]==record.candidate_sha256
          and review["source_candidate_sha256"]==record.source_candidate_sha256, "REVIEW_PIN")
    a=record.arrays
    _need(all(array_digest_v1(v)==record.array_hashes[k] for k,v in a.items()),"ARRAY_PIN")
    index={node:k for k,node in enumerate(record.node_ids)}
    pairs=review["pairs"]
    _need(type(pairs) is list and len(pairs)<=4096, "PAIR_DOMAIN")
    seen=set()
    for row in pairs:
        _need(type(row) is dict and set(row)=={"group","anchor","object_node","anchor_node"}
              and all(type(row[k]) is str and row[k].strip() for k in ("group","anchor"))
              and all(type(row[k]) is int and row[k] in index for k in ("object_node","anchor_node"))
              and (row["group"],row["anchor"]) not in seen,"PAIR_DOMAIN")
        seen.add((row["group"],row["anchor"]))
    t,r,s=(torch.from_numpy(a[k].copy()) for k in ("translation","rotation6d","logscale"))
    w=native_local_trs_worlds_v1(record.parents,t,r,s)
    ri=record.reference_state_index
    authored=[ri]+[record.state_ids.index(k) for k in record.motion_state_ids]
    authored=sorted(set(authored))
    R=_rotation6d(r)
    relative=R[ri].transpose(-1,-2)@R
    skew=torch.stack((relative[...,2,1]-relative[...,1,2],
                      relative[...,0,2]-relative[...,2,0],
                      relative[...,1,0]-relative[...,0,1]),-1)
    ang=torch.atan2(skew.norm(dim=-1)*.5,
        (relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5)
    _need(bool(torch.isfinite(ang).all()),"ROTATION")
    td=(t-t[ri]).abs();sd=(s-s[ri]).abs()
    node_observations=[]
    for k,node in enumerate(record.node_ids):
        node_observations.append(dict(source_node=node,axis_index=k,
            sampled_translation_absmax=td[authored,k].amax(0).tolist(),
            sampled_rotation_angle_max_rad=float(ang[authored,k].max()),
            sampled_logscale_absmax=sd[authored,k].amax(0).tolist(),
            legal_dof_qualified=False))
    relations=[]
    for row in pairs:
        x,y=(index[row[k]] for k in ("object_node","anchor_node"))
        rel=torch.linalg.solve(w[:,y],w[:,x])
        delta=rel-rel[ri]
        lin=delta[:,:3,:3].flatten(1).norm(dim=-1)
        trans=delta[:,:3,3].norm(dim=-1)
        world_gap=(w[:,x,:3,3]-w[:,y,:3,3]).norm(dim=-1)
        _need(bool(torch.isfinite(rel).all()),"RELATIVE_MATRIX")
        relations.append(dict(**row,same_action=x==y,
            authored_max_linear_frobenius=float(lin[authored].max()),
            authored_max_local_translation_l2=float(trans[authored].max()),
            all_states_max_linear_frobenius=float(lin.max()),
            all_states_max_local_translation_l2=float(trans.max()),
            default_linear_frobenius=float(lin[0]),
            default_local_translation_l2=float(trans[0]),
            authored_world_pivot_gap_min=float(world_gap[authored].min()),
            authored_world_pivot_gap_max=float(world_gap[authored].max()),
            reference_relative_matrix=rel[ri].tolist(),
            contact_qualified=False,attachment_qualified=False))
    return dict(schema=SCHEMA,binder_sha256=record.candidate_sha256,
        review_sha256=expected_review_sha256,reference_state_id=record.reference_state_id,
        authored_evidence_state_ids=[record.state_ids[k] for k in authored],
        observed_nodes=node_observations,relations=relations,
        legal_dof_qualified=False,attachment_qualified=False,teacher_admission=False)
