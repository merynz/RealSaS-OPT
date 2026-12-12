"""Exact rebind of reviewed material-address hypotheses and control response.

The source motion and skin already carry authored equipment motion.
This measures relations, not new AXIS socket/constraint labels. No
proximity-based host choice, reparenting, or physical absence inference.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from models.rss_vnext.native_parent_control_v1 import native_parent_frame_trial_v1
from models.rss_vnext.native_material_pair_constraint_v1 import (
    native_material_pair_points_v1,native_material_pair_gap_v1)
from .native_reference_render_plan_v1 import array_digest_v1
from .native_actor_scope_candidate_v1 import replay_native_actor_scope_review_v1
from .native_trs_record_v1 import _FIELDS

SCHEMA="BUSTED.NativeAttachmentResponseCandidate.v1"

def _need(ok,why):
    if not ok:raise ValueError("NATIVE_ATTACHMENT_RESPONSE_"+why)


@torch.no_grad()
def prepare_native_attachment_response_candidate_v1(binder,arrays,*,expected_binder_sha256,
        lineage,expected_lineage_sha256,reviews,expected_review_sha256s,
        scope_review,expected_scope_review_sha256,carrier_review,
        control_identity,control_arrays,expected_control_sha256):
    """Transport old reviewed addresses through a pinned global chart rebind.

    Uses retained state XYZ as independent target; LBS only unique pair
    corners. Evaluate verified parent-frame trials on the selected state.
    The action used as a local chart is derived ONLY for exact single
    carrier endpoints, never interpreted as a physical socket or host.
    """
    b=binder;l=lineage;c=control_identity;pin=expected_binder_sha256
    _need(digest_json(b)==pin==l["new_binder_sha256"]==c["binder_sha256"]
        and digest_json(l)==expected_lineage_sha256
        and digest_json(c)==expected_control_sha256
        and c["schema"]=="BUSTED.NativeAxisParentControlCandidate.v1"
        and c["parent_control_convention"]=="LEFT_DELTA_PARENT_LOCAL_R_PRESERVE_T_S_V1"
        and b["sampled_replay_within_existing_reference_tolerance"] is True
        and b["teacher_admission"] is False
        and l["teacher_admission"] is False and l["training_admission"] is False
        and all(c[k] is False for k in ("teacher_admission","training_admission",
            "physical_limits_qualified","legal_dof_qualified","axis_frame_teacher_qualified"))
        and digest_json(carrier_review)==l["new_carrier_review_sha256"]
        and carrier_review["binder_sha256"]==pin
        and carrier_review["source_candidate_sha256"]==b["source_candidate_sha256"]
        and carrier_review["teacher_admission"] is False,"LINEAGE")
    z={k:np.asarray(v) for k,v in arrays.items()}
    ca={k:np.asarray(v) for k,v in control_arrays.items()}
    _need(set(z)==set(b["arrays"])==_FIELDS
        and all(array_digest_v1(v)==b["arrays"][k] for k,v in z.items())
        and set(ca)==set(c["array_sha256"])
        and all(array_digest_v1(v)==c["array_sha256"][k] for k,v in ca.items()),"ARRAY_PIN")
    parents=tuple(z["parents"].tolist());j=len(parents);s=len(b["state_ids"])
    ri=b.get("reference_state_index",0);f=z["faces"];n=len(z["bind_vertices"])
    mask=ca["control_candidate_mask"];basis=ca["parent_control_frame_6d"]
    _need(list(parents)==b["source_graph"]["axis_parents"]
        and z["node_ids"].tolist()==b["source_graph"]["axis_nodes"]
        and c["action_count"]==j and c["state_count"]==s
        and c["reference_state_id"]==b["state_ids"][ri]
        and mask.dtype==np.bool_ and mask.shape==(j,) and basis.shape==(j,6)
        and int(mask.sum())==c["control_candidate_count"]
        and np.array_equal(z["native_face_ids"],np.arange(len(f)))
        and np.array_equal(z["native_vertex_rows"],np.arange(n))
        and carrier_review["ordered_faces_sha256"]==digest_json(f.tolist()),"ADDRESS_DOMAIN")
    scope=replay_native_actor_scope_review_v1(f,n,source_candidate_sha256=b["source_candidate_sha256"],
        review=scope_review,expected_review_sha256=expected_scope_review_sha256)
    _need(scope["complete_candidate"],"ACTOR_SCOPE")
    _need(type(reviews) is list and 1<=len(reviews)<=8
        and len(reviews)==len(expected_review_sha256s),"REVIEW_DOMAIN")
    pairs=[];names=set()
    for review,review_pin in zip(reviews,expected_review_sha256s):
        _need(type(review) is dict and set(review)=={"schema","binder_sha256","source_candidate_sha256","pairs","teacher_admission"}
            and review["schema"]=="BUSTED.NativeAttachmentAddressReviewCandidate.v1"
            and review["teacher_admission"] is False and digest_json(review)==review_pin
            and review["binder_sha256"] in (l["old_binder_sha256"],pin)
            and review["source_candidate_sha256"]==b["source_candidate_sha256"],"REVIEW_PIN")
        for p in review["pairs"]:
            _need(type(p) is dict and set(p)=={"name","face_ids","barycentric"}
                and type(p["name"]) is str and p["name"].strip() and p["name"] not in names
                and type(p["face_ids"]) is list and len(p["face_ids"])==2
                and all(type(k) is int for k in p["face_ids"]),"PAIR")
            pairs.append(p);names.add(p["name"])
    identity=dict(schema=SCHEMA,binder_sha256=pin,lineage_sha256=expected_lineage_sha256,
        source_candidate_sha256=b["source_candidate_sha256"],review_sha256s=expected_review_sha256s,
        carrier_review_sha256=digest_json(carrier_review),scope_review_sha256=expected_scope_review_sha256,
        control_binding_sha256=expected_control_sha256,reference_state_id=b["state_ids"][ri],
        state_ids=b["state_ids"],pair_count=len(pairs),pair_rows=[],control_trials=[],
        native_graph_and_skin_preserved=True,physical_contact_qualified=False,
        attachment_constraint_qualified=False,legal_dof_qualified=False,
        teacher_admission=False,training_admission=False)
    if not pairs:
        identity.update(status="NO_REVIEWED_PAIRS",array_sha256={})
        return dict(identity=identity,binding_sha256=digest_json(identity),arrays={})
    ids=np.array([p["face_ids"] for p in pairs],np.int64)
    beta=np.array([p["barycentric"] for p in pairs],np.float64)
    _need(len(ids)<=4096 and np.isin(ids,scope["actor_face_ids"]).all()
        and np.all(ids[:,0]!=ids[:,1]) and beta.shape==(*ids.shape,3)
        and np.isfinite(beta).all() and np.all(beta>=0)
        and np.allclose(beta.sum(-1),1.,atol=1e-12,rtol=0),"PAIR_DOMAIN")
    tri=f[ids]
    # Compact exact native vertex addresses; no dense full actor skin allocation.
    v,inv=np.unique(tri,return_inverse=True);inv=inv.reshape(tri.shape)
    weights=np.zeros((len(v),j),np.float64)
    exact_single=np.full(len(v),-1,np.int64)
    for i,q in enumerate(v):
        sl=slice(z["indptr"][q],z["indptr"][q+1])
        col=z["columns"][sl];w=z["weights"][sl]
        _need(len(col)==len(set(col.tolist())),"CSR_ADDRESS")
        weights[i,col]=w
        if len(col)==1 and w[0]==1.:exact_single[i]=col[0]
    fsmall=inv.reshape(-1,3);psmall=np.arange(len(fsmall),dtype=np.int64).reshape(-1,2)
    t=lambda a:torch.from_numpy(np.ascontiguousarray(a).copy())
    tr={k:t(z[k]) for k in ("translation","rotation6d","logscale")}
    W=native_local_trs_worlds_v1(parents,**tr)
    def point(world):
        return native_material_pair_points_v1(t(z["bind_vertices"][v]),t(weights),world,
            t(z["inverse_bind"]),t(fsmall),t(psmall),t(beta),t(z["output_origin_offset"]))
    points=point(W)
    source=np.einsum("apc,sapcd->sapd",beta,z["posed_xyz"][:,tri,:])
    error=float(np.max(np.linalg.norm(points.numpy()-source,axis=-1)))
    _need(error<=2e-5,"RETAINED_POINT_REPLAY")
    gap=points[:,:,0]-points[:,:,1]
    authored=sorted({ri,*range(1,s)})
    anchors=np.full(len(ids),-1,np.int64)
    local=np.zeros((s,len(ids),3),np.float64)
    group=[None]*len(f)
    for rr in carrier_review["ranges"]:
        group[rr["start"]:rr["end"]]=[rr["group"]]*(rr["end"]-rr["start"])
    for i,p in enumerate(pairs):
        m=np.einsum("pc,pcj->pj",beta[i],weights[inv[i]])
        row=dict(name=p["name"],face_ids=p["face_ids"],barycentric=p["barycentric"],
            endpoint_visual_groups=[group[k] for k in ids[i]],
            endpoint_skin_mass=[[[int(k),float(q[k])] for k in np.flatnonzero(q)] for q in m],
            reference_gap=float(gap[ri,i].norm()),sampled_gap_min=float(gap[authored,i].norm(dim=-1).min()),
            sampled_gap_max=float(gap[authored,i].norm(dim=-1).max()),held_carrier_action=None)
        support=exact_single[inv[i,0]][beta[i,0]>0]
        if len(support) and support[0]>=0 and np.all(support==support[0]):
            k=int(support[0]);anchors[i]=k
            loc=native_material_pair_gap_v1(points[:,i:i+1],W,torch.tensor([k]))["anchor_local_gap"][:,0]
            local[:,i]=loc.numpy()
            row.update(held_carrier_action=k,held_carrier_source_node=int(z["node_ids"][k]),
                sampled_carrier_local_gap_drift=float((loc[authored]-loc[ri]).norm(dim=-1).max()))
        identity["pair_rows"].append(row)
    trial_points=[];trial_meta=[]
    for action in np.flatnonzero(mask):
        for angle in (-10.,10.):
            out=native_parent_frame_trial_v1(parents,**{k:q[ri] for k,q in tr.items()},
                parent_control_frame_6d=t(basis),reviewed_candidate_mask=t(mask),
                action=int(action),radians=torch.tensor(np.deg2rad(angle),dtype=torch.float64))
            P=point(out["worlds"][None])[0]
            g=P[:,0]-P[:,1]
            trial_points.append(P.numpy())
            rows=[]
            for i,k in enumerate(anchors):
                row=dict(pair=pairs[i]["name"],endpoint_displacement=(P[i]-points[ri,i]).norm(dim=-1).tolist(),
                    trial_gap=float(g[i].norm()),chart_gap_vector_change=float((g[i]-gap[ri,i]).norm()))
                if k>=0:
                    A=out["worlds"][int(k),:3,:3]
                    row["held_carrier_gap_residual_chart_l2"]=float((g[i]-A@t(local[ri,i])).norm())
                rows.append(row)
            trial_meta.append(dict(action=int(action),angle_deg=angle,rows=rows))
    payload=dict(source_face_pairs=ids,barycentric=beta,points=points.numpy(),
        held_carrier_action=anchors,held_carrier_local_gap=local,
        trial_points=np.asarray(trial_points,np.float64).reshape(-1,len(ids),2,3))
    identity.update(status="PASS_CANDIDATE_ONLY",sampled_state_point_replay_max_l2=error,
        sampled_pair_state_count=len(ids)*s,control_trials=trial_meta,
        array_sha256={k:array_digest_v1(v) for k,v in payload.items()})
    return dict(identity=identity,binding_sha256=digest_json(identity),arrays=payload)
