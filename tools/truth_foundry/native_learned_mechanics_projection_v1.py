"""Reversible native mechanics projection, separate from immutable F00/TRS.

Diagnostic target ABI only. No source graph mutation, source rights, DCC
constraint authority, teacher admission, or production control inference.
"""
import hashlib
import json
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from models.rss_vnext.native_bind_parameter_v1 import (
    factor_bind_matrix_v1,inverse_bind_from_parameters_v1)
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_record_v1 import verify_native_trs_source_join_v1


def _need(ok, reason):
    if not ok:
        raise ValueError("NATIVE_LEARNED_MECHANICS_"+reason)


def _worlds(parents, pose):
    return native_local_trs_worlds_v1(tuple(int(p) for p in parents),
        **{k:torch.from_numpy(np.array(v,copy=True)) for k,v in pose.items()}).numpy()


def _max(x):
    return float(np.max(np.abs(x),initial=0.))


def remap_mechanical_actions_v1(source_to_learned, source_rows):
    """Remap a verified action address, fail closed on removed references."""
    m=np.asarray(source_to_learned);r=np.asarray(source_rows)
    _need(m.ndim==1 and m.dtype==np.int64 and r.dtype==np.int64
          and np.all(r>=-1) and np.all(r<len(m)),"REFERENCE_ADDRESS")
    out=np.full(r.shape,-1,np.int64);known=r>=0
    out[known]=m[r[known]]
    _need(np.all(out[known]>=0),"REFERENCE_OMITTED_HOLD")
    return out


@torch.no_grad()
def prepare_native_learned_mechanics_projection_v1(raw_candidate,record,*,
        review_bytes,expected_review_byte_sha256,protected_action_rows):
    """Consume exact retained projection review, independently replay math.

    protected_action_rows is the union of externally verified positive owner
    references, NOT an assertion of full source control absence.
    All omitted leaf trajectories remain addressable in a source sidecar.
    The single root stays as a reference gauge, not a learned motion handle.
    """
    _,raw,z,_=verify_native_trs_source_join_v1(raw_candidate,record)
    _need(type(review_bytes) is bytes
          and hashlib.sha256(review_bytes).hexdigest()==expected_review_byte_sha256,
          "REVIEW_PIN")
    review=json.loads(review_bytes)
    _need(review["binder_sha256"]==record.candidate_sha256
          and review["source_mutated"] is False
          and review["qualified_for_removal"] is False
          and review["training_admission"] is False,"REVIEW_LINEAGE")
    p=np.asarray(record.parents,dtype=np.int64);j=len(p);ri=record.reference_state_index
    roots=np.flatnonzero(p<0)
    _need(len(roots)==1,"SINGLE_ROOT_HOLD")
    root=int(roots[0]);cols=z["columns"]
    child=np.bincount(p[p>=0],minlength=j);support=np.bincount(cols,minlength=j)
    drop=np.flatnonzero((p>=0)&(child==0)&(support==0))
    protect=np.asarray(protected_action_rows,dtype=np.int64)
    _need(protect.ndim==1 and np.all((protect>=0)&(protect<j)),"PROTECTED_DOMAIN")
    reported={r["action"] for r in review["review_rows"] if r["retained_positive_references"]}
    _need(reported.issubset(set(protect.tolist())),"PROTECTED_REVIEW_DRIFT")
    _need(not np.intersect1d(drop,protect).size,"PROTECTED_LEAF_HOLD")
    keep=np.setdiff1d(np.arange(j,dtype=np.int64),drop)
    _need(review["original_actions"]==j and review["unsupported_leaf_rows"]==drop.tolist()
          and review["retained_action_rows"]==keep.tolist(),"REVIEW_GRAPH_DRIFT")
    mapping=np.full(j,-1,np.int64);mapping[keep]=np.arange(len(keep))
    pp=remap_mechanical_actions_v1(mapping,p[keep])
    cc=remap_mechanical_actions_v1(mapping,cols)
    pose={k:np.array(z[k],copy=True) for k in ("translation","rotation6d","logscale")}
    W=_worlds(p,pose);B=z["inverse_bind"];M=W@B
    # A global affine placement factor (not necessarily rigid). Reapply before
    # adding the source output offset. Keep the exact reference root chart.
    Q=W[:,root]@np.linalg.inv(W[ri,root]);Q[ri]=np.eye(4)
    newpose={k:v[:,keep].copy() for k,v in pose.items()}
    root_new=int(mapping[root])
    for k,v in newpose.items():v[:,root_new]=pose[k][ri,root]
    bp=B[keep].copy()
    charts=np.broadcast_to(np.eye(4),(len(keep),4,4)).copy()
    kind=np.zeros(len(keep),np.int64);kind[root_new]=1
    derived={int(r["node"]) for r in raw.get("dynamic_rigid_node_chart_candidate",{}).get("records",[])}
    rigid=sorted(k for k,node in enumerate(record.node_ids) if node in derived)
    _need([r["action"] for r in review["rigid_chart_rows"]]==rigid,"RIGID_SOURCE_DRIFT")
    vr=np.repeat(np.arange(len(z["bind_vertices"])),np.diff(z["indptr"]))
    for k in rigid:
        h=int(mapping[k]);rows=vr[cols==k];weights=z["weights"][cols==k]
        _need(h>=0 and p[k]>=0 and child[k]==0 and len(rows)>0,"RIGID_LEAF_HOLD")
        centroid=np.average(z["reference_xyz"][rows]-z["output_origin_offset"],
                            axis=0,weights=weights)
        c=np.linalg.solve(W[ri,k,:3,:3],centroid-W[ri,k,:3,3])
        charts[h,:3,3]=c;kind[h]=2
        # Local linear block is the original R diag(S). Recover it via the
        # existing FK owner on a one-joint graph, not a new rotation convention.
        L=_worlds((-1,),{name:v[:,k:k+1] for name,v in pose.items()})[:,0]
        newpose["translation"][:,h]+=L[:,:3,:3]@c
        bp[h]=np.linalg.solve(charts[h],B[k])
    Wp=_worlds(pp,newpose)
    # The existing bind owner encodes the FORWARD affine bind.
    bind_params=factor_bind_matrix_v1(torch.from_numpy(np.linalg.inv(bp))).numpy()
    realized=inverse_bind_from_parameters_v1(torch.from_numpy(bind_params)).numpy()
    Mp=Wp@realized
    err=_max(Q[:,None]@Mp-M[:,keep])
    _need(err<=1e-8 and _max(realized-bp)<=1e-8,"AFFINE_REPLAY_HOLD")
    # Targets in the root-reference chart. The native observation reference
    # is unchanged; only authored state geometry is unplaced.
    offset=z["output_origin_offset"]
    invQ=np.linalg.inv(Q)
    # Native CSR is preserved, including tiny source weight-sum deviations.
    # A global affine translation acts once per weighted action, not once per vertex.
    weight_sum=np.add.reduceat(z["weights"],z["indptr"][:-1])
    unplaced=np.einsum("sab,snb->sna",invQ[:,:3,:3],z["posed_xyz"]-offset)
    unplaced+=invQ[:,None,:3,3]*weight_sum[None,:,None]+offset
    unplaced[ri]=z["reference_xyz"]
    # Independently check all original vertices after joint-column remapping.
    # Reuse source CSR replay; bounded per-state memory.
    from .native_trs_supervision_candidate_v1 import _replay
    replay_error=0.
    for s in range(len(record.state_ids)):
        y=_replay(z["bind_vertices"],vr,cc,z["weights"],Mp[s],offset)
        y=(y-offset)@Q[s,:3,:3].T+weight_sum[:,None]*Q[s,:3,3]+offset
        replay_error=max(replay_error,float(np.linalg.norm(y-z["posed_xyz"][s],axis=1).max()))
    _need(replay_error<=2e-5,"VERTEX_REPLAY_HOLD")
    arrays=dict(source_to_learned=mapping,learned_to_source=keep,parents=pp,
        node_ids=z["node_ids"][keep].copy(),columns=cc,indptr=z["indptr"].copy(),
        weights=z["weights"].copy(),chart_transforms=charts,action_kind=kind,
        inverse_bind=bp,bind_parameters=bind_params,global_placement=Q,
        reference_joints=Wp[ri,:,:3,3]+offset,posed_xyz=unplaced,
        nondeform_source_rows=drop,nondeform_source_parents=p[drop],
        nondeform_source_nodes=z["node_ids"][drop].copy(),**newpose)
    for k,v in pose.items():
        arrays["nondeform_"+k]=v[:,drop].copy()
        arrays["source_root_"+k]=v[:,root].copy()
    identity=dict(schema="BUSTED.NativeLearnedMechanicsProjection.v1",
        source_binder_sha256=record.candidate_sha256,
        source_candidate_sha256=record.source_candidate_sha256,
        review_byte_sha256=expected_review_byte_sha256,
        state_ids=list(record.state_ids),reference_state_id=record.reference_state_id,
        protected_action_rows=sorted(set(protect.tolist())),
        action_kind_names=["NATIVE_MECHANICS","ROOT_REFERENCE_GAUGE","RIGID_ATTACHMENT_CHART"],
        source_actions=j,learned_actions=len(keep),omitted_reference_count=len(drop),
        rigid_chart_count=len(rigid),root_source_row=root,
        max_skin_matrix_abs=err,max_source_vertex_l2=replay_error,
        array_sha256={k:array_digest_v1(v) for k,v in arrays.items()},
        source_mutated=False,source_control_absence_qualified=False,
        physical_control_qualified=False,image_conditioned_qualified=False,
        teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),arrays=arrays)


def project_verified_action_channels_v1(projection,*,role_ids,role_known,
        parent_control_arrays,attachment_arrays):
    """Transport already verified action-indexed targets, not raw evidence.

    Parent-control masks on chart-changed actions are held until physical
    control transport is qualified. Attachment face addresses are unchanged.
    Held-carrier local gap is a vector: translation-only chart does not alter
    its linear basis; global placement cancels in the carrier-local gap.
    World-space trial/point arrays remain SOURCE evidence, not new targets.
    """
    a=projection["arrays"];ident=projection["identity"]
    _need(digest_json(ident)==projection["binding_sha256"]
          and set(a)==set(ident["array_sha256"])
          and all(array_digest_v1(v)==ident["array_sha256"][k] for k,v in a.items()),"PROJECTION_PIN")
    keep=a["learned_to_source"];m=a["source_to_learned"];j=len(m)
    roles=np.asarray(role_ids);known=np.asarray(role_known)
    _need(roles.shape==known.shape==(j,) and roles.dtype==np.int64
          and known.dtype==np.bool_ and np.array_equal(roles>=0,known),"ROLE_DOMAIN")
    remap_mechanical_actions_v1(m,np.flatnonzero(known))
    ctrl={}
    if parent_control_arrays is not None:
        ctrl={k:np.asarray(v) for k,v in parent_control_arrays.items()}
        _need("control_candidate_mask" in ctrl,"CONTROL_DOMAIN")
        mask=ctrl["control_candidate_mask"]
        _need(mask.shape==(j,) and mask.dtype==np.bool_
              and all(v.ndim>0 and v.shape[0]==j for v in ctrl.values()),"CONTROL_DOMAIN")
        remap_mechanical_actions_v1(m,np.flatnonzero(mask))
        _need(not np.any(mask[keep] & (a["action_kind"]!=0)),"CONTROL_CHART_HOLD")
    att={}
    if attachment_arrays:
        att["held_carrier_action"]=remap_mechanical_actions_v1(m,attachment_arrays["held_carrier_action"])
        for k in ("source_face_pairs","barycentric","held_carrier_local_gap"):
            att[k]=np.array(attachment_arrays[k],copy=True)
    return dict(role_ids=roles[keep].copy(),role_known=known[keep].copy(),
        parent_control_arrays={k:v[keep].copy() for k,v in ctrl.items()},
        attachment_address_candidate=att,source_world_trial_targets_transported=False,
        teacher_admission=False,training_admission=False)
