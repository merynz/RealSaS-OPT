"""Native AXIS sampled-motion and anatomical hinge-frame candidates.

A native action coordinate, a reference anatomical frame and a legal
DOF are different objects. No rest-pose correction, graph replacement,
source rig-axis convention rewrite or permission to move is issued.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import ROLE_NAMES_V2
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_record_v1 import _FIELDS, _FLOATS, _INTS

SCHEMA="BUSTED.NativeAxisFrameMotionCandidate.v1"
HINGE_ROLES=((6,7,8),(10,11,12),(13,14,15),(16,17,18))
# Diagnostic consistency policy only; NOT anatomical legal-motion limits.
MOTION_ACTIVITY_DEG=1.
FRAME_MIN_BEND_SINE=.1
FRAME_MAX_LINE_ANGLE_DEG=5.
FRAME_MIN_LINE_CONCENTRATION=.995
FRAME_MAX_PARENT_CONDITION=1.0001


def _need(ok,why):
    if not ok:raise ValueError("NATIVE_AXIS_FRAME_MOTION_"+why)


def _rotation6d(x):
    x=np.asarray(x,dtype=np.float64)
    _need(x.ndim==3 and x.shape[-1]==6 and np.isfinite(x).all(),"ROTATION_DOMAIN")
    u=x[...,:3];a=np.linalg.norm(u,axis=-1,keepdims=True)
    _need(np.all(a>1e-6),"ROTATION_DOMAIN")
    u=u/a;v=x[...,3:]-(x[...,3:]*u).sum(-1,keepdims=True)*u
    b=np.linalg.norm(v,axis=-1,keepdims=True)
    _need(np.all(b>1e-6),"ROTATION_DOMAIN")
    v=v/b
    return np.stack((u,v,np.cross(u,v)),axis=-1)


def observed_rotation_lines_v1(rotation6d,reference_index):
    """Sign-invariant second moment of principal axis-angle samples.

    D=R(t) R(ref)^T lives in immediate parent local coordinates.
    P=(sym(D)-cos(theta)I)/(1-cos(theta)) is the unoriented axis
    projector, including theta=pi. It avoids choosing a log sign.
    The spectrum is sampled support, never an inferred legal DOF rank.
    """
    R=_rotation6d(rotation6d)
    _need(type(reference_index) is int and 0<=reference_index<len(R),"REFERENCE_INDEX")
    d=R@R[reference_index].swapaxes(-1,-2)
    c=np.clip((np.trace(d,axis1=-2,axis2=-1)-1)/2,-1,1)
    skew=np.stack((d[...,2,1]-d[...,1,2],d[...,0,2]-d[...,2,0],
        d[...,1,0]-d[...,0,1]),axis=-1)/2
    angle=np.arctan2(np.linalg.norm(skew,axis=-1),c)
    active=angle>np.deg2rad(MOTION_ACTIVITY_DEG)
    cov=np.zeros((R.shape[1],3,3),np.float64)
    for k in range(len(R)):
        rows=np.flatnonzero(active[k])
        if not len(rows):continue
        P=((d[k,rows]+d[k,rows].swapaxes(-1,-2))/2-c[k,rows,None,None]*np.eye(3))/(1-c[k,rows,None,None])
        cov[rows]+=angle[k,rows,None,None]**2*P
    eig,vec=np.linalg.eigh(cov)
    eig=np.maximum(eig[:,::-1],0)
    total=eig.sum(-1);spectrum=np.divide(eig,total[:,None],out=np.zeros_like(eig),where=total[:,None]>0)
    defined=(total>0)&((spectrum[:,0]-spectrum[:,1])>1e-8)
    line=np.zeros((R.shape[1],3,3),np.float64)
    v=vec[defined,:,-1];line[defined]=v[:,:,None]*v[:,None,:]
    return dict(rotation_angle_rad=angle,rotation_active=active,
        sampled_rotation_spectrum=spectrum,dominant_parent_line_projector=line,
        dominant_line_defined=defined)


def _path(parents,ancestor,child):
    path=[];k=child
    while k>=0 and k!=ancestor:
        path.append(k);k=int(parents[k])
    return tuple(reversed(path)) if k==ancestor else None


def prepare_native_axis_frame_motion_candidate_v1(binder_identity,arrays,*,expected_binder_sha256,
        structural_identity,expected_structural_sha256,role_identity,expected_role_sha256,
        role_subset):
    """Consume exact already replayed TRS and positive role receipts.

    Recheck all array hashes; only FK of joints is needed here (no LBS
    rerun, source import or rasterization). The candidate frame is a new
    explicitly typed anatomical convention, not AXIS FRAME teacher ABI.
    """
    b=binder_identity;s=structural_identity;r=role_identity
    _need(digest_json(b)==expected_binder_sha256 and digest_json(s)==expected_structural_sha256
        and digest_json(r)==expected_role_sha256
        and b.get("schema") in ("BUSTED.NativeTRSSupervisionCandidate.v1","BUSTED.NativeTRSSupervisionCandidate.v2")
        and b.get("sampled_replay_within_existing_reference_tolerance") is True
        and b["teacher_admission"] is False and s["teacher_admission"] is False
        and s["training_admission"] is False and r["teacher_admission"] is False
        and r["schema"]=="BUSTED.NativeAxisPositiveRoleBindingCandidate.v1"
        and s["schema"]=="BUSTED.NativeTRSStructuralBindingCandidate.v1"
        and s["binder_sha256"]==r["binder_sha256"]==expected_binder_sha256
        and r["structural_binding_sha256"]==expected_structural_sha256
        and b["source_candidate_sha256"]==s["source_candidate_sha256"]==r["source_candidate_sha256"]
        and digest_json(role_subset)==r["role_subset_sha256"]
        and tuple(r["axis_role_names"])==tuple(ROLE_NAMES_V2)
        and r["semantic_frame_qualified"] is False and r["legal_dof_qualified"] is False,
        "LINEAGE")
    z={k:np.asarray(v) for k,v in arrays.items()}
    _need(set(z)==set(b["arrays"])==_FIELDS
        and all(z[k].dtype==np.float64 and np.isfinite(z[k]).all() for k in _FLOATS)
        and all(z[k].dtype==np.int64 for k in _INTS)
        and all(array_digest_v1(v)==b["arrays"][k] for k,v in z.items()),
        "ARRAY_PIN")
    parents=tuple(z["parents"].tolist());nodes=tuple(z["node_ids"].tolist())
    j=len(nodes);n=len(b["state_ids"]);ri=b.get("reference_state_index",0)
    _need(j>0 and len(set(nodes))==j and len(parents)==j
        and all(type(p) is int and -1<=p<i for i,p in enumerate(parents))
        and list(nodes)==b["source_graph"]["axis_nodes"] and list(parents)==b["source_graph"]["axis_parents"]
        and type(ri) is int and 0<=ri<n and b["state_ids"][ri]==r["reference_state_id"]
        and z["translation"].shape==z["logscale"].shape==(n,j,3)
        and z["rotation6d"].shape==(n,j,6),"ACTION_ADDRESS")
    role_nodes=role_subset["axis_role_nodes"];order={node:k for k,node in enumerate(nodes)}
    ids=np.full(j,-1,np.int64)
    _need(len(role_nodes)==len(ROLE_NAMES_V2),"ROLE_DOMAIN")
    for role,node in enumerate(role_nodes):
        if node is not None:
            _need(node in order and ids[order[node]]==-1,"ROLE_ADDRESS")
            ids[order[node]]=role
    _need(array_digest_v1(ids)==r["role_ids_sha256"] and array_digest_v1(ids>=0)==r["role_known_sha256"]
        and int((ids>=0).sum())==r["positive_role_count"]
        and array_digest_v1(np.zeros((j,6),np.float32))==r["frame_payload_sha256"]
        and array_digest_v1(np.zeros(j,np.bool_))==r["frame_known_sha256"],"ROLE_PIN")
    with torch.no_grad():
        W=native_local_trs_worlds_v1(parents,**{k:torch.from_numpy(z[k].copy())
            for k in ("translation","rotation6d","logscale")}).numpy()
    X=W[ri,:,:3,3]+z["output_origin_offset"]
    motion=observed_rotation_lines_v1(z["rotation6d"],ri)
    # Root rotations remain observed motion but not anatomical hinge evidence.
    dt=np.linalg.norm(z["translation"]-z["translation"][ri],axis=-1)
    ds=np.max(abs(z["logscale"]-z["logscale"][ri]),axis=-1)
    frame=np.zeros((j,6),np.float64);known=np.zeros(j,np.bool_)
    plane=np.zeros((j,3),np.float64);plane_known=np.zeros(j,np.bool_)
    rows=[]
    for proximal,role,distal in HINGE_ROLES:
        if any(role_nodes[k] is None for k in (proximal,role,distal)):
            rows.append(dict(role=ROLE_NAMES_V2[role],status="WITHHELD_ROLE_LANDMARK"));continue
        a,k,c=[order[role_nodes[q]] for q in (proximal,role,distal)]
        path1=_path(parents,a,k);path2=_path(parents,k,c)
        row=dict(role=ROLE_NAMES_V2[role],action=k,node=nodes[k],
            proximal_path=None if path1 is None else list(path1),
            distal_path=None if path2 is None else list(path2),
            active_states=int(motion["rotation_active"][:,k].sum()),
            max_observed_rotation_deg=float(np.rad2deg(motion["rotation_angle_rad"][:,k].max())),
            spectrum=motion["sampled_rotation_spectrum"][k].tolist(),
            parent_translation_max=float(dt[:,k].max()),local_logscale_max=float(ds[:,k].max()))
        if path1 is None or path2 is None or parents[k]<0:
            rows.append(dict(row,status="WITHHELD_ANCESTRY"));continue
        A=W[ri,parents[k],:3,:3];condition=float(np.linalg.cond(A))
        row["parent_condition"]=condition
        if not np.isfinite(condition) or condition>1e8:
            rows.append(dict(row,status="WITHHELD_PARENT_CONDITION"));continue
        u=np.linalg.solve(A,X[k]-X[a]);v=np.linalg.solve(A,X[c]-X[k])
        if min(np.linalg.norm(u),np.linalg.norm(v))<=1e-10:
            rows.append(dict(row,status="WITHHELD_CHORD"));continue
        u/=np.linalg.norm(u);v/=np.linalg.norm(v)
        cross=np.cross(u,v);strength=float(np.linalg.norm(cross))
        row["bend_sine"]=strength
        if strength<=1e-10:
            rows.append(dict(row,status="WITHHELD_STRAIGHT_LANDMARKS"));continue
        normal=cross/strength;plane[k]=normal;plane_known[k]=True
        defined=motion["dominant_line_defined"][k]
        alignment=float(np.sqrt(np.clip(normal@motion["dominant_parent_line_projector"][k]@normal,0,1))) if defined else None
        deg=None if alignment is None else float(np.rad2deg(np.arccos(alignment)))
        row["axis_to_plane_deg"]=deg
        # Count distinct sampled excursions, not repeated identical state rows.
        active_angles=np.sort(motion["rotation_angle_rad"][:,k][motion["rotation_active"][:,k]])
        distinct=0 if not len(active_angles) else 1+int((np.diff(active_angles)>np.deg2rad(.1)).sum())
        row["distinct_excursion_count"]=distinct
        row["intermediate_action_count"]=len(path1)+len(path2)-2
        supported=(defined and distinct>=2 and strength>=FRAME_MIN_BEND_SINE
            and condition<=FRAME_MAX_PARENT_CONDITION
            and motion["sampled_rotation_spectrum"][k,0]>=FRAME_MIN_LINE_CONCENTRATION
            and deg<=FRAME_MAX_LINE_ANGLE_DEG)
        if not supported:
            rows.append(dict(row,status="PARTIAL_GEOMETRY_AND_MOTION_ONLY"));continue
        # Directed proximal->joint chord fixes Y, directed bend normal fixes X.
        # Chart basis is proper; no relationship to arbitrary source bone roll
        # is asserted. A nearly conformal parent is required for this transport.
        y=X[k]-X[a];y/=np.linalg.norm(y)
        x=np.linalg.solve(A.T,normal);x-=y*(x@y);x/=np.linalg.norm(x)
        zz=np.cross(x,y);zz/=np.linalg.norm(zz)
        basis=np.stack((x,y,zz),axis=1)
        _need(np.allclose(basis.T@basis,np.eye(3),atol=1e-10,rtol=0)
            and abs(np.linalg.det(basis)-1)<1e-10,"ANATOMICAL_BASIS")
        frame[k]=np.r_[x,y];known[k]=True
        rows.append(dict(row,status="CORROBORATED_HINGE_FRAME_CANDIDATE"))
    payload=dict(**motion,reference_joint_xyz=X,translation_excursion=dt,logscale_excursion=ds,
        role_ids=ids,reference_bend_normal_parent=plane,reference_bend_normal_known=plane_known,
        anatomical_hinge_frame_6d=frame,anatomical_hinge_frame_candidate_mask=known)
    identity=dict(schema=SCHEMA,binder_sha256=expected_binder_sha256,
        structural_binding_sha256=expected_structural_sha256,axis_role_binding_sha256=expected_role_sha256,
        role_subset_sha256=digest_json(role_subset),reference_state_id=b["state_ids"][ri],
        action_count=j,state_count=n,positive_roles=int((ids>=0).sum()),
        sampled_nonroot_rotation_action_count=int(motion["rotation_active"][:,np.asarray(parents)>=0].any(0).sum()),
        anatomical_hinge_frame_candidate_count=int(known.sum()),hinge_rows=rows,
        array_sha256={k:array_digest_v1(v) for k,v in payload.items()},
        frame_convention="X_DIRECTED_BEND_NORMAL_Y_PROXIMAL_TO_JOINT_Z_CROSS_XY_V1",
        sampled_motion_convention="PARENT_LOCAL_REFERENCE_RELATIVE_UNSIGNED_AXIS_PROJECTOR_V1",
        policy=dict(activity_deg=MOTION_ACTIVITY_DEG,min_bend_sine=FRAME_MIN_BEND_SINE,
            max_line_angle_deg=FRAME_MAX_LINE_ANGLE_DEG,min_line_concentration=FRAME_MIN_LINE_CONCENTRATION,
            max_parent_condition=FRAME_MAX_PARENT_CONDITION,min_distinct_excursions=2,
            distinct_excursion_deg=.1),
        native_pose_changed=False,axis_frame_teacher_qualified=False,
        legal_dof_qualified=False,teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),arrays=payload)
