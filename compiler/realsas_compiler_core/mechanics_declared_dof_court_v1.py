from __future__ import annotations

"""Read-only measured rigid pose court for explicit declared local DOFs.

Same chart as mechanics_multigoal_solver_v1: axes in declared order,
B @ (R1 ... Rn) @ B.T in rest-world coordinates. No inference of source
limits, no clamping, no solver modification. Nonunit scale is outside this
rigid court; unsupported/singular bounded charts HOLD instead of claiming
physical infeasibility. Root placement is explicitly included.
"""
import math
import warnings
from collections.abc import Mapping
import numpy as np
from scipy.spatial.transform import Rotation
from .types import QualificationError

AXES=("RX","RY","RZ")
TRANS=("TX","TY","TZ")
SCALE=("SX","SY","SZ")


def _axis_rotation(label,angle):
    v=np.zeros(3);v[AXES.index(label)]=angle
    return Rotation.from_rotvec(v).as_matrix()


def _wrap(q):
    return (q+math.pi)%(2.*math.pi)-math.pi


def _rotation_chart(R,labels,limits,tolerance):
    """Return a witnessed chart factorization, not a bounded IK solver."""
    if not labels:
        return np.linalg.norm(R-np.eye(3))<=tolerance,()
    if len(labels)==3 and not limits:return True,None
    if len(labels)==3:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            q=Rotation.from_matrix(R).as_euler("".join(k[-1] for k in labels))
        # At a bounded gimbal singularity a continuum of charts can exist.
        # Test principal and alternate witnesses only; absence means HOLD.
        candidates=[q,np.array([q[0]+math.pi,math.pi-q[1],q[2]+math.pi])]
    else:
        # In Ri(a) Rj(b), the j axis is invariant under Rj. Recover a
        # from its signed rotation about i; then recover b from the remainder.
        candidates=[];remain=R.copy();angles=[]
        for i,label in enumerate(labels):
            axis=np.eye(3)[AXES.index(label)]
            witness=np.eye(3)[AXES.index(labels[i+1])] if i+1<len(labels) else np.eye(3)[(AXES.index(label)+1)%3]
            target=remain@witness
            q=math.atan2(float(axis@np.cross(witness,target)),float(witness@target))
            angles.append(q);remain=_axis_rotation(label,q).T@remain
        candidates=[np.asarray(angles)]
    for q in candidates:
        q=_wrap(q)
        # +pi and -pi are identical rotations; consider whichever satisfies
        # the explicit interval. No wider than [-pi,pi] chart is supported.
        q=np.asarray([math.pi if abs(x+math.pi)<=1e-12 and k in limits and limits[k][0]>-math.pi else x
            for k,x in zip(labels,q)])
        S=np.eye(3)
        for k,x in zip(labels,q):S=S@_axis_rotation(k,float(x))
        if np.linalg.norm(R-S)<=tolerance and all(
            limits[k][0]-tolerance<=x<=limits[k][1]+tolerance for k,x in zip(labels,q) if k in limits):
            return True,tuple(map(float,q))
    return False,None


def _rotation(R,tol):
    a=np.asarray(R,dtype=np.float64)
    if (a.shape!=(3,3) or not np.isfinite(a).all() or
            np.linalg.norm(a.T@a-np.eye(3))>max(tol,1e-6) or np.linalg.det(a)<=0.):
        raise QualificationError("DECLARED_DOF_ROTATION_DOMAIN")
    return a


def measure_rigid_declared_dof_v1(rig,pose,*,position_tolerance,rotation_tolerance):
    if (any(type(t) not in (int,float) or not math.isfinite(t) or t<=0
            for t in (position_tolerance,rotation_tolerance))
        or pose.rig_lineage_hash!=rig.rig_lineage_hash or pose.control_program_hash!=rig.control_program_hash):
        raise QualificationError("DECLARED_DOF_PARENT_OR_TOLERANCE")
    joints={j.canonical_joint_id:j for j in rig.joints}
    frames={f.canonical_joint_id:f for f in rig.local_frames}
    solved={j.canonical_joint_id:j for j in pose.joints}
    if (not joints or len(joints)!=len(rig.joints) or len(frames)!=len(rig.local_frames)
            or len(solved)!=len(pose.joints) or set(joints)!=set(frames) or set(joints)!=set(solved)):
        raise QualificationError("DECLARED_DOF_ADDRESS_DOMAIN")
    points={};rest={};R={};unit={}
    for jid,j in joints.items():
        row=solved[jid]
        rest[jid]=np.asarray(j.P,dtype=np.float64)
        points[jid]=np.asarray(row.solved_P,dtype=np.float64)
        scale=np.asarray(row.scale,dtype=np.float64)
        if (any(x.shape!=(3,) or not np.isfinite(x).all() for x in (rest[jid],points[jid],scale))
                or np.any(scale<=0) or not np.allclose(row.rest_P,rest[jid],atol=position_tolerance,rtol=0)):
            raise QualificationError("DECLARED_DOF_POINT_DOMAIN")
        R[jid]=_rotation(row.rotation_basis,rotation_tolerance)
        unit[jid]=bool(np.allclose(scale,1.,atol=1e-8,rtol=0))
    rows=[]
    for jid,j in joints.items():
        f=frames[jid];B=_rotation(f.basis,rotation_tolerance).T
        labels=tuple(f.dof_labels)
        if len(set(labels))!=len(labels) or set(labels)-set(AXES+TRANS+SCALE):
            raise QualificationError("DECLARED_DOF_LABEL_DOMAIN")
        axes=tuple(k for k in labels if k in AXES)
        limits=f.metadata.get("rotation_limits_rad",{})
        if not isinstance(limits,Mapping) or set(limits)-set(axes):
            raise QualificationError("DECLARED_DOF_LIMIT_DOMAIN")
        for k,value in limits.items():
            a=np.asarray(value,dtype=np.float64)
            if a.shape!=(2,) or not np.isfinite(a).all() or not -math.pi<=a[0]<a[1]<=math.pi:
                raise QualificationError("DECLARED_DOF_LIMIT_DOMAIN")
        parent=j.parent_canonical_joint_id
        if parent is not None and parent not in joints:
            raise QualificationError("DECLARED_DOF_PARENT_ADDRESS")
        if not unit[jid] or (parent is not None and not unit[parent]):
            rows.append(dict(joint_id=jid,status="HOLD_NONRIGID_SCALE_UNSUPPORTED",explicit_rotation_limits=len(limits)))
            continue
        P=np.eye(3) if parent is None else R[parent]
        relative= B.T @ P.T @ R[jid] @ B
        p=points[jid] if parent is None else points[jid]-points[parent]
        b=rest[jid] if parent is None else rest[jid]-rest[parent]
        local_delta=B.T@(P.T@p-b)
        forbidden=float(np.linalg.norm([local_delta[i] for i,k in enumerate(TRANS) if k not in labels]))
        ok,angles=_rotation_chart(relative,axes,limits,rotation_tolerance)
        status=("HOLD_TRANSLATION_CHART" if forbidden>position_tolerance else
                "HOLD_ROTATION_CHART" if not ok else "PASS_DECLARED_CHART")
        rows.append(dict(joint_id=jid,status=status,local_translation=local_delta.tolist(),
            forbidden_translation_error_world=forbidden,rotation_angles_rad=angles,
            explicit_rotation_limits=len(limits)))
    passed=all(r["status"]=="PASS_DECLARED_CHART" for r in rows)
    return dict(schema="RealSaS.MeasuredRigidDeclaredDOF.v1",rows=rows,
        status="PASS_MEASURED_RIGID_DECLARED_DOF" if passed else "HOLD_RIGID_DECLARED_DOF",
        source_limits_qualified=False,global_feasibility_certified=False,
        compiler_admission=False)
