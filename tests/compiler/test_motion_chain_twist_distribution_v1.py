from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalDeformJointIRV2, CanonicalJointFrameIRV2, CanonicalRigControlIRV2,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1, ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1, seal_control_motion_proposal_v1, qualify_control_motion_v1,
)
from compiler.realsas_compiler_core.canonical_motion_ir_v2 import mint_canonical_motion_v2
from compiler.realsas_compiler_core.control_motion_runtime_v2 import sample_control_transforms_v2
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import solve_control_pose_v1
from compiler.realsas_compiler_core.motion_chain_twist_distribution_v1 import (
    POLICY, distribute_retarget_twist_v1,
)
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import (
    retarget_source_motion_to_canonical_controls_v1,
)
from compiler.realsas_compiler_core.joint_frames_v1 import derive_joint_frames_from_rows
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_control_motion_v2 import _rig, _mechanics


def _parents(helper_count):
    rig=_rig()
    ids=["J0",*[f"H{i}" for i in range(helper_count)],"E","tip"]
    xyz=[(0.,0.,0.),*[(float(i+1),0.,0.) for i in range(helper_count)],
         (float(helper_count+1),0.,0.),(float(helper_count+1),1.,0.)]
    joints=tuple(CanonicalDeformJointIRV2(j,p,ids[i-1] if i else None,"P:"+j)
        for i,(j,p) in enumerate(zip(ids,xyz)))
    controls=tuple(CanonicalRigControlIRV2("C:"+j,"ROOT" if i==0 else "FK",(j,),
        "C:"+ids[i-1] if i else None,p)
        for i,(j,p) in enumerate(zip(ids,xyz)) if j!="tip")
    frames=tuple(CanonicalJointFrameIRV2(j,tuple(map(tuple,np.eye(3))),("RX","RY","RZ"))
        for j in ids)
    rig=replace(rig,joints=joints,controls=controls,local_frames=frames)
    return rig,_mechanics(rig)


def _request(n):
    return {"policy":POLICY,"chains":[{"anchor_joint_id":"E",
        "helper_joint_ids":[f"H{i}" for i in range(n)],
        "helper_weights":[.75/n]*n}]}


def _q(axis,angle):
    x,y,z,w=Rotation.from_rotvec(np.asarray(axis)*angle).as_quat()
    return (w,x,y,z)


def _proposal(rig,mechanics):
    return seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
        proposal_clip_id="twist",display_name="Twist",intent="IMPORTED_SOURCE_CLIP",
        duration_seconds=1.,loop=True,rig_lineage_hash=rig.rig_lineage_hash,
        control_program_hash=rig.control_program_hash,
        mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
        tracks=(
            ControlMotionTrackProposalIRV1("root","C:J0",(
                ControlMotionKeyProposalIRV1(0.,translation=(1.,0.,0.),rotation_quat_wxyz=_q((0,0,1),.3)),
                ControlMotionKeyProposalIRV1(1.,translation=(2.,0.,0.),rotation_quat_wxyz=_q((0,0,1),.7)),
            )),
            ControlMotionTrackProposalIRV1("end","C:E",(
                ControlMotionKeyProposalIRV1(0.),
                ControlMotionKeyProposalIRV1(1.,translation=(.1,0.,0.),rotation_quat_wxyz=_q((1,0,0),1.2)),
            )),
        ),
    ))


@pytest.mark.parametrize("n",[1,2,5])
def test_variable_length_twist_preserves_mechanics_anchor_and_downstream_pose(n):
    rig,mechanics=_parents(n)
    original=_proposal(rig,mechanics)
    result=distribute_retarget_twist_v1(original,rig=rig,mechanics=mechanics,request=_request(n))
    receipt=result.metadata["twist_distribution_report"]
    assert receipt["maximum_joint_position_error"]<1.e-8
    assert receipt["maximum_nonhelper_rotation_matrix_error"]<1.e-8
    assert receipt["maximum_helper_rotation_change"]>.1
    assert receipt["probe_count"]==3
    assert receipt["continuous_time_equivalence_proven"] is False
    assert len(result.tracks)==n+2
    assert result.loop==original.loop
    def solve(proposal,t):
        m=replace(mint_canonical_motion_v2(qualify_control_motion_v1(proposal,
            rig=rig,mechanics=mechanics)),loop=False)
        c=sample_control_transforms_v2(m,rig=rig,mechanics=mechanics,time_seconds=t)
        return {j.canonical_joint_id:j for j in solve_control_pose_v1(rig,c).joints}
    for t in (0.,.25,.5,.75,1.):
        a,b=solve(original,t),solve(result,t)
        for j in a:
            np.testing.assert_allclose(a[j].solved_P,b[j].solved_P,atol=1.e-8)
            if not j.startswith("H"):
                np.testing.assert_allclose(a[j].rotation_basis,b[j].rotation_basis,atol=1.e-8)


def test_source_retarget_path_actually_emits_helper_control_tracks():
    rig,mechanics=_parents(2)
    rows=[dict(source_joint_id="root",parent_source_joint_id=None,rest_position=[0.,0.,0.]),
          dict(source_joint_id="end",parent_source_joint_id="root",rest_position=[3.,0.,0.])]
    frames=derive_joint_frames_from_rows(rows,joint_id_key="source_joint_id",
        parent_id_key="parent_source_joint_id",position_key="rest_position")
    tracks=[]
    for sid,f in frames.items():
        F=np.asarray(f.rotation_matrix)
        keys=[]
        for t in (0.,1.):
            world=Rotation.from_rotvec([t if sid=="end" else 0.,0.,0.]).as_matrix()
            keys.append({"time_seconds":t,"local_rotation_quat_xyzw":
                Rotation.from_matrix(F.T@world@F).as_quat().tolist(),
                "local_translation_xyz":[0.,0.,0.],"local_scale_xyz":[1.,1.,1.]})
        tracks.append({"source_joint_id":sid,"keyframes":keys})
    source={"source_skeleton":rows,"tracks":tracks,"metadata":{"source_body_scale":3.}}
    p=retarget_source_motion_to_canonical_controls_v1(source,rig=rig,mechanics=mechanics,
        target_joint_to_source={"J0":"root","E":"end"},
        target_joint_to_control={"J0":"C:J0","E":"C:E"},object_rotation=np.eye(3),
        target_body_scale=3.,clip_id="test",display_name="Test",intent="IMPORT",
        loop=False,twist_distribution=_request(2))
    assert {t.canonical_control_id for t in p.tracks}=={"C:J0","C:E","C:H0","C:H1"}
    assert p.metadata["twist_distribution_report"]["maximum_helper_rotation_change"]>.1


def test_chain_rejects_off_axis_helper_and_inconsistent_control_parent():
    rig,mechanics=_parents(1)
    p=_proposal(rig,mechanics)
    joints=tuple(replace(j,P=(1.,.2,0.)) if j.canonical_joint_id=="H0" else j for j in rig.joints)
    controls=tuple(replace(c,rest_P=(1.,.2,0.)) if c.canonical_control_id=="C:H0" else c for c in rig.controls)
    crooked=replace(rig,joints=joints,controls=controls)
    with pytest.raises(QualificationError,match="NONCOLLINEAR_CHAIN"):
        distribute_retarget_twist_v1(p,rig=crooked,mechanics=mechanics,request=_request(1))
    broken=replace(rig,controls=tuple(replace(c,parent_canonical_control_id="C:J0")
        if c.canonical_control_id=="C:E" else c for c in rig.controls))
    with pytest.raises(QualificationError,match="CONTROL_HIERARCHY_MISMATCH"):
        distribute_retarget_twist_v1(p,rig=broken,mechanics=mechanics,request=_request(1))


def test_midpoint_replay_rejects_mixed_rotation_that_does_not_preserve_pose():
    rig,mechanics=_parents(1)
    p=_proposal(rig,mechanics)
    end=p.tracks[1]
    mixed=replace(end,keys=(end.keys[0],replace(end.keys[1],
        rotation_quat_wxyz=_q((1.,1.,0.),.8))))
    p=seal_control_motion_proposal_v1(replace(p,tracks=(p.tracks[0],mixed)))
    with pytest.raises(QualificationError,match="REPLAY_POSE_DRIFT"):
        distribute_retarget_twist_v1(p,rig=rig,mechanics=mechanics,request=_request(1))
