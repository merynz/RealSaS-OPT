from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from compiler.realsas_compiler_core.motion_rotation_readout_v1 import (
    readout_direction_rotation_v1, solve_bounded_sequence_v1,
)
from compiler.realsas_compiler_core.motion_contact_fk_ik_v1 import correct_planted_anchor_fk_ik_v1
from compiler.realsas_compiler_core.motion_surface_refinement_v1 import select_surface_aware_twist_v1
from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
from compiler.realsas_compiler_core.control_motion_ir_v1 import seal_control_motion_proposal_v1
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_motion_chain_twist_distribution_v1 import _parents, _proposal, _request as twist_request
from tests.compiler.test_motion_contact_fk_ik_v1 import _stationary, _request
from tests.compiler.test_motion_contact_root_correction_v1 import _pose
from tests.compiler.test_control_motion_v2 import _mechanics
from tests.compiler.test_mechanics_control_solver_v1 import _mesh, _skin


def test_direction_readout_proper_rotation_and_rank_one_prior():
    p=Rotation.from_rotvec([.7,0.,0.]).as_matrix()
    R,report=readout_direction_rotation_v1([[1.,0.,0.]],[[1.,0.,0.]], [1.],p,.1)
    np.testing.assert_allclose(R,p,atol=1.e-10)
    assert report["direction_rank"]==1
    assert not report["unobserved_rotation_source_truth"]
    Q=Rotation.from_rotvec([0.,0.,.45]).as_matrix()
    R,_=readout_direction_rotation_v1(np.eye(3),Q.T,[1.,1.,1.],np.eye(3),1.e-6)
    assert np.linalg.det(R)==pytest.approx(1.)
    np.testing.assert_allclose(R,Q,atol=1.e-6)
    reflected=np.diag([-1.,1.,1.])
    R,_=readout_direction_rotation_v1(np.eye(3),reflected,[1.,1.,1.],np.eye(3),.1)
    assert np.linalg.det(R)==pytest.approx(1.)
    with pytest.raises(QualificationError,match="DIRECTION_DOMAIN"):
        readout_direction_rotation_v1([[0.,0.,0.]],[[1.,0.,0.]], [1.],p,.1)


def test_bounded_sequence_regularizes_corrections_not_base_motion():
    targets=[.2,.8,.2]
    args=dict(times=[0.,.3,1.],lower=[[-1.]]*3,upper=[[1.]]*3,scales=[1.],
        frame_residual=lambda i,x: x-targets[i],baseline_weight=.01,max_nfev=80)
    a,ra=solve_bounded_sequence_v1(**args,temporal_weight=.001)
    b,rb=solve_bounded_sequence_v1(**args,temporal_weight=.2)
    assert ra["objective_after"]<ra["objective_before"]
    assert rb["objective_after"]<rb["objective_before"]
    assert rb["correction_velocity_energy"]<ra["correction_velocity_energy"]
    assert np.max(np.abs(b))<=1.
    with pytest.raises(QualificationError,match="DOMAIN"):
        solve_bounded_sequence_v1(**{**args,"times":[0.,0.,1.]},temporal_weight=.2)


def test_direction_only_sequence_uses_real_mechanics_and_preserves_unaffected_root():
    rig,mechanics=_parents(2)
    p=_stationary(rig,mechanics)
    Q=Rotation.from_rotvec([0.,0.,.25]).as_matrix()
    req=_request()
    req["sequence_refinement"]={"baseline_weight":.01,"temporal_weight":.1,
        "direction_targets":[{"joint_id":"H0","rest_directions":np.eye(3).tolist(),
            "world_directions":[Q.T.tolist(),Q.T.tolist()],"weights":[1.,1.,1.],
            "prior_weight":1.e-5,"angular_tolerance_rad":.001}]}
    got=correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,request=req)
    report=got.metadata["contact_fk_ik_report"]
    assert report["sequence_refinement_report"]["objective_after"]<report["sequence_refinement_report"]["objective_before"]
    assert report["maximum_sampled_orientation_error_rad"]<.001
    assert not report["direction_evidence_independently_verified"]
    for t in (0.,.5,1.):
        a,b=_pose(p,rig,mechanics,t),_pose(got,rig,mechanics,t)
        np.testing.assert_allclose(a["J0"].solved_P,b["J0"].solved_P,atol=1.e-9)
        np.testing.assert_allclose(b["H0"].rotation_basis,Q,atol=.001)
    with pytest.raises(QualificationError,match="DIRECTION_TARGET_UNREACHABLE|OPTIMIZATION_NOT_CONVERGED"):
        correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,
            request={**req,"maximum_rotation_correction_rad":.02})


def _surface_fixture():
    mesh=_mesh()
    mesh=replace(mesh,vertices=tuple(replace(v,P=p) for v,p in zip(mesh.vertices,
        [(0.,1.,0.),(1.,1.,0.),(2.,1.1,0.)])))
    mesh=replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    rig,_=_parents(1)
    rig=replace(rig,mesh_lineage_hash=mesh.mesh_lineage_hash)
    skin=_skin(mesh,rig)
    skin=replace(skin,rows=tuple(replace(r,influences=((jid,1.),))
        for r,jid in zip(skin.rows,["J0","H0","E"])))
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    mechanics=replace(_mechanics(rig),skin_lineage_hash=skin.skin_lineage_hash)
    p=_proposal(rig,mechanics)
    # Pure axial twist isolates the surface effect from root travel.
    p=seal_control_motion_proposal_v1(replace(p,tracks=tuple(
        replace(tr,keys=tuple(replace(k,translation=(0.,0.,0.),
            rotation_quat_wxyz=(1.,0.,0.,0.) if tr.canonical_control_id=="C:J0" else k.rotation_quat_wxyz)
            for k in tr.keys)) for tr in p.tracks),loop=False))
    return mesh,rig,skin,mechanics,p


def test_native_surface_twist_search_reduces_strain_without_changing_anchor_pose():
    mesh,rig,skin,mechanics,p=_surface_fixture()
    got=select_surface_aware_twist_v1(p,mesh=mesh,rig=rig,skin=skin,mechanics=mechanics,
        twist_request=twist_request(1),max_candidates=8)
    report=got.metadata["surface_aware_twist_research_report"]
    assert report["status"]=="IMPROVED_MEASURED_STRAIN"
    assert report["selected_mean_squared_log_edge_strain"]<report["baseline_mean_squared_log_edge_strain"]
    assert report["selected_maximum_log_edge_strain"]<=report["baseline_maximum_log_edge_strain"]
    assert not report["visual_quality_proven"]
    assert not report["collision_proven"]
    for t in (0.,.5,1.):
        a,b=_pose(p,rig,mechanics,t),_pose(got,rig,mechanics,t)
        for jid in a:
            np.testing.assert_allclose(a[jid].solved_P,b[jid].solved_P,atol=1.e-8)
            if jid!="H0":np.testing.assert_allclose(a[jid].rotation_basis,b[jid].rotation_basis,atol=1.e-8)
    with pytest.raises(QualificationError,match="LINEAGE_DRIFT"):
        select_surface_aware_twist_v1(p,mesh=mesh,rig=rig,skin=replace(skin,skin_lineage_hash="bad"),
            mechanics=mechanics,twist_request=twist_request(1),max_candidates=8)


def test_surface_twist_rest_clip_is_explicit_no_improvement():
    mesh,rig,skin,mechanics,p=_surface_fixture()
    p=seal_control_motion_proposal_v1(replace(p,tracks=tuple(
        replace(tr,keys=tuple(replace(k,rotation_quat_wxyz=(1.,0.,0.,0.)) for k in tr.keys))
        for tr in p.tracks)))
    got=select_surface_aware_twist_v1(p,mesh=mesh,rig=rig,skin=skin,mechanics=mechanics,
        twist_request=twist_request(1),max_candidates=4)
    assert got.tracks==p.tracks
    assert got.metadata["surface_aware_twist_research_report"]["status"]=="NO_MEASURED_IMPROVEMENT"
