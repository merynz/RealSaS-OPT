import numpy as np
import pytest

from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import (
    prepare_surface_self_contact_topology_v1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_surface_swept_guard_v1 import (
    certify_linear_surface_sweep_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def _pos(**kw):
    return {k:np.asarray(v,dtype=float) for k,v in kw.items()}


def test_swept_vertex_triangle_detects_tunneling_despite_separated_endpoints():
    topology=prepare_surface_self_contact_topology_v1((("a","b","c"),),())
    start=_pos(a=(-1,-1,0),b=(1,-1,0),c=(0,1,0),p=(0,0,1))
    end={**start,"p":np.array([0.,0.,-1.])}
    with pytest.raises(QualificationError,match="SWEEP_UNRESOLVED:VT"):
        certify_linear_surface_sweep_v1(start,end,topology)
    clear={**start,"p":np.array([0.,0.,.1])}
    assert certify_linear_surface_sweep_v1(start,clear,topology).candidate_pairs==0


def test_swept_edge_edge_rejects_transverse_crossing_and_certifies_rigid_motion():
    topology=prepare_surface_self_contact_topology_v1((),(("a","b",2.),("c","d",2.)))
    start=_pos(a=(-1,0,0),b=(1,0,0),c=(0,-1,1),d=(0,1,1))
    end={**start,"c":np.array([0.,-1.,-1.]),"d":np.array([0.,1.,-1.])}
    with pytest.raises(QualificationError,match="SWEEP_UNRESOLVED:EE"):
        certify_linear_surface_sweep_v1(start,end,topology)
    shift=np.array([0.,0.,-3.])
    # Swept AABBs overlap, but their relative separation is invariant.
    moved={j:p+shift for j,p in start.items()}
    receipt=certify_linear_surface_sweep_v1(start,moved,topology)
    assert receipt.candidate_pairs==1
    assert receipt.interval_visits==1


def test_adjacent_faces_are_not_misclassified_as_self_contact():
    topology=prepare_surface_self_contact_topology_v1((("a","b","c"),),
        (("a","b",1.),("a","c",1.),("b","c",1.),("a","p",1.)))
    start=_pos(a=(-1,-1,0),b=(1,-1,0),c=(0,1,0),p=(0,0,1))
    end={**start,"p":np.array([0.,0.,-1.])}
    assert certify_linear_surface_sweep_v1(start,end,topology).candidate_pairs==0


def test_opt_in_guard_is_executed_in_surface_step_and_bound_to_policy(monkeypatch):
    from dataclasses import replace
    from compiler.realsas_compiler_core import mechanics_xpbd_surface_v1 as surface
    from tests.compiler.test_mechanics_xpbd_surface_v1 import _setup,_simulate
    parents,domain,policy,primary=_setup(gravity_xyz=(0.,0.,0.),self_collision_thickness=.005)
    enabled=replace(policy,self_collision_swept_guard=True)
    old=_simulate(parents,domain,policy,primary)
    initial=_simulate(parents,domain,enabled,primary)
    assert old.state.policy_hash!=initial.state.policy_hash
    calls=[]
    original=surface.certify_linear_surface_sweep_v1
    def spy(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(surface,"certify_linear_surface_sweep_v1",spy)
    out=_simulate(parents,domain,enabled,primary,previous_state=initial.state,dt_seconds=1./60.)
    assert len(calls)==2
    assert out.metadata["self_contact_linear_substep_sweep_guard_passed"] is True
    assert out.metadata["self_contact_continuous_projection_performed"] is False
    with pytest.raises(QualificationError,match="SWEEP_POLICY_INVALID"):
        _simulate(parents,domain,replace(enabled,self_collision_thickness=0.),primary)


def test_swept_bvh_matches_reference_on_sparse_moving_mesh():
    faces=[];edges=[];start={}
    for i in range(32):
        names=tuple(f"{i}:{j}" for j in range(3))
        faces.append(names)
        edges.extend((names[j],names[(j+1)%3],1.) for j in range(3))
        for j,p in enumerate(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.))):
            start[names[j]]=np.array(p)+np.array([4.*i,0.,0.])
    topology=prepare_surface_self_contact_topology_v1(tuple(faces),tuple(edges))
    end={j:p+np.array([.1,.2,.3]) for j,p in start.items()}
    a=certify_linear_surface_sweep_v1(start,end,topology,_reference_scan=True)
    b=certify_linear_surface_sweep_v1(start,end,topology)
    assert a.candidate_pairs==b.candidate_pairs==0
    assert a.interval_visits==b.interval_visits
    assert b.broadphase_visits<a.broadphase_visits


def test_swept_bvh_accepts_sparse_workload_above_old_quadratic_bound():
    faces=[];edges=[];start={}
    for i in range(600):
        names=tuple(f"{i}:{j}" for j in range(3))
        faces.append(names)
        edges.extend((names[j],names[(j+1)%3],1.) for j in range(3))
        for j,p in enumerate(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.))):
            start[names[j]]=np.array(p)+np.array([4.*i,0.,0.])
    topology=prepare_surface_self_contact_topology_v1(tuple(faces),tuple(edges))
    with pytest.raises(QualificationError,match="BROADPHASE_RESOURCE_BOUND"):
        certify_linear_surface_sweep_v1(start,start,topology,_reference_scan=True)
    receipt=certify_linear_surface_sweep_v1(start,start,topology)
    assert receipt.candidate_pairs==0
    assert receipt.broadphase_visits<200_000


def test_swept_positive_clearance_and_recovery_reject_crossing_without_moving_pins():
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_swept_guard_v1 import recover_linear_surface_sweep_v1
    topology=prepare_surface_self_contact_topology_v1((("a","b","c"),),())
    start=_pos(a=(-1,-1,0),b=(1,-1,0),c=(0,1,0),p=(0,0,1))
    end={**start,"p":np.array([0.,0.,-1.])}
    near={**start,"p":np.array([0.,0.,.05])}
    assert certify_linear_surface_sweep_v1(start,near,topology).candidate_pairs==0
    for reference in (True,False):
        with pytest.raises(QualificationError,match="SWEEP_UNRESOLVED:VT"):
            certify_linear_surface_sweep_v1(start,near,topology,clearance=.1,_reference_scan=reference)
    visited=[]
    def endpoint(candidate):
        visited.append(candidate["p"].copy())
        return candidate["p"][2]>.6
    got,receipt=recover_linear_surface_sweep_v1(start,end,topology,
        dynamic_ids=("p",),clearance=.1,max_pairs=32,accept_endpoint=endpoint)
    assert receipt.accepted_fraction==.125 and receipt.rejected_attempts==3
    assert len(visited)==2
    np.testing.assert_array_equal(got["p"],[0.,0.,.75])
    for j in ("a","b","c"):np.testing.assert_array_equal(got[j],start[j])
    np.testing.assert_array_equal(end["p"],[0.,0.,-1.])
    with pytest.raises(QualificationError,match="RECOVERY_UNQUALIFIED"):
        recover_linear_surface_sweep_v1(start,end,topology,dynamic_ids=("p",),
            clearance=.1,max_pairs=32,accept_endpoint=lambda _:False,maximum_backtracks=2)
    with pytest.raises(QualificationError,match="MOVING_PIN_UNSUPPORTED"):
        recover_linear_surface_sweep_v1(start,{**end,"a":start["a"]+1.},topology,
            dynamic_ids=("p",),clearance=.1,max_pairs=32,accept_endpoint=lambda _:True)


def test_recovery_policy_executes_in_real_surface_step_without_unnecessary_truncation():
    from dataclasses import replace
    from tests.compiler.test_mechanics_xpbd_surface_v1 import _setup,_simulate
    parents,domain,policy,primary=_setup(gravity_xyz=(0.,0.,0.),self_collision_thickness=.005,
        self_collision_swept_guard=True,self_collision_swept_recovery=True)
    initial=_simulate(parents,domain,policy,primary)
    got=_simulate(parents,domain,policy,primary,previous_state=initial.state,dt_seconds=1./60.)
    assert got.status=="PASS_XPBD_SURFACE_RUNTIME"
    assert got.metadata["self_contact_swept_recovery_minimum_fraction"]==1.
    assert got.metadata["self_contact_swept_recovery_rejected_attempts"]==0
    assert got.metadata["self_contact_impulse_recovery_performed"] is False
    assert got.metadata["self_contact_linear_clearance_lower_bound"]>0.
    with pytest.raises(QualificationError,match="RECOVERY_POLICY_INVALID"):
        _simulate(parents,domain,replace(policy,self_collision_swept_guard=False),primary)


def test_moving_pin_recovery_retains_prescribed_endpoint_and_rechecks_full_chord():
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_swept_guard_v1 import recover_linear_surface_sweep_v1
    topology=prepare_surface_self_contact_topology_v1((("a","b","c"),),())
    start=_pos(a=(-1,-1,0),b=(1,-1,0),c=(0,1,0),p=(0,0,1))
    end={j:p+np.array([0.,0.,.1]) for j,p in start.items()}
    end["p"]=np.array([0.,0.,-1.])
    got,receipt=recover_linear_surface_sweep_v1(start,end,topology,
        dynamic_ids=("p",),clearance=.1,max_pairs=32,
        accept_endpoint=lambda _:True,allow_moving_pins=True)
    assert receipt.moving_pins is True
    assert receipt.accepted_fraction==.25
    for j in ("a","b","c"):np.testing.assert_array_equal(got[j],end[j])
    np.testing.assert_array_equal(got["p"],[0.,0.,.5])
    certify_linear_surface_sweep_v1(start,got,topology,clearance=.1)
    # Moving pins can themselves force a crossing. No dynamic retry may
    # change the prescribed endpoints or claim this trajectory was safe.
    impossible={j:p+np.array([0.,0.,2.]) for j,p in start.items()}
    impossible["p"]=start["p"].copy()
    with pytest.raises(QualificationError,match="RECOVERY_UNQUALIFIED"):
        recover_linear_surface_sweep_v1(start,impossible,topology,dynamic_ids=("p",),
            clearance=.1,max_pairs=32,accept_endpoint=lambda _:True,
            allow_moving_pins=True,maximum_backtracks=2)


def test_moving_pin_recovery_policy_preserves_actual_lbs_anchors():
    from dataclasses import replace
    from tests.compiler.test_mechanics_xpbd_surface_v1 import _setup,_simulate
    parents,domain,policy,primary=_setup(gravity_xyz=(0.,0.,0.),self_collision_thickness=.005,
        self_collision_swept_guard=True,self_collision_swept_recovery=True,
        self_collision_swept_recovery_moving_pins=True)
    initial=_simulate(parents,domain,policy,primary)
    shifted=replace(primary,positions=tuple(tuple(np.asarray(p)+[.00001,0.,0.])
        for p in primary.positions))
    got=_simulate(parents,domain,policy,shifted,previous_state=initial.state,dt_seconds=1./120.)
    assert got.status=="PASS_XPBD_SURFACE_RUNTIME"
    assert got.metadata["self_contact_moving_pin_substeps"]==1
    for j,p in got.state.pinned_positions:
        index=primary.canonical_mesh_vertex_ids.index(j)
        np.testing.assert_array_equal(p,shifted.positions[index])
