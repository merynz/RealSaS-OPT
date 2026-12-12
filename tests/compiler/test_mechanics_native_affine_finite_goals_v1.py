import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from compiler.realsas_compiler_core.mechanics_multigoal_solver_v1 import (
    solve_native_affine_material_goals_v1, _native_rotvec_left_jacobian_v1)


def _case():
    parents=(-1,0,1,0)
    T=np.array([[0.,0,0],[.2,.3,.1],[.1,.6,.2],[-.4,.1,.2]])
    base=Rotation.from_rotvec([[0.,0,0],[.4,.2,0],[.2,.1,-.1],[0,0,0]]).as_matrix()
    R=np.concatenate((base[...,0],base[...,1]),axis=-1)
    S=np.log(np.array([[2.,.7,1.4],[1.2,.9,1.],[1.,1.,1.],[1.,1.,1.]]))
    x=np.array([[.1,.2,.3],[.2,.6,.1],[-.3,.1,.8],[.3,-.4,.2]])
    skin=np.array([[.1,.3,.6,0],[0,.7,0,.3],[.2,0,.5,.3],[0,0,0,1.]])
    ib=np.broadcast_to(np.eye(4),(4,4,4)).copy();ib[2,:3,3]=[.1,.2,-.1]
    faces=np.array([[0,1,2],[1,2,3]]);pairs=np.array([[0,1]])
    beta=np.array([[[.2,.3,.5],[.4,.1,.5]]]);anchor=np.array([2])
    def target(q):
        L=np.broadcast_to(np.eye(4),(4,4,4)).copy();b=base.copy()
        b[1]=Rotation.from_rotvec([q[0],q[1],0]).as_matrix()@b[1]
        b[3]=Rotation.from_rotvec([0.,0,.1]).as_matrix()@b[3]
        L[:,:3,:3]=b*np.exp(S)[:,None,:];L[:,:3,3]=T
        W=L.copy()
        for i,p in enumerate(parents):
            if p>=0:W[i]=W[p]@L[i]
        posed=np.einsum('vj,jcd,vd->vc',skin,(W@ib)[:,:3],np.c_[x,np.ones(len(x))]);pt=(posed[faces[pairs]]*beta[...,None]).sum(-2)
        return np.linalg.solve(W[anchor,:3,:3],(pt[:,0]-pt[:,1])[...,None]).squeeze(-1)
    kw=dict(bind_xyz=x,skin=skin,inverse_bind=ib,faces=faces,face_pairs=pairs,
        barycentric=beta,output_origin_offset=np.array([.1,.2,.3]),anchor_actions=anchor,
        target_local_gap=target([.13,-.17]),action_axes=[(1,np.array([1.,0,0])),(1,np.array([0.,1,0]))],
        fixed_rotvecs={3:np.array([0.,0,.1])},lower_radians=np.array([-.3,-.3]),
        upper_radians=np.array([.3,.3]),initial_parameters=np.array([-.06,.09]),
        tolerance=1e-8,verify_analytic_jacobian=True)
    return (parents,T,R,S),kw


def test_so3_left_jacobian_nonzero():
    v=np.array([.5,-.3,.2]);D=Rotation.from_rotvec(v).as_matrix();h=1e-6
    num=np.column_stack([Rotation.from_matrix(Rotation.from_rotvec(v+d).as_matrix()@D.T).as_rotvec()/h for d in h*np.eye(3)])
    assert np.max(abs(num-_native_rotvec_left_jacobian_v1(v)))<1e-6
    assert np.array_equal(_native_rotvec_left_jacobian_v1(np.zeros(3)),np.eye(3))


def test_native_finite_multiaxis_goal_and_immutability():
    args,kw=_case();before=[v.copy() for v in args[1:]]
    r=solve_native_affine_material_goals_v1(*args,**kw)
    assert r['status']=='PASS_DIAGNOSTIC_GOAL'
    assert np.max(r['final_pair_residual_l2'])<1e-8 and r['jacobian_max_abs']<1e-7
    assert np.allclose(r['parameters_rad'],[.13,-.17],atol=1e-6)
    assert all(np.array_equal(v,w) for v,w in zip(args[1:],before))
    assert not r['legal_dof_qualified'] and not r['training_admission']


def test_unsatisfied_goal_does_not_publish_pose():
    args,kw=_case();kw['target_local_gap']=np.array([[10.,10.,10.]])
    r=solve_native_affine_material_goals_v1(*args,**kw)
    assert r['status']=='HOLD_RESIDUAL' and all(r[k] is None for k in ('worlds','points','rotation6d'))


def test_duplicate_basis_and_fixed_overlap_rejected():
    args,kw=_case();kw['action_axes']=[(1,np.array([1.,0,0])),(1,np.array([1.,0,0]))]
    with pytest.raises(ValueError,match='BASIS'):solve_native_affine_material_goals_v1(*args,**kw)
    args,kw=_case();kw['fixed_rotvecs']={1:np.zeros(3)}
    with pytest.raises(ValueError,match='FIXED_ACTION'):solve_native_affine_material_goals_v1(*args,**kw)


def test_chart_cut_and_resource_fail_closed():
    args,kw=_case();kw['upper_radians']=np.array([3.,3.])
    with pytest.raises(ValueError,match='CHART_BOX'):solve_native_affine_material_goals_v1(*args,**kw)
    args,kw=_case();kw['max_nfev']=201
    with pytest.raises(ValueError,match='POLICY'):solve_native_affine_material_goals_v1(*args,**kw)
