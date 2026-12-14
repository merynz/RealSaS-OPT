import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from compiler.realsas_compiler_core.mechanics_multigoal_solver_v1 import native_affine_material_goal_jacobian_v1


def _case():
    parents=(-1,0,1,0)
    local=np.broadcast_to(np.eye(4),(4,4,4)).copy()
    local[0,:3,:3]=np.diag([2.,.7,1.4])
    local[1,:3,:3]=Rotation.from_rotvec([.4,.2,0]).as_matrix()@np.diag([1.2,.9,1.])
    local[1:,:3,3]=[[.2,.3,.1],[.1,.6,.2],[-.4,.1,.2]]
    x=np.array([[.1,.2,.3],[.2,.6,.1],[-.3,.1,.8],[.3,-.4,.2]])
    skin=np.array([[.1,.3,.6,0],[0,.7,0,.3],[.2,0,.5,.3],[0,0,0,1.]])
    ib=np.broadcast_to(np.eye(4),(4,4,4)).copy();ib[2,:3,3]=[.1,.2,-.1]
    faces=np.array([[0,1,2],[1,2,3]]);pairs=np.array([[0,1]])
    beta=np.array([[[.2,.3,.5],[.4,.1,.5]]]);anchor=np.array([2]);target=np.array([[.2,.1,-.3]])
    def world(k=None,u=None,t=0.):
        L=local.copy()
        if k is not None:L[k,:3,:3]=Rotation.from_rotvec(t*u).as_matrix()@L[k,:3,:3]
        W=L.copy()
        for i,p in enumerate(parents):
            if p>=0:W[i]=W[p]@L[i]
        return W
    def res(w):
        posed=np.einsum('vj,jcd,vd->vc',skin,(w@ib)[:,:3],np.c_[x,np.ones(len(x))]);pt=(posed[faces[pairs]]*beta[...,None]).sum(-2)
        return pt[:,0]-pt[:,1]-np.einsum('aij,aj->ai',w[anchor,:3,:3],target)
    return world,res,(parents,ib,x,skin,faces,pairs,beta,anchor,target)


def test_affine_mixed_skin_and_moving_anchor():
    world,res,args=_case();columns=[(0,np.array([1.,0,0])),(1,np.array([0.,1,0])),(2,np.array([0.,0,1])),(3,np.array([1.,0,0]))]
    a=native_affine_material_goal_jacobian_v1(world(),*args,columns)
    h=1e-5;num=np.stack([(res(world(k,u,h))-res(world(k,u,-h)))/(2*h) for k,u in columns],axis=-1)
    assert np.max(abs(a-num))<1e-9


def test_bad_axis_rejected():
    world,_,args=_case()
    with pytest.raises(ValueError,match='AXIS'):
        native_affine_material_goal_jacobian_v1(world(),*args,[(1,[2.,0.,0.])])


def test_bad_address_rejected():
    world,_,args=_case();args=list(args);args[5]=np.array([[0,9]])
    with pytest.raises(ValueError,match='DOMAIN'):
        native_affine_material_goal_jacobian_v1(world(),*args,[(1,[1.,0.,0.])])
