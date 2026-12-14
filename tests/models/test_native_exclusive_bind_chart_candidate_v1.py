import numpy as np
from tools.truth_foundry.native_exclusive_bind_chart_candidate_v1 import factor

def sample(mixed=False,cross=False):
    w=np.repeat(np.eye(4)[None],3,axis=0);w[1,:3,:3]*=100;w[1,:3,3]=[1,2,3]
    ib=np.repeat(np.eye(4)[None],3,axis=0);ib[2,:3,:3]*=2
    x=np.array([[0,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0]],float)
    ix=np.array([[0,1]]*3+[[1,0]]*3);wt=np.array([[1.,0.]]*6)
    if mixed:wt[3]=[.5,.5]
    faces=np.array([[0,1,2],[3,4,5]] if not cross else [[0,1,3],[3,4,5]])
    p=dict(xc=x,ix=ix,w=wt,f=faces,host=None)
    return w,np.arange(3),ib,[p]

def replay(w,ib,p,x):
    m=(w@ib)[p['ix']];return ((np.einsum('vkij,vj->vki',m[:,:,:3,:3],x)+m[:,:,:3,3])*p['w'][...,None]).sum(1)

def test_exclusive_exact_replay_random_affine():
    w,pal,ib,parts=sample();r=factor(w,pal,ib,parts,1.)
    assert [c['node'] for c in r['charts']]==[1]
    assert r['unknown']==[2] and not r['blocked']
    rng=np.random.default_rng(9)
    for _ in range(30):
        q=w.copy();q[:,:3,:3]+=rng.normal(size=(3,3,3));q[:,:3,3]+=rng.normal(size=(3,3))
        np.testing.assert_allclose(replay(q,ib,parts[0],parts[0]['xc']),replay(q@r['Di'],r['ib'],parts[0],r['parts'][0]['x_new']),atol=1e-12,rtol=1e-12)
    np.testing.assert_array_equal(parts[0]['ix'],r['parts'][0]['ix']);np.testing.assert_array_equal(parts[0]['w'],r['parts'][0]['w']);np.testing.assert_array_equal(parts[0]['f'],r['parts'][0]['f'])

def test_mixed_support_blocks_chart():
    w,pal,ib,parts=sample(mixed=True);r=factor(w,pal,ib,parts,1.)
    assert not r['charts'] and r['blocked'][0]['node']==1

def test_cross_face_blocks_chart():
    w,pal,ib,parts=sample(cross=True);r=factor(w,pal,ib,parts,1.)
    assert not r['charts'] and r['blocked'][0]['node']==1

def test_derived_rigid_host_default_chart_is_not_original_bind():
    w,pal,ib,parts=sample();p=parts[0];a=dict(p,xc=p['xc'][:3],ix=p['ix'][:3],w=p['w'][:3],f=p['f'][:1]);b=dict(p,xc=p['xc'][3:],ix=p['ix'][3:],w=p['w'][3:],f=p['f'][1:]-3,host=1);r=factor(w,pal,ib,[a,b],1.)
    assert not r['charts'][0]['original_skin_bind'];np.testing.assert_allclose(r['B'][1],w[1]@r['Di'][1])
