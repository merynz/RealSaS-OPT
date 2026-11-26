import torch
import models.rss_vnext.humanoid_reciprocal_skin_v1 as geo

def test_workspace_reuses_exact_values_and_rejects_mutated_geometry(monkeypatch):
    real=geo.surface_bone_segment_geodesic_v1
    calls=[]
    def counted(**kw):
        calls.append(1)
        return real(**kw)
    monkeypatch.setattr(geo,"surface_bone_segment_geodesic_v1",counted)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    j=torch.tensor([[0.,0.,0.],[.25,.25,0.]])
    args=dict(vertex_xyz=x,faces=f,joint_xyz=j,joint_parents=(-1,0))
    cache=geo.ExactGeodesicReplayWorkspaceV1()
    a=cache.evaluate(**args)
    b=cache.evaluate(**{**args,"vertex_xyz":x.clone(),"joint_xyz":j.clone()})
    assert len(calls)==1 and a[0] is b[0]
    x[1,0]=.9
    c=cache.evaluate(**args)
    assert len(calls)==2 and c[0] is not a[0]
    torch.testing.assert_close(c[0],real(**args,return_component_ids=True)[0])
    cache.clear()
    cache.evaluate(**args)
    assert len(calls)==3


def test_workspace_keys_include_geodesic_policy(monkeypatch):
    real=geo.surface_bone_geodesic_for_policy_v1
    calls=[]
    def counted(*,policy,**kwargs):
        calls.append(policy)
        return real(policy=policy,**kwargs)
    monkeypatch.setattr(geo,"surface_bone_geodesic_for_policy_v1",counted)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    j=torch.tensor([[.25,.25,.1]])
    args=dict(vertex_xyz=x,faces=f,joint_xyz=j,joint_parents=(-1,))
    cache=geo.ExactGeodesicReplayWorkspaceV1()
    old=cache.evaluate(**args)
    new=cache.evaluate(**args,policy="TRIANGLE_STEINER_V2")
    assert old[0] is not new[0]
    assert cache.evaluate(**args,policy="TRIANGLE_STEINER_V2")[0] is new[0]
    assert calls==["VERTEX_EDGE_V1","TRIANGLE_STEINER_V2"]
    assert not torch.allclose(old[0],new[0])
    cache.evaluate(**args)
    assert calls[-1]=="VERTEX_EDGE_V1"
