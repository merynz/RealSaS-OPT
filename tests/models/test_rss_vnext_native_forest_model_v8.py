import pytest
import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISSequenceV6,RigProgramEventV6,RigTokenKindV6
from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import candidate_dynamic_body_roles_v2,source_body_path_mask_v2
from models.rss_vnext.humanoid_reciprocal_skin_v1 import (
    axis_joint_rest_from_sequence_v1,axis_joint_rest_from_cas_events_v1,
    surface_bone_geodesic_for_policy_v1,ExactGeodesicReplayWorkspaceV1)
from models.rss_vnext.skeleton_topological_chains_v1 import skeleton_topological_chains_v1
from models.rss_vnext.hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1


def test_forest_role_scope_and_exact_axis_replay():
    roles=(-1,0,1)
    parents=(-1,0,-1,2)
    def run(new_parent):
        return candidate_dynamic_body_roles_v2(role_parents=roles,joint_parents=parents,
            joint_roles=(0,1,-1,-1),new_parent=new_parent,allow_forest=True)
    assert run(-1)==(-1,) and run(3)==(-1,) and run(1)==(-1,2)
    kw=dict(joint_parents=torch.tensor(parents),role_parents=roles,allow_forest=True)
    assert source_body_path_mask_v2(joint_roles=torch.tensor([0,1,-1,-1]),**kw).tolist()==[True,True,False,False]
    with pytest.raises(ValueError,match="ANCESTRY"):
        source_body_path_mask_v2(joint_roles=torch.tensor([0,-1,1,-1]),**kw)
    with pytest.raises(ValueError,match="ACROSS_ROOTS"):
        source_body_path_mask_v2(joint_roles=torch.tensor([1,-1,2,-1]),**kw)
    c=AXISRigProgramConfigV6(scene_dim=8,allow_deform_forest=True)
    assert AXISRigProgramConfigV6.from_dict(c.to_dict()).allow_deform_forest
    events=[RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(i,i,i),pointer_a=p) for i,p in enumerate(parents)]
    seq=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    x,p=axis_joint_rest_from_sequence_v1(seq,c)
    y,q=axis_joint_rest_from_cas_events_v1([dict(kind=int(e.kind),coord_indices=list(e.coord_indices),pointer_a=e.pointer_a) for e in events],c)
    assert p==q==parents and torch.equal(x,y)
    legacy=AXISRigProgramConfigV6(scene_dim=8)
    assert "allow_deform_forest" not in legacy.to_dict()
    with pytest.raises(ValueError,match="PARENT_GRAPH_INVALID"):
        axis_joint_rest_from_sequence_v1(seq,legacy)


def test_forest_structural_context_and_isolated_root():
    parents=(-1,0,1,-1,3,-1)
    graph=skeleton_topological_chains_v1(parents,allow_forest=True)
    assert graph.paths==((0,1,2),(3,4),(5,))
    with pytest.raises(ValueError,match="ROOT_COUNT"):
        skeleton_topological_chains_v1(parents)
    head=HierarchicalSkeletonEncoderV1(8,allow_forest=True)
    x=torch.randn(1,6,8,requires_grad=True)
    y=head(x,parents)
    y[:,:3].square().sum().backward()
    assert torch.equal(x.grad[:,3:],torch.zeros_like(x.grad[:,3:]))
    assert bool(torch.isfinite(y).all())


@pytest.mark.parametrize("policy",["VERTEX_EDGE_V1","TRIANGLE_STEINER_V2"])
def test_forest_geodesic_root_columns_equal_independent_point_seeds(policy):
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [4.,0.,0.],[5.,0.,0.],[4.,1.,0.]])
    f=torch.tensor([[0,1,2],[3,4,5]])
    j=torch.tensor([[.1,.1,.2],[4.1,.1,.2]])
    kw=dict(vertex_xyz=x,faces=f,joint_xyz=j,joint_parents=(-1,-1),policy=policy)
    g=surface_bone_geodesic_for_policy_v1(**kw,allow_forest=True)
    for i in range(2):
        a=surface_bone_geodesic_for_policy_v1(vertex_xyz=x,faces=f,joint_xyz=j[i:i+1],joint_parents=(-1,),policy=policy)
        torch.testing.assert_close(g[:,i],a[:,0])
    cache=ExactGeodesicReplayWorkspaceV1()
    got,_=cache.evaluate(**kw,allow_forest=True)
    torch.testing.assert_close(g,got)
    with pytest.raises(ValueError,match="DOMAIN|INVALID"):
        cache.evaluate(**kw)
