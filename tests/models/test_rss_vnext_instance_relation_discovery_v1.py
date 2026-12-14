import pytest
import torch
from models.rss_vnext.material_instance_mechanics_v1 import (
    InstanceRelationDiscoveryPolicyV1, discover_indexed_instance_relations_v1)

def test_indexed_relation_discovery_no_anchor_and_no_physical_authority():
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
        [0.,0.,.01],[1.,0.,.01],[0.,1.,.01],
        [0.,0.,.02],[1.,0.,.02],[0.,1.,.02]],dtype=torch.float64)
    faces=torch.arange(9).reshape(3,3)
    skin=torch.nn.functional.one_hot(torch.tensor([0]*6+[1]*3),2).double()
    ids=torch.tensor([8,9,-1])
    policy=InstanceRelationDiscoveryPolicyV1()
    r=discover_indexed_instance_relations_v1(xyz,faces,skin,ids,policy=policy)
    assert r["instance_count"]==2 and r["unknown_faces"]==1
    assert len(r["candidates"])==1
    row=r["candidates"][0]
    assert row["face_pair"]==(0,1)
    assert abs(row["sampled_distance"]-.01)<1e-12
    assert row["primary_transport"]=="SAME_EXACT_CARRIER"
    assert not row["activation"] and not row["contact_qualified"]
    assert not r["training_admission"] and not r["physical_authority"]
    skin[3:6]=torch.tensor([0.,1.],dtype=skin.dtype)
    q=discover_indexed_instance_relations_v1(xyz,faces,skin,ids,policy=policy)
    assert q["candidates"][0]["primary_transport"]=="NOT_ESTABLISHED"
    with pytest.raises(ValueError,match="BUDGET_HOLD"):
        discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
            policy=InstanceRelationDiscoveryPolicyV1(max_samples=1))


def test_relation_pair_budget_counts_only_spatially_relevant_pairs():
    # All 66 group pairs would exceed the old budget. Exactly one overlaps.
    triangle=torch.tensor([[0.,0.,0.],[.05,0.,0.],[0.,.05,0.]],dtype=torch.float64)
    offsets=torch.tensor([[0.,0.,0.],[0.,0.,.01]]+
        [[float(i),0.,0.] for i in range(1,11)],dtype=torch.float64)
    xyz=(triangle[None]+offsets[:,None]).reshape(-1,3)
    faces=torch.arange(len(xyz)).reshape(-1,3)
    skin=torch.ones((len(xyz),1),dtype=xyz.dtype)
    ids=torch.arange(len(faces))
    # Intentionally reverse group order relative to x; preserve native IDs.
    ids=ids.flip(0)
    small=discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
        policy=InstanceRelationDiscoveryPolicyV1(max_instance_pairs=1))
    large=discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
        policy=InstanceRelationDiscoveryPolicyV1(max_instance_pairs=100))
    assert small==large
    assert small["instance_pairs_tested"]==1
    assert small["candidates"][0]["face_pair"]==(1,0)
    assert small["candidates"][0]["instance_ids"]==(10,11)
    assert not small["physical_authority"]
    with pytest.raises(ValueError,match="BROADPHASE_BUDGET_HOLD"):
        discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
            policy=InstanceRelationDiscoveryPolicyV1(max_broadphase_checks=1))
    xyz[6:9]=triangle+torch.tensor([0.,0.,.02],dtype=xyz.dtype)
    with pytest.raises(ValueError,match="RELATION_BUDGET_HOLD"):
        discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
            policy=InstanceRelationDiscoveryPolicyV1(max_instance_pairs=1))


def test_relation_patch_budget_keeps_spatially_separate_regions_of_same_pair():
    triangle=torch.tensor([[0.,0.,0.],[.02,0.,0.],[0.,.02,0.]],dtype=torch.float64)
    # Separate raw native triangles at coincident positions; never weld.
    offsets=torch.tensor([[0.,0.,0.]]*3+[[1.,0.,0.]]*3+
        [[0.,0.,.001]]*3+[[1.,0.,.002]]*3,dtype=torch.float64)
    xyz=(triangle[None]+offsets[:,None]).reshape(-1,3)
    faces=torch.arange(len(xyz)).reshape(-1,3)
    ids=torch.tensor([0]*6+[1]*6)
    skin=torch.ones((len(xyz),1),dtype=xyz.dtype)
    old=discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
        policy=InstanceRelationDiscoveryPolicyV1(max_candidates_per_pair=2,patch_radius_fraction=0.))
    new=discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
        policy=InstanceRelationDiscoveryPolicyV1(max_candidates_per_pair=2,patch_radius_fraction=.5))
    assert len(old["candidates"])==len(new["candidates"])==2
    assert all(q["face_pair"][0]<3 for q in old["candidates"])
    assert {q["face_pair"][0]//3 for q in new["candidates"]}=={0,1}
    assert new["proposal_policy"]=="TWO_ENDPOINT_SPATIAL_PATCH_V1"
    assert new["represented_sample_face_pairs"]+new["unrepresented_sample_face_pairs"]==new["distinct_sample_face_pairs"]
    assert all(q["patch_member_count"]>=1 and q["patch_local_refinement_required"]
        and not q["activation"] and not q["contact_qualified"] for q in new["candidates"])
    assert sum(q["patch_member_count"] for q in new["candidates"])==new["represented_sample_face_pairs"]
    with pytest.raises(ValueError,match="RELATION_POLICY"):
        discover_indexed_instance_relations_v1(xyz,faces,skin,ids,
            policy=InstanceRelationDiscoveryPolicyV1(patch_radius_fraction=1.1))
