import pytest
import torch
from models.rss_vnext.material_slr_v1 import (
    MaterialSLRReadoutV1,MaterialSLRPartitionPolicyV1,partition_material_slr_v1,
)
from models.rss_vnext.student_layered_raster_v1 import opaque_subset_face_owner_v1


def test_partition_same_role_distinct_instances_and_permutation():
    e=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    role=torch.zeros(4,4)
    p=MaterialSLRPartitionPolicyV1(1.,-1.,100)
    q=partition_material_slr_v1(MaterialSLRReadoutV1(role,e),policy=p)
    assert q.instance_count==2
    assert q.face_instance_ids.tolist()==[0,0,1,1]
    perm=torch.tensor([3,0,2,1])
    z=partition_material_slr_v1(MaterialSLRReadoutV1(role[perm],e[perm]),policy=p)
    ids=q.face_instance_ids[perm]
    assert torch.equal(ids[:,None]==ids[None],z.face_instance_ids[:,None]==z.face_instance_ids[None])


def test_partition_rejects_nontransitive_positive_chain():
    e=torch.tensor([[1.,0.],[.8,.6],[.28,.96]])
    p=MaterialSLRPartitionPolicyV1(1.,-1.,100)
    with pytest.raises(ValueError,match="NONTRANSITIVE_OR_AMBIGUOUS"):
        partition_material_slr_v1(MaterialSLRReadoutV1(torch.zeros(3,4),e),policy=p)


def test_same_camera_removal_reveals_original_back_face_id():
    xy=torch.tensor([[-.8,-.8],[.8,-.8],[0.,.8]])
    a=torch.cat((xy,torch.full((3,1),-.5),torch.ones(3,1)),1)
    b=torch.cat((xy,torch.full((3,1),.5),torch.ones(3,1)),1)
    clip=torch.cat((a,b))[None]
    f=torch.tensor([[0,1,2],[3,4,5]])
    kw=dict(clip=clip,faces=f,height=16,width=16,max_faces=2)
    full=opaque_subset_face_owner_v1(keep=torch.tensor([True,True]),**kw)
    reveal=opaque_subset_face_owner_v1(keep=torch.tensor([False,True]),**kw)
    assert bool((full==0).any())
    assert bool((reveal[full==0]==1).all())
    empty=opaque_subset_face_owner_v1(keep=torch.tensor([False,False]),**kw)
    assert bool((empty==-1).all())
