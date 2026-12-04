import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.material_slr_v1 import MaterialSLRReadoutV1,MaterialSLRPartitionPolicyV1,partition_material_slr_v1
from models.rss_vnext.material_instance_mechanics_v1 import measure_instance_mechanics_v1


def test_instance_skin_support_does_not_infer_attachment_or_ignore_small_influence():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    f=torch.tensor([[0,1,2],[0,3,1]])
    pred=MaterialSLRReadoutV1(torch.zeros(2,4),torch.eye(2))
    partition=partition_material_slr_v1(pred,policy=MaterialSLRPartitionPolicyV1(1.,-1.,100),faces=f)
    w=torch.tensor([[1.,0.],[1.,0.],[1.,0.],[.999,.001]])
    o=dict(faces=f,slr_partition=partition,slr_prediction=pred,
        bind_view=SimpleNamespace(xyz=x[None]),mechanics={"hard":w[None]})
    result=measure_instance_mechanics_v1(o,max_instance_joint_entries=4)
    assert result.rigid_joint_candidate.tolist()==[0,-1]
    assert result.shared_raw_vertex_mask.tolist()==[True,True,False,False]
    torch.testing.assert_close(result.joint_mass.sum(-1),result.bind_area)
    assert float(result.joint_mass[1,1])>0
    with pytest.raises(ValueError,match="BINDING_HOLD"):
        measure_instance_mechanics_v1(dict(o,faces=f.flip(0)),max_instance_joint_entries=4)
