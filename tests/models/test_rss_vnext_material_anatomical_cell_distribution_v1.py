import torch
from models.rss_vnext.material_anatomical_cell_distribution_v1 import AnatomicalCellDistributionV1
from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1, MaterialRecordStructureV1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1


def test_discrete_logistic_normalized_and_far_cells_have_gradients():
    m=AnatomicalCellDistributionV1(8,components=2)
    memory=torch.randn(1,5,8)
    params=m.parameters_from_memory(memory)
    one=(torch.zeros(1,dtype=torch.double),torch.zeros(1,3,dtype=torch.double),torch.ones(1,3,dtype=torch.double))
    x=torch.arange(-16,17)
    cells=torch.cartesian_prod(x,x,x)
    assert abs(float(m.log_prob(cells,one).exp().sum())-1.)<1e-6
    far=torch.tensor([[100,-200,0],[100,-200,0],[-400,20,1]])
    loss=-m.log_prob(far,params).mean()
    loss.backward()
    assert bool(torch.isfinite(loss))
    assert bool(torch.isfinite(m.head[-1].weight.grad).all())
    assert float(m.head[-1].weight.grad.abs().sum())>0


def test_existing_flow_accepts_far_canonical_support_and_uses_multiset():
    p=MaterialRecordPolicyV1((0.,0.,0.),.25,4,"ANATOMICAL_REFERENCE_V1")
    flow=MaterialRecordFlowV1(width=8,surface_width=4,articulation_width=7,
        heads=2,layers=1,policy=p,record_cap=32,joint_cap=16)
    memory=torch.randn(1,5,8)
    cells=torch.tensor([[40,0,0],[40,0,0],[-100,8,2]])
    d=MaterialRecordStructureV1(cells,2)
    a=flow.structure_loss(d,memory)
    b=flow.structure_loss(MaterialRecordStructureV1(cells.flip(0),2),memory)
    torch.testing.assert_close(a["cell_nll"],b["cell_nll"])
    a["structure_nll"].backward()
    assert flow.lattice.numel()==0
    assert flow.cell_distribution.head[-1].weight.grad is not None
    d1=flow.sample_structure(memory,generator=torch.Generator().manual_seed(4))
    d2=flow.sample_structure(memory,generator=torch.Generator().manual_seed(4))
    assert torch.equal(d1.cells,d2.cells)
    assert d1.joint_count==d2.joint_count
