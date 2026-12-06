import pytest
import torch
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1,MaterialRecordStructureV1
from tools.truth_foundry.native_factory_flow_structure_v8 import (
    measure_cell_multiset_v8,measure_flow_structure_v8,sample_latent_on_native_structure_v8)

def fixture():
    f=MaterialRecordFlowV1(width=8,surface_width=4,articulation_width=5,heads=2,layers=1,
        policy=MaterialRecordPolicyV1((-1.,-1.,-1.),1.,4),record_cap=32,joint_cap=16).eval()
    return f,torch.randn(1,6,8),MaterialRecordStructureV1(f.lattice[:4].clone(),2)

def test_multiset_distinguishes_duplicate_cells_from_new_support():
    a=torch.tensor([[0,0,0],[0,0,0],[1,0,0],[2,0,0]])
    b=torch.tensor([[0,0,0],[1,0,0],[1,0,0],[3,0,0]])
    r=measure_cell_multiset_v8(a,b)
    assert r["unique_cell_recall"]==pytest.approx(2/3)
    assert r["native_multiplicity_recall"]==.5
    assert r["off_native_support_fraction"]==.25 and r["multiset_l1"]==4
    assert measure_cell_multiset_v8(a,a.flip(0))["multiset_l1"]==0

def test_empirical_oracle_and_fixed_structure_do_not_use_global_rng_or_sample_d(monkeypatch):
    f,m,d=fixture()
    before=torch.random.get_rng_state().clone()
    r=measure_flow_structure_v8(f,m,d,seed=5,draws=3)
    assert r["empirical_iid_expected_unique_recall"]==pytest.approx(1-(3/4)**4)
    assert r["learned_native_support_mass"]+r["learned_off_native_support_mass"]==pytest.approx(1.)
    assert r==measure_flow_structure_v8(f,m,d,seed=5,draws=3)
    assert torch.equal(before,torch.random.get_rng_state())
    monkeypatch.setattr(f,"sample_structure",lambda *a,**kw:(_ for _ in ()).throw(AssertionError("unexpected D sample")))
    a=sample_latent_on_native_structure_v8(f,m,d,seed=7,steps=2)
    b=sample_latent_on_native_structure_v8(f,m,d,seed=7,steps=2)
    assert torch.equal(a["latent"].surface.cells,d.cells)
    torch.testing.assert_close(a["latent"].surface.codes,b["latent"].surface.codes)
    assert a["latent"].articulation.shape==(1,2,5)
    assert not a["compiler_admission"] and not a["native_latent_teacher_forced"]
    assert torch.equal(before,torch.random.get_rng_state())
