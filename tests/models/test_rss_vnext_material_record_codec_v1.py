import pytest
import torch

from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1, native_material_record_targets_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1, MaterialRecordCodeV1, MaterialOrientedPointerV1


def fixture():
    x = torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[10.,0.,0.],[10.,.2,0.],[10.,0.,.2]])
    f = torch.tensor([[0,1,2],[1,3,2],[3,4,5],[3,5,4]])
    policy = MaterialRecordPolicyV1((0.,0.,0.),1.,4)
    t = native_material_record_targets_v1(x,f,policy=policy)
    return x,f,t,MaterialRecordCodecV1(width=16,code_width=24,heads=4,policy=policy),MaterialOrientedPointerV1(16)


def test_native_codec_gradients_and_no_source_decoder_inputs():
    torch.manual_seed(7)
    x,f,t,codec,ptr=fixture()
    h=torch.randn(len(x),16,requires_grad=True)
    z=codec.encode(x,h,t)
    assert z.codes.shape==(2,24)
    assert set(vars(z))=={'cells','codes'}
    opened=codec.open(z)
    actual=opened.realize()
    assert len(actual.xyz)==int((opened.count_logits.argmax(-1)+1).sum())
    native=opened.realize(t.counts)
    terms=codec.native_loss(opened,x,t)
    p=ptr.native_loss(native,t,chunk=2)
    assert set(p)=={'within','cross','stop'}
    loss=sum(terms.values())+sum(p.values())
    loss.backward()
    for grad in (h.grad,codec.encode_code.weight.grad,codec.count_head.weight.grad,
                 codec.xyz_head.weight.grad,ptr.first.weight.grad,ptr.second.weight.grad,
                 ptr.stop.weight.grad,ptr.record_key.weight.grad,ptr.vertex_key.weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0


def test_record_reordering_open_equivariance_and_count_override():
    x,f,t,codec,ptr=fixture()
    z=codec.encode(x,torch.randn(len(x),16),t)
    a=codec.open(z)
    p=torch.tensor([1,0])
    b=codec.open(MaterialRecordCodeV1(z.cells[p],z.codes[p]))
    torch.testing.assert_close(a.xyz[p],b.xyz)
    torch.testing.assert_close(a.count_logits[p],b.count_logits)
    torch.testing.assert_close(a.features[p],b.features)
    with pytest.raises(ValueError,match='COUNT_DOMAIN'):
        a.realize(torch.tensor([0,1]))


def test_pointer_global_reachability_and_stop_budget():
    x,f,t,codec,ptr=fixture()
    opened=codec.open(codec.encode(x,torch.randn(len(x),16),t)).realize(t.counts)
    keys=ptr._keys(opened)
    # Both far and near targets remain legal; no hard neighbor mask.
    u=torch.tensor([0,0]); v=torch.tensor([5,1]); q=torch.randn(2,16)
    assert torch.isfinite(ptr._pointer(q,u,torch.full_like(u,-1),opened,keys,v)).all()
    with torch.no_grad():
        ptr.stop.weight.zero_(); ptr.stop.bias.fill_(100.)
        assert ptr.emit(opened,max_faces=100,max_steps_per_owner=2).shape==(0,3)
        ptr.stop.bias.fill_(-100.)
    with pytest.raises(ValueError,match='HOLD'):
        ptr.emit(opened,max_faces=100,max_steps_per_owner=1,chunk=1)


def test_tiny_native_overfit_free_open_and_free_face_emission():
    torch.manual_seed(41)
    x,f,t,codec,ptr=fixture()
    # No source face input at emit; frozen source feature inputs are encoder only.
    h=torch.randn(len(x),16)
    optim=torch.optim.Adam(list(codec.parameters())+list(ptr.parameters()),lr=.02)
    for _ in range(220):
        z=codec.encode(x,h,t)
        opened=codec.open(z)
        losses=codec.native_loss(opened,x,t)
        p=ptr.native_loss(opened.realize(t.counts),t,chunk=16)
        loss=sum(losses.values())+sum(p.values())
        optim.zero_grad();loss.backward();optim.step()
    with torch.no_grad():
        opened=codec.open(codec.encode(x,h,t))
        realized=opened.realize()
        assert torch.equal(realized.offsets,t.record_offsets)
        assert (realized.xyz-x[t.raw_vertex_ids]).abs().max()<.05
        got=ptr.emit(realized,max_faces=20,max_steps_per_owner=8)
        assert sorted(map(tuple,got.tolist()))==sorted(map(tuple,t.face_addresses.tolist()))


def test_record_encoder_blocked_exact_values_and_gradients_with_unequal_counts():
    import copy
    x,f,t,codec,_=fixture()
    # Counts 3, 3 in fixture; split a cell to exercise uneven padding.
    from dataclasses import replace
    policy=replace(t.policy,max_vertices=2)
    t=native_material_record_targets_v1(x,f,policy=policy)
    codec=MaterialRecordCodecV1(width=16,code_width=24,heads=4,policy=policy).double()
    reference=copy.deepcopy(codec)
    h=torch.randn(len(x),16,dtype=torch.double,requires_grad=True)
    rh=h.detach().clone().requires_grad_()
    z=codec.encode(x,h,t,max_records_per_block=1)
    raw=t.raw_vertex_ids
    r,slot=t.handles(torch.arange(len(x))).unbind(-1)
    cells=t.record_cells
    rel=((x[raw].double()-x.new_tensor(policy.cell_origin,dtype=torch.double))/policy.cell_spacing-cells[r].double())
    values=reference.native_input(torch.cat((rh[raw],rel),-1))+reference.slots[slot]
    packed=values.new_zeros(len(cells),policy.max_vertices,16)
    packed[r,slot]=values
    invalid=torch.arange(policy.max_vertices)[None]>=t.counts[:,None]
    pooled=reference.pool(reference.pool_queries[None].expand(len(cells),-1,-1),
        packed,packed,key_padding_mask=invalid,need_weights=False)[0]
    expected=reference.encode_code(pooled.flatten(1))
    torch.testing.assert_close(z.codes,expected)
    z.codes.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(h.grad,rh.grad)
    for a,b in zip(codec.parameters(),reference.parameters()):
        if a.grad is None:assert b.grad is None
        else:torch.testing.assert_close(a.grad,b.grad)
    assert len(set(t.counts.tolist()))>1


def test_factored_record_open_preserves_all_slots_and_parameter_gradients():
    import copy
    _,_,_,codec,_=fixture()
    codec=codec.double()
    reference=copy.deepcopy(codec)
    cells=torch.tensor([[0,0,0],[0,0,0],[3,-1,0],[8,2,1],[0,2,3]])
    h=torch.randn(len(cells),16,dtype=torch.double,requires_grad=True)
    rh=h.detach().clone().requires_grad_()
    z=MaterialRecordCodeV1(cells,torch.zeros(len(cells),24,dtype=torch.double))
    got=codec.open_from_hidden(z,h,max_records_per_block=2)
    expected_features=reference.open_slots(torch.cat((rh[:,None].expand(-1,4,-1),
        reference.slots[None].expand(len(cells),-1,-1)),-1))
    center=h.new_tensor(codec.policy.cell_origin)+(cells.double()+.5)*codec.policy.cell_spacing
    expected_xyz=(center[:,None]+codec.policy.cell_spacing*reference.xyz_head(expected_features)).float()
    expected_count=reference.count_head(rh)
    torch.testing.assert_close(got.features,expected_features)
    torch.testing.assert_close(got.xyz,expected_xyz)
    torch.testing.assert_close(got.count_logits,expected_count)
    (got.features.square().sum()+got.xyz.double().square().sum()+got.count_logits.square().sum()).backward()
    (expected_features.square().sum()+expected_xyz.double().square().sum()+expected_count.square().sum()).backward()
    torch.testing.assert_close(h.grad,rh.grad,rtol=1e-7,atol=1e-7)
    for a,b in zip(codec.parameters(),reference.parameters()):
        if a.grad is None:assert b.grad is None
        else:torch.testing.assert_close(a.grad,b.grad,rtol=1e-7,atol=1e-7)
    assert got.features.shape==(len(cells),4,16)


def test_pointer_grammar_forces_stop_on_impossible_last_two_owners(monkeypatch):
    x,f,t,codec,ptr=fixture()
    opened=codec.open(codec.encode(x,torch.randn(len(x),16),t)).realize(t.counts)
    # Force all legal owners to stop, impossible owners to continue.
    def context(h,owner,prev,step):
        out=h.new_zeros(len(owner),ptr.width);out[:,0]=torch.where(owner+2<len(h),1.,-1.)
        return out
    monkeypatch.setattr(ptr,"_context",context)
    with torch.no_grad():
        ptr.stop.weight.zero_();ptr.stop.weight[0,0]=1.;ptr.stop.bias.zero_()
    assert ptr.emit(opened,max_faces=10,max_steps_per_owner=2).shape==(0,3)
