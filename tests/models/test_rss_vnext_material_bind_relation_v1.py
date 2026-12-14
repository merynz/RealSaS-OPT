import torch
from models.rss_vnext.material_bind_relation_v1 import (
    MaterialBindRelationHeadV1, reference_skin_from_bind_relation_v1,
)
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
from types import SimpleNamespace


def test_bind_relation_decoder_and_reference_cycle_gradients():
    torch.manual_seed(1)
    head=MaterialBindRelationHeadV1(8)
    out=SimpleNamespace(xyz=torch.randn(1,3,3,requires_grad=True),
        surface_h=torch.randn(1,3,8,requires_grad=True),
        articulation_h=torch.randn(1,2,8,requires_grad=True))
    p=torch.randn(2,3,requires_grad=True)
    r=torch.eye(3).expand(2,3,3)
    b=head(out,p)
    m=reference_skin_from_bind_relation_v1(b,p,r)
    w=torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
    y=bind_to_canonical_v1(b.xyz,w,m)
    loss=(y-out.xyz[0]).square().mean()+b.xyz.square().mean()+b.joint_xyz.square().mean()+b.joint_basis.square().mean()
    loss.backward()
    for x in (head.surface.weight,head.joint.weight,out.surface_h,out.articulation_h,p):
        assert x.grad is not None and bool(torch.isfinite(x.grad).all()) and bool(x.grad.abs().sum()>0)


def test_bind_context_distinguishes_same_reference_different_bind():
    head=MaterialBindRelationHeadV1(8)
    x=torch.zeros(3,3);j=torch.zeros(2,3);r=torch.eye(3).expand(2,3,3)
    a,b=head.encode_context(x,j,x,j,r)
    c,d=head.encode_context(x,j,x+1.,j+1.,r)
    assert not torch.equal(a,c) and not torch.equal(b,d)


def test_native_bind_head_uses_shared_context_and_all_affine_parameters():
    from models.rss_vnext.material_bind_relation_v1 import native_bind_relation_terms_v1
    from models.rss_vnext.material_record_pose_v1 import native_trs_replay_candidate_v1
    from models.rss_vnext.native_bind_parameter_v1 import realize_bind_matrix_v1
    torch.manual_seed(73)
    head=MaterialBindRelationHeadV1(8)
    x=torch.tensor([[0.,0.,0.],[.5,.4,.2],[1.,.2,-.1]])
    j=torch.tensor([[0.,0.,0.],[.5,0.,0.]])
    r=torch.eye(3).expand(2,3,3)
    q=torch.cat((j,r[:,:,0],r[:,:,1],torch.zeros(2,6)),-1)
    q[:,9:12]=torch.tensor([[.3,-.15,.1],[-.2,.1,.4]])
    q[:,12:]=torch.tensor([[.2,-.1,.1],[-.1,.1,.3]])
    c0=head.encode_context(x,j,x,j,r)
    c1=head.encode_native_context(x,j,x,torch.cat((q[:,:9],torch.zeros(2,6)),-1))
    for a,b in zip(c0,c1): torch.testing.assert_close(a,b)
    # A dense proper rotation exercises all six input coordinates. Identity
    # would necessarily give zero weight gradient in four zero columns.
    from models.rss_vnext.material_bind_relation_v1 import basis6d_v1
    local=basis6d_v1(torch.tensor([[1.,2.,3.,4.,5.,6.],[2.,-1.,3.,1.,4.,2.]]))
    pose=dict(translation=torch.tensor([[.2,.1,.3],[.3,.4,.5]]),
        rotation6d=torch.cat((local[:,:,0],local[:,:,1]),-1),
        logscale=torch.tensor([[.1,.2,.3],[.2,.3,.4]]),
        output_origin_offset=torch.tensor([.1,.2,.3]),reference_xyz=x)
    c2=head.encode_native_context(x,j,x,q,reference_pose=pose)
    assert not torch.equal(c1[1],c2[1])
    assert not torch.equal(c2[1],head.encode_native_context(x,j,x,q)[1])
    out=SimpleNamespace(xyz=x[None].clone().requires_grad_(),
        surface_h=torch.randn(1,3,8,requires_grad=True),
        articulation_h=torch.randn(1,2,8,requires_grad=True))
    b=head.decode_native(out,j)
    rigid=head(out,j)
    torch.testing.assert_close(rigid.xyz,b.xyz)
    torch.testing.assert_close(rigid.joint_xyz,b.parameters[:,:3])
    torch.testing.assert_close(realize_bind_matrix_v1(b.parameters)@b.inverse_bind(),
        torch.eye(4).expand(2,4,4),atol=2e-6,rtol=2e-6)
    terms=native_bind_relation_terms_v1(b,bind_xyz=x+.1,bind_parameters=q,area=torch.ones(3))
    assert set(terms)=={"bind_position","bind_joint_position","bind_joint_basis","bind_logscale","bind_shear"}
    w=torch.tensor([[1.,0.],[.4,.6],[0.,1.]])
    # Nonroot translation and anisotropic scale are pose parameters, never
    # the static bind shear. Exercise the existing actual indexed LBS ABI.
    tr=torch.tensor([[.1,.2,0.],[.2,.1,.3]],requires_grad=True)
    ls=torch.tensor([[.05,0.,-.02],[0.,.1,-.1]],requires_grad=True)
    rot=torch.cat((r[:,:,0],r[:,:,1]),-1).clone().requires_grad_()
    off=torch.tensor([.2,-.1,.3],requires_grad=True)
    y=native_trs_replay_candidate_v1(b.xyz,w,parents=(-1,0),translation=tr,
        rotation6d=rot,logscale=ls,inverse_bind=b.inverse_bind(),output_origin_offset=off)
    loss=sum(terms.values())+(y-x).square().mean()+c2[1].square().mean()
    loss.backward()
    for a in (head.joint.weight.grad,head.joint_input.weight.grad,head.surface.weight.grad,
            out.articulation_h.grad,out.surface_h.grad,tr.grad,ls.grad,rot.grad,off.grad):
        assert a is not None and bool(torch.isfinite(a).all()) and bool(a.abs().sum()>0)
    assert bool((head.joint.weight.grad.abs().sum(-1)>0).all())
    assert bool((head.joint_input.weight.grad[:,9:].abs().sum(0)>0).all())


def test_explicit_rigid_bind_head_lift_preserves_rigid_subdomain():
    from models.rss_vnext.material_bind_relation_v1 import lift_rigid_bind_head_state_v1
    import pytest
    torch.manual_seed(3)
    head=MaterialBindRelationHeadV1(8)
    old={k:v.clone() for k,v in head.state_dict().items()}
    old["joint.weight"]=old["joint.weight"][:9].clone()
    old["joint.bias"]=old["joint.bias"][:9].clone()
    old["joint_input.weight"]=old["joint_input.weight"][:,:9].clone()
    lifted=lift_rigid_bind_head_state_v1(old)
    head.load_state_dict(lifted,strict=True)
    j=torch.randn(2,3);h=torch.randn(1,2,8)
    out=SimpleNamespace(xyz=torch.randn(1,3,3),surface_h=torch.randn(1,3,8),articulation_h=h)
    b=head.decode_native(out,j)
    expected=torch.nn.functional.linear(h[0],old["joint.weight"],old["joint.bias"])
    torch.testing.assert_close(b.parameters[:,:3],j+expected[:,:3])
    torch.testing.assert_close(b.parameters[:,3:9],expected[:,3:9])
    assert torch.equal(b.parameters[:,9:],torch.zeros(2,6))
    with pytest.raises(ValueError,match="MIGRATION_SHAPE"):
        lift_rigid_bind_head_state_v1(lifted)
