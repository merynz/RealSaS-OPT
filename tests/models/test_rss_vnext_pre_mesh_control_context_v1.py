from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from models.rss_vnext.pre_mesh_control_context_v1 import build_pre_mesh_control_context_v1


class _IRIS(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(3,8)

    def query(self,planes,xyz):
        return {"H":self.proj(xyz)+planes.mean()}


class _Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.distance=nn.Linear(8,1)
        self.kind=nn.Linear(8,3)
        with torch.no_grad():
            self.kind.bias.copy_(torch.tensor([-20.,-20.,20.]))

    def query_all(self,h,slots):
        return F.softplus(self.distance(h[:,:,None]+slots[:,None])).squeeze(-1)

    def topology_kind_logits(self,slots):
        return self.kind(slots)


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(8,8)

    def forward(self,*,vertex_xyz,vertex_features,vertex_mass):
        assert (vertex_mass>0).all()
        token=self.proj((vertex_features*vertex_mass[...,None]).sum(1,keepdim=True))
        return SimpleNamespace(body_joint_tokens=token,
            aligned_joint_xyz=(vertex_xyz*vertex_mass[...,None]).sum(1,keepdim=True),parents=(-1,))


class _Aux(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(8,8)

    def forward(self,features,*,requested_auxiliary_labels,vertex_mass):
        return SimpleNamespace(category_context=self.proj((features*vertex_mass[...,None]).sum(1,keepdim=True)),
            category_control_mask=torch.ones(1,dtype=torch.bool),category_mass=torch.ones(1,1))

    def component_auxiliary_context_v1(self,semantic,features,slot_ids,*,vertex_mass):
        ids=slot_ids.unique(sorted=True)
        tokens=torch.stack([features[:,slot_ids==i].mean(1) for i in ids],dim=1)
        return self.proj(tokens),ids,torch.zeros_like(ids)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.iris=_IRIS()
        self.component_udf=_Field()
        self.fc_surface_position=nn.Linear(3,8)
        self.control_cross=nn.MultiheadAttention(8,2,batch_first=True)
        self.control_norm=nn.LayerNorm(8)
        self.humanoid_body_aligner=_Body()
        self.body_aligned_xyz_to_control=nn.Linear(3,8)
        self.humanoid_semantic_auxiliary=_Aux()
        self.humanoid_label_aware_grounding=None
        self.cfg=SimpleNamespace(axis_body_role_policy="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2")

    @staticmethod
    def _make_query_grid(side):
        a=torch.linspace(-1,1,side)
        return torch.stack(torch.meshgrid(a,a,a,indexing="ij"),dim=-1).reshape(1,-1,3)

    def _structural_memory(self,state,aux):
        assert aux is None
        return state.local_features[:,:2]

    def build_mesh_candidate(self,*args,**kwargs):
        raise AssertionError("native AXIS must not invoke extraction")


def _state(model,count=3):
    xyz=model._make_query_grid(2)
    planes=torch.ones(1,3,2,2,2,requires_grad=True)
    slots=torch.randn(1,count,8,requires_grad=True)
    return SimpleNamespace(scene_triplanes=planes,region_slot_features=slots,
        local_features=model.iris.query(planes,xyz)["H"],region_relation_tokens=slots)


def test_unknown_fields_keep_every_slot_and_nonzero_gradient_without_mesh():
    torch.manual_seed(47)
    model=_Model()
    state=_state(model)
    out=build_pre_mesh_control_context_v1(model,state)
    q=out.points.shape[1]//3
    assert out.slot_ids.unique().tolist()==[0,1,2]
    assert torch.equal(out.points[:,:q],out.points[:,q:2*q])
    assert not torch.allclose(out.features[:,:q],out.features[:,q:2*q])
    assert (out.mass>0).all() and torch.allclose(out.mass.sum(),torch.tensor(1.))
    assert out.body_alignment is not None and out.category_context is not None
    assert out.memory.shape==(1,5,8)
    # Nonconstant loss (LayerNorm squared norm alone is nearly constant).
    loss=out.memory[...,0].mean()+out.body_alignment.body_joint_tokens[...,1].mean()
    loss.backward()
    for p in (model.iris.proj.weight,model.control_cross.in_proj_weight,
              model.component_udf.distance.weight,model.fc_surface_position.weight,
              model.humanoid_body_aligner.proj.weight,state.region_slot_features):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0


def test_support_budget_and_validation():
    torch.manual_seed(48)
    model=_Model()
    state=_state(model,64)
    with torch.no_grad():
        out=build_pre_mesh_control_context_v1(model,state)
    assert out.points.shape[1]<=16384
    assert out.slot_ids.unique().numel()==64
    state.region_slot_features=torch.zeros(1,0,8)
    with pytest.raises(ValueError,match="PREMESH_SUPPORT_DOMAIN"):
        build_pre_mesh_control_context_v1(model,state)
