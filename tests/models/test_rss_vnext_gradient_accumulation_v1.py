import torch
import pytest
from types import SimpleNamespace
from models.rss_vnext.training_engine import RSSvNextStructuralTrainer

class Fixture:
    gradient_accumulation_steps=2
    _accumulation_in_progress=False
    _accumulation_failed=False
    global_step=0
    train_accumulated_step_v1=RSSvNextStructuralTrainer.train_accumulated_step_v1
    _assert_accumulation_boundary_v1=RSSvNextStructuralTrainer._assert_accumulation_boundary_v1
    def __init__(self):
        self.model=torch.nn.Linear(2,1,bias=False)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=.01)
    def _backward_microbatch_v1(self,batch):
        self.optimizer.zero_grad(set_to_none=True)
        loss=self.model(batch).square().mean()
        loss.backward()
        return SimpleNamespace(total_loss=loss)
    def _finish_optimizer_step_v1(self):
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),.3,error_if_nonfinite=True)
        self.optimizer.step()
        self.global_step+=1
        return norm

def test_mean_gradient_once_clipped_matches_reference():
    t=Fixture()
    ref=Fixture()
    ref.model.load_state_dict(t.model.state_dict())
    xs=[torch.tensor([[1.,2.]]),torch.tensor([[-1.,3.]])]
    reports,norm=t.train_accumulated_step_v1(iter(xs),observe=lambda r,i:float(r.total_loss.detach()))
    loss=torch.stack([ref.model(x).square().mean() for x in xs]).mean()
    loss.backward()
    expected=ref._finish_optimizer_step_v1()
    torch.testing.assert_close(t.model.weight,ref.model.weight)
    assert abs(norm-float(expected))<1.e-6 and len(reports)==2 and t.global_step==1

def test_partial_window_never_updates_and_requires_restore():
    t=Fixture()
    old=t.model.weight.detach().clone()
    with pytest.raises(RuntimeError,match="INCOMPLETE_WINDOW"):
        t.train_accumulated_step_v1(iter([torch.ones(1,2)]),observe=lambda r,i:None)
    assert t.global_step==0 and not t.optimizer.state
    torch.testing.assert_close(t.model.weight,old)
    with pytest.raises(RuntimeError,match="RESTORE_REQUIRED"):
        t._assert_accumulation_boundary_v1()
