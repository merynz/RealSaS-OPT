from types import SimpleNamespace
import pytest
import torch
from models.rss_vnext.training_engine import RSSvNextStructuralTrainer

def test_validation_entry_requires_all_eval_and_no_grad():
    model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Dropout(.5))
    calls=[]
    fixture=SimpleNamespace(model=model,training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
                            objective=lambda batch,**kw:calls.append((batch,kw)) or "ok")
    entry=RSSvNextStructuralTrainer.validation_objective_v1
    model.eval()
    with pytest.raises(RuntimeError,match="EVAL_NO_GRAD"):
        entry(fixture,"source")
    with torch.no_grad():
        model[1].train()
        with pytest.raises(RuntimeError,match="EVAL_NO_GRAD"):
            entry(fixture,"source")
        model.eval()
        assert entry(fixture,"source")=="ok"
    assert calls==[("source",{"_validation":True})]
