import random
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.structural_resume_state_v1 import (
    SCHEMA,capture_host_rng_v1,restore_host_rng_v1,train_epoch_order_v1,
    loader_seed_v1,validate_managed_progress_v1,verify_managed_source_prefix_v1,
)

def test_host_rng_safe_checkpoint_roundtrip(tmp_path):
    before=capture_host_rng_v1()
    try:
        random.seed(91);np.random.seed(29)
        state=capture_host_rng_v1()
        path=tmp_path/"rng.pt"
        torch.save(state,path)
        want=(random.random(),np.random.rand(8))
        restore_host_rng_v1(torch.load(path,weights_only=True))
        assert random.random()==want[0]
        np.testing.assert_array_equal(np.random.rand(8),want[1])
    finally:
        restore_host_rng_v1(before)

def test_sampler_cursor_rebuilds_prefix_without_val():
    index={x:SimpleNamespace(source_id=x,source_asset_sha256=x*64,split=split)
           for x,split in (("a","TRAIN"),("b","TRAIN"),("c","VAL"),("d","UNSEEN_TEST"))}
    order=train_epoch_order_v1(index,seed=4,epoch=0)
    assert set(order)=={"a","b"}
    assert order==train_epoch_order_v1(dict(reversed(list(index.items()))),seed=4,epoch=0)
    rows=[dict(source_id=x,source_asset_sha256=x*64,step=1,microbatch_index=i+1,
        accumulation_steps=2,sampler_cursor=i,loader_seed=loader_seed_v1(4,i,x),
        total_loss=.2) for i,x in enumerate(order)]
    progress=dict(schema=SCHEMA,seed=4,rows=rows)
    validate_managed_progress_v1(progress,seed=4,step=1,k=2,cursor=2)
    verify_managed_source_prefix_v1(rows,index,seed=4)
    with pytest.raises(ValueError,match="ORDER_DRIFT"):
        verify_managed_source_prefix_v1(rows[::-1],index,seed=4)
    with pytest.raises(ValueError,match="PROGRESS_DRIFT"):
        validate_managed_progress_v1(progress,seed=4,step=1,k=2,cursor=1)
