"""Unified config must not silently reinterpret historical AXIS coordinates."""
from dataclasses import asdict,replace
import pytest
import torch
from models.rss_vnext.contracts import RSSvNextConfig
from models.rss_vnext.inference_checkpoint_v1 import _load_config


def test_unified_core_tail_policy_preserves_core_centers_and_changes_vocab():
    old=RSSvNextConfig.tiny_for_test()
    a=old.axis_config()
    assert a.coordinate_policy=="LINEAR_V6" and a.root_policy=="SINGLE_ROOT_V6"
    new=replace(old,axis_coordinate_policy="CORE_TAIL_V1")
    b=new.axis_config()
    assert b.coordinate_policy=="CORE_TAIL_V1"
    assert (b.coord_bins,b.coord_min,b.coord_max)==(1024,-256.,256.)
    g=b.coordinate_grid(device="cpu",dtype=torch.float64)
    torch.testing.assert_close(g[384:640],a.coordinate_grid(device="cpu",dtype=torch.float64),
                               atol=1e-15,rtol=0.)
    x=torch.tensor([[.2,-.3,0.],[200.,-10.,1.]],dtype=torch.float64)
    ids=b.quantize_coordinates(x)
    radius=b.coordinate_cell_radius(ids)
    error=(b.decode_coordinates(ids).double()-x).norm(dim=-1)
    assert bool((error<=radius+1.e-5).all())
    with pytest.raises(ValueError,match="COORDINATE_RANGE"):
        b.quantize_coordinates(torch.tensor([[257.,0.,0.]]))


def test_unified_policy_checkpoint_roundtrip_and_legacy_defaults():
    cfg=RSSvNextConfig.tiny_for_test()
    payload=asdict(cfg)
    del payload["axis_coordinate_policy"]
    del payload["axis_root_policy"]
    loaded=_load_config(payload)
    assert loaded.axis_config().to_dict()==cfg.axis_config().to_dict()
    new=replace(cfg,axis_coordinate_policy="CORE_TAIL_V1")
    loaded=_load_config(asdict(new))
    assert loaded.axis_config().to_dict()==new.axis_config().to_dict()
    broken=asdict(new)
    del broken["axis_root_policy"]
    with pytest.raises(RuntimeError,match="CHECKPOINT_CONFIG_KEYS"):
        _load_config(broken)


def test_native_forest_opt_in_requires_dynamic_graph_and_dense_capacity():
    cfg=RSSvNextConfig.for_busted_product_v2()
    new=replace(cfg,axis_coordinate_policy="CORE_TAIL_V1",
                axis_root_policy="NATIVE_FOREST_V1").with_dense_auxiliary_capacity(joint_count=1207)
    axis=new.axis_config()
    assert axis.root_policy=="NATIVE_FOREST_V1"
    assert axis.max_pointer_entities>=1207
    assert axis.max_sequence_length>=7754
    assert cfg.axis_config().root_policy=="SINGLE_ROOT_V6"
    with pytest.raises(ValueError,match="FOREST_REQUIRES_DYNAMIC_ROLE_GRAPH"):
        replace(RSSvNextConfig.tiny_for_test(),axis_root_policy="NATIVE_FOREST_V1").validate()


def test_refined_product_config_checkpoint_identity_and_capacity():
    from models.rss_vnext.training_engine import architecture_digest
    from models.axis.rig_program_model_v6 import AXISRigProgramModelV6
    base=RSSvNextConfig.for_busted_product_v2()
    cfg=replace(base,axis_coordinate_policy="CORE_TAIL_REFINED_V1",
        axis_root_policy="NATIVE_FOREST_V1").with_dense_auxiliary_capacity(joint_count=1207)
    cfg.validate()
    assert _load_config(asdict(cfg))==cfg
    assert architecture_digest(cfg)!=architecture_digest(base)
    a=cfg.axis_config()
    assert a.coordinate_policy=="CORE_TAIL_REFINED_V1"
    assert a.max_pointer_entities>=1207
    assert a.max_sequence_length>=7754
    assert (a.coord_bins,a.coord_min,a.coord_max)==(1024,-256.,256.)
    # Construct a lightweight instance using the same policy/registration ABI.
    tiny=replace(RSSvNextConfig.tiny_for_test(),axis_coordinate_policy="CORE_TAIL_REFINED_V1")
    model=AXISRigProgramModelV6(tiny.axis_config())
    assert model.coordinate_refinement is not None
    assert any(k.startswith("coordinate_refinement.") for k in model.state_dict())
    assert _load_config(asdict(tiny))==tiny
