from types import SimpleNamespace
import pytest
from models.rss_vnext.native_factory_source_use_v8 import (
    require_native_objective_source_v8,require_raw_factory_actor_use_v8)
from models.rss_vnext import native_material_training_v1 as native
from models.rss_vnext.material_observation_pose_v1 import material_observation_pose_objective_v1
from models.rss_vnext.material_edit_training_v1 import material_edit_training_objective_v1


def fixture():
    ident=dict(dataset_manifest_sha256="a"*64,source_asset_sha256="b"*64,
        source_qualification_key="actor",raw_source_actor_key="raw",
        raw_source_family_key="family",raw_source_split="VAL",raw_source_use="PHASE_EVALUATION_ONLY")
    review=dict(schema="BUSTED.RawFactoryActorUse.v8.1",**ident,
        factory_actor_candidate_sha256="c"*64,independently_reviewed_source_purpose=True)
    reg={"actor:material_codec":dict(ident),"actor:raw_factory_actor_use":review}
    return ident,reg


def test_raw_val_review_allows_only_explicit_evaluation():
    ident,reg=fixture()
    kw=dict(candidate_sha256="c"*64,registry=reg)
    require_raw_factory_actor_use_v8(ident,evaluation=True,**kw)
    with pytest.raises(ValueError,match="EVALUATION_ONLY_SOURCE"):
        require_raw_factory_actor_use_v8(ident,evaluation=False,**kw)
    with pytest.raises(ValueError,match="USE_RECEIPT_HOLD"):
        require_raw_factory_actor_use_v8(dict(ident,raw_source_split="TRAIN"),evaluation=True,**kw)
    stripped={k:v for k,v in ident.items() if not k.startswith("raw_")}
    with pytest.raises(ValueError,match="USE_RECEIPT_HOLD"):
        require_raw_factory_actor_use_v8(stripped,evaluation=True,**kw)
    with pytest.raises(ValueError,match="EXTERNAL_REVIEW_HOLD"):
        require_raw_factory_actor_use_v8(ident,evaluation=True,
            candidate_sha256="d"*64,registry=reg)


def test_low_level_objective_guards_before_model_access():
    _,reg=fixture()
    t=SimpleNamespace(source_qualification_key="actor")
    common=dict(teacher=t,sequence=None,manifest="a"*64,registry=reg)
    image=dict(state=None,proposal=None,canonical=None,canonical_axis=None,observation_grid_target=None)
    for fn,kw in (
        (native.native_material_objective_v1,common),
        (native.material_token_objective_v1,common),
        (native.material_flow_objective_v1,dict(common,**image)),
        (material_observation_pose_objective_v1,dict(common,**image,targets=None)),
        (material_edit_training_objective_v1,dict(common,**image,source_poses=None,
            source_mask=None,probes=None,policy=None,cost_weights=None)),
    ):
        with pytest.raises(ValueError,match="EVALUATION_ONLY_SOURCE"):
            fn(None,**kw)
    require_native_objective_source_v8(t,{})
    with pytest.raises(ValueError,match="EVALUATION_ONLY_SOURCE"):
        require_native_objective_source_v8(t,{"actor:phase_source_split":{"split":"heldout"}})
