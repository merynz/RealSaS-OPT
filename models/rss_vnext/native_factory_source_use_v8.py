"""Separate reviewed raw-source purpose from numeric teacher qualification.

TRAIN may enter objectives; VAL is read-only phase evaluation; UNSEEN_TEST
is reserved for a later final-product court. Legacy unmarked receipts retain
their existing ABI, but cannot serve as a VAL raw actor in the new executor.
"""
from collections.abc import Mapping


def require_native_objective_source_v8(teacher,registry):
    key=teacher.source_qualification_key
    codec=registry.get(key+":material_codec",{})
    split=registry.get(key+":phase_source_split")
    if (not isinstance(codec,Mapping)
            or codec.get("raw_source_split","TRAIN")!="TRAIN"
            or codec.get("raw_source_use","TRAINING")!="TRAINING"
            or (split is not None and
                (not isinstance(split,Mapping) or split.get("split")!="fit"))):
        raise ValueError("FACTORY_NATIVE_EVALUATION_ONLY_SOURCE")


def require_raw_factory_actor_use_v8(identity,*,candidate_sha256,registry,evaluation):
    if type(evaluation) is not bool:
        raise ValueError("FACTORY_ACTOR_USE_DOMAIN")
    key=identity["source_qualification_key"]
    row=registry.get(key+":material_codec",{})
    if not isinstance(row,Mapping):
        raise ValueError("FACTORY_ACTOR_USE_RECEIPT_HOLD")
    fields=("raw_source_split","raw_source_use","raw_source_actor_key","raw_source_family_key")
    # Legacy identity cannot silently drop the purpose carried by a new
    # external material row. New identity must bind all fields exactly.
    present={k for k in fields if k in identity or k in row}
    if not present:
        return
    if present!=set(fields) or any(k not in identity or row.get(k)!=identity[k] for k in fields):
        raise ValueError("FACTORY_ACTOR_USE_RECEIPT_HOLD")
    split,use=identity["raw_source_split"],identity["raw_source_use"]
    if (split,use) not in (("TRAIN","TRAINING"),("VAL","PHASE_EVALUATION_ONLY")):
        raise ValueError("FACTORY_ACTOR_USE_DOMAIN")
    expected=dict(schema="BUSTED.RawFactoryActorUse.v8.1",
        dataset_manifest_sha256=identity["dataset_manifest_sha256"],
        source_qualification_key=key,source_asset_sha256=identity["source_asset_sha256"],
        factory_actor_candidate_sha256=candidate_sha256,
        raw_source_actor_key=identity["raw_source_actor_key"],
        raw_source_family_key=identity["raw_source_family_key"],
        raw_source_split=split,raw_source_use=use,
        independently_reviewed_source_purpose=True)
    if registry.get(key+":raw_factory_actor_use")!=expected:
        raise ValueError("FACTORY_ACTOR_USE_EXTERNAL_REVIEW_HOLD")
    if not evaluation and use!="TRAINING":
        raise ValueError("FACTORY_NATIVE_EVALUATION_ONLY_SOURCE")


def read_mars_factory_source_v1(core_root, weight_root, actor, *,
                                source_manifest_sha256, weight_manifest_sha256,
                                source_purpose):
    """Explicit source-replay opt-in; does not grant Factory actor use.

    This entry point is independent of existing TRAIN/VAL receipt gates. It
    never constructs a qualified native teacher or changes any active model
    path. The caller must supply the verified external trust roots.
    """
    from .mars_source_core_v1 import load_mars_source_core_v1
    return load_mars_source_core_v1(
        core_root, weight_root, actor,
        source_manifest_sha256=source_manifest_sha256,
        weight_manifest_sha256=weight_manifest_sha256,
        purpose=source_purpose,
    )


def read_mars_typed_factory_source_v1(root, actor, *, source_manifest_sha256, source_purpose, multi_skin_witness=None):
    """Explicit typed source replay only; optional independently pinned v3
    multi-skin witness, no automatic V1 or training fallback."""
    from .mars_typed_source_operator_v1 import load_mars_typed_source_v1
    return load_mars_typed_source_v1(root, actor,
                                    source_manifest_sha256=source_manifest_sha256,
                                    purpose=source_purpose,
                                    multi_skin_witness=multi_skin_witness)
