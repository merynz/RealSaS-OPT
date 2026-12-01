import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    SCHEMA, SHARED_FIELDS, LEVEL_FIELDS, semantic_policy_digest,
    actor_truth_digest, bank_digest, qualify_stage_b_factory_bank_v1,
)

def seal(rows):
    h = bank_digest([rows[k] for k in ("a", "b", "c")])
    for row in rows.values():
        row["factory_layer_bank_sha256"] = h
    return h

def fixture():
    roles = ["anatomy", "garment", "equipment", "hair_fur"]
    policy = dict(schema_id="fixture_not_product", roles=roles,
                  keep_roles=[roles, roles[:2], roles[:1]])
    rows = {}
    for i,k in enumerate(("a", "b", "c")):
        row = {x:"a"*64 for x in SHARED_FIELDS + LEVEL_FIELDS}
        row.update(factory_render_contract_schema=SCHEMA,
            factory_semantic_policy=policy, semantic_policy_sha256=semantic_policy_digest(policy),
            source_geometry_inventory_independently_reviewed=True,
            source_face_role_assignment_independently_reviewed=True,
            source_layer_selection_independently_audited=True,
            source_appearance_independently_reviewed=True,
            source_missing_geometry_synthesized_as_truth=False,
            generated_model_prediction_as_teacher=False,
            factory_keep_roles=policy["keep_roles"][i], semantic_level=i,
            factory_role_presence={r:"PRESENT_IN_SOURCE" for r in roles},
            stage="B_PAIRED_RGB_NORMAL_MVADAPTER",
            schema="RealSaS.RSSvNext.SourceQualifiedSDXLMVAdapterStageAB.v2",
            admission_status="QUALIFIED_INDEPENDENT_NATIVE_3D_RENDER_NOT_GENERATED",
            source_render_qualification_key=k, canonical_reference_count=1,
            canonical_reference_is_full_front=True, source_3d_renders_independently_audited=True,
            factory_source_face_roles_complete=True, factory_full_valid_rgb_normal_alpha=True,
            factory_layer_bank_member_keys=["a","b","c"])
        row["factory_actor_truth_sha256"]=actor_truth_digest(row)
        rows[k]=row
    seal(rows)
    return rows

def test_same_bank_all_levels():
    r=fixture()
    assert len({qualify_stage_b_factory_bank_v1(key=k,registry=r) for k in r})==1

@pytest.mark.parametrize("field",["canonical_state_sha256","target_cameras_sha256",
    "canonical_rgba_sha256","appearance_policy_sha256","source_asset_sha256",
    "face_role_assignment_sha256","source_geometry_inventory_sha256"])
def test_foreign_state_resealed_is_not_same_bank(field):
    r=fixture();r["b"][field]="b"*64
    r["b"]["factory_actor_truth_sha256"]=actor_truth_digest(r["b"])
    seal(r)
    with pytest.raises(ValueError):
        qualify_stage_b_factory_bank_v1(key="a",registry=r)

@pytest.mark.parametrize("mode",["missing","unknown","synthetic","role"])
def test_invalid_authority(mode):
    r=fixture()
    if mode=="missing": del r["c"]
    elif mode=="unknown":
        for m in r.values():m["factory_role_presence"]["garment"]="UNKNOWN"
        seal(r)
    elif mode=="synthetic":
        r["c"]["source_missing_geometry_synthesized_as_truth"]=True;seal(r)
    else:
        r["b"]["factory_keep_roles"]=["equipment"];seal(r)
    with pytest.raises(ValueError):
        qualify_stage_b_factory_bank_v1(key="a",registry=r)

def test_known_absence_no_forced_distinct_pixels():
    r=fixture()
    for m in r.values(): m["factory_role_presence"]["hair_fur"]="ABSENT_IN_COMPLETE_SOURCE"
    h=seal(r)
    assert qualify_stage_b_factory_bank_v1(key="b",registry=r)==h

def test_unsealed_mutation():
    r=fixture();r["c"]["rgb_sha256"]="b"*64
    with pytest.raises(ValueError,match="DIGEST_DRIFT"):
        qualify_stage_b_factory_bank_v1(key="a",registry=r)
