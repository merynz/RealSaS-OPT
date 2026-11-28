import numpy as np
import pytest
from tools.truth_foundry.component_domain_v2 import Leaf, Domain, validate_inventory, field_batches, signed_mask
from tools.truth_foundry.factory_v2 import validate_recipe, REVIEWABLE

def test_variable_inventory_452_without_weld_or_truncation():
    leaves = [Leaf(i,(i,),(i,),"OPEN") for i in range(452)]
    domains = [Domain(0,tuple(range(452)),"a"*64)]
    result = validate_inventory(np.arange(452),leaves,domains)
    assert result["leaves"] == 452 and result["domains"] == 1
    assert not result["teacher_admission"]
    batches = list(field_batches(leaves,query_count=13,pair_budget=5))
    assert sum(s.stop-s.start for _,s in batches) == 452*13

def test_face_loss_and_missing_domain_refuse():
    leaf = Leaf(0,(0,),(0,),"OPEN")
    with pytest.raises(ValueError,match="FACE_PARTITION"):
        validate_inventory(np.arange(2),[leaf],[Domain(0,(0,),"a"*64)])
    with pytest.raises(ValueError,match="LEAF_PARTITION"):
        validate_inventory(np.arange(1),[leaf],[])

def test_signed_candidate_not_admitted():
    leaf = Leaf(0,(0,),(0,),"CLOSED_CANDIDATE")
    with pytest.raises(ValueError,match="SIGN_NOT_INDEPENDENT"):
        signed_mask(leaf,[1.,1.],[-1.,1.],[True,True],trusted_receipts=set())

def test_signed_per_leaf_only():
    leaf = Leaf(0,(0,),(0,),"CLOSED_QUALIFIED","a"*64)
    assert signed_mask(leaf,[1.,1.],[-1.,1.],[True,True],trusted_receipts={"a"*64}).all()
    with pytest.raises(ValueError,match="SIGN_NOT_INDEPENDENT"):
        signed_mask(leaf,[1.,1.],[-1.,1.],[True,True],trusted_receipts=set())

def test_recipe_request_never_admits():
    h="a"*64
    r={k:dict(state="HOLD",reason="missing independent review",evidence_sha256=[h]) for k in REVIEWABLE}
    assert validate_recipe(r,{h})["teacher_admission"] is False
    r["F16"]=r["F00"]
    with pytest.raises(ValueError,match="FIELD_COVERAGE"):
        validate_recipe(r,{h})

def test_noncontiguous_native_faces_remain_addresses():
    leaves=[Leaf(0,(7,100),(3,4),"UNKNOWN")]
    assert validate_inventory(np.array([3,4]),leaves,[Domain(0,(0,),"a"*64)],native_face_ids=np.array([7,100]))["faces"]==2
    with pytest.raises(ValueError,match="LEAF_FACE_SCOPE"):
        validate_inventory(np.array([3,4]),[Leaf(0,(0,1),(3,4),"UNKNOWN")],[Domain(0,(0,),"a"*64)],native_face_ids=np.array([7,100]))

def test_component_evidence_import_hash_and_address(tmp_path):
    import json, hashlib
    from tools.truth_foundry.import_component_evidence_v1 import import_candidates
    np.savez(tmp_path/"FACE_DOMAINS.npz",native_face_ids=np.array([7,100]),selected_indexed_shell=np.array([3,4]),geometric_domain_candidate_id=np.array([0,0]),trainer_mask=np.array([False,False]))
    (tmp_path/"DOMAINS.json").write_text(json.dumps([dict(domain=0,faces=2,native_shells=2,signed_teacher_admission=False,field_status="CLOSED_TOPOLOGY_CANDIDATE_NEEDS_EMBEDDING_VALIDATION")]))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    summary=tmp_path/"SUMMARY.json"
    summary.write_text(json.dumps(dict(teacher_admission=False,rows=[dict(actor="test",files=hashes,selected_faces=2,conservative_domain_candidates=1,closed_topology_candidates=1,source_sha256="a"*64,scene_sha256="b"*64)])))
    leaves,domains,receipt=import_candidates(summary,tmp_path,"test")
    assert leaves[0].face_ids==(7,100) and receipt["candidate_only"] and not receipt["teacher_admission"]
    (tmp_path/"DOMAINS.json").write_text("[]")
    with pytest.raises(ValueError,match="BYTES_DRIFT"):
        import_candidates(summary,tmp_path,"test")



def test_triangle_union_udf_plane_edge_degenerate_and_chunk():
    from tools.truth_foundry.component_distance_measure_v2 import triangle_union_udf
    t=np.array([[[0.,0,0],[1,0,0],[0,1,0]],[[3,0,0],[4,0,0],[4,0,0]],[[7,0,0],[7,0,0],[7,0,0]]])
    q=np.array([[.25,.25,1.],[2.,0,0],[3.5,1,0],[7,0,2],[.25,.25,0]])
    np.testing.assert_allclose(triangle_union_udf(q,t,pair_budget=1),[1,1,1,2,0],atol=1e-12)
    np.testing.assert_allclose(triangle_union_udf(q,t,pair_budget=1024),triangle_union_udf(q,t,pair_budget=1),atol=1e-12)
    with pytest.raises(ValueError,match="UDF_INPUT_DOMAIN"):
        triangle_union_udf(q,t,pair_budget=0)
