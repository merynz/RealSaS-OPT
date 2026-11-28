import numpy as np
import pytest
import torch
from tools.truth_foundry.component_domain_v2 import Leaf, Domain, validate_inventory, field_batches, signed_mask
from tools.truth_foundry.factory_v2 import validate_recipe, REVIEWABLE
from models.rss_vnext.component_sequence_candidate_v2 import ComponentSequenceCandidateV2, stop_loss, OPEN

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

def test_recurrent_rollout_beyond_old_limit_and_gradient():
    model=ComponentSequenceCandidateV2(8)
    h=torch.randn(1,4,8,requires_grad=True)
    slots,logits=model.unroll(h,66)
    loss=stop_loss(logits,torch.full((65,),OPEN),complete_inventory=True)
    loss=loss+model.query_leaf(h,slots[:,64],chunk=2).mean()
    loss.backward()
    assert slots.shape==(1,66,8) and torch.isfinite(h.grad).all() and h.grad.abs().sum()>0

def test_budget_exhaustion_never_returns_partial_inventory():
    model=ComponentSequenceCandidateV2(8)
    with torch.no_grad():
        model.kind.weight.zero_()
        model.kind.bias.copy_(torch.tensor([-10.,10.,-10.]))
    with pytest.raises(ValueError,match="BUDGET_EXHAUSTED"):
        model.propose(torch.randn(1,3,8),step_budget=453)

def test_partial_inventory_cannot_supervise_stop():
    with pytest.raises(ValueError,match="COMPLETE_INVENTORY"):
        stop_loss(torch.zeros(1,2,3),torch.tensor([OPEN]),complete_inventory=False)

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

def test_variable_leaf_objective_qualified_permutation_and_gradients():
    from models.rss_vnext.component_sequence_training_v2 import SourceLeafFieldInventoryV2, matched_leaf_objective, SCHEMA
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    n=35
    q=torch.randn(5,3)
    u=torch.rand(n,5)+.1
    teacher=SourceLeafFieldInventoryV2("a"*64,"test","b"*64,q,torch.arange(n),torch.full((n,),OPEN),u,torch.ones_like(u,dtype=torch.bool),torch.zeros_like(u),torch.zeros_like(u,dtype=torch.bool),torch.arange(n)//2)
    row=dict(schema=SCHEMA,source_asset_sha256="a"*64,inventory_sha256="b"*64,independently_complete_inventory=True,source_rights_independently_verified=True,canonical_frame_independently_verified=True,per_leaf_fields_independently_verified=True,geometric_domain_relations_independently_verified=True)
    for key in ("query_xyz","native_leaf_ids","kinds","udf","udf_mask","sdf","sdf_mask","domain_ids"):
        row[key+"_sha256"]=tensor_sha256_v1(getattr(teacher,key))
    m=ComponentSequenceCandidateV2(8)
    h=torch.randn(1,3,8,requires_grad=True)
    ph=torch.randn(1,5,8,requires_grad=True)
    out=matched_leaf_objective(m,h=h,point_h=ph,source_query_xyz=q,teacher=teacher,registry={"test":row},query_chunk=2)
    assert len(set(out["matched_source_rows"]))==n and out["known_relation_pairs"]==n*(n-1)//2
    out["loss"].backward()
    assert h.grad is not None and ph.grad is not None and torch.isfinite(h.grad).all()
    with pytest.raises(ValueError,match="INDEPENDENT_SOURCE"):
        matched_leaf_objective(m,h=h,point_h=ph,source_query_xyz=q,teacher=teacher,registry={})
