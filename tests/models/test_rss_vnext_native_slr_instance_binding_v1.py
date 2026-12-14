import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from models.rss_vnext.material_slr_v1 import (MaterialSLRHeadV1,ROLES_V8,
    native_material_slr_instance_candidate_loss_v1,_native_slr_pair_risk_v1)
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import (
    prepare_native_slr_instance_binding_candidate_v1 as prepare,
    verify_native_slr_instance_binding_candidate_v1 as verify)

def fixture():
    ids=np.array([3,4,7,8,12],np.int64)
    r=SimpleNamespace(candidate_sha256='a'*64,source_candidate_sha256='b'*64,array_hashes={'faces':'c'*64})
    s=dict(binder_sha256=r.candidate_sha256,source_candidate_sha256=r.source_candidate_sha256,
        actor_domain_sha256='d'*64,witness_sha256='e'*64,source_purpose={'split':'VAL'},
        teacher_admission=False,training_admission=False)
    st=dict(identity=s,binding_sha256=digest_json(s),actor_domain=dict(domain_sha256='d'*64,native_face_ids=ids))
    q=dict(schema='BUSTED.NativeSLRInstanceReviewCandidate.v1',source_candidate_sha256=r.source_candidate_sha256,
        binder_sha256=r.candidate_sha256,structural_binding_sha256=st['binding_sha256'],
        actor_domain_sha256='d'*64,native_face_ids_sha256=array_digest_v1(ids),
        source_faces_sha256='c'*64,visual_evidence_sha256='f'*64,instances=[
            dict(instance_id=0,ranges=[[3,5]],reason='reviewed'),
            dict(instance_id=1,ranges=[[7,9]],reason='reviewed')],
        reviewed_native_pairs=[[3,4],[4,7],[7,8]],teacher_admission=False,training_admission=False)
    return r,st,q

def run(r,s,q):return prepare(r,s,q,expected_review_sha256=digest_json(q))

def test_compact_pair_transport_and_replay():
    r,s,q=fixture();o=run(r,s,q)
    assert o['instance_ids'].tolist()==[0,0,1,1,-1]
    assert o['reviewed_pairs'].tolist()==[[0,1],[1,2],[2,3]]
    assert o['identity']['positive_pair_count']==2 and o['identity']['negative_pair_count']==1
    assert not o['identity']['physical_release_qualified']
    verify(r,s,q,expected_review_sha256=digest_json(q),identity=o['identity'],expected_binding_sha256=o['binding_sha256'])

def test_unknown_and_hole_rejected():
    r,s,q=fixture();q['reviewed_native_pairs']=[[3,12]]
    with pytest.raises(ValueError,match='UNKNOWN_OR_SCOPE'):run(r,s,q)
    r,s,q=fixture();q['instances'][0]['ranges']=[[3,8]]
    with pytest.raises(ValueError,match='SCOPE_OR_OVERLAP'):run(r,s,q)

def test_overlap_and_duplicate_rejected():
    r,s,q=fixture();q['instances'][1]['ranges']=[[4,5],[7,9]]
    with pytest.raises(ValueError,match='SCOPE_OR_OVERLAP'):run(r,s,q)
    r,s,q=fixture();q['reviewed_native_pairs'].insert(0,[3,4])
    with pytest.raises(ValueError,match='PAIR_DOMAIN'):run(r,s,q)

def test_loss_gradient_and_unknown_mask():
    torch.manual_seed(42)
    xyz=torch.tensor([[[0.,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0],[4,0,0],[5,0,0],[4,1,0]]],requires_grad=True)
    h=torch.randn(1,9,8,requires_grad=True);faces=torch.arange(9).reshape(3,3);w=SimpleNamespace(faces=faces)
    o=SimpleNamespace(xyz=xyz,surface_h=h);head=MaterialSLRHeadV1(8,role_names=ROLES_V8)
    ids=torch.tensor([0,1,-1]);pairs=torch.tensor([[0,1]])
    l=native_material_slr_instance_candidate_loss_v1(head,o,w,ids,pairs)['slr_instance']
    assert torch.allclose(l,_native_slr_pair_risk_v1(head,head(o,faces),ids,pairs),atol=1e-6)
    l.backward();assert h.grad[0,6:].abs().sum()==0 and xyz.grad[0,6:].abs().sum()==0
    assert head.instance.weight.grad.norm()>0 and head.role.weight.grad is None
    assert native_material_slr_instance_candidate_loss_v1(head,o,w,ids,torch.empty((0,2),dtype=torch.long))=={}
    with pytest.raises(ValueError,match='CANDIDATE_DOMAIN'):native_material_slr_instance_candidate_loss_v1(head,o,w,ids,torch.tensor([[0,2]]))
