import json
from hashlib import sha256
import pytest
from tools.truth_foundry.scope_cpu_resume_bridge_v1 import import_candidate_v1, validate_candidate_v1

def test_cpu_bridge_preserves_receipt_and_rejects_tamper(tmp_path):
    src=tmp_path/'cpu';src.mkdir();(src/'fields').mkdir()
    key=dict(schema='BUSTED.First97ScopeFactory.v1',native_receipt_sha256='a'*64,
             source_id='x',scope='x',operator_sha256='b'*64,policy={'seed':0},input_sha256={})
    common=dict(native_receipt_sha256='a'*64,teacher_admission=False,model_batch_bound=False)
    review=dict(inventory_complete=False)
    data=b'numeric fixture'
    def put(n,v):(src/n).write_text(json.dumps(v))
    put('FRAME_REVIEW.json',dict(**common,review_candidate=review))
    (src/'fields/SCOPED_FIELD_TARGETS.npz').write_bytes(data)
    put('fields/REPORT.json',dict(**common,review=review,targets_sha256=sha256(data).hexdigest(),
         scope_count=1,pairs=2,rows=[{'signed_pairs':0}]))
    names=('FRAME_REVIEW.json','fields/REPORT.json','fields/SCOPED_FIELD_TARGETS.npz')
    receipt=dict(**key,teacher_admission=False,model_batch_bound=False,scope_count=1,pairs=2,
                 signed_candidate_pairs=0,files={n:sha256((src/n).read_bytes()).hexdigest() for n in names})
    put('FACTORY_RECEIPT.json',receipt)
    dst=tmp_path/'gpu'
    assert import_candidate_v1(src,dst,key)==receipt
    for n in (*names,'FACTORY_RECEIPT.json'):
        assert (src/n).read_bytes()==(dst/n).read_bytes()
    with pytest.raises(ValueError,match='IDENTITY'):
        validate_candidate_v1(dst,dict(key,operator_sha256='c'*64))
    (src/names[-1]).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='HASH'):
        import_candidate_v1(src,tmp_path/'bad',key)
    assert not (tmp_path/'bad').exists()
