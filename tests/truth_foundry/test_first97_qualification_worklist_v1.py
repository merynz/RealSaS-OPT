import pytest
from tools.truth_foundry.first97_qualification_worklist_v1 import join_inventory_v1
from tools.truth_foundry.first97_admission_inventory_v1 import SCHEMA

def fixture():
    a=[];b=[]
    for i in range(98):
        source=str(min(i,96))
        a.append(dict(scope=str(i),source_id=source,native_receipt_sha256="a"*64,state="NUMERIC_COMPLETE"))
        b.append(dict(scope=str(i),record_id=source,native_receipt_sha256="a"*64))
    return dict(schema="BUSTED.First97ScopeUnionManifest.v1",teacher_admission=False,model_batch_bound=False,rows=a),dict(schema=SCHEMA,teacher_admission=False,model_batch_bound=False,rows=b)

def test_exact_join_and_drift():
    a,b=fixture()
    assert len(list(join_inventory_v1(a,b)))==98
    b["rows"][-1]["native_receipt_sha256"]="b"*64
    with pytest.raises(ValueError,match="ACTOR_IDENTITY"):
        list(join_inventory_v1(a,b))

def test_no_admission_authority_from_join():
    a,b=fixture()
    a["teacher_admission"]=True
    with pytest.raises(ValueError,match="INPUT_AUTHORITY"):
        list(join_inventory_v1(a,b))
