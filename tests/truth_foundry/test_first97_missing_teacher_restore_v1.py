import pytest
from tools.truth_foundry.first97_missing_teacher_restore_v1 import select_missing_v1
from tools.truth_foundry.first97_admission_inventory_v1 import SCHEMA

def test_only_missing_baseline_families_selected():
    a=[];b=[]
    for i in range(98):
        identity=dict(scope=str(i),native_receipt_sha256="a"*64,source_asset_sha256="b"*64)
        a.append(dict(identity,families={f:dict(origin="baseline") for f in ("frame","rig","surface")}))
        b.append(dict(identity,families={f:dict(state="OK") for f in ("frame","rig","surface")}))
    inv=dict(schema=SCHEMA,teacher_admission=False,rows=a)
    work=dict(teacher_admission=False,visited_actors=98,rows=b)
    b[0]["families"]["rig"]=dict(state="HOLD",reason="INVENTORY_RECEIPT_MISSING")
    b[1]["families"]["surface"]=dict(state="HOLD",reason="INVENTORY_ARCHIVE_HASH")
    assert [(r["scope"],f) for r,f in select_missing_v1(inv,work)]==[("0","rig")]
    a[0]["families"]["rig"]["origin"]="recovery"
    with pytest.raises(ValueError,match="UNSUPPORTED_ORIGIN"):
        select_missing_v1(inv,work)
