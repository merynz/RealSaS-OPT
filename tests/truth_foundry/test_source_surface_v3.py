import json
import numpy as np
import pytest
from tools.truth_foundry.source_surface_v3 import build, materialize, sha, INPUTS

def fixture(root, n=513):
    root.mkdir()
    # Disconnected triangles; identical geometry and differing presentation/skin
    # addresses deliberately remain distinct.
    v = np.tile(np.array([[0.,0,0],[1,0,0],[0,1,0]]), (n,1))
    t = np.arange(n*3).reshape(n,3)
    f = np.arange(n, dtype=np.int64)*3+7
    slr = np.full(n,-1,np.int8)
    slr[0]=1
    shell = np.arange(n)
    group = np.zeros(n,dtype=np.int64)
    z = np.zeros(n,dtype=bool)
    np.savez(root/INPUTS[0], native_face_ids=f, triangles=t, vertices_reference_yup=v,
             selected_face_ids=f, indexed_component=shell, component_candidate=group,
             slr_candidate=slr, scope_candidate=group, domain_candidate=group,
             seam_component_hold=z, ownership_hold=z, native_node_ids=np.array([3,4,5,6]))
    np.savez(root/INPUTS[1], native_face_ids=f, triangles=t, component_id=group,
             slr_candidate=slr, slr_teacher_mask=z)
    j=np.tile([[3,4],[4,4],[3,4]],(n,1))
    w=np.tile([[1.,0],[.25,.75],[.25,.75]],(n,1))
    # One zero-weight row: unknown support on the corresponding face.
    w[-1]=0
    np.savez(root/INPUTS[2], node5_p0_joint_native_nodes=j, node5_p0_weight_normalized=w,
             node5_p0_joint_skin_local=j-3, node5_p0_palette_native_nodes=np.array([3,4]))
    (root/INPUTS[3]).write_text(json.dumps([dict(prefix="node5_p0",node=5,primitive=0,
          material=6,face_start=0,face_count=n,vertex_start=0,vertex_count=3*n,skin=0)]))
    r=dict(schema="BUSTED.First97NativeFoundryReceipt.v2",source_sha256="a"*64,
           scene_sha256="b"*64,decision_sha256="c"*64,teacher_admission=False,
           model_batch_bound=False,faces=n,vertices=3*n,selected_faces=n,
           files={k:sha(root/k) for k in INPUTS})
    (root/"RECEIPT.json").write_text(json.dumps(r))
    return root

def test_no_component_cap_no_weld_and_independent_axes(tmp_path):
    root=fixture(tmp_path/"native")
    a,r=build(root)
    assert r["faces"]==513 and r["indexed_shells"]==513 and r["geometric_candidates"]==1
    assert r["unknown_slr_selected"]==512 and r["skin_support_known_faces"]==512
    assert r["skin_support_nnz"]==1024 and not a["teacher_mask"].any()
    assert a["native_face_ids"][0]==7 and a["native_face_ids"][-1]==1543
    assert a["face_material"][0]==6
    np.testing.assert_array_equal(a["skin_support_node"][:2],[3,4])
    np.testing.assert_allclose(a["skin_support_mass"][:2],[5/12,7/12])
    assert a["skin_support_indptr"][-1]==a["skin_support_indptr"][-2]
    assert not r["teacher_admission"] and not r["sign_authority"]

def test_hash_bound_input_and_cache_reuse(tmp_path,monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS",raising=False)
    root=fixture(tmp_path/"native",3)
    out=tmp_path/"cache"
    a,reused=materialize(root,out)
    assert not reused
    b,reused=materialize(root,out)
    assert reused and a==b
    (out/a["cache_key"]/"SURFACE_EVIDENCE.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="CACHE_DRIFT"):
        materialize(root,out)
    (root/INPUTS[3]).write_text("[]")
    with pytest.raises(ValueError,match="INPUT_DRIFT"):
        build(root)

def test_matching_receipt_does_not_override_address_validation(tmp_path):
    root=fixture(tmp_path/"native",3)
    r=json.loads((root/"RECEIPT.json").read_text())
    with np.load(root/INPUTS[1]) as src:
        data={k:src[k] for k in src.files}
    data["native_face_ids"]=data["native_face_ids"][::-1]
    np.savez(root/INPUTS[1],**data)
    r["files"][INPUTS[1]]=sha(root/INPUTS[1])
    (root/"RECEIPT.json").write_text(json.dumps(r))
    with pytest.raises(ValueError,match="POLICY_ADDRESS_DRIFT"):
        build(root)


def test_batch_scope_isolation_and_resume(tmp_path,monkeypatch):
    from tools.truth_foundry.source_surface_v3 import batch_from_gate
    monkeypatch.delenv("GITHUB_ACTIONS",raising=False)
    native=tmp_path/"native"
    (native/"actors").mkdir(parents=True)
    for scope in ("first","last"):
        actor=fixture(native/"actors"/scope,3)
        r=json.loads((actor/"RECEIPT.json").read_text())
        r["record_id"]=scope
        (actor/"RECEIPT.json").write_text(json.dumps(r))
    rows=[dict(scope=s,record_id=s,receipt_valid=True,variant=None)
          for s in ("first","missing","last")]
    gate=native/"TRAINER_GATE.json"
    gate.write_text(json.dumps({"rows":rows}))
    output=tmp_path/"cache"
    a=batch_from_gate(native,gate,output)
    assert a["attempted"]==3 and a["ready"]==2 and a["teacher_admission"]==0
    assert [x["state"] for x in a["rows"]]==["CANDIDATE_READY","HOLD","CANDIDATE_READY"]
    assert not any(x.get("reused",False) for x in a["rows"])
    b=batch_from_gate(native,gate,output)
    assert b["ready"]==2 and b["rows"][0]["reused"] and b["rows"][2]["reused"]


def test_native_joint_palette_drift_even_with_updated_receipt(tmp_path):
    root=fixture(tmp_path/"native",3)
    with np.load(root/INPUTS[2]) as src:
        data={k:src[k] for k in src.files}
    data["node5_p0_palette_native_nodes"]=np.array([4,3])
    np.savez(root/INPUTS[2],**data)
    r=json.loads((root/"RECEIPT.json").read_text())
    r["files"][INPUTS[2]]=sha(root/INPUTS[2])
    (root/"RECEIPT.json").write_text(json.dumps(r))
    with pytest.raises(ValueError,match="SKIN_PALETTE_DRIFT"):
        build(root)
