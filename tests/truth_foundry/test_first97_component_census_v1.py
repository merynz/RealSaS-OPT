from hashlib import sha256
import pytest
from tools.truth_foundry.first97_component_census_v1 import census_first97_v1
from tools.truth_foundry.component_domain_v2 import Leaf,Domain,validate_inventory,field_batches


def test_census_preserves_missing_scope_and_separates_shells_from_candidates(tmp_path):
    (tmp_path/"scope_a").mkdir()
    data=b'{}'
    (tmp_path/"scope_a"/"RECEIPT.json").write_bytes(data)
    digest=sha256(data).hexdigest()
    manifest=[dict(source_id="source_a",scope=s,native_receipt_sha256=digest)
              for s in ("scope_a","scope_b")]
    def measured(path):
        return {},dict(native_receipt_sha256=digest,teacher_admission=False,
            signed_field_admission=False,scope_join_authority=False,model_batch_bound=False,
            selected_faces=1000,native_shells=500,raw_edge_charts=480,
            exact_position_edge_charts=10,scope_candidates=80)
    with pytest.raises(ValueError,match="EXACT_POPULATION"):
        census_first97_v1(manifest,tmp_path,scope_builder=measured)
    report=census_first97_v1(manifest,tmp_path,require_first97=False,scope_builder=measured)
    assert report["measured_scopes"]==1 and report["measured_sources"]==0
    assert not report["population_complete"] and not report["teacher_admission"]
    assert report["indexed_shells"]["maximum"]==500
    assert report["geometric_scope_candidates"]["maximum"]==80
    assert report["rows"][1]["reason"]=="NATIVE_RECEIPT_MISSING"
    assert not report["candidate_counts_are_slot_targets"]


def test_variable_native_inventory_no_truncation_or_signed_promotion():
    leaves=[Leaf(i,(i,),(i,),"UNKNOWN") for i in range(100)]
    domains=[Domain(i,(i,),"a"*64) for i in range(100)]
    report=validate_inventory(list(range(100)),leaves,domains)
    assert report["leaves"]==100 and not report["teacher_admission"]
    chunks=list(field_batches(leaves,query_count=11,pair_budget=3))
    assert len(chunks)==400
    assert sum(s.stop-s.start for _,s in chunks)==1100
    with pytest.raises(ValueError,match="FACE_PARTITION"):
        validate_inventory(list(range(100)),leaves[:-1],domains[:-1])


def test_plan_addresses_colon_dot_and_variants_preserve_pending_identity(tmp_path):
    import json
    from tools.truth_foundry.first97_component_census_v1 import plan_manifest_v1
    plan=dict(expected_sources=97,expected_scopes=98,protected_receipts={"legacy__gol_d._roger":"a"*64},
        pending=[{"scope":"legacy__airi__variant_A"},{"scope":"legacy__airi__variant_B"}],
        source_locators={"legacy__airi":{"source_sha256":"b"*64,"scene_sha256":"c"*64}},blocked={})
    rows=plan_manifest_v1(plan)
    assert [r["source_id"] for r in rows]==["legacy:gol_d._roger","legacy:airi","legacy:airi"]
    assert [r["expected_variant"] for r in rows]==[None,"A","B"]
    folder=tmp_path/rows[1]["scope"];folder.mkdir()
    r=dict(record_id="legacy:airi",variant="A",manual_complete=True,teacher_admission=False,
           source_sha256="x"*64,scene_sha256="c"*64)
    (folder/"RECEIPT.json").write_text(json.dumps(r))
    report=census_first97_v1(rows,tmp_path,require_first97=False)
    assert report["measured_scopes"]==0
    assert report["rows"][1]["reason"]=="NATIVE_PENDING_IDENTITY_HOLD"


def test_sparse_candidate_exact_unsigned_no_signed_or_stop_authority():
    import numpy as np
    from tools.truth_foundry.first97_sparse_field_candidates_v1 import measure_v1
    from tools.truth_foundry.component_distance_measure_v2 import triangle_union_udf
    v=np.array([[0,0,0],[.5,0,0],[0,.5,0],[0,0,.5]],np.float32)
    f=np.array([[0,1,2],[0,1,3]])
    scope=dict(triangles=f,scope_indptr=np.array([0,1,2]),scope_face_rows=np.array([0,1]))
    a,rows=measure_v1(v,scope,local_faces=1,global_probes=8,pair_budget=3)
    assert not a["inventory_complete"] and not a["sdf_mask"].any()
    assert np.all(a["scope_kind"]==-1) and len(rows)==2
    for i in range(2):
        mask=a["scope_rows"]==i
        expected=triangle_union_udf(a["query_xyz"][a["query_rows"][mask]],v[f[i:i+1]])
        np.testing.assert_allclose(a["udf"][mask],expected,rtol=1e-6,atol=1e-7)
    with pytest.raises(ValueError,match="OUTPUT_BUDGET_HOLD"):
        measure_v1(v,scope,max_output_pairs=1)


def test_scope_sign_candidates_require_both_sides_and_remain_unadmitted():
    import numpy as np
    from tools.truth_foundry.native_field_audit_v3 import signed_probe_candidate
    v=np.array([[0.,0.,.4],[-.3,-.2,-.2],[.3,-.2,-.2],[0.,.3,-.2]])
    # Outward-oriented tetrahedron; inward winding must remain rejected.
    f=np.array([[0,1,2],[0,2,3],[0,3,1],[1,3,2]])
    with pytest.raises(ValueError,match="CLOSED_VOLUME_REQUIRED"):
        signed_probe_candidate(v,f[:,::-1],max_faces=4)
    out=signed_probe_candidate(v,f,max_faces=4,pair_budget=3)
    valid=out["sdf_numeric_candidate"]
    assert valid.any() and not out["trainer_mask"].any()
    assert (out["sdf"][valid]<0).any() and (out["sdf"][valid]>0).any()
    np.testing.assert_allclose(np.abs(out["sdf"][valid]),out["udf"][valid])
    with pytest.raises(ValueError,match="CLOSED_VOLUME_REQUIRED"):
        signed_probe_candidate(v,f[:1],max_faces=4)


def test_first97_scope_factory_replays_only_missing_and_rejects_drift(tmp_path):
    import json
    from tools.truth_foundry.first97_scope_factory_v1 import run_v1
    from tools.truth_foundry.native_surface_scope_v4 import sha
    native=tmp_path/"native";native.mkdir()
    scope="s0";folder=native/scope;folder.mkdir()
    names=("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json")
    for name in names:(folder/name).write_bytes(b"fixture")
    rec=dict(schema="BUSTED.First97NativeFoundryReceipt.v2",record_id=scope,
        variant=None,manual_complete=True,teacher_admission=False,model_batch_bound=False,
        files={name:sha(folder/name) for name in names})
    (folder/"RECEIPT.json").write_text(json.dumps(rec))
    h=sha(folder/"RECEIPT.json")
    plan=dict(expected_sources=97,expected_scopes=98,
        protected_receipts={**{f"s{i}":h for i in range(96)}},
        pending=[{"scope":"legacy__airi__variant_A"},{"scope":"legacy__airi__variant_B"}],
        source_locators={},blocked={})
    calls=[]
    def inspect(path,**kw):
        calls.append(path)
        return dict(native_receipt_sha256=h,teacher_admission=False,model_batch_bound=False,
                    review_candidate={"inventory_complete":False})
    def fields(path,review,out,**kw):
        out.mkdir()
        (out/"REPORT.json").write_text("{}")
        (out/"SCOPED_FIELD_TARGETS.npz").write_bytes(b"fixture")
        return dict(native_receipt_sha256=h,teacher_admission=False,model_batch_bound=False,
                    scope_count=2,pairs=8,rows=[{"signed_pairs":0}])
    out=tmp_path/"out"
    def run():
        return run_v1(plan,native,out,inspect_actor=inspect,materialize=fields)
    first=run()
    assert first["measured_scopes"]==1 and first["visited_scopes"]==98
    assert first["rows"][0]["publication"]=="NEW"
    assert run()["rows"][0]["publication"]=="REUSED" and len(calls)==1
    (out/scope/"fields"/"SCOPED_FIELD_TARGETS.npz").write_bytes(b"drift")
    assert run()["rows"][0]["state"]=="HOLD" and len(calls)==1
    assert (folder/"NATIVE_GEOMETRY.npz").read_bytes()==b"fixture"


def test_independent_udf_replay_small_triangles_and_corrupted_archive():
    import numpy as np
    from tools.truth_foundry.native_scope_udf_replay_v1 import normalized_triangle_union_reference_v1,replay_pairs_v1
    from tools.truth_foundry.component_distance_measure_v2 import triangle_union_udf
    v=np.array([[.1859403,-.11545415,.48897984],
        [.18527391,-.11689086,.4886013],[.18581843,-.11620787,.48881949]],np.float32)
    f=np.array([[0,1,2]],np.int64)
    q=np.stack((v.astype(np.float64).mean(0),np.array([.3,.4,.5]))).astype(np.float32)
    ref=normalized_triangle_union_reference_v1(q,v[f],pair_budget=1)
    udf=triangle_union_udf(q,v[f],pair_budget=1).astype(np.float32)
    np.testing.assert_allclose(ref,udf,atol=1e-7,rtol=1e-6)
    assert ref[0]<1e-7
    a=dict(query_xyz=q,scope_ids=np.array([17],np.int64),scope_kind=np.array([-1],np.int64),
        query_rows=np.arange(2,dtype=np.int64),scope_rows=np.zeros(2,np.int64),udf=udf,
        sdf=np.zeros(2,np.float32),sdf_mask=np.zeros(2,bool),inventory_complete=np.asarray(False))
    result=replay_pairs_v1(v,f,np.array([17]),a,pair_budget=1)
    assert result["all_unsigned_pairs_replayed"] and result["verified_query_pairs"]==2
    assert not result["signed_field_independently_verified"] and not result["teacher_admission"]
    assert not replay_pairs_v1(v,f,np.array([17]),a,max_triangle_pairs=1)["all_unsigned_pairs_replayed"]
    corrupted={**a,"udf":udf+.01}
    assert replay_pairs_v1(v,f,np.array([17]),corrupted)["rows"][0]["state"]=="DISTANCE_DRIFT_HOLD"
    # Exact rational active-set fallback now verifies collapsed triangles as
    # closed segments; unsigned distance does not assert a signed domain.
    collapsed=np.array([[[0.,0,0],[1.,0,0],[2.,0,0]]])
    points=np.array([[-1.,3.,4.],[.5,3.,4.],[3.,0.,0.],[1.,0.,0.]])
    expected=np.array([np.sqrt(26.),5.,1.,0.])
    np.testing.assert_allclose(normalized_triangle_union_reference_v1(points,collapsed),expected,rtol=0,atol=1e-14)



def test_replay_factory_binds_exact_archive_and_resumes(tmp_path):
    import json
    from tools.truth_foundry.first97_scope_replay_factory_v1 import run_v1
    from tools.truth_foundry.native_surface_scope_v4 import sha
    native=tmp_path/"native";native.mkdir()
    factory=tmp_path/"factory";factory.mkdir()
    scope="s0";a=native/scope;a.mkdir()
    names=("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json")
    for n in names:(a/n).write_bytes(b"fixture")
    inputs={n:sha(a/n) for n in names}
    rec=dict(schema="BUSTED.First97NativeFoundryReceipt.v2",record_id=scope,variant=None,
        manual_complete=True,teacher_admission=False,model_batch_bound=False,files=inputs)
    (a/"RECEIPT.json").write_text(json.dumps(rec))
    h=sha(a/"RECEIPT.json")
    plan=dict(expected_sources=97,expected_scopes=98,
        protected_receipts={f"s{i}":h for i in range(96)},
        pending=[{"scope":"legacy__airi__variant_A"},{"scope":"legacy__airi__variant_B"}],
        source_locators={},blocked={})
    f=factory/scope;(f/"fields").mkdir(parents=True)
    names=("FRAME_REVIEW.json","fields/REPORT.json","fields/SCOPED_FIELD_TARGETS.npz")
    for n in names:(f/n).write_bytes(b"fixture")
    hashes={n:sha(f/n) for n in names}
    (f/"FACTORY_RECEIPT.json").write_text(json.dumps(dict(
        schema="BUSTED.First97ScopeFactory.v1",source_id=scope,scope=scope,
        native_receipt_sha256=h,input_sha256=inputs,files=hashes,scope_count=2,pairs=8,
        teacher_admission=False,model_batch_bound=False)))
    calls=[]
    def replay(actor,archive,**kw):
        calls.append(actor)
        return dict(schema="BUSTED.NativeScopeUnsignedReplay.v1",native_receipt_sha256=h,
            archive_sha256=hashes["fields/SCOPED_FIELD_TARGETS.npz"],
            materialization_report_sha256=hashes["fields/REPORT.json"],
            teacher_admission=False,signed_field_independently_verified=False,model_batch_bound=False,
            scope_count=2,verified_scopes=2,expected_query_pairs=8,verified_query_pairs=8,
            all_unsigned_pairs_replayed=True)
    out=tmp_path/"replay"
    def run():
        return run_v1(plan,native,factory,out,replay=replay)
    first=run()
    assert first["replayed_sources"]==1 and first["visited_scopes"]==98
    assert first["verified_query_pairs"]==8 and not first["teacher_admission"]
    assert run()["rows"][0]["publication"]=="REUSED" and len(calls)==1
    (f/"fields"/"SCOPED_FIELD_TARGETS.npz").write_bytes(b"tampered")
    assert run()["rows"][0]["state"]=="HOLD" and len(calls)==1


def test_independent_signed_parity_replay_and_open_rejection():
    import numpy as np
    from tools.truth_foundry.native_scope_signed_replay_v1 import parity_v1,replay_signed_scope_v1
    from tools.truth_foundry.native_scope_udf_replay_v1 import normalized_triangle_union_reference_v1
    v=np.array([[0.,0.,.4],[-.3,-.2,-.2],[.3,-.2,-.2],[0.,.3,-.2]],np.float32)
    f=np.array([[0,1,2],[0,2,3],[0,3,1],[1,3,2]])
    q=np.array([[0,0,0],[.9,.8,.7]],np.float32)
    labels,votes=parity_v1(q,v[f],pair_budget=1)
    assert labels.tolist()==[1,0]
    s=normalized_triangle_union_reference_v1(q,v[f])*np.array([-1,1])
    result=replay_signed_scope_v1(v,f,q,s,pair_budget=3)
    assert result["state"]=="NUMERIC_SIGN_REPLAY_PASS" and result["verified_pairs"]==2
    assert not result["teacher_admission"]
    assert replay_signed_scope_v1(v,f,q,-s)["sign_disagreement"]==2
    with pytest.raises(ValueError,match="CLOSED_VOLUME_HOLD"):
        replay_signed_scope_v1(v,f[:1],q,s)
    with pytest.raises(ValueError,match="CLOSED_VOLUME_HOLD"):
        replay_signed_scope_v1(v,f[:,::-1],q,s)
    boundary,_=parity_v1(v[:1],v[f],pair_budget=1)
    assert boundary.tolist()==[-1]


def test_boundary_witness_retains_cross_scope_seams_without_open_label():
    import numpy as np
    from tools.truth_foundry.native_scope_boundary_evidence_v1 import scope_boundary_evidence_v1
    v=np.array([[0.,0,0],[1.,0,0],[0.,1,0],[1.,0,0],[0.,0,0],[0.,-1,0]])
    f=np.array([[0,1,2],[3,4,5]])
    rows=scope_boundary_evidence_v1(v,f,dict(scope_candidate=np.array([0,1]),native_face_ids=np.array([41,99])))
    assert rows[0]["boundary_edges"]==3 and rows[0]["boundary_degree_two"]
    assert rows[0]["cross_scope_boundary_edges"]==1
    assert rows[0]["cross_scope_examples"][0]["neighbor_scope_faces"]==[[1,99]]
    assert not rows[0]["open_domain_admission"] and not rows[0]["scope_join_authority"]


def test_embedding_explicit_work_hold_never_passes_partial_scan():
    import numpy as np
    from tools.truth_foundry.closed_scope_embedding_review_v1 import closed_scope_embedding_review_v1
    v=np.array([[0.,0.,.4],[-.3,-.2,-.2],[.3,-.2,-.2],[0.,.3,-.2]])
    f=np.array([[0,1,2],[0,2,3],[0,3,1],[1,3,2]])
    result=closed_scope_embedding_review_v1(v,f,max_candidate_pairs=1)
    assert not result["numeric_clear"] and "BUDGET_HOLD" in result["reason"]
    result=closed_scope_embedding_review_v1(v,f)
    assert result["numeric_clear"] and not result["exact_embedding_proven"]


def test_rigid_native_owner_is_distinct_seam_witness_not_skin_teacher(tmp_path):
    import json
    import numpy as np
    from tools.truth_foundry.native_surface_scope_v4 import build,sha
    from tools.truth_foundry.native_scope_frame_review_v1 import scope_working_faces_v1
    v=np.array([[0.,0,0],[1.,0,0],[0.,1,0],[1.,0,0],[0.,0,0],[0.,-1,0]])
    f=np.array([[0,1,2],[3,4,5]],np.int64)
    np.savez(tmp_path/"NATIVE_GEOMETRY.npz",vertices_reference_yup=v,triangles=f,
        native_face_ids=np.array([10,20]),selected_face_ids=np.array([10,20]),
        native_node_ids=np.array([7,9]),indexed_component=np.array([0,1]),
        slr_candidate=np.array([-1,-1]))
    np.savez(tmp_path/"NATIVE_SKIN.npz")
    address=tmp_path/"ADDRESS_TABLE.json"
    def prim(node,fs,fc,vs,vc):
        return dict(node=node,skin=None,prefix=f"node{node}_p0",face_start=fs,face_count=fc,
            vertex_start=vs,vertex_count=vc)
    def run(owners,addresses):
        address.write_text(json.dumps(addresses))
        receipt=dict(schema="BUSTED.First97NativeFoundryReceipt.v2",teacher_admission=False,
            vertices=6,faces=2,selected_faces=2,rigid_nodes=owners,files={n:sha(tmp_path/n) for n in
            ("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json")})
        (tmp_path/"RECEIPT.json").write_text(json.dumps(receipt))
        return build(tmp_path)
    a,r=run([], [prim(7,0,2,0,6)])
    assert r["scope_candidates"]==2 and r["seam_counts"]["skin_unknown"]==1
    a,r=run([7],[prim(7,0,2,0,6)])
    assert r["scope_candidates"]==1 and r["seam_counts"]["compatible_rigid_unknown_slr"]==1
    assert not r["rigid_witness_is_skin_teacher"] and not r["scope_join_authority"]
    mapped,joined=scope_working_faces_v1(v,a,r)
    assert joined==1 and np.array_equal(v[mapped],v[f]) and not a["trainer_mask"].any()
    a,r=run([7,9],[prim(7,0,1,0,3),prim(9,1,1,3,3)])
    assert r["scope_candidates"]==2 and r["seam_counts"]["different_primitive"]==1
    with pytest.raises(ValueError,match="RIGID_NODE_DOMAIN"):
        run([99],[prim(7,0,2,0,6)])
