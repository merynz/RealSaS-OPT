import io,json,hashlib
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from models.rss_vnext.mars_chart_training_item_v1 import load_chart_teacher_item_v1
from models.rss_vnext.mars_chart_source_transfer_v1 import transfer_chart_source_v1

def pack(**d):
    f=io.BytesIO();np.savez_compressed(f,**d);return f.getvalue()
def sha(b):return hashlib.sha256(b).hexdigest()
def fixture():
    v=np.array([[0,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],np.float32)
    f=np.array([[0,1,2],[0,3,1]],np.int64)
    comp=np.zeros(4,np.int32)
    chart=pack(node_cell=np.array([0,1],np.int32),local_slot=np.zeros(2,np.int16),features=np.ones((2,32),np.float32),links26=np.array([[0,1]],np.int32),dtype=np.array("torch.float32"))
    mesh=pack(vertices=v,faces=f,vertex_component=comp)
    kind=np.array([1,2,1,3],np.int64);valid=np.array([1,1,0,0],bool);weights=np.zeros((4,4),np.float32);weights[:2,0]=1
    raw=np.zeros((4,4),np.int64);raw[1,0]=1
    p=dict(source_face_row=np.zeros(4,np.int64),source_face_id=np.ones(4,np.int64),source_barycentric=np.tile([1.,0.,0.],(4,1)),
        source_distance=np.zeros(4,np.float64),source_geometric_known=np.ones(4,bool),source_ambiguity_mask=np.zeros(4,bool),
        source_row_kind=kind,row_valid=valid,support_raw=raw,support_weight=weights,support_count=np.array([1,1,0,0],np.int64),
        raw_interpolated_support_count=np.array([1,1,5,0],np.int64),source_skin_known=np.array([1,0,0,0],bool),
        source_rigid_owner_known=np.array([0,1,0,0],bool),morph_hold=np.array([0,0,0,1],bool),
        vertex_component=comp,reference_xyz=v,faces=f,component_to_source_chart=np.array([[0,1]],np.int64),parents=np.array([-1,0,1,2],np.int64),
        bind_parameters=np.zeros((4,15),np.float32),translation=np.zeros((4,3),np.float32),rotation6d=np.zeros((4,6),np.float32),
        logscale=np.zeros((4,3),np.float32),output_origin_offset=np.zeros(3,np.float32),extent=np.array(1.,np.float64),
        source_native_ids=np.arange(4,dtype=np.int64),source_local_basis_parity=np.ones(4,np.float64),source_bind_declared=np.ones(4,bool),training_admission=np.array(False))
    d={}
    for res,nt in [(512,1029),(1024,4101)]:
        pos=np.zeros((1,nt,1024),np.float32);pos[0,0,0]=1
        d["dino"+str(res)]=pack(cond=pos,neg_cond=np.zeros_like(pos))
    rec=dict(status="PASS_DINO512_AND_1024",actor="actor",view="NEG_Y",source_image_sha="a"*64,feature_extractor_sha="b"*64,
             pixel_adapter="MIRROR_HORIZONTAL_FIXED_FULL_512_FRAME_BLACK_ALPHA_COMPOSITING",training_admission=False,
             features={str(res):dict(actual=True,shape=[1,nt,1024],stored_dtype="float32")for res,nt in [(512,1029),(1024,4101)]},
             artifact_pins={"DINO_"+str(res)+".npz":sha(d["dino"+str(res)])for res in (512,1024)})
    files=dict(chart=chart,mesh=mesh,physical=pack(**p),dino_receipt=json.dumps(rec).encode(),**d)
    m=dict(schema="MARS_CHART_TEACHER_ITEM_V1",actor="actor",source_original_sha="c"*64,split="UNASSIGNED",family="UNASSIGNED",rights_state="LICENSE_RECHECK_REQUIRED",view="NEG_Y",source_image_sha="a"*64,feature_extractor_sha="b"*64,geometry_model_sha="d"*64,geometry_encoder_sha="e"*64,source_visual_reviewed=True,training_admission=False,distance_limit=4/512)
    return m,files,p

def load(m,files):
    m["files"]={k:dict(sha256=sha(v),bytes=len(v))for k,v in files.items()}
    b=json.dumps(m).encode()
    return load_chart_teacher_item_v1(b,files,expected_manifest_sha256=sha(b),max_chart_rows=100,max_chart_links=100,max_components=20)

def test_typed_teacher_loader_and_explicit_no_admission():
    m,f,p=fixture();x=load(m,f)
    assert not x.training_admission and not x.optimizer_admission
    assert set(x.condition)=={"dino512","dino512_unconditional","dino1024","dino1024_unconditional"}
    assert x.condition["dino1024"].shape==(1,4101,1024)
    assert x.loss_masks["skin"].sum()==1 and x.loss_masks["rigid"].sum()==1
    assert x.loss_masks["morph_hold"].sum()==1 and x.loss_masks["physical"].sum()==2
    assert "source_face_id" not in x.physical_targets and "source_face_id" in x.evaluation_addresses
    with pytest.raises(ValueError):x.condition["dino1024"][0,0,0]=0

def test_invalid_mask_and_admission_fail_closed():
    m,f,p=fixture();p["support_weight"][2,0]=1;f["physical"]=pack(**p)
    with pytest.raises(ValueError,match="MASKED_SUPPORT"):load(m,f)
    m,f,p=fixture();m["training_admission"]=True
    with pytest.raises(ValueError,match="SOURCE_GATE"):load(m,f)

def test_weak_family_or_image_binding_cannot_relabel_condition():
    m,f,p=fixture();m["view"]="POS_X"
    with pytest.raises(ValueError,match="DINO_RECEIPT"):load(m,f)

def test_source_transfer_chart_occurrences_and_ambiguous_tie():
    # Same geometric triangle twice, separate native chart occurrences. A
    # third supported triangle coincides in chart0 but different W.
    tri=np.array([[0.,0.,0.],[.1,0,0],[0,.1,0]])
    x=np.concatenate([tri,tri,tri]);faces=np.arange(9,dtype=np.int64).reshape(3,3)
    W=csr_matrix((np.ones(9),(np.arange(9),np.repeat([0,1,2],3))),shape=(9,4))
    y=np.concatenate([tri,tri]);ff=np.arange(6,dtype=np.int64).reshape(2,3)
    r=transfer_chart_source_v1(source_xyz=x,source_faces=faces,source_face_ids=np.arange(3,dtype=np.int64),
        source_chart=np.array([0,1,0],np.int64),source_row_kind=np.ones(9,np.int64),source_rigid_owner=np.full(9,-1,np.int64),
        source_W=W,source_mapped=np.ones(9,bool),generated_xyz=y,generated_faces=ff,
        generated_component=np.repeat([0,1],3).astype(np.int32),component_to_chart=np.array([[0,0],[1,1]],np.int64),max_distance=4/512)
    assert np.array_equal(r["row_valid"],[False]*3+[True]*3)
    assert np.array_equal(r["source_ambiguity_mask"],[True]*3+[False]*3)
    assert not r["support_weight"][:3].any() and np.all(r["support_raw"][3:,0]==1)

def test_generated_chart_budget_does_not_drop_separate_small_components():
    from models.rss_vnext.mars_chart_mesh_budget_v1 import allocate_faces_v1,compact_chart_v1
    b=allocate_faces_v1(np.array([1,2,3]),120)
    assert b.sum()==120 and (b>=4).all()
    pytest.importorskip("fast_simplification")
    tri=np.array([[0.,0.,0.],[.1,0,0],[0,.1,0]],np.float32)
    v=np.concatenate([tri,tri+np.array([.2,0,0],np.float32)]);f=np.arange(6,dtype=np.int64).reshape(2,3)
    x,y,r=compact_chart_v1(v,f,4)
    assert r["before"]["components"]==r["after"]["components"]==2
    assert len(x)==6 and len(y)==2
