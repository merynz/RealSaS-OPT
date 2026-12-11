import numpy as np
import pytest
from tools.truth_foundry.native_attachment_address_candidate_v1 import replay_native_address_pairs_v1


def test_fixed_material_address_not_nearest_per_pose():
    f=np.array([[0,1,2],[3,4,5]],np.int64)
    y=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]])
    x=np.stack((y,y+[4.,2.,3.],y.copy()))
    x[2,3:]+=[0,0,2.]
    p=np.array([[0,1]],np.int64);b=np.array([[[.2,.3,.5],[.2,.3,.5]]])
    r=replay_native_address_pairs_v1(f,x,p,b,reference_state_index=0)
    np.testing.assert_allclose(r['distance'][:,0],[1,1,3],atol=1e-14)
    np.testing.assert_allclose(r['gap_change'][:,0],[0,0,2],atol=1e-14)
    assert not r['attachment_qualified'] and not r['teacher_admission']
    r2=replay_native_address_pairs_v1(f,x,p[:,::-1],b[:,::-1],reference_state_index=1)
    np.testing.assert_allclose(r2['gap'],-r['gap'])


def test_reject_invalid_address_and_barycentric():
    f=np.array([[0,1,2],[3,4,5]],np.int64);x=np.zeros((1,6,3),np.float64)
    p=np.array([[0,1]],np.int64);b=np.array([[[1.,0,0],[.2,.3,.5]]])
    for ids,beta in [(np.array([[0,0]]),b),(np.array([[0,2]]),b),(p,b*2),(p,b-np.array([[[0.,.1,0.],[0.,0,0.]]]))]:
        with pytest.raises(ValueError,match='ADDRESS_DOMAIN'):
            replay_native_address_pairs_v1(f,x,ids,beta,reference_state_index=0)


def test_candidate_wrapper_rejects_review_drift():
    from tools.truth_foundry.native_attachment_address_candidate_v1 import measure_native_attachment_addresses_candidate_v1
    from tools.truth_foundry.native_trs_record_v1 import NativeTRSRecordV1
    from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    a=dict(faces=np.array([[0,1,2],[3,4,5]],np.int64),posed_xyz=np.zeros((2,6,3),np.float64))
    rec=NativeTRSRecordV1("a"*64,"b"*64,"c"*64,{k:array_digest_v1(v) for k,v in a.items()},
        ("default","clip:0:t:0"),(-1,),(0,),a)
    review=dict(schema="BUSTED.NativeAttachmentAddressReviewCandidate.v1",binder_sha256="a"*64,
        source_candidate_sha256="c"*64,pairs=[dict(name="hypothesis",face_ids=[0,1],
        barycentric=[[1.,0.,0.],[1.,0.,0.]])],teacher_admission=False)
    pin=digest_json(review)
    result=measure_native_attachment_addresses_candidate_v1(rec,review=review,expected_review_sha256=pin)
    assert result["identity"]["authored_indices"]==[0,1]
    assert result["identity"]["teacher_admission"] is False
    review["pairs"][0]["name"]="changed"
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        measure_native_attachment_addresses_candidate_v1(rec,review=review,expected_review_sha256=pin)
