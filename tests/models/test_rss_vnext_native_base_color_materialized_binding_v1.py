from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
import pytest
import torch
try:
    from models.rss_vnext.native_base_color_materialized_binding_v1 import bind_materialized_base_color_v1, REVIEW_SCHEMA, REVIEW_STATUS
    from models.rss_vnext.surface_base_color_supervision_v1 import BaseColorBindingV1, NativeBaseColorTargetV1, SCHEMA
except ModuleNotFoundError as e:
    if e.name != 'models': raise
    from hat_b14.native_base_color_materialized_binding_v1 import bind_materialized_base_color_v1, REVIEW_SCHEMA, REVIEW_STATUS
    from hat_b14.surface_base_color_supervision_v1 import BaseColorBindingV1, NativeBaseColorTargetV1, SCHEMA


def fixture(tmp_path, *, conflict=False):
    # Synthetic review rows only; not a real source admission issuer.
    a=dict(query_xyz=np.array([[[0,0,0],[.2,0,0],[.4,0,0]]],np.float32),native_face=np.array([[0,1,2]],np.int64),barycentric=np.array([[[1,0,0]]*3],np.float32),material_id=np.array([[0,1,2]],np.int64),rgb_linear=np.array([[[1,0,0],[0,1,0],[0,0,1]]],np.float32),numeric_candidate_mask=np.ones((1,3),bool),trainer_mask=np.zeros((1,3),bool))
    if conflict:a['query_xyz'][0,1]=a['query_xyz'][0,0]
    p=tmp_path/'DIRECT_SURFACE_COLOR_CANDIDATE.npz';np.savez_compressed(p,**a)
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    b=BaseColorBindingV1('C_SLRM','scope','a'*64,'b'*64,'c'*64,digest(p),'d'*64,'e'*64,'f'*64,'1'*64,'2'*64)
    frame='3'*64
    r=dict(schema='BUSTED.First97DirectSurfaceColorCandidate.v1',scope=b.scope,source_asset_sha256=b.source_asset_sha256,manifest_sha256=b.dataset_manifest_sha256,native_receipt_sha256=b.native_receipt_sha256,artifact_sha256=b.replay_artifact_sha256,canonical_frame_sha256=frame,source_sampling='NATIVE_TRIANGLE_AREA_NOT_CAMERA',coordinate_authority='NUMERIC_DISPLAY_FRAME_CANDIDATE',query_count=3,teacher_admission=False,model_batch_bound=False,training_started=False)
    rp=tmp_path/'REPORT.json';rp.write_text(json.dumps(r))
    mask=np.array([[True,True,False]]);mp=tmp_path/'MASK.npy';np.save(mp,mask)
    review=dict(schema=REVIEW_SCHEMA,admission_status=REVIEW_STATUS,scope=b.scope,source_asset_sha256=b.source_asset_sha256,dataset_manifest_sha256=b.dataset_manifest_sha256,native_receipt_sha256=b.native_receipt_sha256,artifact_sha256=b.replay_artifact_sha256,canonical_frame_sha256=frame,frame_qualification_sha256=b.frame_qualification_sha256,address_qualification_sha256=b.address_qualification_sha256,rights_qualification_sha256=b.rights_qualification_sha256,source_rights_independently_verified=True,canonical_frame_independently_verified=True,source_color_independently_verified=True,coordinate_field_compatibility_independently_verified=True,teacher_role='LOSS_ONLY',opacity_authority=False,report_sha256=digest(rp),qualified_mask_sha256=digest(mp))
    t=NativeBaseColorTargetV1(**{k:torch.from_numpy(a[k]) for k in ('query_xyz','native_face','barycentric','material_id','rgb_linear')},valid=torch.from_numpy(mask))
    receipt=dict(schema=SCHEMA,admission_status='QUALIFIED_NATIVE_BASE_COLOR',color_space='LINEAR_RGB',coordinate_authority='QUALIFIED_CANONICAL_REST',address_policy='COORDINATE_FIELD_COMPATIBILITY_QUALIFIED',teacher_role='LOSS_ONLY',query_dtype='torch.float32',**b.fields(),**t.tensor_hashes())
    return dict(directory=tmp_path,mask_path=mp,binding=b,canonical_frame_sha256=frame,review_key='review',review_registry={'review':review},admission_key='objective',teacher_registry={'objective':receipt})


def test_independent_binding(tmp_path):
    t=bind_materialized_base_color_v1(**fixture(tmp_path))
    assert t.valid.tolist()==[[True,True,False]]
    assert t.query_xyz.dtype==torch.float32


@pytest.mark.parametrize('change',['review','objective','frame','observation','mask','archive','report','rights','compatibility'])
def test_fail_closed(tmp_path,change):
    a=fixture(tmp_path)
    if change=='review':a['review_registry']={}
    if change=='objective':a['teacher_registry']={}
    if change=='frame':a['canonical_frame_sha256']='4'*64
    if change=='observation':a['binding']=replace(a['binding'],observation_binding_sha256='5'*64)
    if change=='mask':np.save(a['mask_path'],np.ones((1,3),bool))
    if change=='archive':(tmp_path/'DIRECT_SURFACE_COLOR_CANDIDATE.npz').write_bytes(b'drift')
    if change=='report':(tmp_path/'REPORT.json').write_text('{}')
    if change=='rights':a['review_registry']['review']['source_rights_independently_verified']=False
    if change=='compatibility':a['review_registry']['review']['coordinate_field_compatibility_independently_verified']=False
    with pytest.raises(ValueError,match='RSS_NATIVE_BASE_COLOR_'):bind_materialized_base_color_v1(**a)


def test_conflict_even_with_review(tmp_path):
    with pytest.raises(ValueError,match='EXACT_COORDINATE_CONFLICT'):
        bind_materialized_base_color_v1(**fixture(tmp_path,conflict=True))
