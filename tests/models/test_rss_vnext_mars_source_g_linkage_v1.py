"""Synthetic exact source G external linkage; no pretrained/private data."""
import io,json
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest

from models.rss_vnext.mars_source_encoder_v1 import encode_material_occurrences_v1
from models.rss_vnext.mars_source_g_linkage_v1 import (
    SourceGArtifactPins, materialize_source_g_linkage_v1,
)

h=lambda x:sha256(x).hexdigest()
i=lambda x:np.array(x,np.int64)
K=lambda x:x*4096+32*64+32


def packet(coords,features):
    b=io.BytesIO();np.savez_compressed(b,coords=coords,feats=features)
    return b.getvalue()


def fixture():
    # First material occurrence is in cell 32 but rounds exactly to cell 33.
    # Second has no exact cell lookup but a reviewed existing G target.
    # Third remains genuinely missing.
    M=encode_material_occurrences_v1(
        np.array([[.0156249,0,0],[.04,0,0],[.05,0,0]],np.float32),
        np.empty((0,3),np.int64)).material
    coords=np.array([[0,33,32,32],[0,32,32,32]],np.int32)
    feats=np.arange(64,dtype=np.float32).reshape(2,32)
    b=packet(coords,feats)
    receipt=dict(actor='synthetic',resolution=1024,latent_resolution=64,
       status='COMPLETE_SOURCE_G_QUALIFICATION_DIAGNOSTIC',optimizer_steps=0,
       training_admission=False,production_admission=False,teacher_admission=False,
       artifacts={'G_FLOAT.npz':{'sha256':h(b),'bytes':len(b)}},
       stages={k:{'status':'PASS'} for k in ('SOURCE_OVOXEL','DIRECT_OVOXEL_DECODE',
                    'STRICT_SOURCE_VAE_RESTORE','SOURCE_FLOAT_VAE_CACHE_FREE')},
       source_npz_sha256='a'*64,
       checkpoint_pins={'encoder':'b'*64,'decoder':'c'*64,'decoder_resolution':1024})
    rr=json.dumps(receipt).encode()
    pins=SourceGArtifactPins('synthetic',h(b),h(rr),'a'*64,'b'*64,'c'*64)
    kw=dict(g_packet_bytes=b,source_receipt_bytes=rr,pins=pins,
            source_cell_keys=i([K(32),K(33)]),
            source_material_cell_index=i([0,1,-1]),
            reviewed_override_index=i([1]),reviewed_override_cell=i([K(33)]))
    return M,kw,coords,feats,receipt


def replace_receipt(kw,receipt):
    rr=json.dumps(receipt).encode()
    kw['source_receipt_bytes']=rr
    kw['pins']=replace(kw['pins'],source_receipt_sha256=h(rr))


def replace_packet(kw,receipt,coords,features):
    b=packet(coords,features);kw['g_packet_bytes']=b
    kw['pins']=replace(kw['pins'],g_packet_sha256=h(b))
    receipt['artifacts']['G_FLOAT.npz']={'sha256':h(b),'bytes':len(b)}
    replace_receipt(kw,receipt)


def test_exact_native_tokens_authoritative_m_cell_and_reviewed_patch():
    M,kw,c,f,r=fixture()
    assert M.coordinates.cell[0,0]==32 and M.coordinates.decode()[0,0]==.015625
    q=materialize_source_g_linkage_v1(M,**kw)
    np.testing.assert_array_equal(q.address.original_link,[1,-1,-1])
    np.testing.assert_array_equal(q.address.effective_link,[1,0,-1])
    np.testing.assert_array_equal(q.address.exact_mask,[True,False,False])
    np.testing.assert_array_equal(q.address.patch_mask,[False,True,False])
    np.testing.assert_array_equal(q.address.missing_mask,[False,False,True])
    np.testing.assert_array_equal(q.native_coords,c)
    np.testing.assert_array_equal(q.native_features,f)
    assert q.native_coords.dtype==np.int32 and q.native_features.dtype==np.float32
    assert q.original_packet_bytes==kw['g_packet_bytes']
    assert q.original_receipt_bytes==kw['source_receipt_bytes']
    p=q.patch_npz_arrays()
    assert p['index'].dtype==np.uint32 and p['G_cell'].dtype==np.int32
    assert q.diagnostics.exact_links==q.diagnostics.independently_reviewed_patches==q.diagnostics.missing_links==1
    assert q.diagnostics.material_occurrences==3 and q.diagnostics.source_tokens==2


def test_native_row_order_remains_intact_when_key_table_permuted():
    M,kw,c,f,r=fixture();a=materialize_source_g_linkage_v1(M,**kw)
    kw['source_cell_keys']=kw['source_cell_keys'][::-1]
    kw['source_material_cell_index']=i([1,0,-1])
    q=materialize_source_g_linkage_v1(M,**kw)
    np.testing.assert_array_equal(a.native_coords,q.native_coords)
    np.testing.assert_array_equal(a.native_features,q.native_features)
    np.testing.assert_array_equal(a.address.effective_link,q.address.effective_link)


def test_immutable_source_tokens_and_link_masks():
    M,kw,c,f,r=fixture();q=materialize_source_g_linkage_v1(M,**kw)
    for a in [q.native_coords,q.native_features,q.address.original_link,
              q.address.effective_link,q.address.exact_mask,q.address.patch_mask,
              q.address.missing_mask,*q.patch_npz_arrays().values()]:
        with pytest.raises(ValueError):a.setflags(write=True)
    kw['source_material_cell_index'][:]=0
    np.testing.assert_array_equal(q.address.effective_link,[1,0,-1])


@pytest.mark.parametrize('field',['g_packet_bytes','source_receipt_bytes'])
def test_bytes_pin_tamper(field):
    M,kw,c,f,r=fixture();kw[field]+=b' '
    with pytest.raises(ValueError,match='(G_PACKET|RECEIPT)_PIN'):
        materialize_source_g_linkage_v1(M,**kw)


@pytest.mark.parametrize('field,value',[
    ('actor','other'),('resolution',512),('resolution',1024.),('latent_resolution',32),
    ('optimizer_steps',1),('optimizer_steps',False),('training_admission',True),
    ('production_admission',True),('teacher_admission',True),('status','STARTED'),
])
def test_source_qualification_mismatch_rejected(field,value):
    M,kw,c,f,r=fixture();r[field]=value;replace_receipt(kw,r)
    with pytest.raises(ValueError,match='SOURCE_QUALIFICATION'):
        materialize_source_g_linkage_v1(M,**kw)


def test_source_scope_and_checkpoint_pin_hold():
    M,kw,c,f,r=fixture();r['source_npz_sha256']='d'*64;replace_receipt(kw,r)
    with pytest.raises(ValueError,match='G_SOURCE_SCOPE'):
        materialize_source_g_linkage_v1(M,**kw)
    M,kw,c,f,r=fixture();r['checkpoint_pins']['encoder']='d'*64;replace_receipt(kw,r)
    with pytest.raises(ValueError,match='CHECKPOINT_PINS'):
        materialize_source_g_linkage_v1(M,**kw)


def test_source_stage_and_artifact_binding_hold():
    M,kw,c,f,r=fixture();r['stages']['SOURCE_FLOAT_VAE_CACHE_FREE']['status']='FAIL';replace_receipt(kw,r)
    with pytest.raises(ValueError,match='SOURCE_STAGE_HOLD'):
        materialize_source_g_linkage_v1(M,**kw)
    M,kw,c,f,r=fixture();r['artifacts']['G_FLOAT.npz']['bytes']+=1;replace_receipt(kw,r)
    with pytest.raises(ValueError,match='RECEIPT_G_PACKET_BINDING'):
        materialize_source_g_linkage_v1(M,**kw)


def test_strict_json_rejects_duplicate_and_nonfinite():
    M,kw,c,f,r=fixture()
    rr=b'{"actor":"same",'+kw['source_receipt_bytes'][1:]
    kw['source_receipt_bytes']=rr;kw['pins']=replace(kw['pins'],source_receipt_sha256=h(rr))
    with pytest.raises(ValueError,match='RECEIPT_DUPLICATE_KEY'):
        materialize_source_g_linkage_v1(M,**kw)
    M,kw,c,f,r=fixture();r['metrics']={'err':float('nan')};replace_receipt(kw,r)
    with pytest.raises(ValueError,match='RECEIPT_NONFINITE'):
        materialize_source_g_linkage_v1(M,**kw)


@pytest.mark.parametrize('bad',[i([K(32),K(32)]),i([K(32),K(31)]),i([K(32)]),
                                  np.array([K(32),2**64-1],np.uint64),
                                  np.array([K(32),K(33)],np.float64)])
def test_source_key_set_mismatch_rejected(bad):
    M,kw,c,f,r=fixture();kw['source_cell_keys']=bad
    with pytest.raises(ValueError,match='SOURCE_G_KEY_SET'):
        materialize_source_g_linkage_v1(M,**kw)


@pytest.mark.parametrize('bad',[i([0,1,-2]),i([0,2,-1]),i([0,1]),np.array([0,1,2**64-1],np.uint64)])
def test_source_link_index_invalid_rejected(bad):
    M,kw,c,f,r=fixture();kw['source_material_cell_index']=bad
    with pytest.raises(ValueError,match='SOURCE_M_LINK_INDEX'):
        materialize_source_g_linkage_v1(M,**kw)


@pytest.mark.parametrize('index,cell',[(i([]),i([])),(i([1]),i([K(32)])),
                                     (i([0,1]),i([K(32),K(33)])),
                                     (i([1,1]),i([K(33),K(33)])),
                                     (i([1]),i([64**3]))])
def test_unreviewed_or_extra_overrides_rejected(index,cell):
    M,kw,c,f,r=fixture();kw['reviewed_override_index']=index;kw['reviewed_override_cell']=cell
    with pytest.raises(ValueError,match='UNREVIEWED_OVERRIDE'):
        materialize_source_g_linkage_v1(M,**kw)


def test_negative_override_not_supported_never_fakes_target():
    M,kw,c,f,r=fixture();kw['source_material_cell_index']=i([-1,1,-1])
    with pytest.raises(ValueError,match='NEGATIVE_OVERRIDE_UNSUPPORTED'):
        materialize_source_g_linkage_v1(M,**kw)


@pytest.mark.parametrize('kind',['batch','range','duplicate','dtype','feature_shape','feature_dtype','nonfinite'])
def test_bad_native_token_arrays_rejected_even_when_hashes_match(kind):
    M,kw,c,f,r=fixture()
    if kind=='batch':c[0,0]=1
    if kind=='range':c[0,1]=64
    if kind=='duplicate':c[0]=c[1]
    if kind=='dtype':c=c.astype(np.int64)
    if kind=='feature_shape':f=f[:,:31]
    if kind=='feature_dtype':f=f.astype(np.float64)
    if kind=='nonfinite':f[0,0]=float('nan')
    replace_packet(kw,r,c,f)
    with pytest.raises(ValueError,match='(NATIVE_COORDS|NATIVE_FEATURES|DUPLICATE_NATIVE_CELL)'):
        materialize_source_g_linkage_v1(M,**kw)
