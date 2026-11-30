"""Native base-color page bytes. Separate from the existing RSUVT/RSUVP ABI."""
import hashlib
import struct
import numpy as np

MAGIC = b'RSBCP001'
HEADER = struct.Struct('<8sIIIII')
DIGEST_KEYS = ('canonical_mesh_lineage_hash', 'parent_uv_page_sha256', 'scene_sha256', 'checkpoint_sha256')


def need(ok, reason):
    if not ok:
        raise ValueError('BASE_COLOR_NATIVE_' + reason)


def pack_page(rgb, mask, receipt):
    w, h = receipt['atlas_size']; n = receipt['face_count']; first = receipt['first_global_face_id']
    need(all(type(x) is int for x in (w,h,n,first)) and 1<=w<=2048 and 1<=h<=2048 and 1<=n<=4096 and 0<=first<=65536-n, 'DOMAIN')
    need(rgb.dtype==np.dtype('<u2') and rgb.shape==(h,w,3) and mask.dtype==np.uint8 and mask.shape==(h,w) and np.all(mask<=1) and not rgb[mask==0].any(), 'PAYLOAD')
    need(receipt['color_encoding']=='LINEAR_RGB_UNORM16' and receipt['texel_count']==int(mask.sum()) and all(receipt[k] is False for k in ('source_rgb_authority','opacity_authority','trained_quality_qualified','runtime_parity_qualified')), 'AUTHORITY')
    raw_rgb=rgb.tobytes(order='C'); raw_mask=mask.tobytes(order='C')
    need(hashlib.sha256(raw_rgb).hexdigest()==receipt['rgb_sha256'] and hashlib.sha256(raw_mask).hexdigest()==receipt['mask_sha256'], 'ARRAY_HASH')
    digests=[]
    for k in DIGEST_KEYS:
        x=receipt[k]; need(isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x), 'DIGEST'); digests.append(x.encode('ascii'))
    return HEADER.pack(MAGIC,1,w,h,n,first)+b''.join(digests)+raw_rgb+raw_mask


def encode_native_page(*, sidecar, parent_page, expected_scene_sha256, expected_checkpoint_sha256):
    from .rss_vnext_base_color_uv_bake_v1 import reopen_sidecar
    a,r=reopen_sidecar(sidecar,parent_page,expected_scene_sha256=expected_scene_sha256,expected_checkpoint_sha256=expected_checkpoint_sha256)
    blob=pack_page(a['base_color_linear_u16'],a['base_color_mask_u8'],r)
    return blob, dict(schema='BUSTED.BaseColorNativePage.v1',native_sha256=hashlib.sha256(blob).hexdigest(),sidecar_sha256=hashlib.sha256(sidecar).hexdigest(),**{k:r[k] for k in DIGEST_KEYS},first_global_face_id=r['first_global_face_id'],face_count=r['face_count'],native_bytes=len(blob),runtime_parity_qualified=False)
