"""Independent PNG8 LOD0 glTF parameter sampler, not shader/render parity."""
from __future__ import annotations
import numpy as np

BASE_COLOR_ONLY_EXTENSIONS = frozenset(('KHR_materials_unlit','KHR_materials_clearcoat','KHR_materials_specular'))


def need(ok, code):
    if not ok:
        raise ValueError('FACTORY_APPEARANCE_INDEPENDENT_'+code)


def decode_png8(raw):
    import cv2
    need(raw[:8] == b'\x89PNG\r\n\x1a\n', 'PNG_ONLY_HOLD')
    need(len(raw)>=33 and raw[12:16]==b'IHDR' and raw[24]==8 and raw[25] in (2,6), 'PNG8_RGB_RGBA_ONLY_HOLD')
    w,h=int.from_bytes(raw[16:20],'big'),int.from_bytes(raw[20:24],'big')
    need(0<w and 0<h and w*h<=32_000_000, 'PIXEL_BUDGET_HOLD')
    im=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
    need(im is not None and im.dtype==np.uint8 and im.shape[:2]==(h,w) and im.ndim==3 and im.shape[2] in (3,4), 'DECODE_HOLD')
    if im.shape[2]==3:
        return np.concatenate((im[:,:,::-1],np.full((h,w,1),255,dtype=np.uint8)),axis=2)
    return im[:,:,[2,1,0,3]]


def sample_rgba8(image, uv, *, wrap_s=10497, wrap_t=10497, mag=9729):
    """Separate table-based sRGB decoding, four-tap gather, explicit wrap."""
    im=np.asarray(image); uv=np.asarray(uv,dtype=np.float64)
    need(im.ndim==3 and im.shape[2]==4 and im.dtype==np.uint8 and min(im.shape[:2])>0,'IMAGE_DOMAIN')
    need(uv.ndim==2 and uv.shape[1]==2 and np.isfinite(uv).all() and np.max(abs(uv),initial=0)<=1e6,'UV_DOMAIN')
    need(mag in (9728,9729) and wrap_s in (33071,10497,33648) and wrap_t in (33071,10497,33648),'SAMPLER_DOMAIN')
    h,w=im.shape[:2]; pos=uv*np.array([w,h]); lookup=np.arange(256,dtype=np.float64)/255
    rgb=np.array([x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in lookup])
    def wrap(v,extent,mode):
        if mode==33071:return np.minimum(np.maximum(v,0),extent-1)
        q=np.floor_divide(v,extent); r=v-q*extent
        if mode==10497:return r
        return np.where(q%2==0,r,extent-1-r)
    def gather(ix,iy):
        rgba=im[wrap(iy,h,wrap_t),wrap(ix,w,wrap_s)]
        return np.column_stack((rgb[rgba[:,:3]],lookup[rgba[:,3]]))
    if mag==9728:
        ij=np.floor(pos).astype(np.int64)
        return gather(ij[:,0],ij[:,1])
    pos-=.5; ij=np.floor(pos).astype(np.int64); frac=pos-ij
    x,y=ij.T; t,s=frac.T
    top=gather(x,y)*(1-t[:,None])+gather(x+1,y)*t[:,None]
    bottom=gather(x,y+1)*(1-t[:,None])+gather(x+1,y+1)*t[:,None]
    return top*(1-s[:,None])+bottom*s[:,None]


def parameter_rgba(image, uv, *, factor, alpha_mode, alpha_cutoff=.5, wrap_s=10497, wrap_t=10497, mag=9729):
    factor=np.asarray(factor,dtype=np.float64)
    need(factor.shape==(4,) and np.isfinite(factor).all() and np.all((0<=factor)&(factor<=1)),'FACTOR_DOMAIN')
    need(alpha_mode in ('OPAQUE','MASK','BLEND') and np.isfinite(alpha_cutoff) and alpha_cutoff>=0,'ALPHA_DOMAIN')
    value=sample_rgba8(image,uv,wrap_s=wrap_s,wrap_t=wrap_t,mag=mag)*factor
    rgb=value[:,:3]; low=rgb<=.0031308; rgb[low]*=12.92; rgb[~low]=1.055*rgb[~low]**(1/2.4)-.055
    if alpha_mode=='OPAQUE':value[:,3]=1
    elif alpha_mode=='MASK':value[:,3]=value[:,3]>=alpha_cutoff
    return np.clip(value,0,1)
