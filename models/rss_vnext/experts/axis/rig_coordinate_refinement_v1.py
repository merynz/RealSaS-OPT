"""Candidate lossless-address coarse/fine AXIS coordinate codec.
Not a model head, checkpoint migration or mechanical acceptance. Existing
coarse JOINT token identities remain unchanged. Refine wide nearest-center
cells only; the other core cells keep their exact V6 coordinates.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class RigCoordinateRefinementV1:
    grid: np.ndarray
    half_bins: int = 512

    def __post_init__(self):
        g=np.asarray(self.grid,dtype=np.float64)
        if (g.ndim!=1 or len(g)!=1024 or not np.isfinite(g).all()
            or not (np.diff(g)>0).all() or g[0]!=-256 or g[-1]!=256
            or not np.array_equal(g[384:640],np.linspace(-1.,1.,256))
            or type(self.half_bins) is not int or self.half_bins!=512):
            raise ValueError('AXIS_REFINEMENT_POLICY')
        g=g.copy();g.setflags(write=False);object.__setattr__(self,'grid',g)

    def widths(self,ids):
        i=np.asarray(ids)
        if i.dtype.kind not in 'iu' or (i<0).any() or (i>=len(self.grid)).any():
            raise ValueError('AXIS_REFINEMENT_COARSE_TOKEN')
        g=self.grid;c=g[i]
        lo=.5*(c-g[np.maximum(i-1,0)]);hi=.5*(g[np.minimum(i+1,len(g)-1)]-c)
        return c,lo,hi,np.maximum(lo,hi)>1./255.+1e-12

    def encode(self,xyz):
        x=np.asarray(xyz,np.float64)
        if not np.isfinite(x).all() or (np.abs(x)>256).any():
            raise ValueError('AXIS_REFINEMENT_DOMAIN')
        g=self.grid;r=np.minimum(np.searchsorted(g,x,side='left'),len(g)-1);l=np.maximum(r-1,0)
        coarse=np.where(x-g[l]<=g[r]-x,l,r).astype(np.int64)
        c,lo,hi,active=self.widths(coarse);d=x-c
        width=np.where(d<0,lo,hi)
        # End cells have a zero outward half: x cannot enter that side.
        z=np.divide(d,width,out=np.zeros_like(d),where=width>0)
        if (np.abs(z)>1+1e-10).any():raise ValueError('AXIS_REFINEMENT_CELL_DRIFT')
        fine=np.where(active,np.rint(z*self.half_bins),0).astype(np.int64)+self.half_bins
        return coarse,fine

    def decode(self,coarse,fine):
        c,lo,hi,active=self.widths(coarse);f=np.asarray(fine)
        if (f.shape!=c.shape or f.dtype.kind not in 'iu' or (f<0).any() or (f>2*self.half_bins).any()
            or (f[~active]!=self.half_bins).any()):raise ValueError('AXIS_REFINEMENT_FINE_TOKEN')
        d=(f.astype(np.float64)-self.half_bins)/self.half_bins
        if ((d<0)&(lo==0)).any() or ((d>0)&(hi==0)).any():raise ValueError('AXIS_REFINEMENT_EMPTY_HALF_CELL')
        return c+d*np.where(d<0,lo,hi)

    def conservative_radius(self,coarse):
        _,lo,hi,active=self.widths(coarse)
        half=np.maximum(lo,hi)
        # Ordinary core stays legacy nearest-center; refined cells use the
        # worst fine-cell radius across both unequal halves.
        return np.where(active,half/(2*self.half_bins),half)
