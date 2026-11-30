from __future__ import annotations

"""Candidate AXIS coordinate vocabulary with an unchanged central lattice.

This is an explicit new ABI, not a reinterpretation of V6 token IDs.
It is not selected by production config until all encoders/decoders, losses,
checkpoint identity and real rig error budgets have been migrated.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np

SCHEMA="RSSvNext.AXIS.CoreTailCoordinateLattice.v1"

@dataclass(frozen=True)
class RigCoordinateLatticeV1:
    core_bins:int=256
    tail_bins:int=384
    extent:float=256.

    def __post_init__(self):
        if (type(self.core_bins) is not int or self.core_bins<2 or
            type(self.tail_bins) is not int or self.tail_bins<1 or
            not math.isfinite(self.extent) or self.extent<=1):
            raise ValueError("AXIS_LATTICE_POLICY")
        grid=self.grid()
        if not np.isfinite(grid).all() or not (np.diff(grid)>0).all():
            raise ValueError("AXIS_LATTICE_GRID")

    @property
    def bins(self):
        return self.core_bins+2*self.tail_bins

    def grid(self):
        # The offset preserves legacy token IDs relative to the core. The
        # core points are exactly the legacy linear centers, not re-scaled.
        core=np.linspace(-1.,1.,self.core_bins,dtype=np.float64)
        tail=np.exp(np.arange(1,self.tail_bins+1,dtype=np.float64)
                    *(math.log(self.extent)/self.tail_bins))
        tail[-1]=self.extent
        return np.concatenate((-tail[::-1],core,tail))

    def identity(self):
        payload=dict(schema=SCHEMA,core_bins=self.core_bins,tail_bins=self.tail_bins,
                     extent=self.extent,grid_float64_sha256=sha256(self.grid().astype("<f8").tobytes()).hexdigest())
        return sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    def encode(self,xyz):
        x=np.asarray(xyz,dtype=np.float64)
        if not np.isfinite(x).all() or (np.abs(x)>self.extent).any():
            raise ValueError("AXIS_LATTICE_COORDINATE_HOLD")
        grid=self.grid()
        right=np.searchsorted(grid,x,side="left")
        # The finite input domain above is checked; these clips are array
        # lookup bounds, never coordinate clipping.
        right=np.minimum(right,len(grid)-1)
        left=np.maximum(right-1,0)
        return np.where(x-grid[left]<=grid[right]-x,left,right).astype(np.int64)

    def decode(self,indices):
        i=np.asarray(indices)
        if i.dtype.kind not in "iu" or (i<0).any() or (i>=self.bins).any():
            raise ValueError("AXIS_LATTICE_TOKEN_HOLD")
        return self.grid()[i]

    def torch_grid(self,*,device,dtype):
        import torch
        if dtype not in (torch.float32,torch.float64):
            raise ValueError("AXIS_LATTICE_METRIC_PRECISION")
        return torch.as_tensor(self.grid(),device=device,dtype=dtype)

    def measure(self,xyz):
        x=np.asarray(xyz,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all():
            raise ValueError("AXIS_LATTICE_PIVOT_DOMAIN")
        inside=(np.abs(x)<=self.extent).all(1)
        core=(np.abs(x)<=1.).all(1)
        out=dict(schema=SCHEMA,coordinate_abi_sha256=self.identity(),bins=self.bins,
                 core_bins=self.core_bins,tail_bins=self.tail_bins,extent=self.extent,
                 joints=len(x),core_joints=int(core.sum()),tail_joints=int((inside&~core).sum()),
                 outside_joints=int((~inside).sum()),core_max_abs_error=None,tail_max_abs_error=None,
                 max_joint_l2_error=None,metric_qualification=False)
        if inside.any():
            errors=self.decode(self.encode(x[inside]))-x[inside]
            out["max_joint_l2_error"]=float(np.linalg.norm(errors,axis=1).max())
            for name,mask in (("core",core[inside]),("tail",~core[inside])):
                if mask.any():
                    out[name+"_max_abs_error"]=float(np.abs(errors[mask]).max())
        return out
