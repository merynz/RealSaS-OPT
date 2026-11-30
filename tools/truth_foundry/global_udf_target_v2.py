"""Global unsigned distance is the minimum over a complete selected face union.
No independent component label or count is required by the global UDF loss.
Incomplete source coverage cannot teach a global nearest-surface distance.
"""
import numpy as np

def reduce_global_udf_v2(distances,mask,*,complete_inventory):
    d=np.asarray(distances);m=np.asarray(mask)
    if complete_inventory is not True:
        raise ValueError("GLOBAL_UDF_COMPLETE_INVENTORY_REQUIRED")
    if d.ndim!=2 or not d.shape[0] or not d.shape[1] or d.shape!=m.shape or m.dtype!=np.bool_ or not np.isfinite(d[m]).all() or (d[m]<0).any():
        raise ValueError("GLOBAL_UDF_MEASURED_DOMAIN")
    valid=m.all(axis=0)
    out=np.zeros(d.shape[1],dtype=d.dtype)
    out[valid]=d[:,valid].min(axis=0)
    return out,valid
