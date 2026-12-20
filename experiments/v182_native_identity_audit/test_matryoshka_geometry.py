import numpy as np
from pathlib import Path
import importlib.util
_spec=importlib.util.spec_from_file_location('matryoshka_geometry',Path(__file__).with_name('matryoshka_geometry.py'))
_mod=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
geometry_features,audit_geometry,sample_pairs,components=(_mod.geometry_features,_mod.audit_geometry,_mod.sample_pairs,_mod.components)
def test_geometry_only_invariance_and_collision():
    # Two interleaved disconnected strips in one coarse cell, known by faces only.
    x=np.array([[.1,.1,.1],[.2,.1,.1],[.3,.2,.1],[.1,.1,.2],[.2,.1,.2],[.3,.2,.2],
                [.6,.1,.1],[.7,.1,.1],[.7,.2,.1],[.9,.1,.1]])
    f=np.array([[0,1,2],[3,4,5],[6,7,8]])
    g=geometry_features(x,np.zeros(3),1.)
    assert g['C'].shape[1]==156
    assert g['fine_id'][0]==g['fine_id'][3]
    assert g['C'][g['fine_id'][0]].tolist()==g['C'][g['fine_id'][3]].tolist()
    perm=np.array([7,9,2,3,1,0,6,8,5,4])
    gp=geometry_features(x[perm],np.zeros(3),1.)
    for k in ('A','B','I','C'): np.testing.assert_allclose(g[k],gp[k],rtol=1e-8,atol=1e-8)
    out=audit_geometry(x,f,np.arange(len(x)),np.arange(len(x))%2,np.ones(len(x)),np.zeros(3),1.,182)
    assert out['proxy']['local_sheet_proxy']['positive']>0
    assert out['proxy']['local_sheet_proxy']['positive_same_child']>0
    assert out['proxy']['local_sheet_proxy']['scores']['A_coarse']['positive_zero_distance_rate']==1
    assert len(sample_pairs(np.arange(10),182))==0
    empty=audit_geometry(np.array([[.1,.1,.1],[1.1,1.1,1.1]]),np.empty((0,3),int),np.arange(2),np.arange(2),np.ones(2),np.zeros(3),1.,182)
    assert empty['sample_pairs']==0
    print('V182-C synthetic invariance, collision, nonempty and no-pair controls pass')
