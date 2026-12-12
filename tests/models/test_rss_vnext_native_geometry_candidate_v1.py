"""Geometry-only candidate cannot masquerade as qualified semantic evidence."""
from dataclasses import replace
import pytest
import torch
from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceGeometryCandidateV1,NativeFaceLayerSamplesV1,validate_native_face_samples_v1)
from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1


def _case():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
    f=torch.tensor([[0,1,2],[1,3,2]])
    c=torch.tensor([0,0])
    ids=torch.tensor([0,1])
    b=torch.tensor([[.25,.25,.5],[.5,.25,.25]])
    g=NativeFaceGeometryCandidateV1(x,f,c,ids,b,"a"*64,"b"*64)
    l=NativeFaceLayerSamplesV1(x,f,torch.tensor([0,0]),c,ids,b,"a"*64,"c"*64)
    return g,l


def test_geometry_only_exact_targets_and_opt_in_pool():
    g,l=_case()
    x,c=g.replay_geometry_v1()
    old,_,old_c=l.replay()
    assert torch.equal(x,old) and torch.equal(c,old_c)
    assert g.receipt_sha256()!=l.receipt_sha256()
    assert not hasattr(g,"face_layer_ids") and not hasattr(g,"replay")
    for name in ("raw_edges","incidence_edges","incidence_faces","oriented_faces"):
        assert torch.equal(g.explicit_topology_targets_v1()[name],l.explicit_topology_targets_v1()[name])
    kwargs=dict(vertex_features=g.vertices,vertex_weights=torch.ones(4,1))
    with pytest.raises(ValueError,match="SOURCE_REQUIRED"):
        native_bone_surface_pool_v1(witness=g,**kwargs)
    a=native_bone_surface_pool_v1(witness=g,geometry_candidate=True,**kwargs)
    b=native_bone_surface_pool_v1(witness=l,**kwargs)
    assert all(torch.equal(a[k],b[k]) for k in a)
    with pytest.raises(ValueError,match="WITNESS_REQUIRED"):
        validate_native_face_samples_v1(g,source_xyz=x,source_layer_ids=c,
            source_component_ids=c,source_asset_sha256=g.source_asset_sha256,
            layer_namespace_sha256="c"*64,receipt={})


def test_geometry_only_rejects_invalid_addresses():
    g,_=_case()
    with pytest.raises(ValueError,match="COMPONENT_DRIFT"):
        replace(g,face_component_ids=torch.tensor([0,1])).replay_geometry_v1()
    with pytest.raises(ValueError,match="CANDIDATE_DOMAIN"):
        replace(g,sample_face_ids=torch.tensor([0,2])).replay_geometry_v1()
    with pytest.raises(ValueError,match="CANDIDATE_DOMAIN"):
        replace(g,sample_barycentric=torch.zeros_like(g.sample_barycentric)).replay_geometry_v1()
    with pytest.raises(ValueError,match="CANDIDATE_DOMAIN"):
        replace(g,source_candidate_sha256="bad").replay_geometry_v1()
