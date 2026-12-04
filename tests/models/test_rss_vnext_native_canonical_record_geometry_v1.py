import pytest
import torch
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1, SCALE_EDGES, calibrate_anatomical_frame_v1
from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from models.rss_vnext.material_domain_v1 import MaterialDomainV1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1


def fixture():
    p=CanonicalProfileV1.provisional_a()
    frame=calibrate_anatomical_frame_v1(p,p.xyz,torch.ones(19,dtype=torch.bool),
                                      torch.ones(len(SCALE_EDGES),dtype=torch.bool))
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    w=NativeFaceLayerSamplesV1(x,f,torch.tensor([0]),torch.tensor([0]),torch.tensor([0]),
                              torch.tensor([[.25,.25,.5]]),"a"*64,"b"*64)
    skin=torch.ones(3,1)
    posed=torch.eye(4)[None]
    posed[0,0,3]=2.
    g=NativeCanonicalRecordGeometryV1(frame,posed,torch.eye(4)[None],
                                      x+torch.tensor([2.,0.,0.]),"c"*64)
    fields=g.receipt_fields(w,skin,manifest="d"*64,source_key="fixture")
    auth=dict(manifest="d"*64,source_key="fixture",registry={"fixture:native_canonical_geometry":fields})
    return w,skin,g,auth


def test_canonical_pose_partition_preserves_bind_and_faces():
    w,s,g,a=fixture()
    y,j,fr=g.admit(w,s,**a)
    torch.testing.assert_close(y,w.vertices.double()+torch.tensor([2.,0.,0.]))
    torch.testing.assert_close(j,torch.tensor([[2.,0.,0.]],dtype=torch.double))
    assert torch.equal(fr,torch.tensor([[1.,0.,0.,0.,1.,0.]],dtype=torch.double))
    p=MaterialRecordPolicyV1((0.,0.,0.),.5,4,"ANATOMICAL_REFERENCE_V1")
    t=MaterialDomainV1.native_record_targets_v1(w,policy=p,canonical_xyz=y)
    assert int(t.record_cells[:,0].min())==4
    assert torch.equal(t.restore_faces(),w.faces)
    assert float(w.vertices[:,0].min())==0.
    with pytest.raises(ValueError,match="COORDINATE_AUTHORITY"):
        MaterialDomainV1.native_record_targets_v1(w,policy=p)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        g.admit(w,s,**dict(a,registry={}))


def test_bind_area_canonical_centroid_and_drift():
    from dataclasses import replace
    w,s,g,a=fixture()
    y,_,_=g.admit(w,s,**a)
    pool=native_bone_surface_pool_v1(witness=w,vertex_features=torch.ones(3,2),
                                    vertex_weights=s,centroid_xyz=y)
    torch.testing.assert_close(pool["total_area"],torch.tensor(.5,dtype=torch.double))
    torch.testing.assert_close(pool["centroid"],y.mean(0)[None])
    wrong=replace(g,observed_reference_xyz=g.observed_reference_xyz+1.)
    with pytest.raises(ValueError,match="INDEPENDENT_REPLAY"):
        wrong.evaluate(w,s)


def test_public_behavior_objective_does_not_suppress_grad(monkeypatch):
    from models.rss_vnext import native_material_training_v1 as training
    from models.rss_vnext.unified_character_model import RSSvNextUnifiedCharacterModel
    x=torch.tensor(2.,requires_grad=True)
    monkeypatch.setattr(training,"record_behavior_edit_objective_v1",
                        lambda *args,**kwargs: x.square())
    result=RSSvNextUnifiedCharacterModel.record_behavior_edit_objective_v1(None,None,None,None,None)
    result.backward()
    assert x.grad.item()==4.
