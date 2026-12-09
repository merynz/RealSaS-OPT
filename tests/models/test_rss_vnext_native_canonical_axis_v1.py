import pytest
import torch
from models.rss_vnext.material_canonical_frame_v1 import (
    CanonicalGridAdapterV1, canonical_axis_bins_v1, canonical_axis_unbins_v1,
    canonical_axis_local_bins_v1, canonical_axis_local_unbins_v1,
)
from models.rss_vnext.native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
from models.axis.rig_program_model_v6 import AXISSequenceV6, AXISRigProgramConfigV6, RigProgramEventV6, RigTokenKindV6 as K
from models.axis.rig_program_decode_v6 import _world_point, _local_vector


def test_anchor_is_vector_not_world_point():
    a=CanonicalGridAdapterV1(torch.tensor([4.,-2.,1.],dtype=torch.double),10.,.8)
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    kw=dict(coord_min=cfg.coord_min,coord_max=cfg.coord_max,coord_bins=cfg.coord_bins)
    offset=torch.tensor([[1.,0.,0.]],dtype=torch.double)
    p=canonical_axis_bins_v1(a.center[None]+offset,a,**kw)
    v=canonical_axis_local_bins_v1(offset,a,**kw)
    wp=canonical_axis_unbins_v1(p,a,**kw)
    av=canonical_axis_local_unbins_v1(v,a,**kw)
    torch.testing.assert_close(wp-av,a.center[None])
    scale=1./a.factor
    torch.testing.assert_close(torch.tensor(_world_point(cfg,p[0],center=a.center,scale=scale),dtype=torch.double),wp[0])
    torch.testing.assert_close(torch.tensor(_local_vector(cfg,v[0],scale=scale),dtype=torch.double),av[0])
    with pytest.raises(ValueError,match="OUT_OF_SUPPORT"):
        canonical_axis_local_bins_v1(offset*100,a,**kw)


def test_derive_preserves_structure_and_frame_owner_order():
    a=CanonicalGridAdapterV1(torch.tensor([4.,-2.,1.],dtype=torch.double),10.,.8)
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    events=[RigProgramEventV6(K.BOS),RigProgramEventV6(K.JOINT,pointer_a=-1),
            RigProgramEventV6(K.JOINT,pointer_a=0),RigProgramEventV6(K.FRAMES_START),
            RigProgramEventV6(K.FRAME,pointer_a=1),RigProgramEventV6(K.FRAME,pointer_a=0),
            RigProgramEventV6(K.CONTROLS_START),RigProgramEventV6(K.CONTROL,pointer_a=-1,aux_type_id=0),
            RigProgramEventV6(K.CONTROL_TARGET,pointer_a=1),RigProgramEventV6(K.ANCHORS_START),
            RigProgramEventV6(K.ANCHOR,pointer_a=1,anchor_parent_kind=0),RigProgramEventV6(K.EOS)]
    s=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    joints=a.center[None]+torch.tensor([[0.,0.,0.],[1.,0.,0.]])
    frames=torch.tensor([[1.,0.,0.,0.,1.,0.],[0.,1.,0.,-1.,0.,0.]])
    p=NativeCanonicalAXISPayloadV1(a,joints[1:],torch.tensor([[2.,0.,0.]]),torch.empty(0,4))
    out=p._derive(s,cfg,joints,frames)
    for k in ("kind_ids","pointer_a","pointer_b","pointer_c","dof_masks","anchor_parent_kind","attention_mask"):
        assert torch.equal(getattr(out,k),getattr(s,k))
    assert torch.equal(out.frame_6d[0,4],frames[1])
    assert torch.equal(out.frame_6d[0,5],frames[0])
    assert torch.equal(out.coord_indices[0,2],out.coord_indices[0,7])
    assert not torch.equal(out.coord_indices[0,10],out.coord_indices[0,7])
    assert bool((s.coord_indices==-1).all())


def test_structural_mechanics_scope_is_not_an_absence_or_dof_review():
    from dataclasses import replace
    from models.rss_vnext.native_canonical_axis_v1 import (
        STRUCTURAL_MECHANICS_SCOPE, STRUCTURAL_UNKNOWN_FLAGS,
        require_canonical_axis_mechanics_scope_v8)
    from tests.models.test_rss_vnext_native_canonical_record_geometry_v1 import fixture
    w,s,g,authority=fixture()
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    a=CanonicalGridAdapterV1(torch.tensor([2.5,.5,0.],dtype=torch.double),1.,.95)
    E=RigProgramEventV6
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,pointer_a=-1,pointer_b=0),
        E(K.FRAMES_START),E(K.FRAME,pointer_a=0),E(K.CONTROLS_START),E(K.CHAINS_START),
        E(K.CONSTRAINTS_START),E(K.ANCHORS_START),E(K.SKIN_START),
        E(K.SKIN_CODE,skin_code_id=0),E(K.EOS)],device=torch.device("cpu"))
    legacy=NativeCanonicalAXISPayloadV1(a,torch.empty(0,3),torch.empty(0,3),torch.empty(0,4))
    p=replace(legacy,source_mechanics_scope=STRUCTURAL_MECHANICS_SCOPE)
    kwargs=dict(manifest=authority["manifest"],source_key=authority["source_key"])
    full=legacy.receipt_fields(seq,cfg,g,w,s,**kwargs)
    fields=p.receipt_fields(seq,cfg,g,w,s,**kwargs)
    assert "source_mechanics_scope" not in full
    assert fields["source_mechanics_scope"]==STRUCTURAL_MECHANICS_SCOPE
    assert fields["reference_joint_frames_and_order_qualified"] is True
    material=dict(source_mechanics_scope=STRUCTURAL_MECHANICS_SCOPE)
    registry=dict(authority["registry"],**{"fixture:native_canonical_axis":fields,
                                            "fixture:material_codec":material})
    derived=p.admit(seq,cfg,g,w,s,registry=registry,**kwargs)
    assert torch.equal(derived.pointer_a,seq.pointer_a)
    for flag in STRUCTURAL_UNKNOWN_FLAGS:
        with pytest.raises(ValueError,match="UNKNOWN_MECHANICS_CLAIM"):
            require_canonical_axis_mechanics_scope_v8(dict(material,**{flag:True}),fields)
    with pytest.raises(ValueError,match="MECHANICS_SCOPE_DRIFT"):
        p.admit(seq,cfg,g,w,s,registry=dict(registry,**{"fixture:material_codec":{}}),**kwargs)
    with pytest.raises(ValueError,match="RECEIPT_HOLD"):
        legacy.admit(seq,cfg,g,w,s,registry=registry,**kwargs)
    with pytest.raises(ValueError,match="MECHANICS_SCOPE_DRIFT"):
        require_canonical_axis_mechanics_scope_v8(material,full)
    seq.dof_masks[0,3,0]=1
    with pytest.raises(ValueError,match="STRUCTURAL_FOREIGN_MECHANICS"):
        p.receipt_fields(seq,cfg,g,w,s,**kwargs)
