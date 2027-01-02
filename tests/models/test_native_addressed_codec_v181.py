from copy import deepcopy
from types import SimpleNamespace
import torch
import pytest

from models.rss_vnext.material_record_structure_packet_v181 import (
    encode_native_structure_v181,decode_native_structure_v181)
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from models.rss_vnext.material_bind_relation_v1 import NativeMaterialBindRelationV1
from models.rss_vnext.native_addressed_codec_v181 import (
    save_native_addressed_packet_v181,read_native_addressed_packet_v181)
from models.rss_vnext.native_addressed_residual_v181 import (
    NativeResidualCodecV181,encode_residual_v181,decode_residual_v181,
    raw_to_local181)
from models.rss_vnext.experts.axis.native_latent_readout_v181 import (
    LatentParentRelationV155,LatentMechanicsResidualV156)


def test_native_directed_incidence_preserves_duplicate_cells_multiplicity_and_winding():
    cells=torch.tensor([[0,0,0],[0,0,0],[1,2,3]])
    counts=torch.tensor([2,2,2])
    faces=torch.tensor([[0,1,2],[0,1,2],[0,2,1],[1,3,5],[2,4,5]])
    wire=encode_native_structure_v181(cells,counts,faces)
    d=decode_native_structure_v181(wire,cells,slot_cap=32)
    assert torch.equal(d["faces"],faces) and torch.equal(d["record_count"],counts)
    bad=deepcopy(wire);raw=bad["v"]["raw"];bad["v"]["raw"]=bytes([raw[0]^1])+raw[1:]
    with pytest.raises(ValueError,match="INTEGRITY"):
        decode_native_structure_v181(bad,cells,slot_cap=32)
    with pytest.raises(ValueError,match="RECORD_COUNT_RANGE"):
        decode_native_structure_v181(wire,cells,slot_cap=1)
    with pytest.raises(ValueError):
        encode_native_structure_v181(torch.tensor([[0,0,0],[0,0,0],[64,0,0]]),counts,faces)


def test_axis_selected_readout_chunked_addresses_and_mechanics_gradients():
    z=torch.randn(37,11,requires_grad=True)
    relation=LatentParentRelationV155(11)
    mechanics=LatentMechanicsResidualV156(11)
    logits=relation(z);assert logits.shape==(37,38)
    finite=torch.isfinite(logits)
    assert not finite[:,:37].diagonal().any() and finite[:,-1].all()
    b,p,o=mechanics(z);assert (b.shape,p.shape,o.shape)==((37,15),(37,12),(3,))
    assert not b.any() and not p.any() and not o.any()
    (logits[finite].square().mean()+b.sum()+p.sum()+o.sum()).backward()
    assert relation.pair[-1].weight.grad is not None and mechanics.bind.weight.grad is not None


def _case():
    torch.manual_seed(181)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    rot=torch.tensor([1.,0.,0.,0.,1.,0.]).repeat(4,1)
    b=torch.cat((x,rot,torch.zeros(4,6)),1)
    p=dict(translation=torch.zeros(4,3),rotation6d=rot,logscale=torch.zeros(4,3),output_origin_offset=torch.zeros(3))
    w=torch.eye(4)
    # Explicit non-identity raw row order; decoded graph owns the mapping.
    order=(2,0,3,1)
    core=dict(bind_relation=NativeMaterialBindRelationV1(x,b),pose=p,parents=(-1,0,1,2),
        joint_xyz=x,material_order=order)
    base=dict(out=SimpleNamespace(xyz=x[None]),core=core,skin=w,
        report={"raw_parents":[2,3,-1,0]})
    codec=NativeResidualCodecV181(surface_mean=torch.zeros(3),surface_std=torch.ones(3),
        axis_mean=torch.zeros(21),axis_std=torch.ones(21),skin_mean=torch.zeros(3),skin_std=torch.ones(3),
        origin_mean=torch.zeros(3),origin_std=torch.ones(3)).eval()
    # Exercise nontrivial affine couplings, not merely identity defaults.
    with torch.no_grad():
        for m in (codec.surface,codec.axis,codec.mira):
            for l in m.layers:l[-1].bias.copy_(torch.linspace(-.2,.2,len(l[-1].bias)))
    target=dict(bind_xyz=x+.03,bind_parameters=b.clone(),
        pose={**p,"output_origin_offset":torch.tensor([.02,.01,-.01])},
        skin=torch.tensor([[1.,0.,0.,0.],[.2,.6,.2,0.],[.15,.25,.3,.3],[0.,0.,.2,.8]]))
    target["bind_parameters"][:,9:12]+=.01
    return base,codec,target


def test_residual_anchor_roundtrip_source_free_and_graph_hold(tmp_path):
    base,codec,target=_case()
    ext=encode_residual_v181(base,codec,target)
    r=decode_residual_v181(base,codec,ext)
    assert torch.allclose(r["skin"],target["skin"],atol=2e-6)
    assert torch.allclose(r["bind"].xyz,target["bind_xyz"],atol=2e-6)
    assert torch.allclose(r["bind"].parameters,target["bind_parameters"],atol=2e-6)
    assert torch.allclose(r["pose"]["output_origin_offset"],target["pose"]["output_origin_offset"],atol=2e-6)
    with pytest.raises(ValueError,match="AXIS_GRAPH_DRIFT"):
        decode_residual_v181(base,codec,{**ext,"graph_sha256":"0"*64})
    bad=ext["raw"].clone();bad[1,1]=bad[1,0]
    with pytest.raises(ValueError,match="RAW_SUPPORT_DUPLICATE"):
        raw_to_local181(bad,ext["count"],base)
    payload=dict(latent=CoupledMaterialRecordLatentsV1(
        MaterialRecordCodeV1(torch.tensor([[0,0,0]]),torch.zeros(1,8)),torch.zeros(1,4,11)),
        structure=encode_native_structure_v181(torch.tensor([[0,0,0]]),torch.tensor([4]),
          torch.tensor([[0,1,2],[0,2,3]])),token_ids=torch.zeros(4,4,dtype=torch.long),
        vertex_latent=torch.zeros(4,16),joint_latent=torch.zeros(4,16))
    path=tmp_path/"candidate.safetensors";pins={"test":"source-free-wire"}
    digest=save_native_addressed_packet_v181(path,payload,ext,pins=pins)
    loaded,extra=read_native_addressed_packet_v181(path,expected_sha256=digest,expected_pins=pins,device="cpu")
    assert torch.equal(extra["raw"],ext["raw"]) and torch.equal(extra["weight"],ext["weight"])
    assert torch.equal(loaded["latent"].surface.codes,payload["latent"].surface.codes)
    r2=decode_residual_v181(base,codec,extra)
    assert torch.equal(r["skin"],r2["skin"]) and torch.equal(r["xyz"],r2["xyz"])
    with pytest.raises(ValueError,match="DECODER_VERSION"):
        read_native_addressed_packet_v181(path,expected_sha256=digest,expected_pins={},device="cpu")
    with pytest.raises(ValueError,match="FILE_HASH"):
        read_native_addressed_packet_v181(path,expected_sha256="0"*64,expected_pins=pins,device="cpu")


def test_source_inventory_does_not_truncate_or_auto_qualify():
    from tools.truth_foundry.native_addressed_supervision_v181 import native_addressed_source_inventory_v181
    from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
    x=torch.tensor([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]])
    w=torch.ones(3,5)/5
    bound=dict(targets=dict(reference_xyz=x,bind_xyz=x,bind_parameters=torch.zeros(5,15),parents=(-1,0,0,0,0)),
        skin=w,channels=dict(role_known=torch.tensor([True,False,False,False,False]).numpy(),
        parent_control_arrays={},attachment_address_candidate={},source_world_trial_targets_transported=False),
        source_verified=dict(w=SimpleNamespace(faces=torch.tensor([[0,1,2]]))),binding_sha256="0"*64)
    cfg=SimpleNamespace(material_record_policy_v1=lambda:MaterialRecordPolicyV1((0.,0.,0.),.25,32,
        "ANATOMICAL_REFERENCE_V1"))
    original=w.clone()
    row=native_addressed_source_inventory_v181(cfg,bound)
    assert row["candidate_capacity_holds"]==["SUPPORT_GT_K4"]
    assert row["channels"]["body_role_unknown"]==4 and row["channels"]["parent_control_known"] is None
    assert row["source_rows_gt_k4"]==3 and torch.equal(bound["skin"],original)
    assert not row["teacher_admission"] and not row["training_admission"]


def test_mars_physical_lane_address_order_and_context_transport():
    from models.rss_vnext.mars_physical_target_lane_v1 import (
        physical_lane_from_targets_v1,materialize_physical_targets_v1,encode_physical_lane_v1)
    base,codec,target=_case()
    lane=physical_lane_from_targets_v1(base,target)
    restored=materialize_physical_targets_v1(base,lane)
    assert torch.allclose(restored["skin"],target["skin"],atol=1e-6)
    assert torch.allclose(restored["bind_parameters"],target["bind_parameters"],atol=1e-6)
    # Same discrete identity, new decoded AXIS base. Recondition from physical lane.
    new=deepcopy(base)
    new["core"]["pose"]["translation"]=base["core"]["pose"]["translation"]+.12
    new["core"]["bind_relation"]=NativeMaterialBindRelationV1(
        base["core"]["bind_relation"].xyz+.07,base["core"]["bind_relation"].parameters.clone())
    ext=encode_physical_lane_v1(new,codec,lane)
    d=decode_residual_v181(new,codec,ext)
    assert torch.allclose(d["bind"].xyz,target["bind_xyz"],atol=2e-6)
    assert torch.allclose(d["skin"],target["skin"],atol=2e-6)
    assert torch.allclose(d["pose"]["translation"],target["pose"]["translation"],atol=2e-6)
    bad={**lane,"support_raw":lane["support_raw"].clone()}
    bad["support_raw"][1,1]=bad["support_raw"][1,0]
    with pytest.raises(ValueError,match="RAW_DUPLICATE"):
        materialize_physical_targets_v1(base,bad)
    bad={**lane,"rotation6d":torch.zeros_like(lane["rotation6d"])}
    with pytest.raises(ValueError,match="ROTATION"):
        materialize_physical_targets_v1(base,bad)
    bad={**lane,"support_weight":lane["support_weight"]*.5}
    with pytest.raises(ValueError,match="SIMPLEX"):
        materialize_physical_targets_v1(base,bad)

def test_mars_explicit_raw_graph_lane_rejects_cycles_and_invalid_roots():
    from models.rss_vnext.mars_physical_target_lane_v1 import explicit_parent_logits_v1
    z=torch.randn(4,11)
    parents=(2,3,-1,0)
    p=explicit_parent_logits_v1(z,parents)
    assert tuple(p.argmax(-1).tolist())==(2,3,4,0)
    assert not torch.isfinite(p[:,:4].diagonal()).any()
    for bad in [(1,0,-1,2),(-1,-1,0,2),(True,3,-1,0),(2,9,-1,0)]:
        with pytest.raises(ValueError,match="GRAPH"):
            explicit_parent_logits_v1(z,bad)
    assert explicit_parent_logits_v1(z,(-1,-1,0,2),allow_forest=True).shape==(4,5)
