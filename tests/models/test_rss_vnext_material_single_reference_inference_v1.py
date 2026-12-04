from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import pytest
import torch

import models.rss_vnext.material_single_reference_inference_v1 as owner
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBReferenceV1
from models.rss_vnext.trellis2_shape_runtime_v1 import TrellisShapeRuntimeV1
from models.rss_vnext.trellis2_shape_producer_v1 import TrellisShapeRequestV1


def test_single_reference_dispatch_calls_existing_owners(monkeypatch):
    # This is a routing test, not trained-model or CUDA evidence.
    original=torch.zeros(1,4,16,16);original[:,0]=.2;original[:,3]=1
    canonical=original.clone();canonical[:,3,:4]=0
    source_pin=tensor_pin_v1(original)
    seen=[]
    b=NativeStageBReferenceV1(SimpleNamespace(_execution_device="cpu"),(),"a"*64)
    t=TrellisShapeRuntimeV1(None,Path("."),"c"*64)
    req=TrellisShapeRequestV1("c"*64,"a"*64,torch.eye(4),"512",1,100,100,100)
    cam=torch.zeros(1,6,13)
    def sample(self,rgb,*,generator):
        seen.append("B")
        assert torch.equal(rgb,canonical[:,:3]*canonical[:,3:4]+(1-canonical[:,3:4]))
        return tuple((torch.full((1,6,3,16,16),.5),torch.zeros(1,6,3,16,16)) for _ in range(3))
    monkeypatch.setattr(NativeStageBReferenceV1,"sample_reference",sample)
    p=SimpleNamespace(source_rgba_sha256=source_pin,binding_fields=lambda:{"proposal":"x"})
    def produce(self,**kw):
        seen.append("TRELLIS")
        assert torch.equal(kw["original_rgba"],original)
        assert torch.equal(kw["predicted_canonical_rgba"],canonical)
        return SimpleNamespace(proposal=p,execution_fields=dict(
            canonical_rgba_sha256=tensor_pin_v1(canonical),canonical_generator_sha256="a"*64,
            upstream_execution_qualified=False,proposal_binding=p.binding_fields()))
    monkeypatch.setattr(TrellisShapeRuntimeV1,"produce",produce)
    def encode(x,c,**kw):
        seen.append("H")
        assert c is None and x.shape==(1,1,4,16,16)
        assert kw["generated_rgba"].shape==(1,6,4,16,16)
        return SimpleNamespace(observed_rgba=x,camera_features=None,scene_triplanes=torch.zeros(1))
    xyz=torch.zeros(3,3);hard=torch.ones(1,3,1)
    def bootstrap(state,proposal,**kw):
        seen.append("FLOW_AXISMIRA")
        assert proposal is p and "joint_count" not in kw
        return dict(condition_memory=torch.zeros(1),mechanics={"hard":hard},
            reference_view=SimpleNamespace(xyz=xyz[None]),bind_relation=SimpleNamespace(xyz=xyz),
            bind_faces=torch.tensor([[0,1,2]]))
    def observation(*args,**kw):
        seen.append("POSE")
        return SimpleNamespace(xyz=xyz,matrices=torch.eye(4)[None])
    monkeypatch.setattr(owner,"predict_v8_observation_pose_v1",observation)
    monkeypatch.setattr(owner,"replay_v8_observation_pose_v1",lambda *args:xyz)
    m=SimpleNamespace(training=False,cfg=SimpleNamespace(material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"),
        tessa=SimpleNamespace(material_domain=SimpleNamespace(record_codec=SimpleNamespace(
            policy=SimpleNamespace(coordinate_space="ANATOMICAL_REFERENCE_V1")))),
        encode_generated_multiview=encode,propose_record_bind_mechanics_v1=bootstrap)
    kw=dict(original_rgba=original,predicted_canonical_rgba=canonical,
        stage_a_checkpoint_sha256="a"*64,stage_b_checkpoint_sha256="b"*64,
        canonicalization_policy_sha256="d"*64,source_binding_sha256="e"*64,
        stage_b=b,virtual_cameras=cam,camera_frame_evidence_sha256="f"*64,
        trellis_runtime=t,trellis_request=req,budget=owner.SingleReferenceRecordBudgetV1(1,2,3,20,8,100,.01,.01),
        executable_constraint_operators=())
    out=owner.propose_single_reference_record_v1(m,**kw)
    assert seen==["B","H","TRELLIS","FLOW_AXISMIRA","POSE"]
    assert out["receipt"]["original_observation_count"]==1
    assert out["receipt"]["final_edit_selected"] is False
    assert out["mesh_candidate"] is None and not out["receipt"]["compiler_admission"]
    with pytest.raises(ValueError,match="ORIGINAL_RGBA_DOMAIN"):
        owner.propose_single_reference_record_v1(m,**{**kw,"original_rgba":original[:,None].expand(-1,2,-1,-1,-1)})
    with pytest.raises(ValueError,match="CANONICAL_ALPHA_HOLD"):
        owner.propose_single_reference_record_v1(m,**{**kw,"predicted_canonical_rgba":original})
    with pytest.raises(ValueError,match="RUNTIME_BINDING"):
        owner.propose_single_reference_record_v1(m,**{**kw,"trellis_request":replace(req,canonical_generator_sha256="9"*64)})
