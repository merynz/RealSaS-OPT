from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from models.rss_vnext.embedded_mira_decoder_v1 import (
    encode_embedded_mira_decoder_v1,load_embedded_mira_decoder_v1,
)
from models.rss_vnext.model_config_archive_v1 import _digest
from models.rss_vnext.hierarchical_skin_field_v1 import axis_joint_group_ids_from_cas_events_v1

import pytest
import torch

from models.rss_vnext import (
    RSSvNextConfig,RSSvNextPatchEncoderForTests,RSSvNextUnifiedCharacterModel,
)
from models.rss_vnext.humanoid_reciprocal_skin_v1 import (
    axis_joint_rest_from_cas_events_v1,
)
from compiler.realsas_compiler_core.rss_vnext_discrete_skin_replay_v1 import (
    replay_rss_vnext_discrete_skin_candidate_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from models.axis.rig_program_model_v6 import RigTokenKindV6 as K, AXISSequenceV6, RigProgramEventV6
from models.rss_vnext.humanoid_reciprocal_skin_v1 import ExactGeodesicReplayWorkspaceV1


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(651)
    torch.set_num_threads(1)


def _fixture(policy="VERTEX_EDGE_V1",hierarchy="LOCAL_JOINT_V1",mode="DOT_PRODUCT_BASELINE"):
    cfg=replace(
        RSSvNextConfig.tiny_for_test(),
        skin_group_mixture_policy=("HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1"
            if hierarchy=="LOCAL_JOINT_V1" else "HUMANOID_RECIPROCAL_GEODESIC_V1"),
        surface_geodesic_policy=policy,
        skeleton_context_policy=hierarchy,
        skin_max_influences=2,
        skin_decoder_mode=mode,
    )
    net=RSSvNextUnifiedCharacterModel(
        cfg,vision_encoder=RSSvNextPatchEncoderForTests(
            cfg.iris.image_token_dim,
        )
    ).eval()
    net.requires_grad_(False)
    mesh_xyz=torch.tensor([
        [-.4,-.2,0.],[.4,-.2,0.],[.4,.4,0.],[-.4,.4,0.],
    ],dtype=torch.float32)
    faces=torch.tensor([[0,1,2],[0,2,3]],dtype=torch.long)
    feat=torch.randn(1,4,cfg.iris.local_feature_dim)
    normals=torch.tensor([[0.,0.,1.]]*4)[None]
    joint_h=torch.randn(1,2,cfg.control_hidden_dim)
    token_ids=torch.tensor([
        [[1]*cfg.skin_tokens_per_joint,
         [cfg.axis_config().skin_vocab_size-2]*cfg.skin_tokens_per_joint],
    ])
    events=[
        {"kind":int(K.JOINT),"coord_indices":(128,120,128),"pointer_a":-1},
        {"kind":int(K.JOINT),"coord_indices":(150,160,128),"pointer_a":0},
    ]+[
        {"kind":int(K.SKIN_CODE),"skin_code_id":int(x)}
        for x in token_ids.reshape(-1).tolist()
    ]
    geo_xyz,geo_parent=axis_joint_rest_from_cas_events_v1(
        events,cfg.axis_config(),
    )
    with torch.no_grad():
        hard=net.mira.decode_discrete_skin_v1(
            feat,mesh_xyz[None],joint_h,token_ids,
            vertex_normals=normals,
            joint_group_ids=torch.full((1,2),-1,dtype=torch.long),
            faces=faces,joint_xyz=geo_xyz[None],
            joint_parents=torch.tensor(geo_parent)[None],
        )[0]
    mesh={
        "local_features":feat[0].tolist(),
        "rest_xyz":mesh_xyz.tolist(),
        "normals_xyz":normals[0].tolist(),
        "faces":faces.tolist(),
    }
    dynamic={
        "vertices":mesh_xyz.tolist(),
        "weights":hard.tolist(),
        "displacement":torch.zeros(4,3).tolist(),
        "readiness_logits":torch.zeros(4,4).tolist(),
        "authority":"UNQUALIFIED_DYNAMIC_MESH_PROPOSAL",
        "discrete_skin_weights":hard.tolist(),
        "skin_joint_hidden_states":joint_h[0].tolist(),
        "soft_to_discrete_max_abs_difference":0.,
        "soft_to_discrete_mean_abs_difference":0.,
        "soft_to_discrete_parity_qualified":False,
    }
    return cfg,net,mesh,dynamic,events


@pytest.mark.parametrize("policy,hierarchy",[
    ("VERTEX_EDGE_V1","LOCAL_JOINT_V1"),
    ("TRIANGLE_STEINER_V2","LOCAL_JOINT_V1"),
    ("VERTEX_EDGE_V1","JOINT_CHAIN_PART_V1"),
    ("TRIANGLE_STEINER_V2","JOINT_CHAIN_PART_V1"),
])
def test_model_geodesic_hard_fsq_matches_independent_compiler_from_cas(policy,hierarchy):
    cfg,net,mesh,dynamic,events=_fixture(policy,hierarchy)
    receipt=replay_rss_vnext_discrete_skin_candidate_v1(
        mesh=mesh,dynamic=dynamic,control_events=events,
        model_config=cfg,decoder=net.mira,
        checkpoint_sha256="a"*64,inference_evidence_hash="b"*64,
        embedded_decoder_sha256="c"*64,
    )
    assert receipt.vertex_count==4 and receipt.joint_count==2
    assert receipt.dense_weight_max_abs_replay_error<1.e-6
    assert receipt.canonical_skin_authority is False


def test_geodesic_replay_rejects_tampered_joint_location():
    cfg,net,mesh,dynamic,events=_fixture()
    changed=[dict(x) for x in events]
    changed[1]["coord_indices"]=(200,200,128)
    with pytest.raises(QualificationError,match="DISCRETE_WEIGHT_MISMATCH"):
        replay_rss_vnext_discrete_skin_candidate_v1(
            mesh=mesh,dynamic=dynamic,control_events=changed,
            model_config=cfg,decoder=net.mira,
            checkpoint_sha256="a"*64,inference_evidence_hash="b"*64,
            embedded_decoder_sha256="c"*64,
        )



@pytest.mark.parametrize("policy",["VERTEX_EDGE_V1","TRIANGLE_STEINER_V2"])
@pytest.mark.parametrize("hierarchy",["LOCAL_JOINT_V1","JOINT_CHAIN_PART_V1"])
def test_branched_part_replay_from_serialized_independent_decoder(policy,hierarchy):
    cfg,net,mesh,dynamic,_=_fixture(policy,hierarchy,mode="POINT_QUERY_CROSS_ATTENTION")
    # Four causal joints, two overlapping branches in a declared PART.
    # Root is deliberately UNKNOWN, and K=2 < J=4 exercises sparse support.
    j=4
    events=[
        {"kind":int(K.JOINT),"coord_indices":(128,100,128),"pointer_a":-1},
        {"kind":int(K.JOINT),"coord_indices":(128,128,128),"pointer_a":0},
        {"kind":int(K.JOINT),"coord_indices":(95,160,128),"pointer_a":1},
        {"kind":int(K.JOINT),"coord_indices":(160,160,128),"pointer_a":1},
        {"kind":int(K.CHAIN),"pointer_a":1,"pointer_b":2,"pointer_c":0},
        {"kind":int(K.CHAIN),"pointer_a":1,"pointer_b":3,"pointer_c":0},
    ]
    ids=torch.arange(j*cfg.skin_tokens_per_joint).reshape(1,j,-1)%cfg.axis_config().skin_vocab_size
    events.extend({"kind":int(K.SKIN_CODE),"skin_code_id":int(x)} for x in ids.flatten())
    group=axis_joint_group_ids_from_cas_events_v1(events)
    assert group.tolist()==[-1,0,0,0]
    joints,parents=axis_joint_rest_from_cas_events_v1(events,cfg.axis_config())
    # Exercise the actual MIRA causal forward, not just decode twice.
    # Synthetic AXIS hidden/logits are intentional; this is not a generator test.
    source_events=[RigProgramEventV6(K.BOS)]
    for event in events:
        row=dict(event)
        kind=K(row.pop("kind"))
        source_events.append(RigProgramEventV6(kind,**row))
    seq=AXISSequenceV6.from_events(source_events,device=torch.device("cpu"))
    hidden=torch.randn(1,seq.kind_ids.shape[1],cfg.control_hidden_dim)
    logits=torch.zeros(1,seq.kind_ids.shape[1],cfg.axis_config().skin_vocab_size)
    jp=torch.where(seq.kind_ids[0]==int(K.JOINT))[0]
    sp=torch.where(seq.kind_ids[0]==int(K.SKIN_CODE))[0]
    logits[0,sp-1,ids.flatten()]=10.
    h=hidden[:,jp-1]
    feat=torch.tensor(mesh["local_features"])[None]
    xyz=torch.tensor(mesh["rest_xyz"])[None]
    normals=torch.tensor(mesh["normals_xyz"])[None]
    faces=torch.tensor(mesh["faces"])
    workspace=ExactGeodesicReplayWorkspaceV1()
    emitted,valid,joint_h=net.mira(feat,xyz,hidden,logits,seq,
        vertex_normals=normals,faces=faces,use_emitted_skin_codes=True,
        geodesic_workspace=workspace)
    predicted,_,_=net.mira(feat,xyz,hidden,logits,seq,
        vertex_normals=normals,faces=faces,use_emitted_skin_codes=False,
        geodesic_workspace=workspace)
    torch.testing.assert_close(joint_h,h,atol=0.,rtol=0.)
    assert bool(valid.all())
    hard=net.mira.decode_discrete_skin_v1(
        torch.tensor(mesh["local_features"])[None],torch.tensor(mesh["rest_xyz"])[None],h,ids,
        vertex_normals=torch.tensor(mesh["normals_xyz"])[None],
        joint_group_ids=group[None],faces=torch.tensor(mesh["faces"]),
        joint_xyz=joints[None],joint_parents=torch.tensor(parents)[None],
        geodesic_workspace=workspace)[0]
    torch.testing.assert_close(emitted[0],hard,atol=1.e-6,rtol=0.)
    torch.testing.assert_close(predicted[0],hard,atol=1.e-6,rtol=0.)
    assert bool(((hard>0).sum(-1)<=cfg.skin_max_influences).all())
    dynamic.update(weights=hard.tolist(),discrete_skin_weights=hard.tolist(),
                   skin_joint_hidden_states=h[0].tolist())
    raw=encode_embedded_mira_decoder_v1(net,parent_unified_checkpoint_sha256="a"*64)
    digest=sha256(raw).hexdigest()
    decoder,_=load_embedded_mira_decoder_v1(raw,
        expected_parent_unified_checkpoint_sha256="a"*64,
        expected_subcheckpoint_sha256=digest,expected_model_config_sha256=_digest(cfg),
        model_config=cfg)
    assert decoder is not net.mira
    assert set(decoder.state_dict())==set(net.mira.state_dict())
    for key,value in decoder.state_dict().items():
        torch.testing.assert_close(value,net.mira.state_dict()[key],atol=0,rtol=0)
    receipt=replay_rss_vnext_discrete_skin_candidate_v1(
        mesh=mesh,dynamic=dynamic,control_events=events,model_config=cfg,decoder=decoder,
        checkpoint_sha256="a"*64,inference_evidence_hash="b"*64,embedded_decoder_sha256=digest)
    assert receipt.dense_weight_max_abs_replay_error<1.e-6
    assert receipt.joint_count==j and not receipt.canonical_skin_authority
