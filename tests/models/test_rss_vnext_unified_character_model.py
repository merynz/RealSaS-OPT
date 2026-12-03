from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, RigProgramEventV6, RigTokenKindV6,
)
from models.rss_vnext import (
    RSSvNextConfig, RSSvNextPatchEncoderForTests,
    RSSvNextUnifiedCharacterModel,
)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(17)
    torch.set_num_threads(1)


def sample(batch: int = 1):
    images = torch.rand(batch, 2, 4, 8, 8)
    camera = torch.zeros(batch, 2, 13)
    camera[:, :, 3] = 1.0
    camera[:, :, 7] = 1.0
    camera[:, :, 11] = 1.0
    camera[:, :, 12] = 1.0
    return images, camera


def model(cfg=None):
    cfg = cfg or RSSvNextConfig.tiny_for_test()
    return RSSvNextUnifiedCharacterModel(
        cfg, vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),
    )


def sequence_two_joints():
    kinds = [
        RigTokenKindV6.BOS,
        RigTokenKindV6.JOINT, RigTokenKindV6.JOINT,
        RigTokenKindV6.FRAMES_START,
        RigTokenKindV6.FRAME, RigTokenKindV6.FRAME,
        RigTokenKindV6.CONTROLS_START,
        RigTokenKindV6.CHAINS_START,
        RigTokenKindV6.CONSTRAINTS_START,
        RigTokenKindV6.ANCHORS_START,
        RigTokenKindV6.SKIN_START,
        *([RigTokenKindV6.SKIN_CODE] * 8),
        RigTokenKindV6.EOS,
    ]
    return AXISSequenceV6.from_events(
        [RigProgramEventV6(kind) for kind in kinds], device=torch.device("cpu"),
    )


def test_two_observed_images_and_shared_memory():
    net = model()
    img, camera = sample(batch=2)
    out = net(img, camera, topology_prefix=torch.full((2, 3), net.cfg.tessa.BOS))
    assert out.state.observed_rgba.shape == (2, 2, 4, 8, 8)
    assert out.state.source_view_authority == (
        "SOURCE_OBSERVED_FRONT", "SOURCE_OBSERVED_BACK",
    )
    assert out.state.scene_triplanes.shape[:3] == (2, 3, 8)
    assert out.state.local_features.shape == (2, 8, 32)
    assert out.state.semantic_logits.shape == (2, 8, 5)
    assert out.state.affordance_logits.shape == (2, 8, 6)
    assert out.structural_logits.shape == (2, 3, net.cfg.tessa.vocab_size)
    assert out.qualification_status == "UNQUALIFIED_NEURAL_PROPOSAL"


@pytest.mark.parametrize("views", [1, 3, 8])
def test_non_two_view_inputs_fail_closed(views):
    net = model()
    img, cam = sample()
    with pytest.raises(ValueError, match="TWO_SOURCE_RGBA"):
        net(torch.rand(1, views, 4, 8, 8), cam)


def test_constructed_auxiliary_never_becomes_observed_source():
    cfg = replace(RSSvNextConfig.tiny_for_test(), constructed_total_views=6)
    net = model(cfg)
    img, camera = sample()
    # SOURCE cameras must be a calibrated antipodal pair; predicted view
    # conditioning is not allowed to infer a false camera ring from metadata.
    camera[:, 0, 2] = 2
    camera[:, 1, 2] = -2
    camera[:, 0, 11] = -1
    camera[:, 1, 3] = -1
    camera[:, 1, 11] = 1
    out = net(img, camera)
    assert out.state.observed_image_tokens.shape[1] == 2
    assert out.state.source_view_authority == (
        "SOURCE_OBSERVED_FRONT", "SOURCE_OBSERVED_BACK",
    )
    assert out.auxiliary_view_latents.shape == (1, 4, 32)
    assert out.auxiliary_view_log_uncertainty.shape == (1, 4, 1)
    assert out.state.constructed_camera_features.shape == (1, 4, 13)


def test_training_gradient_reaches_shared_scene_from_structure_and_skin():
    net = model()
    img, cam = sample()
    pair = torch.tensor([[[0, 1], [2, 3]]])
    out = net(
        img, cam,
        topology_prefix=torch.full((1, 4), net.cfg.tessa.BOS),
        rig_sequence=sequence_two_joints(),
        pair_indices=pair,
    )
    assert out.skin_weight_proposal.shape == (1, 8, 2)
    assert out.skin_joint_valid_mask.tolist() == [[True, True]]
    assert out.relation_logits.shape == (1, 2, 4)
    # Non-symmetric loss drives the joint-specific FSQ route (not constant sum=1).
    skin_loss = ((out.skin_weight_proposal[:, :, 0] - 0.8) ** 2).mean()
    loss = (
        out.structural_logits.square().mean()
        + skin_loss
        + out.structural_quality_logits.square().mean()
        + out.relation_logits.square().mean()
    )
    loss.backward()
    assert net.iris.scene.scene_queries.grad is not None
    assert torch.isfinite(net.iris.scene.scene_queries.grad).all()
    assert net.tessa.memory.scene.queries.grad is not None
    assert net.axis.skin_code_head.weight.grad is not None
    assert net.mira.codec.code_decode[0].weight.grad is not None
    assert net.vision.patch.weight.grad is not None


def test_skin_logits_do_not_use_skin_code_at_current_label_position():
    net = model()
    seq = sequence_two_joints()
    img, cam = sample()
    out = net(img, cam, rig_sequence=seq)
    first_skin = int(torch.where(seq.kind_ids[0] == int(RigTokenKindV6.SKIN_CODE))[0][0])
    # Causal target at first skin position depends only on prefix through k-1.
    from copy import deepcopy
    altered = deepcopy(seq)
    altered.skin_code_ids[0, first_skin:] = 12
    changed = net(img, cam, rig_sequence=altered)
    # First code's prediction (and its contribution to weights) cannot use itself;
    # later code targets are permitted to use earlier teacher codes.
    before = out.control_logits["skin_code_logits"][0, first_skin - 1]
    after = changed.control_logits["skin_code_logits"][0, first_skin - 1]
    assert torch.allclose(before, after, atol=1e-6, rtol=1e-5)


def test_teacher_free_proposal_stays_unqualified_and_never_accepts_teacher():
    net = model().eval()
    img, cam = sample()
    out = net.propose_teacher_free(img, cam, max_topology_tokens=4)
    assert out["observed_view_count"] == 2
    assert out["qualification_status"] == "UNQUALIFIED_NEURAL_PROPOSAL"
    assert out["structural_token_proposal"].shape[1] <= 4


def test_invalid_pair_access_is_bounded():
    net = model()
    img, cam = sample()
    with pytest.raises(ValueError, match="PAIR_INDEX_RANGE"):
        net(img, cam, pair_indices=torch.tensor([[[0, 999]]]))


def test_training_resume_state_dict_reproduces_outputs():
    net = model().eval()
    img, cam = sample()
    before = net(img, cam).state.geometry["field"]
    clone = model().eval()
    clone.load_state_dict(net.state_dict(), strict=True)
    after = clone(img, cam).state.geometry["field"]
    assert torch.allclose(before, after, atol=1e-6)


@pytest.mark.parametrize("mode", ["DOT_PRODUCT_BASELINE","POINT_QUERY_CROSS_ATTENTION"])
def test_free_running_skin_forward_uses_emitted_ids_not_rescore_argmax(mode):
    cfg=replace(RSSvNextConfig.tiny_for_test(),skin_decoder_mode=mode)
    net=model(cfg).eval()
    seq=sequence_two_joints()
    skin_pos=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE))[0]
    joint_pos=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    vocab=cfg.axis_config().skin_vocab_size
    # Deliberately differ from re-score logits. No actual teacher input:
    # this fixture represents an already emitted event stream.
    ids=torch.tensor([0]*cfg.skin_tokens_per_joint+
                     [vocab-1]*cfg.skin_tokens_per_joint)
    seq.skin_code_ids[0,skin_pos]=ids
    n=6
    h=torch.randn(1,n,cfg.iris.local_feature_dim)
    xyz=torch.randn(1,n,3).clamp(-1.,1.)
    normals=torch.nn.functional.normalize(torch.randn_like(xyz),dim=-1)
    hidden=torch.randn(1,seq.kind_ids.shape[1],cfg.control_hidden_dim)
    logits=torch.zeros(1,seq.kind_ids.shape[1],vocab)
    logits[...,vocab//2]=1.
    logits.requires_grad_()
    emitted,_,_,dense=net.mira(h,xyz,hidden,logits,seq,
        vertex_normals=normals,return_dense_weights=True,use_emitted_skin_codes=True)
    replay=net.mira.decode_discrete_skin_v1(
        h,xyz,hidden[:,joint_pos-1],ids.reshape(1,2,cfg.skin_tokens_per_joint),
        vertex_normals=normals,
    )
    torch.testing.assert_close(emitted,replay,atol=1.e-6,rtol=1.e-5)
    # A nonconstant dense loss tests STE through the re-score logits even
    # when the hard forward follows a different emitted code.
    (dense[...,0]-.8).square().mean().backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())
    assert bool((logits.grad[:,skin_pos-1].abs()>0).any())
    assert not bool((logits.grad[:,skin_pos[-1]].abs()>0).any())
    with torch.no_grad():
        teacher_forced,_,_=net.mira(h,xyz,hidden,logits,seq,vertex_normals=normals)
        changed=replace(seq,skin_code_ids=seq.skin_code_ids.clone())
        changed.skin_code_ids[0,skin_pos]=vocab//2
        other,_,_=net.mira(h,xyz,hidden,logits,changed,vertex_normals=normals)
        torch.testing.assert_close(teacher_forced,other,atol=0.,rtol=0.)
    seq.skin_code_ids[0,skin_pos[0]]=-1
    with pytest.raises(ValueError,match="EMITTED_CODE_ADDRESS"):
        net.mira(h,xyz,hidden,logits,seq,vertex_normals=normals,use_emitted_skin_codes=True)


def test_active_structural_memory_receives_exact_plane_addresses(monkeypatch):
    from models.iris.vnext.coordinate_contract_v1 import triplane_addressed_scene_tokens_v1
    net=model()
    img,camera=sample()
    state,aux,_=net.encode_observations(img,camera)
    captured={}
    original=net.tessa.encode_memory
    def capture(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(net.tessa,"encode_memory",capture)
    memory=net._structural_memory(state,aux)
    source=captured["scene_source"]
    expected=triplane_addressed_scene_tokens_v1(state.scene_triplanes)
    assert source.shape[-1]==net.cfg.iris.plane_channels+5
    torch.testing.assert_close(source,expected)
    assert memory.shape[1]==net.cfg.tessa.total_conditioning_tokens
    # Complete addressed token permutation is immaterial; moving only the
    # feature values to different addresses changes the available evidence.
    c=net.cfg.iris.plane_channels
    permutation=torch.arange(source.shape[1]-1,-1,-1)
    original_scene=net.tessa.memory.scene(source)
    torch.testing.assert_close(original_scene,net.tessa.memory.scene(source[:,permutation]),
                               atol=2e-6,rtol=2e-5)
    moved=torch.cat((source[:,permutation,:c],source[...,c:]),dim=-1)
    assert not torch.allclose(original_scene,net.tessa.memory.scene(moved),atol=1e-6,rtol=1e-5)
    memory.square().mean().backward()
    assert net.iris.scene.scene_queries.grad is not None


def test_auxiliary_latents_do_not_get_a_fake_triplane_address(monkeypatch):
    net=model(replace(RSSvNextConfig.tiny_for_test(),constructed_total_views=6))
    img,camera=sample()
    camera[:,0,2]=2
    camera[:,1,2]=-2
    camera[:,0,11]=-1
    camera[:,0,3]=-1
    state,aux,_=net.encode_observations(img,camera)
    assert aux is not None
    captured={}
    original=net.tessa.encode_memory
    def capture(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(net.tessa,"encode_memory",capture)
    net._structural_memory(state,aux)
    src=captured["scene_source"]
    c=net.cfg.iris.plane_channels
    n=3*state.scene_triplanes.shape[-2]*state.scene_triplanes.shape[-1]
    torch.testing.assert_close(src[:,n:,:c],net.aux_to_scene(aux))
    assert not bool(src[:,n:,c:].any())
    assert bool((src[:,:n,c+2:].sum(-1)==1).all())


def test_scene_assembly_does_not_round_probe_addresses_to_carrier_dtype():
    cfg=replace(RSSvNextConfig.tiny_for_test(),query_grid_side=8)
    net=model(cfg)
    img,cam=sample()
    with torch.no_grad():
        tokens,_,early=net._original_source_tokens(img,cam)
        state,_,_=net.encode_observations(img,cam)
        planes=state.scene_triplanes.bfloat16()
        args=dict(rgba=img,camera_features=cam,source_tokens=tokens,source_early=early)
        a=net._assemble_scene_from_planes(**args,planes=planes)
        b=net._assemble_scene_from_planes(**args,planes=planes.float())
    expected=net._make_query_grid(8)
    assert expected.dtype==torch.float32
    assert not torch.equal(expected,expected.bfloat16().float())
    assert torch.equal(a.query_xyz,expected)
    assert torch.equal(a.query_xyz,b.query_xyz)
    torch.testing.assert_close(a.local_features,b.local_features,rtol=0.,atol=0.)
    # Explicit construction is unaffected by global default floating dtype.
    before=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert torch.equal(net._make_query_grid(8),expected)
    finally:
        torch.set_default_dtype(before)


def test_premesh_body_and_auxiliary_readout_is_used_by_real_axis_without_mesh():
    from models.rss_vnext.humanoid_body_template_alignment_v1 import template_identity_v1
    from models.rss_vnext.humanoid_semantic_auxiliary_v1 import humanoid_taxonomy_sha256_v1
    names=("root","head")
    parents=(-1,0)
    xyz=((0.,0.,0.),(0.,.5,0.))
    labels=("body","wing")
    kinds=("BODY","AUXILIARY")
    cfg=replace(RSSvNextConfig.tiny_for_test(),
        humanoid_body_template_joint_names=names,
        humanoid_body_template_parents=parents,
        humanoid_body_template_reference_xyz=xyz,
        humanoid_body_template_sha256=template_identity_v1(names,parents,xyz),
        humanoid_auxiliary_class_labels=labels,
        humanoid_auxiliary_class_kinds=kinds,
        humanoid_auxiliary_taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds))
    net=model(cfg)
    rgba,cam=sample()
    state,aux,_=net.encode_observations(rgba,cam)
    alignment,semantic,category=net.premesh_articulation_context_v1(state)
    assert alignment.aligned_joint_xyz.shape==(1,2,3)
    assert semantic.vertex_logits.shape==(1,cfg.articulation_probe_side**3,3)
    assert category.shape==(1,2,cfg.iris.local_feature_dim)
    structural=net._structural_memory(state,aux)
    memory=net._control_memory(state,structural,None)
    expected=net.axis.project_articulation_v1(torch.cat((
        net.articulation_prior(state.local_features),
        alignment.body_joint_tokens+net.body_aligned_xyz_to_control(alignment.aligned_joint_xyz),
        category),dim=1))
    torch.testing.assert_close(net.axis.component_memory_v1(memory),expected)
    pred=net.axis(memory,sequence_two_joints())
    (pred["coord_logits"].square().mean()+alignment.aligned_joint_xyz.square().mean()).backward()
    assert net.humanoid_body_aligner.xyz_head[-1].weight.grad.abs().sum()>0
    assert net.humanoid_semantic_auxiliary.classifier[-1].weight.grad.abs().sum()>0
    assert net.iris.scene.scene_queries.grad.abs().sum()>0
    assert net.udf.weight.grad is None
