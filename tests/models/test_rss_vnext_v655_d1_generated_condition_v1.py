"""D1 contract diagnostics. No generated-quality or source admission claim."""
from dataclasses import replace
from hashlib import sha256
import os
import numpy as np
import pytest
import torch
from PIL import Image
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
from models.rss_vnext.trellis2_shape_producer_v1 import (
    TrellisShapeRequestV1,TrellisShapeEvidenceV1,PINNED_REVISION,POLICY,
    _image,_json_pin,trellis2_latent_grid_map_v1,verify_trellis2_shape_evidence_v1)

def evidence_fixture(original=None):
    gen=torch.Generator().manual_seed(655)
    x=torch.rand(1,4,16,16,generator=gen) if original is None else original
    a=torch.rand(1,4,16,16,generator=gen)
    frame=torch.eye(4,dtype=torch.float64);frame[:3,:3]*=1.5;frame[:3,3]=.05
    r=TrellisShapeRequestV1('c'*64,'d'*64,frame,'512',7,64,64,64)
    image=_image(a)
    prep=dict(policy=POLICY,canonical_input_authority='PREDICTED_ONLY',
        canonical_generator_sha256=r.canonical_generator_sha256,canonical_rgba_sha256=tensor_pin_v1(a),
        quantized_rgba_sha256=sha256(image.tobytes()).hexdigest(),processed_rgb_sha256='e'*64,
        processed_rgb_size=[16,16],input_rgba_size=list(image.size),pipeline_type=r.pipeline_type,
        seed=r.seed,max_sparse_rows=r.max_sparse_rows,max_vertices=r.max_vertices,max_faces=r.max_faces,
        actual_mesh_resolution=512,actual_latent_resolution=32,
        grid_address_policy='STRIDE16_CELL_CENTER_IN_UPSTREAM_AABB_TRIAL')
    p=MaterialShapeProposalV1(tensor_pin_v1(x),PINNED_REVISION,r.checkpoint_manifest_sha256,_json_pin(prep),32,
        torch.tensor([[0,0,0],[15,16,17],[31,31,31]]),torch.rand(3,32,generator=gen),
        torch.tensor([[0.,0.,0.],[.3,0.,0.],[0.,.3,0.],[-.3,0.,0.]]),
        torch.tensor([[0,1,2],[0,2,3]]),trellis2_latent_grid_map_v1(frame,32),frame)
    return x,a,r,TrellisShapeEvidenceV1(p,dict(**prep,proposal_binding=p.binding_fields(),
        authority='PREDICTED_SHAPE_EVIDENCE_REQUIRES_INDEPENDENT_ADMISSION',upstream_execution_qualified=False))

def replay(x,a,r,e):
    return verify_trellis2_shape_evidence_v1(e,original_rgba=x,predicted_canonical_rgba=a,request=r)

@pytest.mark.parametrize('n',[32,64,96])
def test_stride_grid_map(n):
    gen=torch.Generator().manual_seed(655)
    m=torch.tensor([[1.2,.07,.12,.10],[.02,.9,-.03,-.05],[-.12,.04,1.1,.02],[0,0,0,1]],dtype=torch.float64)
    c=torch.randint(n,(8192,3),generator=gen).double()
    g=trellis2_latent_grid_map_v1(m,n)
    got=c@g[:3,:3].T+g[:3,3]
    expected=((c+.5)/n-.5)@m[:3,:3].T+m[:3,3]
    torch.testing.assert_close(got,expected,atol=1e-14,rtol=0)
    restored=(((got-m[:3,3])@torch.linalg.inv(m[:3,:3]).T)+.5)*n-.5
    torch.testing.assert_close(restored,c,atol=1e-12,rtol=0)

def test_shape_evidence_replay_and_resealed_grid():
    x,a,r,e=evidence_fixture()
    assert replay(x,a,r,e) is e
    p=e.proposal;g=p.grid_to_a.clone();g[0,3]+=.01
    p=replace(p,grid_to_a=g);bad=replace(e,proposal=p,execution_fields=dict(e.execution_fields,proposal_binding=p.binding_fields()))
    with pytest.raises(ValueError,match='GRID_MAP_DRIFT'):replay(x,a,r,bad)
    with pytest.raises(ValueError,match='PARENT_DRIFT'):replay(x*.5,a,r,e)
    with pytest.raises(ValueError,match='EXECUTION_DRIFT'):replay(x,a*.5,r,e)
    with pytest.raises(ValueError,match='PARENT_DRIFT'):replay(x,a,replace(r,checkpoint_manifest_sha256='f'*64),e)
    with pytest.raises(ValueError,match='PARENT_DRIFT'):replay(x,a,r,replace(e,execution_fields=dict(e.execution_fields,processed_rgb_sha256='0'*64)))
    with pytest.raises(ValueError,match='EXECUTION_DRIFT'):replay(x,a,r,replace(e,execution_fields=dict(e.execution_fields,upstream_execution_qualified=True)))
    with pytest.raises(ValueError,match='RESOLUTION_OR_BUDGET_DRIFT'):
        replay(x,a,r,replace(e,execution_fields=dict(e.execution_fields,actual_latent_resolution=64)))

def test_factory_runtime_import_resolves_before_domain_guard():
    from tools.truth_foundry.native_factory_raw_condition_v8 import prepare_raw_condition_proposal_candidate_v8
    with pytest.raises(ValueError,match='FACTORY_RAW_PROPOSAL_DOMAIN'):
        prepare_raw_condition_proposal_candidate_v8(candidate=None,trellis_runtime=None,trellis_request=None)

def test_actual_v8_memory_owner_with_diagnostic_priors():
    from models.rss_vnext.contracts import RSSvNextConfig
    from tests.models.test_rss_vnext_unified_character_model import model
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,KINDS_V8,TAXONOMY_V8_SHA256
    from models.rss_vnext.realsas_camera_basis_policy_v1 import native_reference_camera_bank_v1,NATIVE_CAMERA_BASIS_V1
    from models.rss_vnext.realsas_scene_conditioning_v1 import NativeStageBConditioningBankV1,native_stage_b_to_shared_conditioning_v1
    from models.iris.vnext.coordinate_contract_v1 import triplane_addressed_scene_tokens_v1,TRIPLANE_AXES_V1
    torch.manual_seed(655);torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),skin_decoder_mode='POINT_QUERY_CROSS_ATTENTION',
        tessa_surface_requirement='OPTIONAL_RESEARCH',humanoid_auxiliary_class_labels=LABELS_V8,
        humanoid_auxiliary_class_kinds=KINDS_V8,humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy='ADAPTIVE_RECORD_CANONICAL_NATIVE_V8',
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24)
    net=model(cfg).eval().requires_grad_(False)
    path=os.environ.get('BUSTED_D1_ORIGINAL_RGBA')
    if path:
        original=torch.from_numpy(np.array(Image.open(path).convert('RGBA').resize((16,16),Image.Resampling.BILINEAR))).permute(2,0,1)[None].float()/255
    else: original=torch.rand(1,4,16,16)
    x,_,_,e=evidence_fixture(original);p=e.proposal
    # Independent synthetic priors, not native side views or TRELLIS output.
    rgb=torch.rand(1,6,3,16,16);n=torch.rand_like(rgb)
    cams=native_reference_camera_bank_v1()
    bank=NativeStageBConditioningBankV1(rgb,n,cams,'a'*64,camera_basis_policy=NATIVE_CAMERA_BASIS_V1)
    def state_for(image,b):
        rgba,cam,normals=native_stage_b_to_shared_conditioning_v1(b)
        return net.encode_generated_multiview(image[:,None],None,generated_rgba=rgba,
            generated_cameras=cam,generated_normals=normals,generation_checkpoint_sha256='b'*64,
            source_binding_sha256='f'*64,conditioning_camera_policy=NATIVE_CAMERA_BASIS_V1)
    with torch.no_grad():
        state=state_for(x,bank);domain=net.tessa.material_domain
        memory,frame=domain.record_flow_memory_v1(state,p,return_frame=True)
        tokens=triplane_addressed_scene_tokens_v1(state.scene_triplanes.float())
        args=(state.observed_image_tokens,state.local_features,state.query_xyz,tokens,p)
        base=domain.flow.conditioner(*args)
        aligned=domain.flow.conditioner(*args,anatomical_frame=frame)
        original_count=state.observed_image_tokens.shape[2]
        counts=[original_count,state.local_features.shape[1],tokens.shape[1],len(p.coords),len(p.faces)]
        assert base.shape[1]==sum(counts)
        assert memory.shape[1]==2*sum(counts)-original_count+1
        torch.testing.assert_close(memory[:,:sum(counts)],base,atol=0,rtol=0)
        torch.testing.assert_close(memory[:,sum(counts):-1],aligned[:,original_count:]+domain.flow.observation_frame.aligned_type,atol=0,rtol=0)
        assert torch.equal(state.observed_rgba,x[:,None])
        torch.testing.assert_close(frame.grid_points(frame.points(state.query_xyz)),state.query_xyz.double(),atol=1e-12,rtol=0)
        transformed=frame.plane_tokens(tokens)
        assert torch.equal(tokens[...,-3:].double(),transformed[...,-3:])
        for i,axes in enumerate(TRIPLANE_AXES_V1):
            mask=tokens[0,:,-3+i]==1
            expected=2*tokens[0,mask,-5:-3].double()*frame.scale()+frame.center[list(axes)].double()
            torch.testing.assert_close(transformed[0,mask,-5:-3],expected,atol=1e-12,rtol=0)
        changed=state_for(x,replace(bank,rgb=1-rgb))
        assert torch.equal(changed.observed_image_tokens,state.observed_image_tokens)
        assert not torch.equal(changed.scene_triplanes,state.scene_triplanes)
        assert not torch.equal(domain.record_flow_memory_v1(changed,p),memory)
        with pytest.raises(ValueError,match='DUAL_BANK_BUDGET_HOLD'):
            domain.record_flow_memory_v1(state,p,max_tokens=memory.shape[1]-1)
        mutations=[dict(observed_rgba=state.observed_rgba.repeat(1,2,1,1,1)),
            dict(observed_image_tokens=state.observed_image_tokens.repeat(1,2,1,1)),
            dict(camera_features=cams),dict(generated_view_count=5),
            dict(scene_conditioning_authority='DIRECT_OBSERVED_TWO_VIEWS'),
            dict(source_view_authority=('SOURCE_OBSERVED_FRONT',)),
            dict(source_camera_authority='ADMITTED_SOURCE_CAMERA_13D')]
        for kw in mutations:
            with pytest.raises(ValueError,match='V8_SINGLE_OBSERVATION_REQUIRED'):
                domain.record_flow_memory_v1(replace(state,**kw),p)
        with pytest.raises(ValueError,match='PROPOSAL_SOURCE_DRIFT'):
            domain.record_flow_memory_v1(replace(state,observed_rgba=state.observed_rgba*.5),p)
        print('D1_DIAGNOSTIC',dict(real_original_image=bool(path),bank_counts=counts,
            memory_shape=list(memory.shape),generated_prior_delta=float((changed.scene_triplanes-state.scene_triplanes).abs().max()),
            source_mutations_rejected=len(mutations)+1,training_admission=False))
