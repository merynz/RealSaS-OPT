"""Synthetic V8 consumer court; no model or corpus qualification."""
from dataclasses import asdict,replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISSequenceV6,RigTokenKindV6 as K,RigProgramEventV6 as E
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import (
    validate_native_v8_deform_graph_v1,derive_body_role_coverage_v2)
from compiler.rss_vnext.workers.rss_vnext_final_record_mechanics_v1 import lower_final_bind_rig_v1
from compiler.rss_vnext.workers.rss_vnext_final_record_archive_v1 import SEQ_FIELDS
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import canonical_rig_from_dict_v2
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1,solve_control_pose_v1,prepare_articulation_graph_v1,deform_mesh_lbs_v1)
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import CanonicalSkinIRV2,CanonicalSkinRowIRV2
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_control_ready_rig_v2 import _mesh
from tests.models.test_rss_vnext_final_record_archive_v1 import fixture,replay


def _events(*,cross_role=False,controls=False):
    events=[E(K.BOS),
        E(K.JOINT,coord_indices=(128,128,128),pointer_a=-1,pointer_b=0),
        E(K.JOINT,coord_indices=(200,128,128),pointer_a=-1,pointer_b=1 if cross_role else -1),
        E(K.FRAMES_START),
        E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.FRAME,pointer_a=1,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START)]
    if controls:
        for i,x in enumerate((128,200)):
            events.extend((E(K.CONTROL,coord_indices=(x,128,128),pointer_a=-1,aux_type_id=1),
                           E(K.CONTROL_TARGET,pointer_a=i)))
    events.extend((E(K.CHAINS_START),E(K.CONSTRAINTS_START),E(K.ANCHORS_START),E(K.SKIN_START)))
    events.extend(E(K.SKIN_CODE,skin_code_id=i) for i in range(4))
    events.append(E(K.EOS))
    return tuple(events)


def _config(axis):
    return SimpleNamespace(material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        axis_config=lambda:axis,humanoid_body_template_parents=(-1,0),
        axis_body_role_policy="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2")


def _forest_fixture():
    t,r,b,bu,c=fixture();c=replace(c,allow_deform_forest=True)
    seq=AXISSequenceV6.from_events(_events(),device=torch.device("cpu"))
    q,_=axis_joint_rest_from_sequence_v1(seq,c)
    j=CanonicalGridAdapterV1(t["axis_grid_center"],1.,1.).to_anatomical(q).float()
    basis=torch.eye(3).repeat(2,1,1);m=torch.eye(4).repeat(2,1,1)
    obs=m.clone();obs[0,0,3]=.25;obs[1,1,3]=.125
    w=torch.tensor([[[1.,0.],[.25,.75],[0.,1.]]])
    t.update(bind_joint_xyz=j,reference_joint_xyz=j,bind_joint_basis=basis,reference_basis=basis,
        skin=w,mira_joint_hidden=torch.zeros(1,2,8),reference_skin_matrices=m,
        observation_matrices=obs,observation_xyz=t["bind_xyz"]+w[0]@obs[:,:3,3])
    t.update({"axis_"+k:getattr(seq,k) for k in SEQ_FIELDS})
    r["axis_sequence_sha256"]=axis_sequence_digest_v1(seq)
    return t,r,b,bu,c


def test_v8_forest_archive_and_actual_bind_lowering():
    t,r,b,bu,c=_forest_fixture()
    out=replay(t,r,b,bu,c)
    assert out["joints"]==2 and out["bind_reference_observation_numeric_replayed"]
    with pytest.raises(ValueError,match="PARENT_GRAPH_INVALID"):
        replay(t,r,b,bu,replace(c,allow_deform_forest=False))
    cfg=_config(c)
    codec=SimpleNamespace(architecture_id="RealSaS.MIRA.FSQSkinCodec.v6",
        config=SimpleNamespace(vocab_size=c.skin_vocab_size,tokens_per_joint=2))
    consumer=SimpleNamespace(axis_config=c,mira_decoder=SimpleNamespace(cfg=cfg,codec=codec),
        reconstruction_checkpoint_sha256="a"*64,binding=b,budget=bu)
    mesh=_mesh()
    rig,codes,qualified,_=lower_final_bind_rig_v1(mesh,t,{"archive":{"axis_grid":{"radius_inf":1.,"fill":1.}}},consumer)
    assert len(rig.deform_root_joint_ids)==2
    assert all(j.parent_canonical_joint_id is None for j in rig.joints)
    assert tuple(row.code_ids for row in codes.rows)==((0,1),(2,3))
    assert canonical_rig_from_dict_v2(rig.to_dict())==rig
    assert qualified.qualification_report["deform_root_count"]==2


def test_independent_compiler_role_court_rejects_cross_root_ancestry():
    c=AXISRigProgramConfigV6(scene_dim=8,allow_deform_forest=True)
    rows=[asdict(e) for e in _events()]
    cfg=_config(c)
    graph=validate_native_v8_deform_graph_v1(rows,model_config=cfg)
    assert graph["parents"]==(-1,-1) and graph["root_indices"]==(0,1)
    assert graph["body_joint_indices"]==(0,)
    with pytest.raises(QualificationError,match="PHYSICAL_JOINT_TREE_INVALID"):
        derive_body_role_coverage_v2(rows,(-1,0))
    with pytest.raises(QualificationError,match="ANCESTRY"):
        validate_native_v8_deform_graph_v1([asdict(e) for e in _events(cross_role=True)],model_config=cfg)


def test_two_root_controls_and_blended_skin_existing_runtime():
    from models.axis.rig_program_decode_v6 import AXISV6CodecBinding,decode_axis_v6_events
    from compiler.realsas_compiler_core.rig_program_ir_v1 import qualify_rig_program_v1
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import mint_canonical_rig_v2
    mesh=_mesh()
    c=AXISRigProgramConfigV6(scene_dim=8,allow_deform_forest=True)
    p,codes=decode_axis_v6_events(_events(controls=True),config=c,
        normalization_center=(0.,0.,0.),normalization_scale=1.,
        mesh_lineage_hash=mesh.mesh_lineage_hash,feature_evidence_binding_hash=mesh.source_evidence_binding_hash,
        carrier_evidence_hash=mesh.carrier_evidence_hash,carrier_topology_hash=mesh.carrier_topology_hash,
        carrier_geometry_hash=mesh.carrier_geometry_hash,model_provenance="synthetic",
        codec_binding=AXISV6CodecBinding("RealSaS.MIRA.FSQSkinCodec.v6","a"*64,c.skin_vocab_size,2))
    rig=mint_canonical_rig_v2(mesh,qualified_program=qualify_rig_program_v1(p))
    a,b=[j.canonical_joint_id for j in rig.joints]
    skin=CanonicalSkinIRV2(rows=tuple(CanonicalSkinRowIRV2(v.canonical_mesh_vertex_id,weights,
        v.source_candidate_vertex_id) for v,weights in zip(mesh.vertices,(((a,1.),),((a,.25),(b,.75)),((b,1.),)))),
        mesh_lineage_hash=mesh.mesh_lineage_hash,deform_structure_hash=rig.deform_structure_hash,
        mesh_carrier_evidence_hash=mesh.carrier_evidence_hash,mesh_carrier_topology_hash=mesh.carrier_topology_hash,
        mesh_carrier_geometry_hash=mesh.carrier_geometry_hash,carrier_skin_qualification_hash="a"*64,
        skin_code_proposal_hash=codes.proposal_lineage_hash,skin_codec_architecture_id="synthetic",
        skin_codec_checkpoint_hash="b"*64,skin_lineage_hash="c"*64)
    graph=prepare_articulation_graph_v1(rig)
    for i,delta in enumerate(((1.,0.,0.),(0.,2.,0.))):
        control=ControlTransformIRV1(rig.controls[i].canonical_control_id,translation=delta)
        old=solve_control_pose_v1(rig,(control,))
        new=solve_control_pose_v1(rig,(control,),prepared_articulation=graph)
        assert old==new
        deformed=deform_mesh_lbs_v1(mesh,rig,skin,new)
        expected=np.asarray([v.P for v in mesh.vertices])+np.asarray(([1,.25,0.] if i==0 else [0.,.75,1.]))[:,None]*np.asarray(delta)
        np.testing.assert_allclose(deformed.positions,expected,atol=1e-12,rtol=0)
