from test_rss_vnext_material_record_archive_v1 import trial
import pytest
import torch
import numpy as np

from compiler.rss_vnext.workers.rss_vnext_material_record_archive_v1 import ABI
from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import _tessa_candidate_tensors_v1, _tensor_archive
from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import _validate_candidate, _archive, MESH_KEYS, SURFACE_EXTRA_KEYS
from compiler.rss_vnext.workers.rss_vnext_raw_mesh_admission_v1 import _replay_tessa
from models.rss_vnext.animation_ready_mesh import RSSvNextStructuralMeshCandidate, _normals_indexed
from models.rss_vnext.native_material_training_v1 import _component_ids


def test_actual_shape_mesh_record_archive_court(trial):
    proof,binding,budget=trial
    xyz=proof['raw_xyz'].float()
    faces=proof['faces']
    ids=_component_ids(faces,xyz.shape[1])
    h=torch.zeros(1,xyz.shape[1],16)
    mesh=RSSvNextStructuralMeshCandidate(topology_token_ids=(),
        source_authority="EXPLICIT_MATERIAL_DECODED_TOPOLOGY",topology_court=None,
        base_vertices_iris=xyz,rest_vertices_iris=xyz,faces=faces,
        vertex_component_ids=ids,face_component_ids=ids[faces[:,0]],
        local_features=h,normals=_normals_indexed(xyz,faces),
        geometry={"unsigned_distance":h[...,0],"sign_logit":h[...,0]},
        semantic_logits=h,presentation_role_logits=h,presentation_role_schema_id="trial",
        affordance_logits=h,graphics_logits=h,static_quality_logits=h[...,:4],
        mechanics_local_features=h)
    proposal=dict(topology_candidate_abi=ABI,mesh_status="UNQUALIFIED_MESH_CANDIDATE",
        mesh_candidate=mesh,structural_token_proposal=torch.empty(1,0,dtype=torch.long),
        record_topology_evidence=proof)
    arrays,receipt=_tessa_candidate_tensors_v1(proposal,record_binding=binding,record_budget=budget)
    receipt["mesh_status"]=proposal["mesh_status"]
    fields=MESH_KEYS|{"tessa_topology_token_ids"}
    reopened=_archive(_tensor_archive(**arrays),required=fields,allowed=fields|SURFACE_EXTRA_KEYS)
    measured=_validate_candidate(reopened,receipt,record_binding=binding,record_budget=budget)
    assert measured["record_topology_replay"]["raw_corner_fans"]["multi_fan_vertex_count"]==1
    assert measured["canonical_mesh_qualified"] is False
    with pytest.raises(RuntimeError,match="TRUST_REQUIRED"):
        _validate_candidate(reopened,receipt)
    with pytest.raises(RuntimeError,match="CANONICAL_ADMISSION_NOT_MIGRATED"):
        _replay_tessa(reopened,receipt)
    with pytest.raises(RuntimeError,match="FOREIGN_RECORD_EVIDENCE"):
        _validate_candidate(reopened,{**receipt,"topology_candidate_abi":"EXPLICIT_MATERIAL_MESH_V1"})
