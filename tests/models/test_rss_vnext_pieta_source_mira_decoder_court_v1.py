from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from models.rss_vnext.pieta_source_mira_decoder_court_v1 import (
    PietaSparseSourceV4,
    load_pieta_v4_sparse_source,
    run_pieta_source_mira_decoder_court_v1,
    sparse_teacher_cross_entropy_v1,
)


def _toy(tmp_path):
    rest = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5], [2, 6, 7]], dtype=np.int32)
    index = np.tile(np.arange(4, dtype=np.int32), (len(rest), 1))
    weights = np.array([[.1, .2, .3, .4]] * len(rest), dtype=np.float32)
    nodes = np.array([10, 20, 30, 40], dtype=np.int32)
    ibm = np.tile(np.eye(4)[None], (4, 1, 1)).astype(np.float64)
    path = tmp_path / "source_numeric_teacher_v4.npz"
    np.savez(path, source_rest_xyz_f32=rest,source_faces_i32=faces,
             source_joint_indices_4_i32=index,source_skin_weights_4_f32=weights,
             source_skin_joint_node_ids_i32=nodes,source_inverse_bind_matrices_f64=ibm)
    digest = sha256(path.read_bytes()).hexdigest()
    source_digest = "a" * 64
    (tmp_path / "teacher_file_manifest_v4.json").write_text(json.dumps({
        "schema": "BUSTED.PietaTeacherFileManifest.v4",
        "all_v3_render_file_hashes_verified": True,
        "source_sha256": source_digest,
        "files": [{"path": path.name,"bytes":path.stat().st_size,"sha256":digest}],
    }))
    (tmp_path / "teacher_capacity_stress_receipt_v4.json").write_text(json.dumps({
        "source_id":"SK190","source_archive_sha256":source_digest,
        "source_geometry_skin_pose_teacher_qualified": True,
        "source_to_model_mstar_correspondence_qualified": False,
        "full_fit_training_allowed": False,
        "source_vertex_count": len(rest),"source_skin_joint_slot_count":len(nodes),
        "source_face_count":len(faces),"source_nonzero_weight_entries":int(np.count_nonzero(weights)),
    }))
    joint_path = tmp_path / "source_joint_world_temporal_v3.npz"
    xyz = np.tile(np.array([[[0, 0, 0], [1, 0, 0],
                             [0, 1, 0], [0, 0, 1]]],dtype=np.float32), (7, 1, 1))
    np.savez(joint_path,source_skin_joint_source_node_i32=nodes,
             source_skin_nearest_joint_parent_node_i32=np.array([-1,10,10,10],dtype=np.int32),
             source_joint_world_xyz_7x495x3_f32=xyz)
    return path, joint_path


def test_sparse_reference_exact_dense_cross_entropy_and_grads():
    logits = torch.tensor([[.1, -.1, .4, .7, .2], [.3, .4, .6, -.2, -.7]],
                          requires_grad=True)
    indices = torch.tensor([[0, 2, 3, 1], [4, 0, 3, 2]],dtype=torch.long)
    weights = torch.tensor([[.1, .2, .3, .4],[.3, .2, .1, .4]])
    result = sparse_teacher_cross_entropy_v1(logits,indices,weights)
    dense = torch.zeros_like(logits).scatter_add(1,indices,weights)
    expected = -(dense * F.log_softmax(logits,dim=-1)).sum(-1).mean()
    assert torch.allclose(result,expected,atol=1e-7)
    first = torch.autograd.grad(result,logits,retain_graph=True)[0]
    second = torch.autograd.grad(expected,logits)[0]
    assert torch.allclose(first,second,atol=1e-7)


def test_sparse_validation_fails_closed():
    x = torch.zeros(2, 5)
    idx = torch.zeros(2, 4,dtype=torch.long)
    weights = torch.tensor([[1.,0,0,0],[1.,0,0,0]])
    with pytest.raises(ValueError,match="CROSS_ENTROPY_DOMAIN"):
        sparse_teacher_cross_entropy_v1(x,idx+5,weights)
    with pytest.raises(ValueError,match="CROSS_ENTROPY_DOMAIN"):
        sparse_teacher_cross_entropy_v1(x,idx,weights*.5)
    with pytest.raises(ValueError,match="CROSS_ENTROPY_DOMAIN"):
        sparse_teacher_cross_entropy_v1(x,idx,weights*float("nan"))


def test_source_receipt_tamper_and_actual_codec_optimizer(tmp_path):
    teacher, joints = _toy(tmp_path)
    manifest = tmp_path / "teacher_file_manifest_v4.json"
    capacity = tmp_path / "teacher_capacity_stress_receipt_v4.json"
    source = load_pieta_v4_sparse_source(teacher,manifest,capacity)
    result = run_pieta_source_mira_decoder_court_v1(
        source, joint_world_temporal_npz=joints,hidden_dim=16,chunk_vertices=3,
    )
    assert result["real_mira_v6_decoder_forward_backward"]
    assert result["real_mira_decoder_optimizer_step"]
    assert result["source_dense_ground_truth_materialized"] is False
    assert result["vertex_chunks"] == 3
    assert not result["product_training_admitted"]
    assert not result["true_fsq_source_encoder_trained"]
    original = json.loads(capacity.read_text())
    original["source_to_model_mstar_correspondence_qualified"] = True
    capacity.write_text(json.dumps(original))
    with pytest.raises(ValueError,match="SOURCE_BINDING"):
        load_pieta_v4_sparse_source(teacher,manifest,capacity)
    capacity.write_text(json.dumps({**original,
        "source_to_model_mstar_correspondence_qualified":False}))
    with teacher.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError,match="SOURCE_BINDING"):
        load_pieta_v4_sparse_source(teacher,manifest,capacity)


def test_toy_sparse_full_fsq_encoder_decoder_gradient(tmp_path):
    from models.rss_vnext.pieta_source_mira_decoder_court_v1 import (
        run_pieta_source_mira_sparse_fsq_court_v1,
    )
    path,joints=_toy(tmp_path)
    source=load_pieta_v4_sparse_source(
        path,tmp_path/"teacher_file_manifest_v4.json",
        tmp_path/"teacher_capacity_stress_receipt_v4.json",
    )
    report=run_pieta_source_mira_sparse_fsq_court_v1(
        source,joint_world_temporal_npz=joints,hidden_dim=16,
        chunk_vertices=3,rank_window=2,
    )
    assert report["real_mira_fsq_encoder_gradient"]
    assert report["real_mira_fsq_decoder_gradient"]
    assert report["hard_token_replay_max_abs_error"] < 1e-5
    assert report["vertex_chunks"] == 3
    assert report["canonical_mstar_correspondence_qualified"] is False


def test_pieta_gpu_v5_notebook_all_code_cells_compile():
    from pathlib import Path
    nb_path = (Path(__file__).resolve().parents[2] /
               "notebooks/BUSTED_PIETA_REAL_MIRA_SPARSE_FSQ_GPU_V5.ipynb")
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 4
    for i, cell in enumerate(code_cells):
        script = "".join(cell["source"])
        compile(script, str(nb_path) + f":cell_{i}", "exec")
    assert "google.colab" in "".join(code_cells[0]["source"])
    assert "sparse_fsq_court" in "".join(code_cells[2]["source"])
