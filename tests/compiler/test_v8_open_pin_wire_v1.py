from dataclasses import replace
from types import SimpleNamespace
import torch
import pytest
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.mechanics_open_pin_evidence_v1 import validate_raw_scores_v1
from compiler.rss_vnext.workers import rss_vnext_v8_bind_program_v1 as worker
from models.rss_vnext.product_open_pin_vertex_head_v1 import OpenPinVertexNeuralOutputV1
from models.rss_vnext.attachment_face_correspondence_v1 import _digest_fields,_digest_tensor


def test_v8_open_pin_wire_preserves_exact_scores_and_rejects_address_drift(monkeypatch):
    import base64
    import numpy as np
    from models.rss_vnext import native_material_training_v1
    monkeypatch.setattr(worker,"axis_sequence_digest_v1",lambda _:"a"*64)
    ids=torch.tensor([0,0,0,1,1,1])
    monkeypatch.setattr(native_material_training_v1,"_component_ids",lambda *a:ids)
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                     [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    faces=torch.tensor([[0,1,2],[3,4,5]])
    digest=_digest_fields(dict(coordinate_space="ANATOMICAL_REFERENCE_V1",
        faces=_digest_tensor(faces),xyz=_digest_tensor(x),components=_digest_tensor(ids)))
    fc=torch.tensor([0,1])
    out=OpenPinVertexNeuralOutputV1((7,),torch.arange(6,dtype=torch.float32)[None],
        torch.ones(6,dtype=torch.bool),fc,ids,digest,"a"*64)
    mechanics=dict(open_pin_prediction=out,open_pin_status="UNQUALIFIED_INDEXED_OPEN_PIN_HYPOTHESES",
        seq=None,socket_prediction=dict(readout=SimpleNamespace(
            mesh_topology_digest=digest,axis_sequence_digest="a"*64,anchor_event_indices=(7,))))
    outcome=dict(mechanics=mechanics,faces=faces,reference_view=SimpleNamespace(xyz=x))
    def wire():
        return worker.v8_open_pin_wire_v1(outcome,scene_content_sha256="b"*64,checkpoint_sha256="c"*64)
    raw=wire()
    assert validate_raw_scores_v1(raw)==(list(range(6)),[7])
    np.testing.assert_array_equal(np.frombuffer(base64.b64decode(raw["scores_f32le_base64"]),dtype="<f4"),
        np.arange(6,dtype=np.float32))
    mechanics["open_pin_prediction"]=replace(out,anchor_event_indices=(8,))
    with pytest.raises(QualificationError,match="MODEL_BINDING"):
        wire()
    mechanics["open_pin_prediction"]=replace(out,automatic_physics_activation=True)
    with pytest.raises(QualificationError,match="MODEL_BINDING"):
        wire()
