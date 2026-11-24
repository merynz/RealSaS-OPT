import torch
import pytest
from types import SimpleNamespace
from models.rss_vnext.native_live_attachment_face_v1 import (
    live_native_socket_loss_v1,ADMISSION,SEMANTICS,
)
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from models.rss_vnext.attachment_face_correspondence_v1 import (
    RSSvNextSocketFaceNeuralOutputV1,mesh_topology_digest_v1,
    axis_sequence_digest_v1,_digest_tensor,
)
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6,RigTokenKindV6


def _case():
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,.1],[1.,0.,.1],[0.,1.,.1]])
    f=torch.tensor([[0,1,2],[3,4,5]])
    w=NativeFaceLayerSamplesV1(v,f,torch.tensor([0,1]),torch.tensor([4,9]),
        torch.tensor([0,1]),torch.full((2,3),1/3),"a"*64,"b"*64)
    seq=AXISSequenceV6.from_events([RigProgramEventV6(RigTokenKindV6.BOS)],device=torch.device("cpu"))
    mesh=SimpleNamespace(topology_token_ids=(),faces=f.flip(0),face_component_ids=torch.tensor([0,1]),
        vertex_component_ids=torch.tensor([1,1,1,0,0,0]),rest_vertices_iris=v[None])
    output=RSSvNextSocketFaceNeuralOutputV1((1,),(0,),
        torch.zeros(1,3,requires_grad=True),torch.zeros(1,3,requires_grad=True),
        mesh.face_component_ids,torch.zeros(2,2),None,
        mesh_topology_digest_v1(mesh),axis_sequence_digest_v1(seq))
    target=torch.tensor([[0,1]]); mask=torch.ones(1,2,dtype=torch.bool)
    receipt=dict(admission_status=ADMISSION,source_semantics=SEMANTICS,
        source_asset_sha256="a"*64,dataset_manifest_sha256="c"*64,source_qualification_key="case",
        native_face_witness_sha256=w.receipt_sha256(),axis_teacher_sequence_sha256=axis_sequence_digest_v1(seq),
        source_face_targets_sha256=_digest_tensor(target),source_face_mask_sha256=_digest_tensor(mask),
        source_native_directed_contact_reviewed=True,source_native_face_addresses_verified=True,
        source_no_face_labels_explicitly_verified=True,generated_views_as_attachment_truth=False)
    return dict(output=output,mesh=mesh,sequence=seq,witness=w,source_face_targets=target,
        source_face_mask=mask,receipt=receipt,source_asset_sha256="a"*64,
        dataset_manifest_sha256="c"*64,source_qualification_key="case",student_to_native=(9,4))


def test_native_socket_live_reordered_faces_and_gradient():
    args=_case()
    result=live_native_socket_loss_v1(**args)
    assert (result.eligible_held,result.eligible_holder,result.eligible_negative)==(1,1,0)
    result.loss.backward()
    assert args["output"].held_face_logits.grad[0,1]<0
    assert args["output"].holder_face_logits.grad[0,0]<0


def test_native_socket_missing_correspondence_never_none_label():
    args=_case(); args["student_to_native"]=None
    result=live_native_socket_loss_v1(**args)
    assert result.loss is None and result.eligible_negative==0


def test_native_socket_receipt_drift_rejected():
    args=_case(); args["receipt"]["source_native_directed_contact_reviewed"]=False
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        live_native_socket_loss_v1(**args)
