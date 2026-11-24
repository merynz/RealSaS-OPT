from dataclasses import replace
import pytest
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.mechanics_neural_attachment_candidates_v1 import (
    measure_neural_attachment_candidates_v1,replay_neural_attachment_candidates_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_controllable_puppet_runtime_v1 import qualified_synthetic_bundle


def _receipts():
    b=qualified_synthetic_bundle()
    r={"schema":"RealSaS.RSSvNext.RawCanonicalRigCompileReceipt.v1",
       "canonical_mesh_lineage_hash":b.mesh.mesh_lineage_hash,
       "canonical_rig_lineage_hash":b.rig.rig_lineage_hash,
       "unified_checkpoint_sha256":"a"*64,"original_source_content_sha256":"b"*64,
       "model_socket_face_replay":{"state":"NO_MODEL_SOCKET_FACE_EVIDENCE"}}
    r["receipt_hash"]=content_sha256(r)
    s={"schema":"RealSaS.RSSvNext.RawCanonicalSkinReplayReceipt.v1",
       "canonical_mesh_lineage_hash":b.mesh.mesh_lineage_hash,
       "canonical_rig_lineage_hash":b.rig.rig_lineage_hash,
       "canonical_skin_lineage_hash":b.skin.skin_lineage_hash,
       "unified_checkpoint_sha256":"a"*64,"original_source_content_sha256":"b"*64}
    args=dict(mesh=b.mesh,rig=b.rig,skin=b.skin,rig_receipt=r)
    s["neural_attachment_candidates"]=measure_neural_attachment_candidates_v1(**args)
    s["receipt_hash"]=content_sha256(s)
    return args,s


def test_no_model_socket_is_not_contact_or_mode_authority():
    args,s=_receipts()
    replay=replay_neural_attachment_candidates_v1(**args,skin_receipt=s)
    assert replay["rows"]==[]
    assert replay["attachment_qualified"] is False


def test_rehashed_candidate_authority_is_not_replay_authority():
    args,s=_receipts()
    s["neural_attachment_candidates"]["attachment_qualified"]=True
    s["receipt_hash"]=content_sha256({k:v for k,v in s.items() if k!="receipt_hash"})
    with pytest.raises(QualificationError,match="CANDIDATE_REPLAY_DRIFT"):
        replay_neural_attachment_candidates_v1(**args,skin_receipt=s)
