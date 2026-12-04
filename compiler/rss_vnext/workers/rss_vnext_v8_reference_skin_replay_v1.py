from __future__ import annotations

"""Exact V8 MIRA replay on the reference domain; bind geometry stays indexed."""
import torch
from compiler.realsas_compiler_core.types import QualificationError
from models.rss_vnext.embedded_mira_decoder_v1 import load_embedded_mira_decoder_v1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from models.rss_vnext.hierarchical_skin_field_v1 import axis_joint_group_ids_v1
from models.axis.rig_program_model_v6 import RigTokenKindV6,AXISSequenceV6
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.material_bind_relation_v1 import reference_skin_from_bind_relation_v1
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
from .rss_vnext_raw_mesh_admission_v1 import measure_bind_reference_static_v1
from compiler.realsas_compiler_core.hashing import content_sha256


@torch.no_grad()
def replay_v8_reference_skin_and_static_v1(outcome,*,source,model_config,decoder_bytes,
        trusted_checkpoint_sha256,trusted_decoder_sha256,trusted_config_sha256,
        max_weights,replay_atol=5e-5,reference_atol=5e-5,_return_replay_tensors=False):
    """Independent embedded decoder on archived conditioning, not full model replay.

    Caller must get trusted release pins from the actual admitted release.
    CPU decode compares exact nonzero support and numerical weights; never
    renormalize, drop influences, or transfer to different topology.
    """
    import math
    if (model_config.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or not model_config.uses_reciprocal_skin
            or outcome.get("authority") not in ("UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
                "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION")
            or type(max_weights) is not int or max_weights<1
            or any(type(t) not in (float,int) or not math.isfinite(t) or not 0<t<=5e-5
                   for t in (replay_atol,reference_atol))):
        raise QualificationError("V8_REFERENCE_SKIN_REPLAY_DOMAIN")
    m=outcome["mechanics"]; seq=m["seq"]; b=outcome["bind_relation"]
    a=outcome["reference_view"].xyz
    f=outcome.get("faces",outcome.get("bind_faces"))
    w=m["hard"]
    n=a.shape[1]; j=m["joint_xyz"].shape[0]
    if (a.shape!=(1,n,3) or not n or not j or n*j>max_weights or w.shape!=(1,n,j)
            or f.ndim!=2 or f.shape[-1]!=3 or f.dtype!=torch.long or not len(f)
            or bool(((f<0)|(f>=n)).any()) or b.xyz.shape!=(n,3)
            or not bool(torch.isfinite(w).all()) or bool((w<0).any())
            or bool(((w.sum(-1)-1).abs()>1e-5).any())):
        raise QualificationError("V8_REFERENCE_SKIN_REPLAY_ADDRESS_OR_BUDGET")
    from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    qualify_humanoid_skin_capacity_v1(vertex_count=n,joint_count=j)
    if axis_sequence_digest_v1(AXISSequenceV6.from_events(m["events"],device=seq.kind_ids.device))!=axis_sequence_digest_v1(seq):
        raise QualificationError("V8_REFERENCE_SKIN_EVENT_DRIFT")
    grid,parents=axis_joint_rest_from_sequence_v1(seq,model_config.axis_config())
    if tuple(parents)!=tuple(m["parents"]) or bool((grid.abs()>1+1e-9).any()):
        raise QualificationError("V8_REFERENCE_SKIN_PARENT_DRIFT")
    adapter=outcome["axis_grid_adapter"]
    joints=adapter.to_anatomical(grid).to(a)
    if not torch.equal(joints,m["joint_xyz"]):
        raise QualificationError("V8_REFERENCE_SKIN_PIVOT_DRIFT")
    codes=seq.skin_code_ids[0,seq.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE)].reshape(
        1,j,model_config.skin_tokens_per_joint)
    if not torch.equal(codes,m["code_ids"]):
        raise QualificationError("V8_REFERENCE_SKIN_FSQ_DRIFT")
    decoder,codec=load_embedded_mira_decoder_v1(decoder_bytes,
        expected_parent_unified_checkpoint_sha256=trusted_checkpoint_sha256,
        expected_subcheckpoint_sha256=trusted_decoder_sha256,
        expected_model_config_sha256=trusted_config_sha256,model_config=model_config)
    def cpu(x): return x.detach().cpu().contiguous()
    actual=decoder.decode_discrete_skin_v1(cpu(m["context"]).float(),cpu(a).float(),
        cpu(m["joints"]).float(),cpu(codes),vertex_normals=cpu(m["normals"]).float(),
        joint_group_ids=cpu(axis_joint_group_ids_v1(seq))[None],faces=cpu(f),
        joint_xyz=cpu(joints)[None].float(),joint_parents=torch.tensor(parents,dtype=torch.long)[None])
    claimed=cpu(w).float()
    if (actual.shape!=claimed.shape or not bool(torch.isfinite(actual).all())
            or bool((actual<0).any()) or bool(((actual.sum(-1)-1).abs()>1e-5).any())
            or not torch.equal(actual>0,claimed>0)):
        raise QualificationError("V8_REFERENCE_SKIN_REPLAY_SUPPORT_DRIFT")
    error=float((actual-claimed).abs().max())
    if error>replay_atol:
        raise QualificationError("V8_REFERENCE_SKIN_REPLAY_WEIGHT_DRIFT")
    # Recompute actual LBS on producer device for claimed-output exactness;
    # independently decoded CPU rows must agree within explicit tolerance.
    from .rss_vnext_v8_bind_program_v1 import _array
    mat=reference_skin_from_bind_relation_v1(b,m["joint_xyz"],outcome["reference_basis"])
    ref=bind_to_canonical_v1(b.xyz,actual[0].to(b.xyz),mat)
    reference_error=float((ref-outcome["canonical_xyz"]).abs().max())
    if not math.isfinite(reference_error) or reference_error>reference_atol:
        raise QualificationError("V8_REFERENCE_SKIN_LBS_REPLAY_DRIFT")
    static=measure_bind_reference_static_v1(source=source,bind_xyz=_array(b.xyz),
        reference_xyz=_array(ref),faces=cpu(f).numpy())
    result=dict(schema="RealSaS.RSSvNext.V8ReferenceSkinAndStaticReplay.v1",
        checkpoint_sha256=trusted_checkpoint_sha256,decoder_sha256=codec.checkpoint_hash,
        config_sha256=trusted_config_sha256,axis_sequence_sha256=axis_sequence_digest_v1(seq),
        adapter_sha256=adapter.sha256(),faces_sha256=tensor_sha256_v1(f),
        reference_xyz_sha256=tensor_sha256_v1(a),bind_xyz_sha256=tensor_sha256_v1(b.xyz),
        context_sha256=tensor_sha256_v1(m["context"]),joint_hidden_sha256=tensor_sha256_v1(m["joints"]),
        normals_sha256=tensor_sha256_v1(m["normals"]),code_ids_sha256=tensor_sha256_v1(codes),
        replayed_hard_skin_sha256=tensor_sha256_v1(actual),
        replayed_reference_xyz_sha256=tensor_sha256_v1(ref),
        weight_max_abs_error=error,reference_max_abs_error=reference_error,
        exact_nonzero_support=True,static=static,full_model_replayed=False,
        compiler_admission=False,skin_admission=False)
    result["replay_sha256"]=content_sha256(result)
    if _return_replay_tensors:
        return result,actual,ref,codec
    return result
