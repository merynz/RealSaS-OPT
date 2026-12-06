"""Lower final V8 bind geometry to the existing canonical rig and skin IRs.

All three consumers reopen the SAME Attempt release and immutable source.
No new model inference, topology/weight transfer, control or constraint synthesis.
Reference AXIS controls use the existing learned control-event bind relation.
Target joints are affected joints, not coordinate hosts. Identity-oriented
Compiler rest frames preserve control-local anchor offsets.
"""
from dataclasses import replace
import torch

from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.rig_program_ir_v1 import (
    qualify_rig_program_v1,seal_rig_program_proposal_v1,
)
from compiler.realsas_compiler_core.skin_code_ir_v1 import (
    seal_skin_code_proposal_v1,validate_skin_code_proposal_v1,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import validate_rig_constraint_operator_v1
from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_from_dict_v1
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import mint_canonical_rig_v2
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import mint_canonical_skin_v2
from compiler.realsas_compiler_core.carrier_skin_v1 import qualify_carrier_skin_v1
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6,RigTokenKindV6
from models.axis.rig_program_decode_v6 import AXISV6CodecBinding,decode_axis_v6_events
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.mira.conditioning_v6 import build_mira_conditioning_v6,carrier_skin_proposal_from_decoded_v6
from .rss_vnext_final_record_archive_v1 import SEQ_FIELDS,_unpack,_require_close,_pose
from .rss_vnext_final_record_transport_v1 import load_single_reference_mesh_parents_v1,SCENE
from .rss_vnext_raw_mesh_admission_v1 import admit_final_record_single_observation_mesh_v1
from .rss_vnext_rig_executor_v3 import _seal
from .rss_vnext_rig_executor_v4 import _json,CANONICAL_MESH,STATIC_QUALIFICATION

RIG="RealSaS.CanonicalRigIR"
CODE="RealSaS.SkinCodeProposalIR"
PROGRAM="RealSaS.QualifiedRigProgramIR"
RIG_RECEIPT="RealSaS.RSSvNextCanonicalRigCompileReceipt"
RIG_TYPES=(RIG,CODE,PROGRAM,RIG_RECEIPT)
SCHEMA="RealSaS.RSSvNext.FinalRecordBindRigCompileReceipt.v1"


def _events(seq):
    def value(k,i):
        return getattr(seq,k)[0,i].tolist()
    return tuple(RigProgramEventV6(kind=RigTokenKindV6(value("kind_ids",i)),
        coord_indices=tuple(value("coord_indices",i)),pointer_a=value("pointer_a",i),
        pointer_b=value("pointer_b",i),pointer_c=value("pointer_c",i),
        aux_type_id=value("aux_type_ids",i),dof_mask=tuple(value("dof_masks",i)),
        frame_6d=tuple(value("frame_6d",i)),scalar_params=tuple(value("scalar_params",i)),
        skin_code_id=value("skin_code_ids",i),anchor_parent_kind=value("anchor_parent_kind",i))
        for i in range(seq.kind_ids.shape[1]))


def _tuple(x):
    return tuple(float(a) for a in x)


def _transport_bind_program(program,t,*,tol):
    """Replace only coordinate fields with the verified learned bind relation.

    AXIS/CanonicalRig bases are ROWS of axes; the model relation uses columns.
    AXIS anchor vectors are expressed in the physical host-local basis.
    Canonical socket runtime consumes bind-world offsets, so joint-host
    vectors must be rotated once by the bind basis (columns).
    Control coordinates come from the separately transported learned relation.
    Targets and parent controls retain their original program semantics.
    No source contact/attachment authority is inferred.
    """
    bj=t["bind_joint_xyz"].double();bb=t["bind_joint_basis"].double()
    rj=t["reference_joint_xyz"].double();rb=t["reference_basis"].double()
    ids={j.proposal_joint_id:i for i,j in enumerate(program.joints)}
    if len(ids)!=len(bj):
        raise QualificationError("FINAL_RECORD_BIND_JOINT_ADDRESS_DRIFT")
    joints=[];frames=[]
    for j in program.joints:
        i=ids[j.proposal_joint_id]
        _require_close(torch.tensor(j.P,dtype=torch.double),rj[i],tol,"FINAL_RECORD_REFERENCE_JOINT_DRIFT")
        joints.append(replace(j,P=_tuple(bj[i])))
    for f in program.local_frames:
        i=ids[f.proposal_joint_id]
        _require_close(torch.tensor(f.basis,dtype=torch.double),rb[i].T,tol,"FINAL_RECORD_REFERENCE_BASIS_DRIFT")
        frames.append(replace(f,basis=tuple(_tuple(row) for row in bb[i].T),
            metadata={**f.metadata,"coordinate_space":"LEARNED_BIND_FRAME"}))
    controls=[]
    # Archive replay has already bound these rows to actual CONTROL events.
    # Direct callers still validate coordinates, proper rotations and parents.
    if program.controls:
        from .rss_vnext_final_record_archive_v1 import CONTROL_FIELDS,_proper
        if not CONTROL_FIELDS<=set(t):
            raise QualificationError("FINAL_RECORD_CONTROL_RELATION_REQUIRED")
        cb=t["bind_control_xyz"].double();cr=t["reference_control_xyz"].double()
        rr=t["reference_control_rotation"].double()
        nc=len(program.controls)
        if (cb.shape!=(nc,3) or cr.shape!=(nc,3) or rr.shape!=(nc,3,3)
                or not bool(torch.isfinite(cb).all() and torch.isfinite(cr).all())):
            raise QualificationError("FINAL_RECORD_CONTROL_RELATION_DOMAIN")
        _proper(rr,tol)
        ci={c.proposal_control_id:i for i,c in enumerate(program.controls)}
        parent=tuple(-1 if c.parent_proposal_control_id is None else ci[c.parent_proposal_control_id]
                     for c in program.controls)
        if tuple(t["control_parent_indices"].tolist())!=parent:
            raise QualificationError("FINAL_RECORD_CONTROL_PARENT_DRIFT")
        for i,c in enumerate(program.controls):
            _require_close(torch.tensor(c.rest_P,dtype=torch.double),cr[i],tol,
                "FINAL_RECORD_CONTROL_REFERENCE_DRIFT")
            controls.append(replace(c,rest_P=_tuple(cb[i]),metadata={**c.metadata,
                "bind_transport":"LEARNED_CONTROL_EVENT_RELATION_V1",
                "reference_rotation_columns":rr[i].tolist(),
                "reference_control_xyz":cr[i].tolist(),
                "control_rest_basis":"IDENTITY",
                "attachment_host_truth_qualified":False}))
    # Runtime uses the same relative rotation and rest-world offset as LBS.
    # Do not reparent an anchor, infer contact, or apply the reference basis
    # twice. The original host-local vector remains available as evidence.
    from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import transport_reference_host_local_anchor_v1
    anchors=[]
    for anchor in program.attachment_anchors:
        jid=anchor.parent_proposal_joint_id;cid=anchor.parent_proposal_control_id
        if (jid is None)==(cid is None):
            raise QualificationError("FINAL_RECORD_ANCHOR_HOST_DOMAIN")
        if jid is not None:
            if jid not in ids:raise QualificationError("FINAL_RECORD_ANCHOR_JOINT_ADDRESS")
            i=ids[jid]
            replay=transport_reference_host_local_anchor_v1(bind_origin=bj[i],bind_basis=bb[i],
                reference_origin=rj[i],reference_basis=rb[i],host_local_P=anchor.local_P)
            anchors.append(replace(anchor,local_P=_tuple(replay["bind_rest_world_offset"]),metadata={
                **anchor.metadata,"host_local_P":list(anchor.local_P),
                "offset_coordinate_space":"BIND_REST_WORLD_OFFSET",
                "reference_world_P":replay["reference_world_point"].tolist(),
                "attachment_host_truth_qualified":False}))
        else:
            if not program.controls or cid not in ci:
                raise QualificationError("FINAL_RECORD_ANCHOR_CONTROL_ADDRESS")
            # Control rest basis is identity by ABI. Its vector is already
            # the correct rest-world offset; preserve the exact old row.
            anchors.append(anchor)
    return seal_rig_program_proposal_v1(replace(program,joints=tuple(joints),local_frames=tuple(frames),
        controls=tuple(controls),attachment_anchors=tuple(anchors),metadata={**program.metadata,
            "coordinate_space":"ANATOMICAL_BIND_V1",
            "reference_program_sha256":program.proposal_lineage_hash,
            "bind_transport_policy":"EXACT_LEARNED_BIND_PIVOTS_FRAMES_CONTROL_EVENT_RELATION_V3",
            "attachment_host_truth_qualified":False}))


def lower_final_bind_rig_v1(mesh,t,receipt,consumer):
    seq=AXISSequenceV6(**{k:t["axis_"+k] for k in SEQ_FIELDS})
    seq.validate(consumer.axis_config)
    codec=consumer.mira_decoder.codec
    pin=consumer.reconstruction_checkpoint_sha256
    if type(pin) is not str or len(pin)!=64 or any(c not in "0123456789abcdef" for c in pin):
        raise QualificationError("FINAL_RECORD_MIRA_RECONSTRUCTION_CHECKPOINT_REQUIRED")
    # Actual inner checkpoint bytes contain the exact MIRA module. No claim
    # of an independently serialized embedded subcheckpoint.
    binding=AXISV6CodecBinding(codec.architecture_id,pin,codec.config.vocab_size,codec.config.tokens_per_joint)
    grid=receipt["archive"]["axis_grid"]
    adapter=CanonicalGridAdapterV1(t["axis_grid_center"],grid["radius_inf"],grid["fill"])
    events=_events(seq)
    graph=None
    if getattr(consumer.axis_config,"allow_deform_forest",False):
        from dataclasses import asdict
        from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import validate_native_v8_deform_graph_v1
        cfg=consumer.mira_decoder.cfg
        if cfg.axis_config()!=consumer.axis_config:
            raise QualificationError("FINAL_RECORD_FOREST_CONFIG_DRIFT")
        graph=validate_native_v8_deform_graph_v1(tuple(asdict(e) for e in events),model_config=cfg)
    p,codes=decode_axis_v6_events(events,config=consumer.axis_config,
        normalization_center=tuple(adapter.center.tolist()),normalization_scale=1./adapter.factor,
        canonical_adapter=adapter,mesh_lineage_hash=mesh.mesh_lineage_hash,
        feature_evidence_binding_hash=mesh.source_evidence_binding_hash,
        carrier_evidence_hash=mesh.carrier_evidence_hash,carrier_topology_hash=mesh.carrier_topology_hash,
        carrier_geometry_hash=mesh.carrier_geometry_hash,model_provenance="RSS.vNext:"+consumer.binding.checkpoint_sha256,
        codec_binding=binding)
    reference_hash=p.proposal_lineage_hash
    p=_transport_bind_program(p,t,tol=consumer.budget.numeric_tolerance)
    codes=seal_skin_code_proposal_v1(replace(codes,rig_program_proposal_hash=p.proposal_lineage_hash,
        metadata={**codes.metadata,"codec_checkpoint_scope":"INNER_RECONSTRUCTION_CHECKPOINT_CONTAINS_MIRA"}))
    for c in p.constraints:
        validate_rig_constraint_operator_v1(operator_id=c.operator_id,
            input_control_count=len(c.input_proposal_control_ids),output_joint_count=len(c.output_proposal_joint_ids),
            has_chain=c.proposal_chain_id is not None,parameters=c.parameters)
    qualified=qualify_rig_program_v1(p)
    validate_skin_code_proposal_v1(codes,expected_proposal_joint_ids=tuple(j.proposal_joint_id for j in p.joints),
        expected_rig_program_proposal_hash=p.proposal_lineage_hash)
    rig=mint_canonical_rig_v2(mesh,qualified_program=qualified)
    if graph is not None:
        # Check actual minted canonical parents, root set and skin-code row
        # identity against the persisted causal graph; no sorted-root guess.
        order={v.canonical_joint_id:i for i,v in enumerate(rig.joints)}
        parents=tuple(-1 if v.parent_canonical_joint_id is None else order[v.parent_canonical_joint_id]
            for v in rig.joints)
        root_ids=tuple(sorted(rig.joints[i].canonical_joint_id for i in graph["root_indices"]))
        if (parents!=graph["parents"] or rig.deform_root_joint_ids!=root_ids
                or tuple(v.source_proposal_joint_id for v in rig.joints)
                    !=tuple(row.proposal_joint_id for row in codes.rows)):
            raise QualificationError("FINAL_RECORD_FOREST_LOWERING_ADDRESS_DRIFT")
    return rig,codes,qualified,reference_hash


def _parents(request,read_object,consumer,*,skin=False):
    extras=(CANONICAL_MESH,STATIC_QUALIFICATION,*(RIG_TYPES if skin else ()))
    source_ref,refs,source,source_pin,receipt,arrays=load_single_reference_mesh_parents_v1(
        request,read_object=read_object,consumer=consumer,extra_types=extras,versions={RIG:"v2"})
    mesh,static,witness=admit_final_record_single_observation_mesh_v1(source=source,arrays=arrays,
        receipt=receipt,scene_digest=refs[SCENE]["content_sha256"],binding=consumer.binding,
        budget=consumer.budget,axis_config=consumer.axis_config,source_rgba_sha256=source_pin,
        mira_decoder=consumer.mira_decoder,policy=consumer.static_observation_policy)
    if (mesh is None or static is None
            or canonical_mesh_from_dict_v1(_json(refs[CANONICAL_MESH],read_object)).mesh_lineage_hash!=mesh.mesh_lineage_hash
            or content_sha256(_json(refs[STATIC_QUALIFICATION],read_object))!=content_sha256(static.to_dict())):
        raise QualificationError("FINAL_RECORD_CANONICAL_BIND_MESH_NOT_REPRODUCIBLE")
    # Bytes were independently replayed above; unpack exact same checked CAS.
    t=_unpack(arrays,receipt["archive"]["tensors"],consumer.budget)
    return source_ref,refs,receipt,mesh,t,witness


def _rig_receipt(source_ref,receipt,mesh,rig,codes,qualified,reference_hash,consumer):
    w=dict(schema=SCHEMA,original_source_content_sha256=source_ref["content_sha256"],
        source_binding_sha256=receipt["source_binding_sha256"],unified_checkpoint_sha256=consumer.binding.checkpoint_sha256,
        reconstruction_checkpoint_sha256=consumer.reconstruction_checkpoint_sha256,
        archive_sha256=receipt["archive_sha256"],canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
        canonical_rig_lineage_hash=rig.rig_lineage_hash,skin_code_proposal_hash=codes.proposal_lineage_hash,
        qualified_program_sha256=qualified.qualification_hash,reference_program_sha256=reference_hash,
        source_3d_joint_teacher_claimed=False,control_bind_host_truth_qualified=False,
        model_socket_face_replay={"state":"NO_MODEL_SOCKET_FACE_EVIDENCE","candidate_count":0,
                                  "abstain_count":0,"attachment_qualified":False},
        product_revision_minted=False)
    return dict(w,receipt_hash=content_sha256(w))


def execute_single_reference_rig_v1(request,*,read_object,put_bytes,consumer):
    src,refs,receipt,mesh,t,witness=_parents(request,read_object,consumer)
    rig,codes,qualified,refhash=lower_final_bind_rig_v1(mesh,t,receipt,consumer)
    w=_rig_receipt(src,receipt,mesh,rig,codes,qualified,refhash,consumer)
    return dict(capability_id="product.rig",status="PASS",failure=None,diagnostics=w,outputs=[
        _seal(rig,role="canonical_rig",kind=RIG,version="v2",put_bytes=put_bytes),
        _seal(codes,role="skin_code_proposal",kind=CODE,version="v1",put_bytes=put_bytes),
        _seal(qualified,role="qualified_rig_program",kind=PROGRAM,version="v1",put_bytes=put_bytes),
        _seal(w,role="rss_rig_rebind_receipt",kind=RIG_RECEIPT,version="v1",put_bytes=put_bytes)])


def execute_single_reference_skin_v1(request,*,read_object,put_bytes,consumer):
    from .rss_vnext_skin_executor_v3 import _qualification_policy
    src,refs,receipt,mesh,t,witness=_parents(request,read_object,consumer,skin=True)
    rig,codes,qualified,refhash=lower_final_bind_rig_v1(mesh,t,receipt,consumer)
    w=_rig_receipt(src,receipt,mesh,rig,codes,qualified,refhash,consumer)
    for kind,obj in ((RIG,rig.to_dict()),(CODE,codes.to_dict()),(PROGRAM,qualified.to_dict()),(RIG_RECEIPT,w)):
        if content_sha256(_json(refs[kind],read_object))!=content_sha256(obj):
            raise QualificationError("FINAL_RECORD_CANONICAL_RIG_PARENT_DRIFT:"+kind)
    n,j=t["skin"].shape[1:]
    if (len(mesh.vertices)!=n or len(rig.joints)!=j
            or any(v.source_candidate_vertex_id!=f"RSSV:{i:08d}" for i,v in enumerate(mesh.vertices))
            or any(v.source_proposal_joint_id!=f"P:J:{i:04d}" for i,v in enumerate(rig.joints))):
        raise QualificationError("FINAL_RECORD_CANONICAL_SKIN_ADDRESS_DRIFT")
    hard=t["skin"][0];cfg=consumer.mira_decoder.cfg
    conditioning=build_mira_conditioning_v6(mesh,rig,device=torch.device("cpu"))
    dense=carrier_skin_proposal_from_decoded_v6(hard,conditioning,
        model_provenance="RSSVNEXT:"+consumer.reconstruction_checkpoint_sha256,max_influences=cfg.skin_max_influences)
    policy=_qualification_policy(request["capability_metadata"])
    if policy["max_influences"]<cfg.skin_max_influences:
        raise QualificationError("FINAL_RECORD_SKIN_INFLUENCE_POLICY_DRIFT")
    qs=qualify_carrier_skin_v1(conditioning.carrier,conditioning.skeleton,dense,**policy)
    skin=mint_canonical_skin_v2(mesh,rig,qualified_skin=qs,skin_code_proposal_hash=codes.proposal_lineage_hash,
        skin_codec_architecture_id=codes.codec_architecture_id,skin_codec_checkpoint_hash=codes.codec_checkpoint_hash)
    # Existing simplex court may normalize rounding residuals. Recheck the
    # actual DEPLOYED coefficients, including zero support and posed geometry.
    vertices={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    joints={v.canonical_joint_id:i for i,v in enumerate(rig.joints)}
    deployed=torch.zeros_like(hard,dtype=torch.double)
    for row in skin.rows:
        i=vertices[row.canonical_mesh_vertex_id]
        for jid,weight in row.influences: deployed[i,joints[jid]]=weight
    tol=consumer.budget.numeric_tolerance
    if not torch.equal(deployed>0,hard>0):
        raise QualificationError("FINAL_RECORD_DEPLOYED_SKIN_SUPPORT_DRIFT")
    _require_close(deployed,hard,tol,"FINAL_RECORD_DEPLOYED_SKIN_WEIGHT_DRIFT")
    order={v.canonical_joint_id:i for i,v in enumerate(rig.joints)}
    parents=tuple(-1 if v.parent_canonical_joint_id is None else order[v.parent_canonical_joint_id] for v in rig.joints)
    for matrix,xyz in (("reference_skin_matrices","reference_replay_xyz"),("observation_matrices","observation_xyz")):
        replay=_pose(t[matrix],t["bind_xyz"],deployed,parents,tol,consumer.budget.chunk)
        _require_close(replay,t[xyz],tol,"FINAL_RECORD_DEPLOYED_SKIN_POSE_DRIFT")
    from compiler.realsas_compiler_core.component_part_skin_evidence_v1 import canonical_component_part_skin_evidence_v1
    from dataclasses import asdict
    part=canonical_component_part_skin_evidence_v1(mesh=mesh,rig=rig,skin=skin,
        control_events=tuple(asdict(e) for e in _events(AXISSequenceV6(**{k:t["axis_"+k] for k in SEQ_FIELDS}))))
    report=dict(schema="RealSaS.RSSvNext.FinalRecordCanonicalSkinReplayReceipt.v1",
        original_source_content_sha256=src["content_sha256"],unified_checkpoint_sha256=consumer.binding.checkpoint_sha256,
        reconstruction_checkpoint_sha256=consumer.reconstruction_checkpoint_sha256,
        archive_sha256=receipt["archive_sha256"],canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
        canonical_rig_lineage_hash=rig.rig_lineage_hash,deform_structure_hash=rig.deform_structure_hash,
        canonical_skin_lineage_hash=skin.skin_lineage_hash,
        discrete_skin_max_abs_replay_error=witness["replay"]["fsq_max_abs_replay_error"],
        deployed_skin_max_abs_delta=float((deployed-hard.double()).abs().max()),
        deployed_reference_observation_replay=True,component_part_skin_evidence=part,
        nearest_neighbor_transfer=False,compiler_code_repair_performed=False,
        source_skin_truth_claimed=False,contact_and_pose_qualified=False,product_revision_minted=False)
    report["receipt_hash"]=content_sha256(report)
    return dict(capability_id="product.skin",status="PASS",failure=None,diagnostics=report,outputs=[
        _seal(skin,role="canonical_skin",kind="RealSaS.CanonicalSkinIR",version="v2",put_bytes=put_bytes),
        _seal(dense,role="exact_discrete_skin_dense_proposal",kind="RealSaS.CarrierSkinProposalIR",version="v1",put_bytes=put_bytes),
        _seal(qs,role="qualified_carrier_skin",kind="RealSaS.QualifiedCarrierSkinIR",version="v1",put_bytes=put_bytes),
        _seal(report,role="rss_skin_replay_receipt",kind="RealSaS.RSSvNextCanonicalSkinReplayReceipt",version="v1",put_bytes=put_bytes)])
