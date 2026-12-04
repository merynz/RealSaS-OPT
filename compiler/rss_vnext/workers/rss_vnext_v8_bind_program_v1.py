from __future__ import annotations

"""V8 exact-address bridge to the existing Compiler IR and solver.

Requires an already independently admitted canonical bind mesh. Does not
mint mesh authority, repair topology, change event relations, or rebind skin.
"""
from dataclasses import replace
import numpy as np
import torch
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    CanonicalMeshIR,canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1,
)
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import mint_canonical_rig_v2
from compiler.realsas_compiler_core.rig_program_ir_v1 import (
    seal_rig_program_proposal_v1,qualify_rig_program_v1,
)
from compiler.realsas_compiler_core.skin_code_ir_v1 import (
    seal_skin_code_proposal_v1,validate_skin_code_proposal_v1,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import validate_rig_constraint_operator_v1
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import evaluate_rigid_reference_program_v1
from compiler.realsas_compiler_core.hashing import content_sha256
from models.axis.rig_program_decode_v6 import decode_axis_v6_events
from models.axis.rig_program_model_v6 import AXISSequenceV6
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.material_reference_anchor_v1 import replay_reference_anchors_v1


def _array(x):
    return x.detach().double().cpu().numpy()


def _vec(x):
    return tuple(map(float,x))


def _mat(x):
    return tuple(_vec(row) for row in x)


def exact_bind_mesh_rows_v1(mesh,xyz,faces):
    """Existing raw mesh ID ABI; no spatial correspondence or face reorder."""
    if (type(mesh) is not CanonicalMeshIR
            or mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
            or mesh.metadata.get("authority")!="COMPILER_CANONICAL_MESH"):
        raise QualificationError("V8_BIND_MESH_PARENT_REQUIRED")
    validate_canonical_mesh_domain_v1(mesh)
    x=np.asarray(xyz); f=np.asarray(faces)
    if (x.ndim!=2 or x.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3
            or not np.issubdtype(f.dtype,np.integer) or not np.isfinite(x).all()
            or np.any(f<0) or np.any(f>=len(x))):
        raise QualificationError("V8_BIND_INDEX_DOMAIN")
    by={v.source_candidate_vertex_id:v for v in mesh.vertices}
    ordered=tuple(by.get("RSSV:%08d"%i) for i in range(len(x)))
    if (len(by)!=len(x) or any(v is None for v in ordered)
            or not np.array_equal(np.asarray([v.P for v in ordered]),x)
            or len(f)!=len(mesh.faces)
            or any(tuple(ordered[int(i)].canonical_mesh_vertex_id for i in row)!=mesh.faces[k]
                   for k,row in enumerate(f))):
        raise QualificationError("V8_BIND_EXACT_MESH_ADDRESS_DRIFT")
    return ordered


@torch.no_grad()
def lower_v8_bind_program_v1(outcome,mesh,*,config,codec_binding,model_provenance,limits):
    """Reuse original AXIS decoder and Compiler rig mint, with bind coordinates.

    Source-free outcome must have been replayed against its actual model by
    caller. This function checks exact material addresses, not checkpoint
    provenance or static admission. Solver result remains diagnostic.
    """
    if outcome.get("authority") not in ("UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
            "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION"):
        raise QualificationError("V8_BIND_OUTCOME_REQUIRED")
    b=outcome["bind_relation"]; m=outcome["mechanics"]; cr=m["control_relation"]
    adapter=outcome["axis_grid_adapter"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    exact_bind_mesh_rows_v1(mesh,_array(b.xyz),faces.detach().cpu().numpy())
    if not torch.equal(outcome["bind_view"].xyz[0],b.xyz):
        raise QualificationError("V8_BIND_VIEW_DRIFT")
    seq=m["seq"]; events=m["events"]
    emitted=AXISSequenceV6.from_events(events,device=seq.kind_ids.device)
    if axis_sequence_digest_v1(emitted)!=axis_sequence_digest_v1(seq):
        raise QualificationError("V8_BIND_EVENT_REPLAY_DRIFT")
    p,codes=decode_axis_v6_events(events,config=config,
        normalization_center=tuple(adapter.center.tolist()),normalization_scale=1./adapter.factor,
        canonical_adapter=adapter,mesh_lineage_hash=mesh.mesh_lineage_hash,
        feature_evidence_binding_hash=mesh.source_evidence_binding_hash,
        carrier_evidence_hash=mesh.carrier_evidence_hash,carrier_topology_hash=mesh.carrier_topology_hash,
        carrier_geometry_hash=mesh.carrier_geometry_hash,model_provenance=model_provenance,
        codec_binding=codec_binding)
    a=_array(m["joint_xyz"]); r=_array(outcome["reference_basis"])
    bj,br=_array(b.joint_xyz),_array(b.joint_basis)
    if (len(p.joints)!=len(bj) or a.shape!=bj.shape or r.shape!=br.shape
            or len(p.controls)!=len(cr.bind_xyz)
            or not np.allclose([j.P for j in p.joints],a,atol=1e-6,rtol=1e-7)):
        raise QualificationError("V8_BIND_RIG_ADDRESS_DRIFT")
    ix={j.proposal_joint_id:i for i,j in enumerate(p.joints)}
    cx={c.proposal_control_id:i for i,c in enumerate(p.controls)}
    if tuple(-1 if j.parent_proposal_joint_id is None else ix[j.parent_proposal_joint_id]
             for j in p.joints)!=tuple(m["parents"]):
        raise QualificationError("V8_BIND_PARENT_DRIFT")
    if tuple(-1 if c.parent_proposal_control_id is None else cx[c.parent_proposal_control_id]
             for c in p.controls)!=cr.parent_indices:
        raise QualificationError("V8_BIND_CONTROL_PARENT_DRIFT")
    if len(p.controls) and not np.allclose([c.rest_P for c in p.controls],_array(cr.reference_xyz),
                                          atol=1e-6,rtol=1e-7):
        raise QualificationError("V8_BIND_CONTROL_REFERENCE_DRIFT")
    for frame in p.local_frames:
        if not np.allclose(np.asarray(frame.basis).T,r[ix[frame.proposal_joint_id]],atol=1e-6,rtol=0):
            raise QualificationError("V8_BIND_REFERENCE_BASIS_ABI_DRIFT")
    replay=replay_reference_anchors_v1(outcome,config)
    if len(replay["rows"])!=len(p.attachment_anchors):
        raise QualificationError("V8_BIND_ANCHOR_COVERAGE")
    anchors=[]
    for anchor,row in zip(p.attachment_anchors,replay["rows"]):
        if ("bind_rest_world_offset" not in row
                or not np.allclose(anchor.local_P,row["host_local_P"],atol=1e-7,rtol=1e-7)):
            raise QualificationError("V8_BIND_ANCHOR_FRAME_HOLD")
        anchors.append(replace(anchor,local_P=_vec(row["bind_rest_world_offset"]),
            metadata={**anchor.metadata,"offset_abi":"COMPILER_BIND_WORLD_OFFSET_V1"}))
    # Legacy FRAME basis stores axes as rows. Preserve that ABI for local DOF.
    p=seal_rig_program_proposal_v1(replace(p,
        joints=tuple(replace(j,P=_vec(bj[i])) for i,j in enumerate(p.joints)),
        local_frames=tuple(replace(f,basis=_mat(br[ix[f.proposal_joint_id]].T)) for f in p.local_frames),
        controls=tuple(replace(c,rest_P=_vec(_array(cr.bind_xyz)[i])) for i,c in enumerate(p.controls)),
        attachment_anchors=tuple(anchors),
        metadata={**p.metadata,"coordinate_space":"ANATOMICAL_BIND_V1",
                  "reference_event_coordinate_space":"ANATOMICAL_REFERENCE_V1",
                  "anchor_coordinate_policy":"COMPILER_BIND_WORLD_OFFSET_V1",
                  "reference_axis_sequence_sha256":axis_sequence_digest_v1(seq)}))
    # No new FSQ tokens: only the final rig program binding changes.
    codes=seal_skin_code_proposal_v1(replace(codes,rig_program_proposal_hash=p.proposal_lineage_hash))
    validate_skin_code_proposal_v1(codes,expected_proposal_joint_ids=tuple(ix),
        expected_rig_program_proposal_hash=p.proposal_lineage_hash)
    for q in p.constraints:
        validate_rig_constraint_operator_v1(operator_id=q.operator_id,
            input_control_count=len(q.input_proposal_control_ids),
            output_joint_count=len(q.output_proposal_joint_ids),
            has_chain=q.proposal_chain_id is not None,parameters=q.parameters)
    qualified=qualify_rig_program_v1(p)
    rig=mint_canonical_rig_v2(mesh,qualified_program=qualified)
    # Map by source proposal ID, not canonical enumeration.
    jt={j.canonical_joint_id:(a[ix[j.source_proposal_joint_id]],
        r[ix[j.source_proposal_joint_id]]@br[ix[j.source_proposal_joint_id]].T) for j in rig.joints}
    ct={c.canonical_control_id:(_array(cr.reference_xyz)[cx[c.source_proposal_control_id]],
        _array(cr.reference_rotation)[cx[c.source_proposal_control_id]]) for c in rig.controls}
    court=evaluate_rigid_reference_program_v1(rig,world_frames=ct,joint_targets=jt,limits=limits)
    return dict(rig=rig,program=p,codes=codes,reference_program=court,
        authority="EXACT_BIND_PROGRAM_STRUCTURAL_MINT_AND_REFERENCE_DIAGNOSTIC",
        compiler_admission=False,skin_admission=False,attachment_qualified=False)


def verify_v8_canonical_skin_rows_v1(outcome,mesh,rig,skin):
    """Compare an existing independently admitted skin to exact hard rows.
    Does not grant MIRA replay/skin qualification or prune small influences.
    """
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import (
        validate_canonical_skin_domain_v2,canonical_skin_lineage_hash_v2,
    )
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    ordered=exact_bind_mesh_rows_v1(mesh,_array(b.xyz),faces.detach().cpu().numpy())
    validate_canonical_skin_domain_v2(skin)
    if (skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
            or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or skin.deform_structure_hash!=rig.deform_structure_hash):
        raise QualificationError("V8_SKIN_PARENT_DRIFT")
    w=_array(m["hard"][0])
    joints={j.canonical_joint_id:int(j.source_proposal_joint_id.split(":")[-1]) for j in rig.joints}
    rows={row.canonical_mesh_vertex_id:row for row in skin.rows}
    if w.shape!=(len(ordered),len(joints)) or set(joints.values())!=set(range(w.shape[1])) or set(rows)!={v.canonical_mesh_vertex_id for v in ordered}:
        raise QualificationError("V8_SKIN_ADDRESS_DRIFT")
    for i,v in enumerate(ordered):
        actual=np.zeros(w.shape[1])
        for j,value in rows[v.canonical_mesh_vertex_id].influences:
            if j not in joints:
                raise QualificationError("V8_SKIN_JOINT_ADDRESS")
            actual[joints[j]]=value
        if not np.array_equal(actual,w[i]):
            raise QualificationError("V8_SKIN_HARD_ROW_DRIFT")
    return dict(mesh=mesh.mesh_lineage_hash,rig=rig.rig_lineage_hash,skin=skin.skin_lineage_hash,
        exact_hard_rows=True,skin_replay_qualification_minted=False)
