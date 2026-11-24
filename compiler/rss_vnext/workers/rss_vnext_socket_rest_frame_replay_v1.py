from __future__ import annotations

"""Rest-frame replay of model-selected socket proposals on canonical rig/mesh.

This records a resolved coordinate frame, not source contact or a rigid
attachment mode. All ownership/type/causal authorization remains separate.
"""
import numpy as np
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import solve_control_pose_v1
from compiler.realsas_compiler_core.mechanics_attachment_frames_v1 import evaluate_attachment_world_frames_v1
from compiler.realsas_compiler_core.types import QualificationError


def replay_socket_rest_frames_v1(*,mesh,rig,surface_proposal,events):
    from models.axis.rig_program_model_v6 import RigTokenKindV6
    if (rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or surface_proposal["canonical_mesh_lineage_hash"]!=mesh.mesh_lineage_hash
        or surface_proposal["proposal_hash"]!=content_sha256({
            k:v for k,v in surface_proposal.items() if k!="proposal_hash"})):
        raise QualificationError("RSS_VNEXT_SOCKET_REST_PARENT_DRIFT")
    anchor_by_source={a.source_proposal_anchor_id:a for a in rig.attachment_anchors}
    controls={c.canonical_control_id:c for c in rig.controls}
    ordinals={i:k for k,i in enumerate(
        i for i,e in enumerate(events) if e.kind==RigTokenKindV6.ANCHOR)}
    if len(ordinals)!=len(anchor_by_source) or len(anchor_by_source)!=len(rig.attachment_anchors):
        raise QualificationError("RSS_VNEXT_SOCKET_REST_ANCHOR_COVERAGE")
    rows=[]
    frames={}
    if surface_proposal["rows"]:
        # Use exactly the same zero-control rest solver as runtime. If the
        # rest solver cannot resolve a frame, leave the proposal unqualified.
        try:
            rest=solve_control_pose_v1(rig,())
            court=evaluate_attachment_world_frames_v1(rig,rest,control_state=())
            frames={f.canonical_anchor_id:f for f in court.frames}
        except QualificationError:
            frames={}
    for row in surface_proposal["rows"]:
        index=row["anchor_event_index"]
        if index not in ordinals:
            raise QualificationError("RSS_VNEXT_SOCKET_REST_EVENT_ADDRESS")
        anchor=anchor_by_source.get(f"P:A:{ordinals[index]:04d}")
        if anchor is None or anchor.parent_canonical_control_id not in controls:
            raise QualificationError("RSS_VNEXT_SOCKET_REST_CONTROL_ADDRESS")
        control=controls[anchor.parent_canonical_control_id]
        if control.source_proposal_control_id!=f"P:C:{row['socket_control_index']:04d}":
            raise QualificationError("RSS_VNEXT_SOCKET_REST_CONTROL_ORDER")
        f=frames.get(anchor.canonical_anchor_id)
        item={
            "anchor_event_index":index,"canonical_anchor_id":anchor.canonical_anchor_id,
            "canonical_control_id":control.canonical_control_id,
            "world_P":None,"world_basis":None,"orientation_authority":None,
            "held_socket_distance":None,"holder_socket_distance":None,
            "attachment_mode":"UNKNOWN","attachment_qualified":False,
            "state":"ABSTAIN_PARENT_REST_FRAME_UNRESOLVED",
        }
        if f is not None:
            item.update(world_P=list(f.world_P),world_basis=[list(r) for r in f.world_basis],
                        orientation_authority=f.orientation_authority,
                        state="REPLAYED_PARENT_REST_FRAME_HYPOTHESIS")
            for side in ("held","holder"):
                if row[side] is not None:
                    point=np.asarray(row[side]["rest_point"],dtype=np.float64)
                    item[side+"_socket_distance"]=float(np.linalg.norm(point-np.asarray(f.world_P)))
        rows.append(item)
    out={"schema":"RealSaS.RSSvNext.SocketRestFrameReplay.v1",
         "mesh_lineage_hash":mesh.mesh_lineage_hash,"rig_lineage_hash":rig.rig_lineage_hash,
         "control_program_hash":rig.control_program_hash,
         "surface_proposal_hash":surface_proposal["proposal_hash"],"rows":rows,
         "source_contact_qualified":False,"attachment_mode_qualified":False,
         "executable_attachment_authority":False}
    out["replay_hash"]=content_sha256(out)
    return out
