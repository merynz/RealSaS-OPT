from __future__ import annotations

"""Generated V8 anchor coordinate bridge, no control or contact fabrication."""
import torch
from models.axis.rig_program_model_v6 import RigTokenKindV6
from .material_canonical_frame_v1 import canonical_axis_local_unbins_v1
from .material_bind_relation_v1 import MaterialBindRelationV1
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import (
    transport_reference_host_local_anchor_v1,
)


@torch.no_grad()
def replay_reference_anchors_v1(outcome,config):
    """Joint-parent anchors can be transported exactly in the predicted frame.
    Control-parent anchors use predicted control relations, never target
    joint substitution. Coordinate replay is not solver feasibility.
    """
    m=outcome["mechanics"]; seq=m["seq"]
    b=outcome["bind_relation"]; a=m["joint_xyz"]; r=outcome["reference_basis"]
    adapter=outcome["axis_grid_adapter"]
    if (type(b) is not MaterialBindRelationV1 or seq.kind_ids.shape[0]!=1
            or a.shape!=b.joint_xyz.shape or r.shape!=b.joint_basis.shape):
        raise ValueError("MATERIAL_ANCHOR_FRAME_DOMAIN")
    mask=seq.attention_mask[0].bool()
    positions=torch.where(mask&(seq.kind_ids[0]==int(RigTokenKindV6.ANCHOR)))[0]
    local=canonical_axis_local_unbins_v1(seq.coord_indices[0,positions],adapter,
        coord_min=config.coord_min,coord_max=config.coord_max,coord_bins=config.coord_bins)
    controls=torch.where(mask&(seq.kind_ids[0]==int(RigTokenKindV6.CONTROL)))[0]
    rows=[]
    def cpu(x):return x.detach().double().cpu().numpy()
    for ordinal,event in enumerate(positions.tolist()):
        k=int(seq.anchor_parent_kind[0,event])
        row=dict(anchor_event_index=event,anchor_ordinal=ordinal,
            host_local_P=local[ordinal].tolist(),attachment_qualified=False)
        if k==0:
            j=int(seq.pointer_a[0,event])
            if not 0<=j<len(a):
                raise ValueError("MATERIAL_ANCHOR_JOINT_ADDRESS")
            t=transport_reference_host_local_anchor_v1(bind_origin=cpu(b.joint_xyz[j]),
                bind_basis=cpu(b.joint_basis[j]),reference_origin=cpu(a[j]),
                reference_basis=cpu(r[j]),host_local_P=cpu(local[ordinal]))
            row.update(parent_joint=j,parent_control=None,status="REPLAYED_JOINT_HOST_COORDINATES",
                **{key:(v.tolist() if hasattr(v,"tolist") else v) for key,v in t.items()})
        elif k==1:
            c=int(seq.pointer_b[0,event])
            if not 0<=c<len(controls):
                raise ValueError("MATERIAL_ANCHOR_CONTROL_ADDRESS")
            cr=m.get("control_relation")
            if cr is None:
                row.update(parent_joint=None,parent_control=c,
                    status="HOLD_BIND_REFERENCE_CONTROL_FRAME_REQUIRED")
            else:
                if cr.event_indices!=tuple(controls.tolist()):
                    raise ValueError("MATERIAL_ANCHOR_CONTROL_FRAME_ADDRESS")
                t=transport_reference_host_local_anchor_v1(bind_origin=cpu(cr.bind_xyz[c]),
                    bind_basis=torch.eye(3,dtype=torch.double).numpy(),
                    reference_origin=cpu(cr.reference_xyz[c]),
                    reference_basis=cpu(cr.reference_rotation[c]),host_local_P=cpu(local[ordinal]))
                row.update(parent_joint=None,parent_control=c,status="REPLAYED_PREDICTED_CONTROL_HOST_COORDINATES",
                    **{key:(v.tolist() if hasattr(v,"tolist") else v) for key,v in t.items()})
        else:
            raise ValueError("MATERIAL_ANCHOR_PARENT_KIND")
        rows.append(row)
    cr=m.get("control_relation")
    control_pins=({} if cr is None else dict(bind_control_sha256=tensor_sha256_v1(cr.bind_xyz),
        reference_control_sha256=tensor_sha256_v1(cr.reference_xyz),
        reference_control_rotation_sha256=tensor_sha256_v1(cr.reference_rotation)))
    return dict(rows=rows,**control_pins,axis_sequence_sha256=axis_sequence_digest_v1(seq),
        adapter_sha256=adapter.sha256(),bind_joint_sha256=tensor_sha256_v1(b.joint_xyz),
        bind_basis_sha256=tensor_sha256_v1(b.joint_basis),reference_joint_sha256=tensor_sha256_v1(a),
        reference_basis_sha256=tensor_sha256_v1(r),
        authority="UNQUALIFIED_REFERENCE_ANCHOR_COORDINATE_REPLAY",compiler_admission=False)
