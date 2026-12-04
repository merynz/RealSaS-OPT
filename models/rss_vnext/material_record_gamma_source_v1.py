from __future__ import annotations

"""Loss-only admission and actual model readout for local Gamma."""
from collections.abc import Mapping
import torch
import torch.nn.functional as F
from .material_record_gamma_v1 import local_gamma_v1,compare_local_gamma_v1,part_category_matrix_v1


def qualified_record_gamma_cost_v1(model,teacher,*,sequence,source_layer_ids,source_joint_categories,
        boxes,min_area,manifest,registry,face_chunk=512):
    """Source layer IDs independently mapped to exact existing role schema.

    -1 = unknown, K = independently reviewed non-AUX residual joint.
    This first comparison aggregates declared parts by shared AUX category,
    not a correspondence between distinct mechanical part instances.
    """
    from .native_face_layer_truth_v1 import tensor_sha256_v1
    from .training_engine import axis_teacher_sequence_sha256_v6
    from .axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1,declared_joint_part_ids_v1
    from .native_material_training_v1 import _material_auxiliary_ownership
    owner=model.humanoid_auxiliary_joint_owner
    if owner is None:
        raise ValueError("MATERIAL_GAMMA_AUX_OWNER_REQUIRED")
    w=teacher.source_face_witness
    k=owner.category_count; l=len(model.cfg.semantic_role_names)
    graph=decode_axis_mechanical_part_graph_v1(sequence)
    parts=declared_joint_part_ids_v1(graph)
    j=source_joint_categories
    if (source_layer_ids.shape!=(len(w.faces),) or source_layer_ids.dtype!=torch.long
            or j.shape!=parts.shape or j.dtype!=torch.long or teacher.native_skin.shape!=(len(w.vertices),len(j))
            or any(t.device!=w.vertices.device for t in (source_layer_ids,j,parts,boxes))
            or bool(((source_layer_ids< -1)|(source_layer_ids>=l)).any())
            or bool(((j< -1)|(j>k)).any())):
        raise ValueError("MATERIAL_GAMMA_SOURCE_DOMAIN")
    positive=(j>=0)&(j<k)
    if bool(positive.any()) and (not bool(owner.auxiliary_category_mask[j[positive]].all())
            or bool((parts[positive]<0).any())):
        raise ValueError("MATERIAL_GAMMA_SOURCE_PART_OWNERSHIP")
    for p in torch.unique(parts[positive]):
        known=j[(parts==p)&(j>=0)]
        if len(torch.unique(known))!=1:
            raise ValueError("MATERIAL_GAMMA_SOURCE_PART_CATEGORY_CONFLICT")
    fields=dict(schema="RSSvNext.QualifiedRegionalGamma.v1",dataset_manifest_sha256=manifest,
        source_qualification_key=teacher.source_qualification_key,source_asset_sha256=w.source_asset_sha256,
        native_face_witness_sha256=w.receipt_sha256(),native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(sequence),
        source_layer_ids_sha256=tensor_sha256_v1(source_layer_ids),
        source_joint_categories_sha256=tensor_sha256_v1(j),region_boxes_sha256=tensor_sha256_v1(boxes),
        presentation_role_schema_id=model.cfg.semantic_role_schema_id,
        presentation_role_names=list(model.cfg.semantic_role_names),
        taxonomy_sha256=model.cfg.humanoid_auxiliary_taxonomy_sha256,
        common_bind_frame_qualified=True,independent_layer_mapping_qualified=True,
        native_part_category_and_other_ownership_qualified=True,
        common_region_support_qualified=True,same_actor_observation_qualified=True,
        rights_source_qualified=True,source_teacher_is_loss_only=True)
    row=registry.get(teacher.source_qualification_key+":record_regional_gamma")
    if (fields["axis_teacher_sequence_sha256"]!=teacher.axis_teacher_sequence_sha256
            or not isinstance(row,Mapping) or any(row.get(a)!=b for a,b in fields.items())):
        raise ValueError("MATERIAL_GAMMA_SOURCE_RECEIPT_HOLD")
    with torch.no_grad():
        s=F.one_hot(source_layer_ids.clamp_min(0),l).double()*(source_layer_ids>=0)[:,None]
        c=F.one_hot(j.clamp_min(0),k+1).double()*(j>=0)[:,None]
        native=local_gamma_v1(w.vertices,w.faces,s[:,None].expand(-1,3,-1),teacher.native_skin,
            c,boxes,face_chunk=face_chunk)
    def cost(outcome):
        if outcome.get("authority")!="UNQUALIFIED_RECORD_EDIT_MECHANICAL_REEVALUATION":
            raise ValueError("MATERIAL_GAMMA_OUTCOME_DOMAIN")
        m=outcome["mechanics"]; seq=m["seq"]
        g=decode_axis_mechanical_part_graph_v1(seq)
        pred=_material_auxiliary_ownership(model,m["control"],seq,m["semantic_context"])
        ids=declared_joint_part_ids_v1(g)
        categories=part_category_matrix_v1(ids,pred.category_logits[0],g.declared_part_count)
        out=outcome["bind_view"]; faces=outcome["faces"]
        s=model.presentation_role_head(out.surface_h)[0].float().softmax(-1)[faces]
        actual=local_gamma_v1(out.xyz[0],faces,s,m["hard"][0],categories,boxes,face_chunk=face_chunk)
        loss,_=compare_local_gamma_v1(actual,native,min_area=min_area)
        return loss
    return cost
