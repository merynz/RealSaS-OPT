from __future__ import annotations

"""Loss-only admission and actual model readout for local Gamma."""
from collections.abc import Mapping
import torch
import torch.nn.functional as F
from .material_record_gamma_v1 import local_gamma_v1,compare_local_gamma_v1,part_category_matrix_v1


def qualified_record_gamma_cost_v1(model,teacher,*,sequence,source_layer_ids,source_joint_categories,
        boxes,min_area,manifest,registry,face_chunk=512,canonical=None):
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
    k=owner.category_count
    if canonical is not None:
        slr_head=model.tessa.material_domain.record_slr
        if model.cfg.material_slr_policy not in ("E2_DIRECT_SUPERVISION","E3_PREDICTED_CONDITIONING"):
            raise ValueError("MATERIAL_GAMMA_PHYSICAL_ROLE_POLICY_REQUIRED")
        role_names,role_schema=slr_head.role_names,slr_head.role_schema
    else:
        role_names,role_schema=model.cfg.semantic_role_names,model.cfg.semantic_role_schema_id
    l=len(role_names)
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
        presentation_role_schema_id=role_schema,
        presentation_role_names=list(role_names),
        taxonomy_sha256=model.cfg.humanoid_auxiliary_taxonomy_sha256,
        common_bind_frame_qualified=True,independent_layer_mapping_qualified=True,
        native_part_category_and_other_ownership_qualified=True,
        common_region_support_qualified=True,same_actor_observation_qualified=True,
        rights_source_qualified=True,source_teacher_is_loss_only=True)
    key=teacher.source_qualification_key+":record_regional_gamma"
    reference=w.vertices
    measure=w.vertices
    if canonical is not None:
        from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
        from .training_engine import content_fields_sha256
        if (not isinstance(canonical,NativeCanonicalRecordGeometryV1)
                or canonical.native_joint_order_sha256!=teacher.native_skin_joint_order_sha256):
            raise ValueError("MATERIAL_GAMMA_CANONICAL_AUTHORITY")
        authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
        reference,_,_=canonical.admit(w,teacher.native_skin,**authority)
        measure=canonical.frame.to_anatomical(w.vertices)
        fields.pop("common_bind_frame_qualified")
        fields.update(schema="RSSvNext.QualifiedAnatomicalPhysicalSLRGamma.v1",
            physical_face_roles_independently_qualified=True,
            canonical_geometry_sha256=content_fields_sha256(canonical.receipt_fields(w,teacher.native_skin,
                manifest=manifest,source_key=teacher.source_qualification_key)),
            common_anatomical_reference_regions_qualified=True,
            measure_policy="SAME_INDEX_ANATOMICAL_BIND_AREA_V1")
        key+=":anatomical_physical_slr"
    row=registry.get(key)
    if (fields["axis_teacher_sequence_sha256"]!=teacher.axis_teacher_sequence_sha256
            or not isinstance(row,Mapping) or any(row.get(a)!=b for a,b in fields.items())):
        raise ValueError("MATERIAL_GAMMA_SOURCE_RECEIPT_HOLD")
    with torch.no_grad():
        s=F.one_hot(source_layer_ids.clamp_min(0),l).double()*(source_layer_ids>=0)[:,None]
        c=F.one_hot(j.clamp_min(0),k+1).double()*(j>=0)[:,None]
        native=local_gamma_v1(reference,w.faces,s[:,None].expand(-1,3,-1),teacher.native_skin,
            c,boxes,face_chunk=face_chunk,measure_xyz=measure)
    def cost(outcome):
        expected=("UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION" if canonical is not None
                  else "UNQUALIFIED_RECORD_EDIT_MECHANICAL_REEVALUATION")
        if outcome.get("authority")!=expected:
            raise ValueError("MATERIAL_GAMMA_OUTCOME_DOMAIN")
        m=outcome["mechanics"]; seq=m["seq"]
        g=decode_axis_mechanical_part_graph_v1(seq)
        pred=_material_auxiliary_ownership(model,m["control"],seq,m["semantic_context"])
        ids=declared_joint_part_ids_v1(g)
        categories=part_category_matrix_v1(ids,pred.category_logits[0],g.declared_part_count)
        out=outcome["bind_view"]; faces=outcome["faces"]
        if canonical is not None:
            slr=outcome.get("slr_prediction")
            if slr is None or slr.role_logits.shape!=(len(faces),l):
                raise ValueError("MATERIAL_GAMMA_PHYSICAL_FACE_READOUT_REQUIRED")
            s=slr.role_logits.float().softmax(-1)[:,None].expand(-1,3,-1)
        else:
            s=model.presentation_role_head(out.surface_h)[0].float().softmax(-1)[faces]
        address=outcome["canonical_xyz"] if canonical is not None else out.xyz[0]
        actual=local_gamma_v1(address,faces,s,m["hard"][0],categories,boxes,face_chunk=face_chunk,
                              measure_xyz=out.xyz[0])
        loss,_=compare_local_gamma_v1(actual,native,min_area=min_area)
        return loss
    return cost
