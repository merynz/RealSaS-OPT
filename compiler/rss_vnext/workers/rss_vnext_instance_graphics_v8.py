"""Decode predicted instance relations on final indexed faces and refine drawables.

A release-owned policy is optional, never guessed. A coherent learned
partition is not evidence of native identity, attachment, or a legal DOF.
The existing fragment binary can preserve actor-local instance addresses
without inventing a second mesh, changing face order or touching skin.
"""
from dataclasses import asdict,replace
from collections import defaultdict
import torch
from models.rss_vnext.material_slr_v1 import (
    MaterialSLRReadoutV1,ROLES_V8,partition_material_slr_v1)
from compiler.realsas_compiler_core.graphics_v1 import (
    compiled_graphics_hash_v1,GraphicsFragmentV1)
from compiler.realsas_compiler_core.hashing import content_sha256

HOLD_CODES={"MATERIAL_SLR_PARTITION_BUDGET_HOLD",
    "MATERIAL_SLR_PARTITION_AMBIGUOUS_HOLD",
    "MATERIAL_SLR_PARTITION_NONTRANSITIVE_OR_AMBIGUOUS_HOLD"}


def refine_instance_graphics_v8(compiled,tensors,*,policy):
    if compiled.graph_hash!=compiled_graphics_hash_v1(compiled):
        raise ValueError("INSTANCE_GRAPHICS_PARENT_DRIFT")
    report=dict(schema="BUSTED.PredictedInstanceGraphics.v8.1",
        status="POLICY_NOT_SUPPLIED",source_instance_identity_qualified=False,
        independent_motion_qualified=False,physical_removal_qualified=False,
        presentation_fragment_addresses_emitted=False)
    if policy is None:return compiled,report
    if compiled.attachments or any(v.order_edges for v in compiled.views):
        raise ValueError("INSTANCE_GRAPHICS_ORDER_OR_ATTACHMENT_REFINEMENT_HOLD")
    pred=MaterialSLRReadoutV1(tensors["slr_face_role_logits"].detach().cpu(),
        tensors["slr_face_instance_embedding"].detach().cpu(),ROLES_V8)
    faces=tensors["faces"].detach().cpu()
    report["policy"]=asdict(policy)
    try:part=partition_material_slr_v1(pred,policy=policy,faces=faces)
    except ValueError as exc:
        if str(exc) not in HOLD_CODES:raise
        return compiled,dict(report,status=str(exc))
    ids=part.face_instance_ids.tolist()
    # Stable within this compiled mesh/partition, not across actors or recompiles.
    grouped=defaultdict(list)
    for face,i in enumerate(ids):grouped[i].append(face)
    instance_ids={i:content_sha256(dict(mesh=compiled.canonical_mesh_binding_hash,
        faces=tuple(rows)))[:24] for i,rows in grouped.items()}
    fragments=[];seen=set()
    for f in compiled.fragments:
        by=defaultdict(list)
        for face in f.face_indices:
            if type(face) is not int or not 0<=face<len(ids) or face in seen:
                raise ValueError("INSTANCE_GRAPHICS_FACE_DOMAIN")
            seen.add(face);by[ids[face]].append(face)
        for i,rows in sorted(by.items()):
            fid="SLR:"+instance_ids[i]+":"+content_sha256(dict(parent=f.fragment_id,faces=tuple(rows)))[:24]
            fragments.append(GraphicsFragmentV1(fid,tuple(rows),f.support_band_pixels,
                metadata=dict(f.metadata,predicted_instance_id=instance_ids[i],
                    original_fragment_id=f.fragment_id,source_instance_identity_qualified=False)))
    if len(seen)!=len(ids):raise ValueError("INSTANCE_GRAPHICS_FACE_COVERAGE")
    # Called before virtual views are constructed, never discard a real schedule.
    if compiled.views:raise ValueError("INSTANCE_GRAPHICS_EXISTING_VIEW_HOLD")
    report.update(status="PREDICTED_PARTITION_ADDRESSABLE",instance_count=part.instance_count,
        pair_evaluations=part.pair_evaluations,face_sha256=part.face_sha256,
        readout_sha256=part.readout_sha256,presentation_fragment_addresses_emitted=True,
        instances=[dict(instance_id=instance_ids[i],face_count=len(rows),
            predicted_role_counts=[sum(int(part.face_role_ids[f])==k for f in rows) for k in range(4)])
            for i,rows in sorted(grouped.items())])
    value=replace(compiled,fragments=tuple(fragments),graph_hash="",
        metadata=dict(compiled.metadata,predicted_instance_graphics=report))
    return replace(value,graph_hash=compiled_graphics_hash_v1(value)),report
