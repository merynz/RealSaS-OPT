"""F01/F07 loss-side role decisions -> native scene pose recipe.

The role graph, profile, and frame come from the existing model owner.
A reviewed mapping is not an automatic source annotation or legal DOF proof.
"""
from __future__ import annotations
import numpy as np
import torch
from models.rss_vnext.material_canonical_frame_v1 import (
    CanonicalProfileV1, calibrate_anatomical_frame_v1, reference_direction_residual_v1,
    anatomical_frame_diagnostics_v1,
)
from .native_reference_pose_program_v1 import evaluate_native_reference_pose_v1, _digest


def compile_reviewed_reference_pose_v1(*, scene, role_nodes, role_evidence,
        scale_edge_valid, body_edges, auxiliary_decisions):
    """Compile explicitly reviewed manual decisions; do not infer missing roles.

    body_edges is 18 records in A19 child-role order: AIM, NATIVE, UNKNOWN.
    AIM aligns the mapped parent's descendant to the profile direction with
    explicit swing/twist authority and a declared angular bound. NATIVE
    records why a profile direction is not imposed; it is not a target.
    AUX decisions address native nodes and their ancestor host. Preserve
    means preserve local transform, not freeze the node in world space.
    This returns an unqualified program candidate, not training truth.
    """
    profile=CanonicalProfileV1.provisional_a()
    ids=tuple(scene["node_ids"]); parents=tuple(scene["parent_ids"])
    palette=tuple(scene["palette_node_ids"])
    allowed={"node_ids","parent_ids","source_local","independent_default_world",
             "palette_node_ids","source_asset_sha256","tolerance"}
    if not set(scene)<=allowed:
        raise ValueError("FACTORY_ROLE_SCENE_FIELDS")
    if (len(ids)!=len(parents) or len(set(ids))!=len(ids)
            or any(p!=-1 and p not in ids for p in parents)):
        raise ValueError("FACTORY_ROLE_SCENE_ADDRESS")
    row={n:i for i,n in enumerate(ids)}
    def ancestors(node):
        found=set()
        while node!=-1:
            if node in found or node not in row:
                raise ValueError("FACTORY_ROLE_SCENE_CYCLE")
            found.add(node);node=parents[row[node]]
        return found
    for n in ids: ancestors(n)
    def evidence(x):
        return isinstance(x,str) and bool(x.strip())
    if (len(role_nodes)!=19 or len(role_evidence)!=19 or len(body_edges)!=18
            or any(n is not None and (type(n) is not int or n not in palette or n not in row)
                   for n in role_nodes)
            or len(set(n for n in role_nodes if n is not None))!=sum(n is not None for n in role_nodes)
            or any(n is not None and not evidence(e) for n,e in zip(role_nodes,role_evidence))
            or any(n is None and e is not None for n,e in zip(role_nodes,role_evidence))):
        raise ValueError("FACTORY_ROLE_MAPPING_DOMAIN")
    body_path=set()
    for i,n in enumerate(role_nodes):
        if n is None: continue
        path=ancestors(n);body_path.update(path)
        for a in ancestors_role(profile.parents,i):
            if role_nodes[a] is not None and role_nodes[a] not in path:
                raise ValueError("FACTORY_ROLE_MAPPING_ANCESTRY")
    world=np.asarray(scene["independent_default_world"],dtype=np.float64)
    if world.shape!=(len(ids),4,4) or not np.isfinite(world).all():
        raise ValueError("FACTORY_ROLE_WORLD_DOMAIN")
    valid=torch.tensor([n is not None for n in role_nodes],dtype=torch.bool)
    landmarks=torch.zeros((19,3),dtype=torch.float64)
    for i,n in enumerate(role_nodes):
        if n is not None: landmarks[i]=torch.from_numpy(world[row[n],:3,3].copy())
    if any(type(x) is not bool for x in scale_edge_valid):
        raise ValueError("FACTORY_ROLE_SCALE_MASK_DOMAIN")
    frame=calibrate_anatomical_frame_v1(profile,landmarks,valid,torch.tensor(scale_edge_valid,dtype=torch.bool))
    edits=[];aim_mask=torch.zeros(18,dtype=torch.bool)
    for i,decision in enumerate(body_edges,1):
        if not isinstance(decision,dict) or decision.get("mode") not in ("AIM","NATIVE","UNKNOWN"):
            raise ValueError("FACTORY_ROLE_EDGE_DECISION")
        mode=decision["mode"];p=profile.parents[i]
        if mode!="AIM":
            if set(decision)!={"mode","evidence"} or (mode=="NATIVE" and not evidence(decision["evidence"])) or (mode=="UNKNOWN" and decision["evidence"] is not None):
                raise ValueError("FACTORY_ROLE_EDGE_DECISION")
            if mode=="NATIVE" and not bool(valid[i] and valid[p]):
                raise ValueError("FACTORY_ROLE_EDGE_SUPPORT")
            continue
        if (set(decision)!={"mode","evidence","twist_rad","max_angle_rad"}
                or not evidence(decision["evidence"]) or not bool(valid[i] and valid[p])):
            raise ValueError("FACTORY_ROLE_EDGE_SUPPORT")
        d=profile.xyz[i]-profile.xyz[p]
        d=frame.rotation @ (d/d.norm())
        edits.append(dict(kind="aim",node=role_nodes[p],descendant=role_nodes[i],
            direction=d.tolist(),twist_rad=decision["twist_rad"],
            max_angle_rad=decision["max_angle_rad"],evidence=decision["evidence"]))
        aim_mask[i-1]=True
    aux_nodes=set(); preserved=[]
    for decision in auxiliary_decisions:
        if not isinstance(decision,dict) or decision.get("mode") not in ("PRESERVE_LOCAL","ROTATE_LOCAL_AXIS"):
            raise ValueError("FACTORY_AUX_REFERENCE_DECISION")
        node,host=decision.get("node"),decision.get("host")
        if (type(node) is not int or type(host) is not int or node not in row or host not in row
                or node==host or host not in ancestors(node) or node in body_path
                or node in aux_nodes or not evidence(decision.get("evidence"))):
            raise ValueError("FACTORY_AUX_REFERENCE_HOST")
        aux_nodes.add(node)
        common={"mode","node","host","evidence"}
        if decision["mode"]=="PRESERVE_LOCAL":
            if set(decision)!=common: raise ValueError("FACTORY_AUX_REFERENCE_DECISION")
            preserved.append(node)
        else:
            if set(decision)!=common|{"local_axis","angle_rad","max_angle_rad"}:
                raise ValueError("FACTORY_AUX_REFERENCE_DECISION")
            # Convert the specified node-local axis after the preceding BODY
            # and AUX edits, never from a stale default frame.
            partial=evaluate_native_reference_pose_v1(**scene,edits=edits,
                profile_sha256=profile.sha256(),frame_sha256=frame.sha256())
            a=partial["world"][row[node],:3,:3]
            singular=np.linalg.svd(a,compute_uv=False)
            if np.linalg.det(a)<=0 or singular[-1]<=1e-12 or singular[0]/singular[-1]>1+1e-6:
                raise ValueError("FACTORY_AUX_REFERENCE_AXIS_FRAME")
            axis=np.asarray(decision["local_axis"],dtype=np.float64)
            if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<=1e-12:
                raise ValueError("FACTORY_AUX_REFERENCE_AXIS")
            edits.append(dict(kind="rotate",node=node,axis=(a@axis).tolist(),
                angle_rad=decision["angle_rad"],max_angle_rad=decision["max_angle_rad"],
                evidence=decision["evidence"]))
    review=dict(schema="BUSTED.ReviewedReferenceRoleDecisions.v1",
        role_nodes=list(role_nodes),role_evidence=list(role_evidence),
        scale_edge_valid=list(scale_edge_valid),body_edges=list(body_edges),
        auxiliary_decisions=list(auxiliary_decisions),profile_sha256=profile.sha256(),
        frame_sha256=frame.sha256())
    inputs=dict(scene,edits=edits,profile_sha256=profile.sha256(),
                frame_sha256=frame.sha256(),review_sha256=_digest(review))
    replay=evaluate_native_reference_pose_v1(**inputs)
    for n in preserved:
        if not np.array_equal(replay["local"][row[n]],np.asarray(scene["source_local"])[row[n]]):
            raise ValueError("FACTORY_AUX_REFERENCE_PRESERVE_DRIFT")
    realized=landmarks.clone()
    for i,n in enumerate(role_nodes):
        if n is not None: realized[i]=torch.from_numpy(replay["world"][row[n],:3,3].copy())
    residual,mask=reference_direction_residual_v1(profile,frame.to_anatomical(realized),valid,
                                                direction_valid=aim_mask)
    if bool((residual[mask]>1e-10).any()):
        raise ValueError("FACTORY_ROLE_REFERENCE_DIRECTION_HOLD")
    return dict(scene_program_inputs=inputs,frame=frame,review=review,replay=replay,
        role_position_valid=valid,role_direction_valid=mask,role_direction_residual=residual,
        scale_edge_ids=frame.scale_edge_ids,
        frame_diagnostics=anatomical_frame_diagnostics_v1(profile,landmarks,valid,
            torch.tensor(scale_edge_valid,dtype=torch.bool)),teacher_admission=False)


def ancestors_role(parents, index):
    result=[]
    p=parents[index]
    while p>=0:
        result.append(p);p=parents[p]
    return result
