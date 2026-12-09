"""F01/F07 loss-side role decisions -> native scene pose recipe.

The role graph, profile, and frame come from the existing model owner.
A reviewed mapping is not an automatic source annotation or legal DOF proof.
"""
from __future__ import annotations
import numpy as np
import torch
from models.rss_vnext.material_canonical_frame_v1 import (
    CanonicalProfileV1, calibrate_anatomical_frame_v1, reference_direction_residual_v1,
    anatomical_frame_diagnostics_v1,SCALE_EDGES,
)
from .native_reference_pose_program_v1 import evaluate_native_reference_pose_v1, _digest


def _scale_chord_path_diagnostic(scene, a, b):
    """Sufficient structural chord invariance, conditional on fixed local
    translations/scales and independent proper rotations. Not legal DOF.
    A chord is a signed sum of path offsets in their parent frames.
    If all nonzero terms share one parent frame, its norm is invariant
    to rotation; a zero-length helper is not itself an extra length.
    Multiple parent frames are NOT automatically unstable in an authored
    rig, since constraints may lock their relative rotations.
    """
    ids=tuple(scene["node_ids"]);parents=dict(zip(ids,scene["parent_ids"]))
    row={n:i for i,n in enumerate(ids)}
    local=np.asarray(scene["source_local"],dtype=np.float64)
    if local.shape!=(len(ids),4,4) or not np.isfinite(local).all():
        raise ValueError("FACTORY_SCALE_PATH_LOCAL_DOMAIN")
    def upward(n):
        out=[]
        while n!=-1:
            out.append(n);n=parents[n]
        return out
    aa,bb=upward(a),upward(b)
    lca=next((n for n in aa if n in bb),None)
    if lca is None:
        return dict(common_ancestor=None,nonzero_offset_parent_nodes=[],
                    conditional_rigid_chord=False)
    path=aa[:aa.index(lca)]+bb[:bb.index(lca)]
    active=sorted({parents[n] for n in path if np.any(local[row[n],:3,3]!=0.)})
    # Check ALL relevant local linear maps, including ancestors above LCA:
    # a nonuniform parent would make Euclidean length direction-dependent.
    similarity=True
    for n in set(aa+bb):
        m=local[row[n],:3,:3];sigma=np.linalg.svd(m,compute_uv=False)
        if np.linalg.det(m)<=0 or sigma[-1]<=1e-12 or sigma[0]/sigma[-1]>1+1e-6:
            similarity=False
    return dict(common_ancestor=lca,nonzero_offset_parent_nodes=active,
                all_path_local_similarities=similarity,
                conditional_rigid_chord=similarity and len(active)==1)


def _scale_edge_review_diagnostics(scene,role_nodes,frame,review_rows):
    """Selected A19 scale chords only. No role or valid mask is minted."""
    report=[]
    review={}
    if review_rows is not None:
        if not isinstance(review_rows,(list,tuple)):
            raise ValueError("FACTORY_SCALE_EDGE_REVIEW_DOMAIN")
        for x in review_rows:
            if (not isinstance(x,dict) or set(x)!={"edge_id","mode","evidence_sha256"}
                or type(x["edge_id"]) is not int or x["edge_id"] in review
                or x["mode"] not in ("CONDITIONAL_RIGID_CHORD","REVIEWED_REFERENCE_CHORD")
                or type(x["evidence_sha256"]) is not str or len(x["evidence_sha256"])!=64
                or any(c not in "0123456789abcdef" for c in x["evidence_sha256"])):
                raise ValueError("FACTORY_SCALE_EDGE_REVIEW_DOMAIN")
            review[x["edge_id"]]=x
        if set(review)!=set(frame.scale_edge_ids):
            raise ValueError("FACTORY_SCALE_EDGE_REVIEW_COVERAGE")
    for i in frame.scale_edge_ids:
        a,b=SCALE_EDGES[i]
        d=_scale_chord_path_diagnostic(scene,role_nodes[a],role_nodes[b])
        d.update(edge_id=i,role_pair=[a,b])
        if i in review:
            x=review[i]
            if x["mode"]=="CONDITIONAL_RIGID_CHORD" and not d["conditional_rigid_chord"]:
                raise ValueError("FACTORY_SCALE_EDGE_RIGID_PATH_HOLD")
            d["review"]=dict(x)
        report.append(d)
    return report


def derive_reviewed_axis_role_subset_v8(scene,role_nodes,calibration_only_review=None):
    """Separate position evidence from the existing causal AXIS role grammar.

    A withheld anatomical landmark remains a source node with its original
    graph and weights. It is not a known non-anatomical/AUX label. No role
    reassignment, constraint inference or graph repair occurs here.
    """
    profile=CanonicalProfileV1.provisional_a()
    ids=tuple(scene["node_ids"]);parents=tuple(scene["parent_ids"])
    pal=set(scene["palette_node_ids"])
    if (len(ids)!=len(parents) or len(set(ids))!=len(ids) or len(role_nodes)!=19
            or any(n is not None and (type(n) is not int or n not in pal or n not in ids) for n in role_nodes)
            or len(set(n for n in role_nodes if n is not None))!=sum(n is not None for n in role_nodes)):
        raise ValueError("FACTORY_ROLE_MAPPING_DOMAIN")
    par=dict(zip(ids,parents));anc={}
    for n in ids:
        p=n;seen=set()
        while p!=-1:
            if p not in par or p in seen:raise ValueError("FACTORY_ROLE_SCENE_CYCLE")
            seen.add(p);p=par[p]
        anc[n]=seen
    conflicts=[]
    for i,n in enumerate(role_nodes):
        if n is not None:
            for p in ancestors_role(profile.parents,i):
                if role_nodes[p] is not None and role_nodes[p] not in anc[n]:
                    conflicts.append([p,i])
    withheld={}
    if calibration_only_review is not None:
        if not isinstance(calibration_only_review,(tuple,list)) or not calibration_only_review:
            raise ValueError("FACTORY_ROLE_CALIBRATION_REVIEW_DOMAIN")
        for r in calibration_only_review:
            if (not isinstance(r,dict) or set(r)!={"role_id","node","reason","evidence_sha256"}
                    or type(r["role_id"]) is not int or not 1<=r["role_id"]<19
                    or r["role_id"] in withheld or type(r["node"]) is not int
                    or r["node"]!=role_nodes[r["role_id"]] or r["reason"]!="NATIVE_ANCESTRY_CONFLICT"
                    or type(r["evidence_sha256"]) is not str or len(r["evidence_sha256"])!=64
                    or any(c not in "0123456789abcdef" for c in r["evidence_sha256"])):
                raise ValueError("FACTORY_ROLE_CALIBRATION_REVIEW_DOMAIN")
            withheld[r["role_id"]]=dict(r)
        if any(not any(k in pair for pair in conflicts) for k in withheld):
            raise ValueError("FACTORY_ROLE_CALIBRATION_UNSUPPORTED_EXCLUSION")
    if any(p not in withheld and i not in withheld for p,i in conflicts):
        raise ValueError("FACTORY_ROLE_MAPPING_ANCESTRY")
    axis=[None if i in withheld else n for i,n in enumerate(role_nodes)]
    if withheld and axis[0] is None:raise ValueError("FACTORY_ROLE_CALIBRATION_PELVIS_REQUIRED")
    return dict(axis_role_nodes=axis,calibration_only_review=[withheld[k] for k in sorted(withheld)],
        ancestry_conflicts=conflicts,anatomical_body_path=sorted(set().union(*(anc[n] for n in role_nodes if n is not None))))


def compile_reviewed_reference_pose_v1(*, scene, role_nodes, role_evidence,
        scale_edge_valid, body_edges, auxiliary_decisions,scale_edge_review=None,
        calibration_only_review=None,native_reference_selection=None,reference_local_updates=None):
    """Compile explicitly reviewed manual decisions; do not infer missing roles.

    body_edges is 18 records in A19 child-role order: AIM, AIM_GROUP,
    NATIVE, UNKNOWN. AIM_GROUP is explicit shared-parent exact direction
    alignment; it cannot silently discard an individual twist decision.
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
    subset=derive_reviewed_axis_role_subset_v8(scene,role_nodes,calibration_only_review)
    body_path=set(subset["anatomical_body_path"])
    withheld={r["role_id"] for r in subset["calibration_only_review"]}
    world=np.asarray(scene["independent_default_world"],dtype=np.float64)
    from .native_reference_selection_v8 import DERIVED_KIND,validate_native_reference_selection_v8
    derived=isinstance(native_reference_selection,dict) and native_reference_selection.get("state_kind")==DERIVED_KIND
    derived_edits=[];calibration_scene=scene
    if derived:
        if not isinstance(reference_local_updates,(list,tuple)) or not reference_local_updates:
            raise ValueError("FACTORY_REFERENCE_DERIVED_UPDATES_REQUIRED")
        if auxiliary_decisions or any(d.get("mode") not in ("NATIVE","UNKNOWN") for d in body_edges):
            raise ValueError("FACTORY_REFERENCE_DERIVED_NO_TEMPLATE_EDITS")
        for u in reference_local_updates:
            if not isinstance(u,dict):raise ValueError("FACTORY_REFERENCE_DERIVED_UPDATE_DOMAIN")
            if u.get("mode")=="REFERENCE_ATTACHMENT_PLACEMENT":
                if (u.get("node") in body_path or u.get("node") not in palette
                        or u.get("holder") not in body_path):
                    raise ValueError("FACTORY_REFERENCE_ATTACHMENT_ANATOMY_HOLD")
        derived_edits=[dict(kind="reviewed_local_state",updates=list(reference_local_updates),
            evidence_sha256=native_reference_selection["source_state_evidence_sha256"])]
        validate_native_reference_selection_v8(native_reference_selection,derived_edits)
        # Evaluate before anatomical calibration. The selected physical state,
        # not default or attachment extent, defines one fixed anatomical frame.
        preliminary=evaluate_native_reference_pose_v1(**scene,edits=derived_edits,
            profile_sha256=profile.sha256(),frame_sha256="0"*64)
        world=preliminary["world"]
        calibration_scene=dict(scene,source_local=preliminary["local"])
    elif reference_local_updates is not None:
        raise ValueError("FACTORY_REFERENCE_DERIVED_SELECTION_REQUIRED")
    if world.shape!=(len(ids),4,4) or not np.isfinite(world).all():
        raise ValueError("FACTORY_ROLE_WORLD_DOMAIN")
    valid=torch.tensor([n is not None for n in role_nodes],dtype=torch.bool)
    landmarks=torch.zeros((19,3),dtype=torch.float64)
    for i,n in enumerate(role_nodes):
        if n is not None: landmarks[i]=torch.from_numpy(world[row[n],:3,3].copy())
    if any(type(x) is not bool for x in scale_edge_valid):
        raise ValueError("FACTORY_ROLE_SCALE_MASK_DOMAIN")
    frame=calibrate_anatomical_frame_v1(profile,landmarks,valid,torch.tensor(scale_edge_valid,dtype=torch.bool))
    scale_paths=_scale_edge_review_diagnostics(calibration_scene,role_nodes,frame,scale_edge_review)
    for path in scale_paths:
        if withheld.intersection(path["role_pair"]) and path.get("review",{}).get("mode")!="REVIEWED_REFERENCE_CHORD":
            raise ValueError("FACTORY_ROLE_CALIBRATION_CHORD_REVIEW_REQUIRED")
    edits=list(derived_edits);aim_mask=torch.zeros(18,dtype=torch.bool)
    groups={};single_nodes=set()
    for i,decision in enumerate(body_edges,1):
        if not isinstance(decision,dict) or decision.get("mode") not in ("AIM","AIM_GROUP","NATIVE","UNKNOWN"):
            raise ValueError("FACTORY_ROLE_EDGE_DECISION")
        mode=decision["mode"];p=profile.parents[i]
        if (i in withheld or p in withheld) and mode!="UNKNOWN":
            raise ValueError("FACTORY_ROLE_CALIBRATION_DIRECTION_HOLD")
        if mode not in ("AIM","AIM_GROUP"):
            if set(decision)!={"mode","evidence"} or (mode=="NATIVE" and not evidence(decision["evidence"])) or (mode=="UNKNOWN" and decision["evidence"] is not None):
                raise ValueError("FACTORY_ROLE_EDGE_DECISION")
            if mode=="NATIVE" and not bool(valid[i] and valid[p]):
                raise ValueError("FACTORY_ROLE_EDGE_SUPPORT")
            continue
        fields={"mode","evidence","max_angle_rad"}|({"twist_rad"} if mode=="AIM" else set())
        if (set(decision)!=fields
                or not evidence(decision["evidence"]) or not bool(valid[i] and valid[p])):
            raise ValueError("FACTORY_ROLE_EDGE_SUPPORT")
        d=profile.xyz[i]-profile.xyz[p]
        d=frame.rotation @ (d/d.norm())
        node=role_nodes[p]
        if mode=="AIM":
            single_nodes.add(node)
            edits.append(dict(kind="aim",node=node,descendant=role_nodes[i],
                direction=d.tolist(),twist_rad=decision["twist_rad"],
                max_angle_rad=decision["max_angle_rad"],evidence=decision["evidence"]))
        else:
            # Insert the group at its first role edge, before any child
            # edit. Later descendants may still invalidate its targets:
            # the existing final-direction court checks every target.
            if node not in groups:
                group=dict(kind="aim_group",node=node,descendants=[],directions=[],
                           max_angle_rad=decision["max_angle_rad"],evidence=decision["evidence"])
                groups[node]=group;edits.append(group)
            group=groups[node]
            if (group["max_angle_rad"]!=decision["max_angle_rad"]
                    or group["evidence"]!=decision["evidence"]):
                raise ValueError("FACTORY_ROLE_SHARED_AIM_REVIEW_DRIFT")
            group["descendants"].append(role_nodes[i]);group["directions"].append(d.tolist())
        aim_mask[i-1]=True
    if set(groups)&single_nodes or any(len(g["descendants"])<2 for g in groups.values()):
        raise ValueError("FACTORY_ROLE_SHARED_AIM_MODE_HOLD")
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
    if derived:
        review["reference_local_updates"]=list(reference_local_updates)
        review["frame_calibration_state"]="SELECTED_REFERENCE_STATE"
    if scale_edge_review is not None:
        # The exact reviewed evidence and structural result are pinned into
        # the existing reference program. No alternate coordinate owner.
        review["scale_edge_review"]=[dict(x) for x in scale_paths]
    if withheld:
        review["calibration_only_review"]=subset["calibration_only_review"]
        review["axis_role_nodes"]=subset["axis_role_nodes"]
        review["native_ancestry_conflicts"]=subset["ancestry_conflicts"]
        review["reference_scope"]="PARTIAL_FK_REFERENCE_NOT_FULL_A_POSE"
    if native_reference_selection is not None:
        from .native_reference_selection_v8 import validate_native_reference_selection_v8
        review["native_reference_selection"]=validate_native_reference_selection_v8(native_reference_selection,edits)
        if withheld:
            review["reference_scope"]="NATIVE_REFERENCE_PARTIAL_AXIS_ROLE_SUPPORT"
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
    for d in scale_paths:
        a,b=d["role_pair"]
        before=float((landmarks[b]-landmarks[a]).norm())
        after=float((realized[b]-realized[a]).norm())
        d["reference_chord_delta_anatomical"]=(after-before)/frame.scale
        # Check the realized program, never re-estimate actor scale from
        # its posed extent. This is not a universal authored-motion proof.
        if (d.get("review",{}).get("mode")=="CONDITIONAL_RIGID_CHORD"
                and abs(d["reference_chord_delta_anatomical"])>1e-6):
            raise ValueError("FACTORY_SCALE_EDGE_REFERENCE_DRIFT")
    return dict(scene_program_inputs=inputs,frame=frame,review=review,replay=replay,
        role_position_valid=valid,role_direction_valid=mask,role_direction_residual=residual,
        scale_edge_ids=frame.scale_edge_ids,scale_path_diagnostics=scale_paths,
        frame_diagnostics=anatomical_frame_diagnostics_v1(profile,landmarks,valid,
            torch.tensor(scale_edge_valid,dtype=torch.bool)),teacher_admission=False)


def ancestors_role(parents, index):
    result=[]
    p=parents[index]
    while p>=0:
        result.append(p);p=parents[p]
    return result
