"""A19 candidate graph diagnostics, not role review or pose authorization."""
import numpy as np
import torch
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1,SCALE_EDGES,anatomical_frame_diagnostics_v1,calibrate_anatomical_frame_v1

def audit_reference_role_addresses_v8(scene,role_nodes,*,scale_edge_candidates):
    profile=CanonicalProfileV1.provisional_a()
    ids=tuple(scene["node_ids"]);parents=tuple(scene["parent_ids"]);pal=set(scene["palette_node_ids"])
    w=np.asarray(scene["independent_default_world"],dtype=np.float64)
    if (len(ids)!=len(parents) or len(set(ids))!=len(ids) or w.shape!=(len(ids),4,4)
        or not np.isfinite(w).all() or len(role_nodes)!=19
        or any(n is not None and (type(n) is not int or n not in pal) for n in role_nodes)
        or len(set(n for n in role_nodes if n is not None))!=sum(n is not None for n in role_nodes)
        or len(scale_edge_candidates)!=len(SCALE_EDGES) or any(type(x) is not bool for x in scale_edge_candidates)):
        raise ValueError("FACTORY_A19_CANDIDATE_DOMAIN")
    par=dict(zip(ids,parents));row={n:i for i,n in enumerate(ids)};anc={}
    for n in ids:
        p=n;path=set()
        while p!=-1:
            if p not in par or p in path:raise ValueError("FACTORY_A19_SOURCE_GRAPH")
            path.add(p);p=par[p]
        anc[n]=path-{n}
    valid=torch.tensor([n is not None for n in role_nodes],dtype=torch.bool)
    xyz=torch.zeros((19,3),dtype=torch.float64);violations=[];direct=[]
    for i,n in enumerate(role_nodes):
        if n is not None:xyz[i]=torch.from_numpy(w[row[n],:3,3].copy())
        p=profile.parents[i]
        if p>=0:
            a=role_nodes[p]
            direct.append(a is not None and n is not None and a in anc[n])
        while p>=0:
            a=role_nodes[p]
            if a is not None and n is not None and a not in anc[n]:
                violations.append(dict(ancestor_role=profile.names[p],descendant_role=profile.names[i],
                    ancestor_node=a,descendant_node=n))
            p=profile.parents[p]
    diagnostics=None;hold=None
    try:diagnostics=anatomical_frame_diagnostics_v1(profile,xyz,valid,torch.tensor(scale_edge_candidates))
    except ValueError as exc:
        if not str(exc).startswith("CANONICAL_"):raise
        hold=str(exc)
    from .native_reference_target_policy_v8 import reference_target_inventory_v8
    from .native_reference_branch_audit_v8 import audit_reference_branch_angles_v8
    targets=None
    if diagnostics is not None:
        frame=calibrate_anatomical_frame_v1(profile,xyz,valid,torch.tensor(scale_edge_candidates))
        targets=reference_target_inventory_v8(scene,role_nodes,profile.parents,
            profile.xyz.detach().cpu().numpy(),frame.rotation.detach().cpu().numpy())
    branches=None
    if "source_local" in scene:
        branches=audit_reference_branch_angles_v8(scene,role_nodes,profile.parents,profile.xyz.detach().cpu().numpy())
    return dict(schema="BUSTED.A19CandidateAddressAudit.v8",reference_target_inventory=targets,
        native_branch_angle_diagnostic=branches,role_names=list(profile.names),
        role_nodes=list(role_nodes),position_candidates=valid.tolist(),direct_fk_edge_candidates=direct,
        ancestry_conflicts=violations,frame_candidate=diagnostics,frame_hold=hold,
        strict_reference_role_compiler_eligible=not violations and diagnostics is not None,
        anatomical_role_review_qualified=False,pose_execution_qualified=False,teacher_admission=False)
