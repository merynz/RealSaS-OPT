"""Lossless native rig target preparation before student extraction.

Native palette addresses, ancestry, local/world transforms, authored scale
and reviewed role candidates remain separate from AXIS tokenization.
A frame rotation derived by polar decomposition is a proposal, not a
substitute for the original affine transform or a motion proof.
"""
import json
from pathlib import Path
import numpy as np
from .native_teacher_replay_v3 import sha,load,need
from .native_scope_frame_review_v1 import display_frame_candidate_v1

SCHEMA="BUSTED.NativeRigTeacherMaterialization.v1"


def measure_native_rig_v1(*,node_ids,parent_ids,local,world,source_to_canonical,
        palette_nodes,joint_decisions,anchor_decisions,role_names,role_parents,
        coord_min=-1.,coord_max=1.,coord_bins=256):
    nodes,parents=np.asarray(node_ids),np.asarray(parent_ids)
    local,world,t=map(lambda x:np.asarray(x,dtype=np.float64),(local,world,source_to_canonical))
    palette=np.asarray(palette_nodes)
    n=len(nodes)
    need(nodes.shape==(n,) and n>0 and nodes.dtype.kind in "iu" and (nodes>=0).all()
        and len(np.unique(nodes))==n and parents.shape==(n,) and parents.dtype.kind=="i"
        and local.shape==world.shape==(n,4,4) and t.shape==(4,4)
        and all(np.isfinite(x).all() for x in (local,world,t))
        and all(np.allclose(x[...,3,:],[0,0,0,1],atol=1e-8,rtol=0) for x in (local,world,t))
        and palette.ndim==1 and len(palette)>0 and palette.dtype.kind in "iu"
        and len(np.unique(palette))==len(palette) and np.isin(palette,nodes).all()
        and len(role_names)==len(role_parents) and len(set(role_names))==len(role_names)
        and all(type(p) is int and -1<=p<i for i,p in enumerate(role_parents))
        and np.isfinite(coord_min) and np.isfinite(coord_max) and coord_min<coord_max
        and type(coord_bins) is int and coord_bins>=2,"NATIVE_RIG_TARGET_DOMAIN")
    a=t[:3,:3]; scale=float(np.linalg.norm(a[:,0]))
    need(scale>0 and np.linalg.det(a)>0 and np.allclose(a.T@a,np.eye(3)*scale**2,atol=1e-10*scale**2,rtol=1e-8),"NATIVE_RIG_FRAME_SIMILARITY")
    lookup={int(k):i for i,k in enumerate(nodes)}
    parent_by={int(k):int(p) for k,p in zip(nodes,parents)}
    need(all(p==-1 or p in lookup for p in parent_by.values()),"NATIVE_RIG_NODE_PARENT")
    for k in lookup:
        seen=set();j=k
        while j!=-1:
            need(j not in seen,"NATIVE_RIG_CYCLE");seen.add(j);j=parent_by[j]
    reconstructed=np.stack([local[i] if p==-1 else world[lookup[int(p)]]@local[i] for i,p in enumerate(parents)])
    error=float(np.abs(reconstructed-world).max())
    need(np.allclose(reconstructed,world,atol=1e-6,rtol=1e-8),"NATIVE_RIG_WORLD_REPLAY")
    selected=set(map(int,palette))
    decisions={int(d["node"]):d for d in joint_decisions}
    need(len(decisions)==len(joint_decisions) and set(decisions)==selected,"NATIVE_RIG_DECISION_COVERAGE")
    need(all(int(d["parent"])==parent_by[k] for k,d in decisions.items()),"NATIVE_RIG_DECISION_PARENT_DRIFT")
    # Parent pointers in the palette domain, preserving skipped scene-node
    # paths separately. No numeric node-id ordering assumption.
    near={};paths={}
    for k in selected:
        path=[];p=parent_by[k]
        while p!=-1 and p not in selected:
            path.append(p);p=parent_by[p]
        near[k]=p;paths[k]=path
    ordered=[];remaining=set(selected);emitted=set()
    while remaining:
        ready=sorted(k for k in remaining if near[k]==-1 or near[k] in emitted)
        need(bool(ready),"NATIVE_RIG_PALETTE_ORDER")
        ordered.extend(ready);emitted.update(ready);remaining.difference_update(ready)
    address={k:i for i,k in enumerate(ordered)}
    slots=np.array([lookup[k] for k in ordered])
    pp=np.array([address.get(near[k],-1) for k in ordered],np.int64)
    roots=int((pp==-1).sum())
    canonical=t@world[slots]
    xyz=canonical[:,:3,3]
    u,s,vh=np.linalg.svd(canonical[:,:3,:3])
    rot=u@vh
    proper=(np.linalg.det(rot)>0)&(s.min(1)>1e-12)
    frame=np.concatenate((rot[:,:,0],rot[:,:,1]),axis=1)
    frame[~proper]=0.
    ratio=s.max(1)/np.maximum(s.min(1),1e-30)
    inrange=((xyz>=coord_min)&(xyz<=coord_max)).all(1)
    quant=np.full(xyz.shape,-1,np.int64)
    quant[inrange]=np.rint((xyz[inrange]-coord_min)/(coord_max-coord_min)*(coord_bins-1)).astype(np.int64)
    role=np.full(len(ordered),-1,np.int64)
    anchors={}
    for a in anchor_decisions:
        name=a["role"];node=int(a["node"])
        need(name not in anchors and name in role_names and node in address
             and role[address[node]]<0 and a["ancestry_evidence_pass"] is True,"NATIVE_RIG_ANCHOR_REVIEW")
        anchors[name]=node;role[address[node]]=role_names.index(name)
    role_errors=[]
    for i,name in enumerate(role_names):
        p=role_parents[i]
        if name not in anchors:role_errors.append(name+":MISSING");continue
        if p<0:continue
        if role_names[p] not in anchors:role_errors.append(name+":PARENT_MISSING");continue
        j=near[anchors[name]];path=[]
        while j!=-1:
            path.append(j);j=near[j]
        if anchors[role_names[p]] not in path:role_errors.append(name+":ANCESTRY")
    # -1 means no retained anchor candidate, not reviewed absence of a role.
    arr=dict(native_node_ids=np.asarray(ordered,np.int64),
        parent_joint_index=pp,palette_order_to_joint_index=np.array([address[int(k)] for k in palette],np.int64),
        joint_xyz=xyz.astype(np.float32),joint_coord_indices_candidate=quant,
        joint_coordinate_numeric_valid=inrange,
        joint_world_gltf=world[slots],joint_local_gltf=local[slots],
        joint_world_canonical=canonical,joint_rotation_candidate=frame.astype(np.float32),
        joint_rotation_numeric_valid=proper,joint_affine_singular_values=s,
        joint_role_anchor_candidate=role,joint_role_teacher_mask=np.zeros(len(role),bool))
    report=dict(schema=SCHEMA,joint_count=len(ordered),root_count=roots,
        world_matrix_replay_max_abs=error,anchor_candidates=len(anchors),
        anchor_ancestry_holds=role_errors,
        outside_coordinate_domain=[int(ordered[i]) for i in np.flatnonzero(~inrange)],
        nonuniform_affine_nodes=[int(ordered[i]) for i in np.flatnonzero(ratio>1.00001)],
        improper_or_singular_frames=[int(ordered[i]) for i in np.flatnonzero(~proper)],
        coord_min=float(coord_min),coord_max=float(coord_max),coord_bins=coord_bins,
        skipped_nonpalette_ancestry={str(k):paths[k] for k in ordered if paths[k]},
        joint_decision_states=[decisions[k]["state"] for k in ordered],
        joint_role_candidates=[decisions[k].get("role_candidate") for k in ordered],
        native_affine_transforms_preserved=True,fsq_codes_materialized=False,
        axis_program_admitted=False,teacher_admission=False,model_batch_bound=False)
    return arr,report


def build_native_rig_targets_v1(actor,*,role_names,role_parents,**policy):
    actor=Path(actor).resolve()
    r=json.loads((actor/"RECEIPT.json").read_text())
    names=("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json","MECHANICAL_RECIPE.json","SOURCE_SCENE.json")
    need(r["teacher_admission"] is False and r["model_batch_bound"] is False,"NATIVE_RIG_RECEIPT")
    for name in names:
        p=actor/name
        need(p.resolve().is_relative_to(actor) and sha(p)==r["files"].get(name),"NATIVE_RIG_HASH:"+name)
    g,s=load(actor/names[0]),load(actor/names[1])
    scene=json.loads((actor/names[-1]).read_text())
    rec=json.loads((actor/"MECHANICAL_RECIPE.json").read_text())
    addresses=json.loads((actor/"ADDRESS_TABLE.json").read_text())
    palette=[]
    for a in addresses:
        if a.get("skin") in (None,-1):continue
        p=s[a["prefix"]+"_palette_native_nodes"]
        need(np.array_equal(p,scene["skins"][a["skin"]]["joints"]),"NATIVE_RIG_PALETTE_SCENE_DRIFT")
        palette.extend(map(int,p))
    palette=np.asarray(list(dict.fromkeys(palette)),np.int64)
    v,f=g["vertices_reference_yup"],g["triangles"]
    selected=np.isin(g["native_face_ids"],g["selected_face_ids"])
    frame=display_frame_candidate_v1(v,f[selected],json.loads((actor/"CAMERAS.json").read_text()))
    t=np.asarray(frame["canonical_from_reference_yup"])@g["source_to_reference"]
    arrays,report=measure_native_rig_v1(node_ids=g["native_node_ids"],parent_ids=g["native_parent_ids"],
        local=g["local_gltf"],world=g["world_gltf"],source_to_canonical=t,palette_nodes=palette,
        joint_decisions=rec["joint_decisions"],anchor_decisions=rec["anchor_decisions"],
        role_names=role_names,role_parents=role_parents,**policy)
    report.update(native_receipt_sha256=sha(actor/"RECEIPT.json"),input_sha256={n:sha(actor/n) for n in names},
        frame=frame)
    return arrays,report


def materialize_native_rig_targets_v1(actor,output,**policy):
    import os
    import tempfile
    actor,output=Path(actor).resolve(),Path(output).resolve()
    need(os.environ.get("GITHUB_ACTIONS")!="true","NATIVE_RIG_PRIVATE_WORKER_ONLY")
    need(not output.is_relative_to(actor) and not output.exists(),"NATIVE_RIG_OUTPUT_PATH")
    arrays,report=build_native_rig_targets_v1(actor,**policy)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-rig-",dir=output.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"NATIVE_RIG_TARGETS.npz",**arrays)
        report.update(targets_sha256=sha(stage/"NATIVE_RIG_TARGETS.npz"),operator_sha256=sha(__file__))
        (stage/"REPORT.json").write_text(json.dumps(report,indent=2,sort_keys=True))
        stage.rename(output)
    return report
