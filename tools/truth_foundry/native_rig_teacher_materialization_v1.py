"""Lossless native rig target preparation before student extraction.

Native palette addresses, ancestry, local/world transforms, authored scale
and reviewed role candidates remain separate from AXIS tokenization.
A frame rotation derived by polar decomposition is a proposal, not a
substitute for the original affine transform or a motion proof.
"""
import json
from pathlib import Path
import numpy as np
from hashlib import file_digest


def need(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        return {key:archive[key].copy() for key in archive.files}


def display_frame_candidate_v1(vertices,faces,cameras):
    """Recover a uniform transform that preserves source orthographic pixels.

    The eight source render angles are NOT the six generated target views.
    This establishes projection parity only, not front/pose correctness.
    """
    v,f=np.asarray(vertices),np.asarray(faces)
    center=np.asarray(cameras["display_center"],np.float64)
    scale=float(cameras["display_scale"])
    angles=np.asarray(cameras["view_angles"],np.float64)
    cam=np.asarray(cameras["camera_13"],np.float64)
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
        and f.ndim==2 and f.shape[1]==3 and len(f) and f.dtype.kind in "iu"
        and f.min()>=0 and f.max()<len(v)
        and center.shape==(3,) and np.isfinite(center).all()
        and np.isfinite(scale) and scale>0
        and angles.shape==(8,) and np.array_equal(angles,np.arange(8)*45)
        and cam.shape==(8,13) and np.isfinite(cam).all()
        and (cam[:,12]>0).all(),"CANONICAL_DISPLAY_DOMAIN")
    t=np.eye(4);t[:3,:3]*=scale;t[:3,3]=-center*scale
    axes=cam[:,3:12].reshape(8,3,3)
    need(np.allclose(axes@axes.transpose(0,2,1),np.eye(3),atol=1e-9,rtol=0)
        and np.allclose(np.linalg.det(axes),1,atol=1e-9,rtol=0),
        "CANONICAL_DISPLAY_CAMERA_AXES")
    normalized=cam.copy()
    normalized[:,:3]=(cam[:,:3]-center)*scale
    normalized[:,12]*=scale
    rad=np.deg2rad(angles)
    radial=np.column_stack((np.sin(rad),np.zeros(8),np.cos(rad)))
    right=np.column_stack((-np.cos(rad),np.zeros(8),np.sin(rad)))
    expected=np.column_stack((2*radial,right,np.tile([0,1,0],(8,1)),-radial,np.ones(8)))
    need(np.allclose(normalized,expected,atol=1e-8,rtol=0),"CANONICAL_DISPLAY_CAMERA_POLICY_DRIFT")
    used=np.unique(f)
    original=v[used]
    canonical=(original-center)*scale
    need(np.max(np.abs(canonical))<=1+1e-8,"CANONICAL_DISPLAY_OUTSIDE_FIELD_DOMAIN")
    # Independently compare all projected native vertices under both frames.
    a=np.einsum("kvi,kji->kvj",original[None]-cam[:,None,:3],axes[:,:2])/cam[:,None,12:13]
    b=np.einsum("kvi,kji->kvj",canonical[None]-normalized[:,None,:3],axes[:,:2])/normalized[:,None,12:13]
    error=float(np.max(np.abs(a-b)))
    need(error<=1e-9,"CANONICAL_DISPLAY_PROJECTION_DRIFT")
    return dict(canonical_from_reference_yup=t.tolist(),
        transformed_camera_13=normalized.tolist(),projection_max_abs=error,
        selected_bounds_min=canonical.min(0).tolist(),selected_bounds_max=canonical.max(0).tolist(),
        observed_candidate_angles=[0,180],virtual_target_angles=[270,315,0,45,90,180],
        source_render_angles=angles.astype(int).tolist(),
        canonical_frame_admission=False,teacher_admission=False)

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
    anchor_abstentions=[]
    seen_roles=set()
    for a in anchor_decisions:
        name=a["role"]
        need(name in role_names and name not in seen_roles
             and type(a["ancestry_evidence_pass"]) is bool,"NATIVE_RIG_ANCHOR_REVIEW")
        seen_roles.add(name)
        if a["ancestry_evidence_pass"] is False:
            # Explicit historical rejection is not a missing numeric rig.
            # Preserve the decision byte-for-byte in the report; never use
            # its address as a positive role or as a negative role label.
            anchor_abstentions.append(a)
            continue
        need(type(a["node"]) is int and a["node"] in address
             and role[address[a["node"]]]<0,"NATIVE_RIG_ANCHOR_REVIEW")
        node=a["node"]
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
        anchor_ancestry_holds=role_errors,source_anchor_abstentions=anchor_abstentions,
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


def adapt_native_mechanical_recipe_v1(recipe,node_ids,parent_ids,palette_nodes):
    """Preserve historical role groups without converting them to joint anchors.

    Legacy exact anchors retain their existing path. Group/palette recipes
    support numeric joint/frame candidates only; no role CE, control or
    semantic absence is inferred from a broad anatomical group.
    """
    if not isinstance(recipe,dict):
        raise ValueError("NATIVE_MECHANICAL_RECIPE_DOMAIN")
    if "joint_decisions" in recipe or "anchor_decisions" in recipe:
        need(isinstance(recipe.get("joint_decisions"),list)
             and isinstance(recipe.get("anchor_decisions"),list),
             "NATIVE_MECHANICAL_LEGACY_LAYOUT")
        return recipe["joint_decisions"],recipe["anchor_decisions"],{
            "source_recipe_layout":"EXACT_LEGACY_JOINT_ANCHOR_RECIPE",
            "group_to_anchor_inference":False}
    node_ids,parent_ids,palette_nodes=map(np.asarray,(node_ids,parent_ids,palette_nodes))
    need(node_ids.ndim==parent_ids.ndim==palette_nodes.ndim==1
         and node_ids.shape==parent_ids.shape and len(np.unique(node_ids))==len(node_ids)
         and len(np.unique(palette_nodes))==len(palette_nodes)
         and np.isin(palette_nodes,node_ids).all(),"NATIVE_MECHANICAL_ADDRESS_DOMAIN")
    parents={int(k):int(p) for k,p in zip(node_ids,parent_ids)}
    groups={}
    if "palette_roles" in recipe:
        layout="SOURCE_PALETTE_ROLE_GROUPS"
        need(isinstance(recipe.get("body_roles"),dict)
             and isinstance(recipe["palette_roles"],list)
             and isinstance(recipe.get("typed_role_abstentions"),list),
             "NATIVE_MECHANICAL_PALETTE_LAYOUT")
        group_keys=("body_roles",)
    else:
        layout="SOURCE_BODY_AUXILIARY_GROUPS"
        group_keys=("body_role_candidates","auxiliary_role_candidates")
        need(all(isinstance(recipe.get(k),dict) for k in group_keys),
             "NATIVE_MECHANICAL_GROUP_LAYOUT")
    for key in group_keys:
        groups[key]={}
        for role,members in recipe[key].items():
            need(isinstance(role,str) and bool(role) and isinstance(members,list)
                 and all(type(n) is int and n in parents for n in members)
                 and len(set(members))==len(members),"NATIVE_MECHANICAL_GROUP_ADDRESS")
            groups[key][role]=list(members)
    rows={}
    for row in recipe.get("palette_roles",[]):
        need(isinstance(row,dict) and type(row.get("node")) is int
             and row["node"] in parents and row["node"] not in rows
             and type(row.get("parent")) is int and row["parent"]==parents[row["node"]]
             and isinstance(row.get("role"),str) and bool(row["role"]),
             "NATIVE_MECHANICAL_PALETTE_ROW_DRIFT")
        rows[row["node"]]=row
    abstain=set()
    for row in recipe.get("typed_role_abstentions",[]):
        need(isinstance(row,dict) and type(row.get("node")) is int
             and row["node"] in parents
             and row.get("parent")==parents[row["node"]],
             "NATIVE_MECHANICAL_ABSTENTION_ADDRESS")
        abstain.add(row["node"])
    decisions=[]
    for value in palette_nodes:
        node=int(value)
        memberships=[role for g in groups.values() for role,members in g.items() if node in members]
        explicit=rows.get(node,{}).get("role")
        held=node in abstain or (explicit is not None and "HOLD" in explicit.upper())
        decisions.append(dict(node=node,parent=parents[node],
            state="SOURCE_ROLE_UNRESOLVED" if held or not (explicit or memberships)
                  else "SOURCE_ROLE_GROUP_CANDIDATE_ONLY",
            role_candidate=None if held else explicit if explicit is not None else
                           memberships[0] if len(memberships)==1 else None))
    return decisions,[],dict(source_recipe_layout=layout,
        source_role_groups=groups,source_palette_role_rows=list(rows.values()),
        source_typed_role_abstentions=recipe.get("typed_role_abstentions",[]),
        group_to_anchor_inference=False,role_anchor_supervision=False)


def build_native_rig_targets_v1(actor,*,role_names,role_parents,**policy):
    actor=Path(actor).resolve()
    r=json.loads((actor/"RECEIPT.json").read_text())
    names=("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json","MECHANICAL_RECIPE.json","SOURCE_SCENE.json")
    need(r.get("schema") in ("BUSTED.First97NativeFoundryReceipt.v1",
                              "BUSTED.First97NativeFoundryReceipt.v2")
        and r.get("manual_complete") is True
        and r.get("teacher_admission") is False and r.get("model_batch_bound") is False,
        "NATIVE_RIG_RECEIPT")
    need(isinstance(r.get("source_sha256"),str) and len(r["source_sha256"])==64
        and all(c in "0123456789abcdef" for c in r["source_sha256"]),
        "NATIVE_RIG_SOURCE_IDENTITY")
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
    decisions,anchors,recipe_report=adapt_native_mechanical_recipe_v1(rec,g["native_node_ids"],g["native_parent_ids"],palette)
    arrays,report=measure_native_rig_v1(node_ids=g["native_node_ids"],parent_ids=g["native_parent_ids"],
        local=g["local_gltf"],world=g["world_gltf"],source_to_canonical=t,palette_nodes=palette,
        joint_decisions=decisions,anchor_decisions=anchors,
        role_names=role_names,role_parents=role_parents,**policy)
    report.update(source_asset_sha256=r["source_sha256"],native_receipt_sha256=sha(actor/"RECEIPT.json"),input_sha256={n:sha(actor/n) for n in names},
        frame=frame,**recipe_report)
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
