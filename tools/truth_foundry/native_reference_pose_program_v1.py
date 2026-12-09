"""Factory-only native scene reference pose program. No source admission."""
from __future__ import annotations
from hashlib import sha256
import json
import numpy as np

SCHEMA = "BUSTED.NativeReferencePoseProgram.v1"
DERIVED_LOCAL_STATE_KIND = "reviewed_local_state"


def _pin(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _affine(value, count):
    a = np.asarray(value, dtype=np.float64)
    if (a.shape != (count, 4, 4) or not np.isfinite(a).all()
            or not np.array_equal(a[:, 3], np.broadcast_to([0., 0., 0., 1.], (count, 4)))
            or np.any(np.linalg.det(a[:, :3, :3]) == 0)):
        raise ValueError("FACTORY_REFERENCE_AFFINE_DOMAIN")
    return a.copy()


def _rotation(axis, angle):
    x, y, z = axis
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k)


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (3,) or not np.isfinite(x).all() or np.linalg.norm(x) <= 1e-12:
        raise ValueError("FACTORY_REFERENCE_DIRECTION_HOLD")
    return x / np.linalg.norm(x)


def _proper_group_rotation(source, target):
    """Solve one proper rotation for multiple direction targets.

    Noncollinear evidence is required: no implicit twist choice. The
    Gram test is necessary, and the final residual also excludes an
    orientation reversal on a full-rank set. No least-squares compromise
    is accepted as an exact anatomical target.
    """
    u=np.stack([_unit(x) for x in source])
    v=np.stack([_unit(x) for x in target])
    if u.shape!=v.shape or len(u)<2:
        raise ValueError("FACTORY_REFERENCE_GROUP_DOMAIN")
    if (np.linalg.svd(u,compute_uv=False)[1]<1e-4
            or np.linalg.svd(v,compute_uv=False)[1]<1e-4):
        raise ValueError("FACTORY_REFERENCE_GROUP_TWIST_UNDERDETERMINED")
    if np.max(np.abs(u@u.T-v@v.T))>1e-6:
        raise ValueError("FACTORY_REFERENCE_GROUP_GRAM_HOLD")
    a,_,bt=np.linalg.svd(v.T@u)
    r=a@np.diag([1.,1.,np.linalg.det(a@bt)])@bt
    if (np.linalg.det(r)<=0 or
            np.max(np.linalg.norm(u@r.T-v,axis=1))>1e-6):
        raise ValueError("FACTORY_REFERENCE_GROUP_PROPER_ROTATION_HOLD")
    return r


def evaluate_native_reference_pose_v1(*, node_ids, parent_ids, source_local,
        independent_default_world, palette_node_ids, edits, source_asset_sha256,
        profile_sha256, frame_sha256, tolerance=1e-8, review_sha256=None):
    """Replay ordered manual edits on the full scene, including nonpalette nodes.

    Each edit aims a native descendant, jointly aims multiple noncollinear
    descendants with one proper rotation, or applies an explicit world-axis
    rotation. Aim twist is an explicit angle about the
    target direction, not an inferred source DOF. The ordered recipe includes
    evidence identifiers and caller-declared angular bounds. A proper parent
    similarity is required for a world rotation to preserve the local metric.
    The result is diagnostic: neither the bounds nor evidence IDs certify legal
    source DOF, constraint evaluation, collisions, or independent posed truth.
    """
    ids, parents, palette = tuple(node_ids), tuple(parent_ids), tuple(palette_node_ids)
    n = len(ids)
    if (not n or len(parents) != n or not palette
            or any(type(i) is not int or i < 0 for i in ids)
            or any(type(i) is not int for i in (*parents, *palette))
            or len(set(ids)) != n or len(set(palette)) != len(palette)
            or any(p != -1 and p not in ids for p in parents)
            or any(j not in ids for j in palette)
            or not np.isfinite(tolerance) or not 0 < tolerance <= 1e-5
            or any(type(h) is not str or len(h) != 64 or any(c not in '0123456789abcdef' for c in h)
                   for h in (source_asset_sha256, profile_sha256, frame_sha256))):
        raise ValueError("FACTORY_REFERENCE_SCENE_ADDRESS")
    if review_sha256 is not None and (type(review_sha256) is not str or len(review_sha256)!=64
            or any(c not in '0123456789abcdef' for c in review_sha256)):
        raise ValueError("FACTORY_REFERENCE_REVIEW_IDENTITY")
    row = {j:i for i,j in enumerate(ids)}
    children = {j:[] for j in ids}
    roots = []
    for j,p in zip(ids,parents):
        (roots if p == -1 else children[p]).append(j)
    order = roots.copy()
    for j in order:
        order.extend(children[j])
    if len(order) != n:
        raise ValueError("FACTORY_REFERENCE_SCENE_CYCLE")
    local = _affine(source_local, n)
    default = _affine(independent_default_world, n)
    original = local.copy()
    def forward():
        world = np.empty_like(local)
        for j in order:
            i = row[j]; p = parents[i]
            world[i] = local[i] if p == -1 else world[row[p]] @ local[i]
        if not np.isfinite(world).all():
            raise ValueError("FACTORY_REFERENCE_WORLD_NONFINITE")
        return world
    world = forward()
    default_error = float(np.max(np.abs(world-default)))
    if default_error > tolerance:
        raise ValueError("FACTORY_REFERENCE_DEFAULT_REPLAY_HOLD")
    if not isinstance(edits,(list,tuple)):
        raise ValueError("FACTORY_REFERENCE_EDIT_DOMAIN")
    realized = []
    derived=[e for e in edits if isinstance(e,dict) and e.get("kind")==DERIVED_LOCAL_STATE_KIND]
    if derived:
        if len(edits)!=1 or len(derived)!=1:
            raise ValueError("FACTORY_REFERENCE_DERIVED_STATE_EXCLUSIVE")
        edit=derived[0]
        if (set(edit)!={"kind","updates","evidence_sha256"} or not _pin(edit["evidence_sha256"])
                or not isinstance(edit["updates"],(tuple,list)) or not edit["updates"]):
            raise ValueError("FACTORY_REFERENCE_DERIVED_STATE_DOMAIN")
        seen=set(); attachments=[]
        for update in edit["updates"]:
            if not isinstance(update,dict):
                raise ValueError("FACTORY_REFERENCE_DERIVED_UPDATE_DOMAIN")
            n=update.get("node");mode=update.get("mode")
            common={"node","mode","local","evidence_sha256"}
            if (type(n) is not int or n not in row or n in seen
                    or mode not in ("REVIEWED_LOCAL_TRS","POSE_LOCAL_ROTATION","REFERENCE_ATTACHMENT_PLACEMENT")
                    or set(update)!=(common|({"holder","holder_local"} if mode=="REFERENCE_ATTACHMENT_PLACEMENT" else set()))
                    or not _pin(update.get("evidence_sha256"))):
                raise ValueError("FACTORY_REFERENCE_DERIVED_UPDATE_DOMAIN")
            seen.add(n);i=row[n]
            m=_affine([update["local"]],1)[0]
            before=original[i,:3,:3];after=m[:3,:3];metric=before.T@before
            # REVIEWED_LOCAL_TRS is a derived state, not a claim of bind recovery.
            # Native graph and bind are immutable. The local linear metric
            # is preserved; no polar repair, reflection, scale or shear edit.
            if (np.linalg.det(before)<=0 or np.linalg.det(after)<=0
                    or np.linalg.norm(after.T@after-metric)>3e-6*np.linalg.norm(metric)):
                raise ValueError("FACTORY_REFERENCE_DERIVED_METRIC_HOLD")
            if mode=="POSE_LOCAL_ROTATION" and not np.allclose(m[:3,3],original[i,:3,3],atol=1e-9,rtol=0):
                raise ValueError("FACTORY_REFERENCE_DERIVED_TRANSLATION_HOLD")
            if mode=="REFERENCE_ATTACHMENT_PLACEMENT":
                holder=update["holder"]
                if type(holder) is not int or holder not in row or holder==n:
                    raise ValueError("FACTORY_REFERENCE_ATTACHMENT_HOLDER_DOMAIN")
                h=holder
                while h!=-1:
                    if h==n:raise ValueError("FACTORY_REFERENCE_ATTACHMENT_HOLDER_CYCLE")
                    h=parents[row[h]]
                relative=_affine([update["holder_local"]],1)[0]
                q=relative[:3,:3]
                if np.linalg.det(q)<=0 or not np.allclose(q.T@q,np.eye(3),atol=1e-5,rtol=0):
                    raise ValueError("FACTORY_REFERENCE_ATTACHMENT_RIGID_RELATION_HOLD")
                attachments.append((n,holder,relative))
            local[i]=m
            realized.append(dict(node=n,mode=mode))
        world=forward()
        for n,holder,relative in attachments:
            if not np.allclose(world[row[n]],world[row[holder]]@relative,atol=tolerance,rtol=0):
                raise ValueError("FACTORY_REFERENCE_ATTACHMENT_RELATION_HOLD")
    for edit in (() if derived else edits):
        if (not isinstance(edit, dict) or edit.get('kind') not in ('aim','aim_group','rotate')
                or type(edit.get('node')) is not int or edit['node'] not in row
                or not isinstance(edit.get('evidence'), str) or not edit['evidence'].strip()):
            raise ValueError("FACTORY_REFERENCE_EDIT_DOMAIN")
        j = edit['node']; i = row[j]; p = parents[i]
        if edit['kind'] == 'aim':
            if set(edit) != {'kind','node','descendant','direction','twist_rad','max_angle_rad','evidence'}:
                raise ValueError("FACTORY_REFERENCE_EDIT_DOMAIN")
            d = edit['descendant']
            if type(d) is not int or d not in row or d == j:
                raise ValueError("FACTORY_REFERENCE_DESCENDANT_ADDRESS")
            a = parents[row[d]]
            while a != -1 and a != j:
                a = parents[row[a]]
            if a != j:
                raise ValueError("FACTORY_REFERENCE_DESCENDANT_ADDRESS")
            u = _unit(world[row[d], :3, 3]-world[i, :3, 3]); v = _unit(edit['direction'])
            cross = np.cross(u,v); sine = np.linalg.norm(cross); cosine = np.clip(u@v,-1.,1.)
            if sine <= 1e-12 and cosine < 0:
                raise ValueError("FACTORY_REFERENCE_ANTIPARALLEL_TWIST_HOLD")
            swing = np.eye(3) if sine <= 1e-12 else _rotation(cross/sine, np.arctan2(sine,cosine))
            twist = float(edit['twist_rad'])
            if not np.isfinite(twist) or abs(twist)>np.pi:
                raise ValueError("FACTORY_REFERENCE_TWIST_DOMAIN")
            r = _rotation(v,twist) @ swing
        elif edit['kind']=='aim_group':
            if (set(edit)!={'kind','node','descendants','directions','max_angle_rad','evidence'}
                    or not isinstance(edit['descendants'],(tuple,list))
                    or not isinstance(edit['directions'],(tuple,list))
                    or len(edit['descendants'])!=len(edit['directions'])
                    or len(edit['descendants'])<2
                    or any(type(d) is not int or d not in row or d==j for d in edit['descendants'])
                    or len(set(edit['descendants']))!=len(edit['descendants'])):
                raise ValueError("FACTORY_REFERENCE_GROUP_DOMAIN")
            source=[]
            for d in edit['descendants']:
                a=parents[row[d]]
                while a!=-1 and a!=j:
                    a=parents[row[a]]
                if a!=j:
                    raise ValueError("FACTORY_REFERENCE_DESCENDANT_ADDRESS")
                source.append(world[row[d],:3,3]-world[i,:3,3])
            r=_proper_group_rotation(source,edit['directions'])
        else:
            if set(edit) != {'kind','node','axis','angle_rad','max_angle_rad','evidence'}:
                raise ValueError("FACTORY_REFERENCE_EDIT_DOMAIN")
            axis = _unit(edit['axis']); angle = float(edit['angle_rad'])
            if not np.isfinite(angle) or abs(angle)>np.pi:
                raise ValueError("FACTORY_REFERENCE_ROTATION_DOMAIN")
            r = _rotation(axis,angle)
        angle = float(np.arccos(np.clip((np.trace(r)-1)/2,-1.,1.)))
        limit = float(edit['max_angle_rad'])
        if not np.isfinite(limit) or not 0 <= limit <= np.pi or angle > limit+1e-9:
            raise ValueError("FACTORY_REFERENCE_DECLARED_ANGLE_HOLD")
        parent = np.eye(3) if p == -1 else world[row[p], :3, :3]
        sigma = np.linalg.svd(parent,compute_uv=False)
        if np.linalg.det(parent) <= 0 or sigma[-1] <= 1e-12 or sigma[0]/sigma[-1] > 1+1e-6:
            raise ValueError("FACTORY_REFERENCE_PARENT_SIMILARITY_HOLD")
        before = local[i,:3,:3].copy()
        local[i,:3,:3] = np.linalg.solve(parent, r@parent@before)
        metric = before.T@before
        if np.linalg.norm(local[i,:3,:3].T@local[i,:3,:3]-metric) > 3e-6*np.linalg.norm(metric):
            raise ValueError("FACTORY_REFERENCE_LOCAL_METRIC_HOLD")
        world = forward()
        realized.append(dict(node=j, rotation_angle_rad=angle))
    # Earlier aims can be invalidated by later edits. Check final directions.
    for edit in edits:
        if edit['kind'] in ('aim','aim_group'):
            pairs=([(edit['descendant'],edit['direction'])] if edit['kind']=='aim'
                   else zip(edit['descendants'],edit['directions']))
            for d,v in pairs:
                u=_unit(world[row[d],:3,3]-world[row[edit['node']],:3,3])
                if np.linalg.norm(u-_unit(v)) > 1e-6:
                    raise ValueError("FACTORY_REFERENCE_FINAL_DIRECTION_HOLD")
    program = dict(schema=SCHEMA, source_asset_sha256=source_asset_sha256,
        profile_sha256=profile_sha256, frame_sha256=frame_sha256, node_ids=ids,
        parent_ids=parents, palette_node_ids=palette, source_local_sha256=_digest(original.tolist()),
        default_world_sha256=_digest(default.tolist()), edits=edits, tolerance=float(tolerance))
    if derived:
        program.update(reference_local_sha256=_digest(local.tolist()),
                       reference_world_sha256=_digest(world.tolist()))
    if review_sha256 is not None:
        program['review_sha256']=review_sha256
    return dict(program=program, program_sha256=_digest(program), local=local, world=world,
        palette_global=world[[row[j] for j in palette]], realized=realized,
        default_replay_max_abs=default_error, teacher_admission=False,
        authority="DIAGNOSTIC_MANUAL_REFERENCE_PROGRAM_NOT_SOURCE_QUALIFICATION")
