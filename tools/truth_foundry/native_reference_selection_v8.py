"""Actor-stable native reference selection. No reposing or review minting."""
from hashlib import sha256
import json
import numpy as np

POLICY = "SOURCE_NATIVE_REFERENCE_V1"
DERIVED_KIND = "SOURCE_DERIVED_REVIEWED_REFERENCE"
KINDS = ("SOURCE_BIND_REST", "SOURCE_DECLARED_DEFAULT", DERIVED_KIND)
DERIVED_REVIEW_FIELDS = dict(derived_reference_pose_independently_verified=True,
    source_graph_and_bind_preserved=True, reference_attachment_configuration_independently_reviewed=True,
    reference_visual_inspection_completed=True)


def _pin(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_native_reference_selection_v8(selection, edits):
    if (not isinstance(selection, dict) or set(selection) != {"policy", "state_kind", "source_state_evidence_sha256"}
            or selection["policy"] != POLICY or selection["state_kind"] not in KINDS
            or not _pin(selection["source_state_evidence_sha256"])):
        raise ValueError("FACTORY_NATIVE_REFERENCE_SELECTION_DOMAIN")
    if not isinstance(edits,(list,tuple)):
        raise ValueError("FACTORY_NATIVE_REFERENCE_REPOSING_HOLD")
    if selection["state_kind"]==DERIVED_KIND:
        if (len(edits)!=1 or not isinstance(edits[0],dict)
                or edits[0].get("kind")!="reviewed_local_state"
                or edits[0].get("evidence_sha256")!=selection["source_state_evidence_sha256"]):
            raise ValueError("FACTORY_NATIVE_REFERENCE_DERIVED_PROGRAM_HOLD")
    elif len(edits):
        raise ValueError("FACTORY_NATIVE_REFERENCE_REPOSING_HOLD")
    return dict(selection)


def native_reference_selection_fields_v8(selection, program, posed_global, inverse_bind):
    """Pin the actual existing reference program and verify a bind-rest claim.

    SOURCE_DECLARED_DEFAULT is not assumed to equal bind. The existing
    reference geometry owner still verifies rigid frames and independent XYZ.
    """
    selection = validate_native_reference_selection_v8(selection, program.get("edits"))
    keys = ("source_asset_sha256", "source_local_sha256", "default_world_sha256", "profile_sha256", "frame_sha256", "review_sha256")
    if (program.get("schema") != "BUSTED.NativeReferencePoseProgram.v1"
            or any(not _pin(program.get(k)) for k in keys)):
        raise ValueError("FACTORY_NATIVE_REFERENCE_PROGRAM_DOMAIN")
    ids = tuple(program["node_ids"]); palette = tuple(program["palette_node_ids"])
    w = np.asarray(posed_global, dtype=np.float64); b = np.asarray(inverse_bind, dtype=np.float64)
    if (not palette or len(set(palette)) != len(palette) or not set(palette) <= set(ids)
            or w.shape != b.shape or w.shape != (len(palette), 4, 4)
            or not np.isfinite(w).all() or not np.isfinite(b).all()
            or not np.array_equal(w[:, 3], np.broadcast_to([0., 0., 0., 1.], (len(w), 4)))
            or not np.array_equal(b[:, 3], np.broadcast_to([0., 0., 0., 1.], (len(b), 4)))):
        raise ValueError("FACTORY_NATIVE_REFERENCE_MATRIX_DOMAIN")
    error = float(np.max(np.abs(w @ b - np.eye(4))))
    if selection["state_kind"] == "SOURCE_BIND_REST" and error > 1e-5:
        raise ValueError("FACTORY_NATIVE_REFERENCE_NOT_BIND_REST")
    # Full source scene state, independent of palette permutation. No per-view
    # reference choice; actor-level registry pins this to one reviewed state.
    state = dict(source_asset_sha256=program["source_asset_sha256"], node_ids=list(ids),
                 parent_ids=list(program["parent_ids"]), source_local_sha256=program["source_local_sha256"],
                 default_world_sha256=program["default_world_sha256"])
    if selection["state_kind"]==DERIVED_KIND:
        for k in ("reference_local_sha256","reference_world_sha256"):
            if not _pin(program.get(k)):
                raise ValueError("FACTORY_NATIVE_REFERENCE_DERIVED_STATE_PIN_HOLD")
            state[k]=program[k]
        state["derived_edit_sha256"]=_digest(program["edits"])
    fields = dict(schema="BUSTED.NativeReferenceSelection.v8", selection=selection,
                  source_asset_sha256=program["source_asset_sha256"],
                  reference_state_sha256=_digest(state), reference_program_sha256=_digest(program),
                  anatomical_frame_sha256=program["frame_sha256"])
    return fields, dict(bind_action_max_abs=error, teacher_admission=False)


def require_native_reference_selection_v8(fields, *, manifest, registry, derived_reference_evidence_sha256=None):
    """External single-reference review, shared across every source view."""
    if not _pin(manifest):
        raise ValueError("FACTORY_NATIVE_REFERENCE_MANIFEST_DOMAIN")
    key = "factory_native_reference_selection:" + fields["source_asset_sha256"]
    expected = dict(fields, dataset_manifest_sha256=manifest,
                    native_reference_independently_qualified=True,
                    stable_actor_reference_independently_verified=True,
                    source_state_kind_independently_verified=True)
    if fields["selection"]["state_kind"]==DERIVED_KIND:
        if not _pin(derived_reference_evidence_sha256):
            raise ValueError("FACTORY_NATIVE_REFERENCE_SELECTION_NOT_ADMITTED")
        expected.update(DERIVED_REVIEW_FIELDS,derived_reference_evidence_sha256=derived_reference_evidence_sha256)
    elif derived_reference_evidence_sha256 is not None:
        raise ValueError("FACTORY_NATIVE_REFERENCE_FOREIGN_DERIVED_EVIDENCE")
    if registry.get(key) != expected:
        raise ValueError("FACTORY_NATIVE_REFERENCE_SELECTION_NOT_ADMITTED")
    return _digest(expected)


def derive_native_bind_reference_candidate_v8(source_local, parent_ids, palette_node_ids,
        inverse_bind, bind_input_to_world, *, alignment_evidence_sha256,
        palette_skin_support=None):
    """Recover a bind-state scene candidate, not an authored default or admission.

    C is an independently reviewable positive proper similarity from the common
    bind-input domain to scene world. For each palette node j set W_j=C I_j^-1;
    recover L_j from its actual parent. Nonpalette locals stay byte-identical
    in the FP64 input domain. No pose-specific polar projection or reparenting.
    Even exact palette replay does not prove source engine/constraint legality.
    With an explicit positive skin-support mask, unweighted palette locals
    are preserved rather than treating unused inverse binds as anatomy.
    None retains the historical all-palette hypothetical diagnostic only.
    The caller must derive the mask from verified native effective CSR.
    A support-only result is not an all-palette SOURCE_BIND_REST claim.
    """
    from .native_palette_graph_v8 import project_native_palette_graph_v8
    l=np.asarray(source_local,dtype=np.float64)
    par=np.asarray(parent_ids); pal=np.asarray(palette_node_ids)
    ib=np.asarray(inverse_bind,dtype=np.float64); c=np.asarray(bind_input_to_world,dtype=np.float64)
    project_native_palette_graph_v8(par,pal)
    def affine(a,shape):
        return (a.shape==shape and np.isfinite(a).all()
                and np.array_equal(a[...,3,:],np.broadcast_to([0.,0.,0.,1.],a.shape[:-2]+(4,)))
                and np.all(np.linalg.det(a[...,:3,:3])>0)
                and np.all(np.linalg.cond(a[...,:3,:3])<=1e6))
    if (not _pin(alignment_evidence_sha256) or not affine(l,(len(par),4,4))
            or not affine(ib,(len(pal),4,4)) or not affine(c,(4,4))):
        raise ValueError("FACTORY_BIND_REFERENCE_INPUT_HOLD")
    s=float(np.cbrt(np.linalg.det(c[:3,:3]))); r=c[:3,:3]/s
    if s<=1e-12 or np.max(abs(r.T@r-np.eye(3)))>3e-6:
        raise ValueError("FACTORY_BIND_REFERENCE_ALIGNMENT_HOLD")
    support=(np.ones(len(pal),dtype=bool) if palette_skin_support is None
             else np.asarray(palette_skin_support))
    if support.shape!=(len(pal),) or support.dtype!=np.bool_ or not support.any():
        raise ValueError("FACTORY_BIND_REFERENCE_SUPPORT_HOLD")
    target=c@np.linalg.inv(ib)
    by_node={int(node):i for i,node in enumerate(pal) if support[i]}
    children=[[] for _ in par]; order=[]
    for node,p in enumerate(par):
        if p==-1:order.append(node)
        else:children[int(p)].append(node)
    for node in order:order.extend(children[node])
    local=l.copy(); world=np.empty_like(l)
    for node in order:
        pw=np.eye(4) if par[node]==-1 else world[par[node]]
        if node in by_node:local[node]=np.linalg.solve(pw,target[by_node[node]])
        world[node]=pw@local[node]
    actions=world[pal]@ib
    if (not np.isfinite(world).all() or not np.allclose(world[pal[support]],target[support],atol=1e-9,rtol=1e-10)
            or not np.allclose(actions[support],c,atol=1e-9,rtol=1e-10)):
        raise ValueError("FACTORY_BIND_REFERENCE_REPLAY_HOLD")
    # A matrix may be exactly replayable but not glTF TRS/rigid admissible.
    q=local[pal,:3,:3]; q=q/np.linalg.norm(q,axis=1)[:,None,:]
    e=np.max(abs(q.transpose(0,2,1)@q-np.eye(3)),axis=(1,2))
    report=dict(schema="BUSTED.NativeBindReferenceCandidateDiagnostic.v8",
        source_alignment_evidence_sha256=alignment_evidence_sha256,common_scale=s,
        palette_world_max_abs=float(np.max(abs(world[pal]-target))),
        skin_action_max_abs=float(np.max(abs(actions-c))),
        supported_palette_world_max_abs=float(np.max(abs(world[pal[support]]-target[support]))),
        supported_skin_action_max_abs=float(np.max(abs(actions[support]-c))),
        support_mode="ALL_PALETTE_HYPOTHESIS" if palette_skin_support is None else "EXPLICIT_POSITIVE_SKIN_SUPPORT",
        supported_palette_count=int(support.sum()),unsupported_palette_count=int((~support).sum()),
        unsupported_palette_locals_preserved=bool(np.array_equal(local[pal[~support]],l[pal[~support]])),
        local_trs_gram_max_abs=float(e.max()),local_trs_outside_1e5=int((e>1e-5).sum()),
        independent_engine_replay=False,source_constraint_transport_qualified=False,
        full_neutral_eligibility=False,teacher_admission=False)
    return dict(local=local,world=world,actions=actions,report=report,teacher_admission=False)
