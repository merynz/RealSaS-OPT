"""Sparse independently scoped distance supervision on the existing same-H decoder.

Candidate bootstrap only. Scope addresses are loss-side identifiers, not native
shell slots or model inputs. Unknown kind is not absence; no sign is invented.
The existing recurrent context proposal is an experimental producer, not a
released inventory architecture. No M0/M*, Compiler or corpus admission.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
from torch.nn import functional as F

SCHEMA = "RealSaS.RSSvNext.SparseScopeFieldTeacher.v1"
UNKNOWN, CLOSED, OPEN = -1, 0, 1


@dataclass(frozen=True)
class SparseScopeFieldTeacherV1:
    query_xyz: Tensor       # [Q,3], canonical normalized coordinates
    scope_ids: Tensor       # [C], qualified geometric scope addresses, not shell IDs
    scope_kind: Tensor      # [C], UNKNOWN/CLOSED/OPEN
    query_rows: Tensor      # [P], sparse independently valid UDF queries
    scope_rows: Tensor      # [P], row into scope_ids
    udf: Tensor             # [P], nonnegative exact distance
    sdf: Tensor             # [P], masked signed values
    sdf_mask: Tensor        # [P], independently qualified closed sign
    inventory_complete: bool
    admission_key: str

    def tensor_fields(self):
        return {k: v for k, v in vars(self).items() if isinstance(v, Tensor)}

    def validate(self):
        q, ids, k, qr, sr, u, s, sm = (
            self.query_xyz, self.scope_ids, self.scope_kind, self.query_rows,
            self.scope_rows, self.udf, self.sdf, self.sdf_mask,
        )
        if not all(isinstance(x, Tensor) for x in (q, ids, k, qr, sr, u, s, sm)):
            raise ValueError("SPARSE_SCOPE_TENSOR")
        if (
            q.ndim != 2 or q.shape[-1] != 3 or not len(q)
            or not q.is_floating_point() or (q.abs() > 1).any()
            or ids.ndim != 1 or not len(ids) or ids.dtype != torch.long
            or (ids < 0).any() or ids.unique().numel() != len(ids)
            or k.shape != ids.shape or k.dtype != torch.long
            or ((k != UNKNOWN) & (k != CLOSED) & (k != OPEN)).any()
            or qr.ndim != 1 or not len(qr) or sr.shape != qr.shape
            or qr.dtype != torch.long or sr.dtype != torch.long
            or qr.min() < 0 or qr.max() >= len(q)
            or sr.min() < 0 or sr.max() >= len(ids)
            or u.shape != qr.shape or s.shape != u.shape or sm.shape != u.shape
            or u.dtype != q.dtype or s.dtype != q.dtype or sm.dtype != torch.bool
            or any(x.device != q.device or x.requires_grad for x in (q,ids,k,qr,sr,u,s,sm))
            or not all(torch.isfinite(x).all() for x in (q,u,s))
            or (u < 0).any()
            or torch.unique(torch.stack((qr,sr),1),dim=0).shape[0] != len(qr)
            or type(self.inventory_complete) is not bool
            or not isinstance(self.admission_key,str) or not self.admission_key
        ):
            raise ValueError("SPARSE_SCOPE_DOMAIN")
        if sm.any():
            if (k[sr[sm]] != CLOSED).any() or not torch.allclose(
                s[sm].abs(),u[sm],atol=2e-6,rtol=2e-5
            ):
                raise ValueError("SPARSE_SCOPE_SIGN_AUTHORITY")
            # Missing signed targets are allowed even for known closed scopes.
            # If sign is admitted, require evidence of both sides per scope.
            for i in sr[sm].unique().tolist():
                v=s[sm & (sr==i)]
                if not ((v<0).any() and (v>0).any()):
                    raise ValueError("SPARSE_SCOPE_SIGN_COVERAGE")
        return self

    def qualify(self, registry, *, manifest_sha256, source_asset_sha256,
                source_qualification_key, source_binding_sha256,
                generation_checkpoint_sha256, tensor_digest):
        self.validate()
        expected = dict(
            schema=SCHEMA, admission_status="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS",
            dataset_manifest_sha256=manifest_sha256,
            source_asset_sha256=source_asset_sha256,
            source_qualification_key=source_qualification_key,
            source_binding_sha256=source_binding_sha256,
            generation_checkpoint_sha256=generation_checkpoint_sha256,
            coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
            independently_complete_inventory=self.inventory_complete,
            source_rights_independently_verified=True,
            canonical_frame_independently_verified=True,
            geometric_scope_addresses_independently_verified=True,
            exact_udf_independently_verified=True,
            known_domain_labels_independently_verified=bool((self.scope_kind>=0).any()),
            signed_distance_independently_verified=bool(self.sdf_mask.any()),
            native_shell_bijection_required=False,
            source_geometry_as_encoder_input=False,
            tensor_sha256={k:tensor_digest(v) for k,v in self.tensor_fields().items()},
        )
        row=registry.get(self.admission_key)
        if not isinstance(row,Mapping) or any(k not in row or row[k]!=v for k,v in expected.items()):
            raise ValueError("SPARSE_SCOPE_RECEIPT_DRIFT")
        return self


def sparse_scope_field_objective_v1(*, model, state, teacher, registry,
        manifest_sha256, source_asset_sha256, source_qualification_key,
        source_binding_sha256, generation_checkpoint_sha256, tensor_digest,
        match_pair_budget=16777216,articulation_memory=None):
    """Loss-only variable scope matching, with the original independent decoder.

    Training rollout length is a loss schedule, not conditioning. Match only
    scopes with admitted numeric observations; do not teach absence or STOP
    on partial inventories. Work-budget failure is explicit, not truncation.
    The matching cost is O(C*P) work and O(C*C) detached storage, without a
    dense component-by-query or component-by-component-by-query tensor.
    """
    from scipy.optimize import linear_sum_assignment
    teacher.qualify(registry,manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256,
        tensor_digest=tensor_digest)
    if (not model.cfg.hybrid_scoped_fields_v3 or not model.training
        or not torch.is_grad_enabled()
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.generating_checkpoint_sha256!=generation_checkpoint_sha256
        or state.scene_triplanes.shape[0]!=1
        or teacher.query_xyz.device!=state.scene_triplanes.device
        or teacher.query_xyz.dtype!=state.scene_triplanes.dtype
        or type(match_pair_budget) is not int or match_pair_budget<1):
        raise ValueError("SPARSE_SCOPE_STATE")
    q,qr,sr,u,s,sm=(teacher.query_xyz,teacher.query_rows,teacher.scope_rows,
                     teacher.udf,teacher.sdf,teacher.sdf_mask)
    active,compact=torch.unique(sr,sorted=True,return_inverse=True)
    n=len(active)
    if n*len(qr)>match_pair_budget:
        raise ValueError("SPARSE_SCOPE_MATCH_WORK_BUDGET_HOLD")
    # Only observed scopes are used to schedule the loss-side rollout.
    stop_known=teacher.inventory_complete and n==len(teacher.scope_ids)
    kinds=teacher.scope_kind[active]
    scene_h=state.local_features
    point_h=model.iris.query(state.scene_triplanes,q[None])["H"]
    if articulation_memory is not None:
        scene_h=model.condition_geometry_on_premesh_rig_v1(scene_h,articulation_memory)
        point_h=model.condition_geometry_on_premesh_rig_v1(point_h,articulation_memory)
    slots, logits=model.component_context_proposal.unroll(scene_h,n+int(stop_known))
    z=slots[0,:n]
    point_h=point_h[0]
    decoder=model.component_udf
    counts=torch.bincount(compact,minlength=n).to(torch.float32)
    sign_counts=torch.bincount(compact[sm],minlength=n).to(torch.float32)
    # Recurrent kind logits are STOP=0, OPEN=1, CLOSED=2; the teacher
    # uses separate UNKNOWN=-1, CLOSED=0, OPEN=1.
    known=kinds!=UNKNOWN
    kind_target=torch.where(kinds==OPEN,0,1)
    with torch.no_grad():
        costs=[]
        for i in range(n):
            rows=torch.full_like(qr,i)
            up=decoder.query_sparse_pairs_v4(point_h,z,qr,rows)
            cost=torch.zeros(n,device=u.device,dtype=torch.float32)
            cost.index_add_(0,compact,(up-u).float().square())
            cost=cost/counts
            if sm.any():
                sp=decoder.query_sparse_pairs_v4(point_h,z,qr[sm],rows[sm],signed=True)
                sc=torch.zeros_like(cost)
                sc.index_add_(0,compact[sm],(sp-s[sm]).float().square())
                cost=cost+sc/sign_counts.clamp_min(1)
            if known.any():
                lp=F.log_softmax(logits[0,i,1:].float(),dim=-1)
                cost[known]=cost[known]-.15*lp[kind_target[known]]
            costs.append(cost)
        cost=torch.stack(costs)
        if not torch.isfinite(cost).all():
            raise ValueError("SPARSE_SCOPE_ASSIGNMENT_NONFINITE")
        pi,ti=linear_sum_assignment(cost.cpu().numpy())
        if len(pi)!=n or tuple(pi.tolist())!=tuple(range(n)):
            raise ValueError("SPARSE_SCOPE_ASSIGNMENT_INCOMPLETE")
    target_to_student=torch.empty(n,dtype=torch.long,device=q.device)
    target_to_student[torch.as_tensor(ti,device=q.device)]=torch.as_tensor(pi,device=q.device)
    matched=target_to_student[compact]
    up=decoder.query_sparse_pairs_v4(point_h,z,qr,matched)
    sums=torch.zeros(n,device=u.device,dtype=torch.float32).index_add(
        0,compact,(up-u).float().square())
    losses={"scoped_udf":(sums/counts).mean()}
    if sm.any():
        sp=decoder.query_sparse_pairs_v4(point_h,z,qr[sm],matched[sm],signed=True)
        sums=torch.zeros_like(counts).index_add(0,compact[sm],(sp-s[sm]).float().square())
        losses["scoped_sdf"]=(sums[sign_counts>0]/sign_counts[sign_counts>0]).mean()
    # Existence and geometric kind are different objectives. UNKNOWN has
    # a valid existence observation but no conditional OPEN/CLOSED target.
    lp=F.log_softmax(logits[0].float(),dim=-1)
    losses["scope_continue"]=-torch.logsumexp(lp[:n,1:],dim=-1).mean()
    if known.any():
        losses["scope_kind"]=F.cross_entropy(
            logits[0,target_to_student[known],1:].float(),kind_target[known])
    if stop_known:
        losses["scope_stop"]=-lp[n,0]
    if not all(torch.isfinite(v) for v in losses.values()):
        raise ValueError("SPARSE_SCOPE_LOSS_NONFINITE")
    report=dict(observed_scopes=n,inventory_scopes=len(teacher.scope_ids),
        unknown_kind_scopes=int((~known).sum()),signed_scopes=int((sign_counts>0).sum()),
        stop_supervised=stop_known,production_admitted=False)
    return losses,report


def load_materialized_scope_teacher_v1(path,*,admission_key,registry,
        manifest_sha256,source_asset_sha256,source_qualification_key,
        source_binding_sha256,generation_checkpoint_sha256,tensor_digest,
        device="cpu"):
    """Read materialized teacher arrays only under independent archive authority.

    The producer report is not an admission receipt. The registry must
    independently bind both the exact archive bytes and all loss tensors.
    No dtype coercion, mask promotion or scope count adaptation is performed.
    """
    from pathlib import Path
    import hashlib
    import numpy as np
    row=registry.get(admission_key)
    if not isinstance(row,Mapping):
        raise ValueError("SPARSE_SCOPE_ARCHIVE_NOT_ADMITTED")
    with Path(path).open("rb") as fh:
        digest=hashlib.file_digest(fh,"sha256").hexdigest()
        if row.get("targets_archive_sha256")!=digest:
            raise ValueError("SPARSE_SCOPE_ARCHIVE_HASH_DRIFT")
        fh.seek(0)
        with np.load(fh,allow_pickle=False) as archive:
            names=("query_xyz","scope_ids","scope_kind","query_rows","scope_rows","udf","sdf","sdf_mask")
            if set(archive.files)!=set(names)|{"inventory_complete"}:
                raise ValueError("SPARSE_SCOPE_ARCHIVE_SCHEMA")
            complete=archive["inventory_complete"]
            if complete.shape!=() or complete.dtype!=np.bool_:
                raise ValueError("SPARSE_SCOPE_ARCHIVE_INVENTORY")
            teacher=SparseScopeFieldTeacherV1(
                **{k:torch.from_numpy(archive[k].copy()).to(device) for k in names},
                inventory_complete=bool(complete),admission_key=admission_key)
    return teacher.qualify(registry,manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256,tensor_digest=tensor_digest)
