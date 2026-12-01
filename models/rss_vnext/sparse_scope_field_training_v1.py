"""Sparse independently scoped distance supervision on the existing same-H decoder.

Explicit opt-in context training only. Scope addresses are loss-side identifiers, not native
shell slots or model inputs. Unknown kind is not absence; no sign is invented.
The context sequence shares the existing component field decoder; neither
this loss nor its assignment is a production extraction admission. No M0/M*, Compiler or corpus admission.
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


def sparse_scope_field_objective_v1(*, model, state, context_sequence, teacher, registry,
        manifest_sha256, source_asset_sha256, source_qualification_key,
        source_binding_sha256, generation_checkpoint_sha256, tensor_digest,
        step_budget, match_pair_budget=16777216, pair_chunk=2048):
    """Exact sparse SmoothL1 assignment; no source IDs enter recurrence.

    Work budget bounds total candidate/observed pair comparisons. Every
    admitted pair is evaluated or the whole objective holds. Field graphs
    are retained only for matched observations and checkpointed by chunk.
    Existence, known topology, and signed support have independent masks.
    """
    from scipy.optimize import linear_sum_assignment
    from torch.utils.checkpoint import checkpoint
    from .component_context_sequence_v1 import (
        ComponentContextSequenceV1, context_existence_loss_v1,
        query_component_context_field_v1,
    )
    teacher.qualify(registry,manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256,
        tensor_digest=tensor_digest)
    if (not isinstance(context_sequence,ComponentContextSequenceV1)
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.generating_checkpoint_sha256!=generation_checkpoint_sha256
        or state.camera_features is not None
        or state.scene_triplanes.shape[0]!=1
        or teacher.query_xyz.device!=state.scene_triplanes.device
        or teacher.query_xyz.dtype!=state.scene_triplanes.dtype
        or type(match_pair_budget) is not int or match_pair_budget<1
        or type(pair_chunk) is not int or pair_chunk<1):
        raise ValueError("SPARSE_SCOPE_STATE")
    q,qr,sr,u,s,sm=(teacher.query_xyz,teacher.query_rows,teacher.scope_rows,
                     teacher.udf,teacher.sdf,teacher.sdf_mask)
    active,compact=torch.unique(sr,sorted=True,return_inverse=True)
    n=len(active)
    # Both the cost matrix and every admitted field comparison consume work.
    if n*n>match_pair_budget:
        raise ValueError("SPARSE_SCOPE_MATCH_WORK_BUDGET_HOLD")
    # Include signed comparison work as well as UDF. Explicit no-truncation.
    if n*(len(qr)+int(sm.sum()))>match_pair_budget:
        raise ValueError("SPARSE_SCOPE_MATCH_WORK_BUDGET_HOLD")
    stop_known=teacher.inventory_complete and n==len(teacher.scope_ids)
    kinds=teacher.scope_kind[active]
    scene_h=state.local_features
    point_h=model.iris.query(state.scene_triplanes,q[None])["H"]
    slots,existence=context_sequence.unroll(scene_h,steps=n+int(stop_known),step_budget=step_budget)
    contexts=slots[:,:n]
    decoder=model.component_udf
    kind_logits=decoder.topology_kind_logits(contexts)[0].float()
    known=kinds!=UNKNOWN
    counts=torch.bincount(compact,minlength=n).float()
    sign_counts=torch.bincount(compact[sm],minlength=n).float()
    # Each row contains all admitted query addresses for a source scope.
    # Group once instead of repeating C*P selection on the matched pass.
    order=torch.argsort(compact,stable=True)
    offsets=torch.cat((counts.new_zeros(1,dtype=torch.long),counts.long().cumsum(0))).cpu().tolist()
    signed_rows=torch.where(sm)[0]
    signed_order=signed_rows[torch.argsort(compact[signed_rows],stable=True)]
    signed_offsets=torch.cat((sign_counts.new_zeros(1,dtype=torch.long),
                              sign_counts.long().cumsum(0))).cpu().tolist()
    def evaluate(h,z,addresses,*,signed=False):
        # Existing decoder, selected context only. No second field network.
        return query_component_context_field_v1(decoder,h[:,addresses],z,index=0,signed=signed)[0]
    with torch.no_grad():
        cost=torch.empty(n,n,device=q.device,dtype=torch.float32)
        for i in range(n):
            z=contexts[:,i:i+1]
            a=torch.zeros(n,device=q.device)
            b=torch.zeros_like(a)
            for rows in torch.arange(len(qr),device=q.device).split(pair_chunk):
                up=evaluate(point_h,z,qr[rows])
                a.index_add_(0,compact[rows],F.smooth_l1_loss(up.float(),u[rows].float(),reduction="none"))
            for rows in signed_rows.split(pair_chunk):
                if rows.numel():
                    sp=evaluate(point_h,z,qr[rows],signed=True)
                    b.index_add_(0,compact[rows],F.smooth_l1_loss(sp.float(),s[rows].float(),reduction="none"))
            cost[:,i]=a/counts+b/sign_counts.clamp_min(1)
            if known.any():
                cost[known,i]-=.15*F.log_softmax(kind_logits[i],dim=-1)[kinds[known]]
        if not bool(torch.isfinite(cost).all()):
            raise ValueError("SPARSE_SCOPE_ASSIGNMENT_NONFINITE")
        ti,pi=linear_sum_assignment(cost.cpu().numpy())
        if tuple(ti.tolist())!=tuple(range(n)) or len(set(pi.tolist()))!=n:
            raise ValueError("SPARSE_SCOPE_ASSIGNMENT_INCOMPLETE")
    matched=torch.as_tensor(pi,device=q.device,dtype=torch.long)
    # Recompute only selected fields. Checkpoint on train path, use the
    # same numeric loss on eval/no-grad validation. Bind closure arguments.
    def matched_loss(z,rows,target,*,signed=False):
        values=[]
        for idx in rows.split(pair_chunk):
            def run(h,context,query_addresses=qr[idx],y=target[idx],sign=signed):
                out=evaluate(h,context,query_addresses,signed=sign)
                return F.smooth_l1_loss(out.float(),y.float(),reduction="sum")
            values.append(checkpoint(run,point_h,z,use_reentrant=False)
                          if torch.is_grad_enabled() else run(point_h,z))
        return torch.stack(values).sum()/len(rows)
    unsigned=[];signed=[]
    for j,i in enumerate(pi.tolist()):
        z=contexts[:,i:i+1]
        rows=order[offsets[j]:offsets[j+1]]
        unsigned.append(matched_loss(z,rows,u))
        rows=signed_order[signed_offsets[j]:signed_offsets[j+1]]
        if len(rows):
            signed.append(matched_loss(z,rows,s,signed=True))
    field=torch.stack(unsigned).mean()
    total=field
    losses={"field":field}
    if known.any():
        kind=F.cross_entropy(kind_logits[matched[known]],kinds[known])
        losses["kind"]=kind
        total=total+.15*kind
    if signed:
        # Same per-inventory row average as existing fixed-slot loss.
        signed_field=torch.stack(signed).sum()/n
        losses["signed_field"]=signed_field
        total=total+signed_field
    exists=context_existence_loss_v1(existence,qualified_count=n,complete_inventory=stop_known)
    losses["existence"]=exists
    total=total+exists
    if not bool(torch.isfinite(total)):
        raise ValueError("SPARSE_SCOPE_LOSS_NONFINITE")
    # Native address -> predicted context is loss-side only. Never return
    # the teacher-conditioned unroll as a released extraction proposal.
    report=dict(observed_scopes=n,inventory_scopes=len(teacher.scope_ids),
        unknown_kind_scopes=int((~known).sum()),signed_scopes=int((sign_counts>0).sum()),
        stop_supervised=stop_known,production_admitted=False,
        matched_native_scope_ids=tuple(teacher.scope_ids[active].tolist()),
        matched_predicted_contexts=tuple(pi.tolist()),
        observed_query_pairs=len(qr),signed_query_pairs=len(signed_rows))
    return dict(total=total,**losses),report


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
