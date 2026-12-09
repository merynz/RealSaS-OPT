from __future__ import annotations

"""Bounded actor-local edit search and counterfactual continuation.

Original proposal identity is never replaced with a synthetic proposal.
V8 learned search uses append-only live transactions; legacy cumulative
plans and the earlier coordinate-only continuation remain readable.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import math
import torch
from torch import Tensor
from .material_record_edit_v1 import MaterialEditPlanV1, MaterialSplitV1, MaterialEditSurfaceV1
from .material_record_edit_policy_v1 import MaterialEditChoiceV1, MaterialEditOutcomeV1, KINDS, counterfactual_expected_cost_v1
from .material_component_bank_v1 import axis_full_bank_attention_v1
from .material_edit_transaction_v8 import MaterialEditTransactionStateV8,face_addresses_v8,MaterialEditCandidateRejectedV8


@dataclass(frozen=True)
class MaterialEditSearchBudgetV1:
    per_kind: int
    add_records: int
    depth: int
    max_nodes: int
    score_chunk: int
    # Number of candidate groups is add_records; this independently bounds
    # the number of distinct decoded records opened by one V8 ADD action.
    max_add_group_records: int=4
    max_add_subset_trials: int=64
    continue_after_add: bool=True

    def validate(self):
        if (any(type(v) is not int or v < 1 for v in (self.per_kind,self.depth,self.max_nodes,self.score_chunk))
                or type(self.add_records) is not int or self.add_records < 0
                or type(self.max_add_group_records) is not int
                or not 1<=self.max_add_group_records<=64
                or type(self.max_add_subset_trials) is not int
                or not 1<=self.max_add_subset_trials<=512
                or type(self.continue_after_add) is not bool):
            raise ValueError('MATERIAL_EDIT_SEARCH_BUDGET_DOMAIN')


@dataclass(frozen=True)
class MaterialEditContinuationV1:
    plan: MaterialEditPlanV1
    delta: Tensor
    surface: MaterialEditSurfaceV1
    actions: tuple[MaterialEditChoiceV1,...] = ()
    # Separate pointer-time coordinates from subsequent EDIT coordinates.
    post_add_delta: Tensor | None = None
    transaction: MaterialEditTransactionStateV8 | None = None
    transaction_deltas: tuple[Tensor,...] = ()

    def packed_transaction_delta(self):
        if self.transaction is None:raise ValueError("MATERIAL_EDIT_TRANSACTION_REQUIRED")
        return torch.cat(self.transaction_deltas,0) if self.transaction_deltas else self.delta.new_empty((0,3))


@dataclass(frozen=True)
class MaterialEditRolloutV1:
    loss: Tensor
    expected_cost: Tensor
    selected: MaterialEditContinuationV1
    evaluated_nodes: int
    rejected_candidate_counts: tuple[tuple[str,int],...] = ()
    attempted_nodes: int = 0


def score_edit_addresses_v1(policy, kind, h, global_h, memory, stats):
    if kind not in KINDS or h.ndim!=2 or h.shape[-1]!=policy.width or stats.shape!=(len(h),3):
        raise ValueError('MATERIAL_EDIT_SEARCH_SCORE_DOMAIN')
    q=policy.query(torch.cat((h,global_h.expand_as(h),stats.to(h)),-1))+policy.kind.weight[KINDS.index(kind)]
    q=q[None]
    logits=policy.score_queries(q,memory)[0]
    if not bool(torch.isfinite(logits).all()): raise ValueError('MATERIAL_EDIT_SEARCH_NONFINITE')
    return logits


@torch.no_grad()
def rank_edit_addresses_v1(policy,kind,h,global_h,memory,stats,*,limit,chunk):
    if any(type(v) is not int or v<1 for v in (limit,chunk)):
        raise ValueError('MATERIAL_EDIT_SEARCH_BUDGET_DOMAIN')
    if not len(h): return ()
    scores=torch.cat([score_edit_addresses_v1(policy,kind,a,global_h,memory,b)
        for a,b in zip(h.split(chunk),stats.split(chunk))])
    return tuple(scores.argsort(descending=True,stable=True)[:limit].tolist())


@torch.no_grad()
def ranked_add_record_groups_v8(cells,counts,ranked,*,available_vertices,max_groups,max_group_records,excluded=()):
    """Bounded, source-free ADD alternatives from learned ranked seeds.

    Preserve singleton alternatives and enumerate cell-neighborhood prefixes
    up to the declared width. Include same-cell distinct records; never
    identify or weld them by XYZ. Only candidate construction is heuristic:
    actual mixed-bank pointer emission and static topology decide legality.
    No quadratic P x P distance matrix or source labels.
    """
    if (not isinstance(cells,Tensor) or cells.ndim!=2 or cells.shape[-1]!=3
        or cells.dtype!=torch.long or not len(cells)
        or bool(((cells<=-(2**53))|(cells>=2**53)).any())
        or not isinstance(counts,Tensor) or counts.shape!=(len(cells),)
        or counts.dtype!=torch.long or counts.device!=cells.device or bool((counts<1).any())
        or type(ranked) is not tuple or len(set(ranked))!=len(ranked)
        or any(type(i) is not int or not 0<=i<len(cells) for i in ranked)
        or type(available_vertices) is not int or available_vertices<0
        or type(max_groups) is not int or max_groups<0
        or type(max_group_records) is not int or not 1<=max_group_records<=64):
        raise ValueError("MATERIAL_EDIT_ADD_GROUP_DOMAIN")
    if (type(excluded) is not tuple or any(type(i) is not int or not 0<=i<len(cells) for i in excluded)):
        raise ValueError("MATERIAL_EDIT_ADD_GROUP_DOMAIN")
    excluded=set(excluded)
    if not max_groups or not available_vertices:return ()
    # Build alternatives lazily per seed; the only large temporary is O(P).
    # Sorting by Chebyshev distance is safe on the supported integer cells.
    # Stable tie order is actor-local decoded record order, not source IDs.
    sizes=counts.detach().cpu().tolist()
    result=[];seen=set()
    for seed in ranked:
        if seed in excluded or sizes[seed]>available_vertices:continue
        group=[seed];used=sizes[seed]
        def append():
            key=tuple(sorted(group))
            if key not in seen:
                seen.add(key);result.append(key)
        append()
        if len(result)>=max_groups:break
        if max_group_records==1:continue
        distance=(cells-cells[seed]).abs().amax(-1)
        for rid in distance.argsort(stable=True).tolist():
            if rid==seed or rid in excluded or used+sizes[rid]>available_vertices:continue
            group.append(rid);used+=sizes[rid]
            append()
            if len(result)>=max_groups or len(group)>=max_group_records:break
        if len(result)>=max_groups:break
    return tuple(result)


def _stats(h,dv=0,df=0,de=0):
    return h.new_tensor([math.log1p(dv),math.log1p(df),math.log1p(de)]).expand(len(h),3)


@torch.no_grad()
def search_existing_edits_v1(policy,state:MaterialEditContinuationV1,memory,*,budget,max_vertices):
    """Score legal original-address DELETE/SPLIT/EDIT candidates in chunks."""
    budget.validate(); s=state.surface; h=s.bank.features; f=s.retained_faces
    if state.transaction is not None:
        return _search_live_edits_v8(policy,state,memory,budget=budget,max_vertices=max_vertices)
    if state.plan.add_records or any(c.kind=='ADD' for c in state.actions):
        if s.coordinate_space!="ANATOMICAL_REFERENCE_V1" or not budget.continue_after_add:
            raise ValueError('MATERIAL_EDIT_CONTINUATION_AFTER_ADD_HOLD')
        # A stable live vertex address includes added records and split rows.
        # No pointer re-emission against moved coordinates.
        degree=torch.bincount(f.flatten(),minlength=len(h))
        ids=torch.where(degree>0)[0];hh=h[ids];gh=h.mean(0)
        # A separate new-slot candidate quota prevents the original proposal
        # from monopolizing the shortlist. Still obey per_kind total.
        new=ids[s.vertex_lineage[ids,0]==2]
        ranked_new=rank_edit_addresses_v1(policy,"EDIT",h[new],gh,memory,
            _stats(h[new],de=1),limit=1,chunk=budget.score_chunk)
        selected=[int(new[i]) for i in ranked_new]
        ranked=rank_edit_addresses_v1(policy,"EDIT",hh,gh,memory,_stats(hh,de=1),
            limit=budget.per_kind,chunk=budget.score_chunk)
        for i in ranked:
            v=int(ids[i])
            if v not in selected and len(selected)<budget.per_kind:selected.append(v)
        return tuple(MaterialEditChoiceV1("EDIT",edit_vertices=(v,)) for v in selected)
    if not len(f) or bool((s.face_lineage[:,0]!=0).any()):
        raise ValueError('MATERIAL_EDIT_SEARCH_FACE_DOMAIN')
    gh=h.mean(0); result=[]
    degree=torch.bincount(f.flatten(),minlength=len(h))
    originals=s.vertex_lineage[:,0]==0
    split_sources={v.vertex for v in state.plan.splits}
    blocked_faces={row for v in state.plan.splits for row,_ in v.corners}
    # Deleting a face must not invalidate an earlier split transaction.
    if len(f)>1:
        protected=torch.zeros(len(h),dtype=torch.bool,device=f.device)
        if split_sources: protected[list(split_sources)]=True
        legal=~(protected[f] & (degree[f]<=1)).any(-1)
        if blocked_faces:
            legal=legal & ~torch.isin(s.face_lineage[:,1],f.new_tensor(sorted(blocked_faces)))
        ids=torch.where(legal)[0]
        hh=h[f[ids]].mean(1)
        for i in rank_edit_addresses_v1(policy,'DELETE',hh,gh,memory,_stats(hh,df=1),limit=budget.per_kind,chunk=budget.score_chunk):
            result.append(MaterialEditChoiceV1('DELETE',MaterialEditPlanV1(delete_faces=(int(s.face_lineage[ids[i],1]),))))
    if len(h)<max_vertices:
        flat=f.flatten(); mask=originals[flat] & (degree[flat]>1)
        loc=torch.where(mask)[0]; hh=(h[flat[loc]]+policy.summarize_region(h[f[loc//3]]))*.5
        for i in rank_edit_addresses_v1(policy,'SPLIT',hh,gh,memory,_stats(hh,dv=1),limit=budget.per_kind,chunk=budget.score_chunk):
            row,corner=divmod(int(loc[i]),3); original_row=int(s.face_lineage[row,1]); v=int(f[row,corner])
            result.append(MaterialEditChoiceV1('SPLIT',MaterialEditPlanV1(splits=(MaterialSplitV1(v,((original_row,corner),)),))))
    # Only original vertices may receive independent EDIT in this trial.
    ids=torch.where(originals & (degree>0))[0]; hh=h[ids]
    for i in rank_edit_addresses_v1(policy,'EDIT',hh,gh,memory,_stats(hh,de=1),limit=budget.per_kind,chunk=budget.score_chunk):
        result.append(MaterialEditChoiceV1('EDIT',edit_vertices=(int(ids[i]),)))
    return tuple(result)


@torch.no_grad()
def _search_live_edits_v8(policy,state,memory,*,budget,max_vertices):
    s=state.surface;h=s.bank.features;f=s.retained_faces
    addresses=face_addresses_v8(s);degree=torch.bincount(f.flatten(),minlength=len(h))
    gh=policy.summarize_region(h[degree>0]);result=[]
    if len(f)>1:
        ids=(torch.arange(len(f),device=f.device) if state.transaction.allow_retirement
             else torch.where((degree[f]>1).all(-1))[0]);hh=policy.summarize_region(h[f[ids]])
        # At most one whole connected-component alternative, sharing the
        # DELETE budget with individual faces. Connectivity is indexed,
        # not inferred from spatial proximity or semantic labels.
        if state.transaction.allow_retirement:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            ff=f.detach().cpu().numpy()
            edges=ff[:,[0,1,1,2,2,0]].reshape(-1,2)
            graph=coo_matrix((torch.ones(len(edges),dtype=torch.int8).numpy(),
                (edges[:,0],edges[:,1])),shape=(len(h),len(h))).tocsr()
            _,labels=connected_components(graph,directed=False)
            lab=torch.as_tensor(labels[ff[:,0]],device=f.device,dtype=torch.long)
            _,group=lab.unique(sorted=True,return_inverse=True)
            count=torch.bincount(group)
            # Ignore singleton-face groups (already in the face shortlist).
            eligible=torch.where((count>1)&(count<len(f)))[0]
            if len(eligible):
                sums=hh.new_zeros((len(count),policy.width)).index_add_(0,group,hh)
                pooled=sums[eligible]/count[eligible,None].to(hh)
                stats=_stats(pooled).clone();stats[:,1]=count[eligible].to(stats).log1p()
                best=rank_edit_addresses_v1(policy,"DELETE",pooled,gh,memory,stats,
                    limit=1,chunk=budget.score_chunk)
                chosen=eligible[best[0]]
                result.append(MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(
                    delete_faces=tuple(int(v) for v in addresses[group==chosen].tolist()))))
        remaining=budget.per_kind-len(result)
        if remaining:
            for i in rank_edit_addresses_v1(policy,"DELETE",hh,gh,memory,_stats(hh,df=1),
                    limit=remaining,chunk=budget.score_chunk):
                result.append(MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(int(addresses[ids[i]]),))))
    if len(h)<max_vertices:
        flat=f.flatten();loc=torch.where(degree[flat]>1)[0]
        hh=(h[flat[loc]]+policy.summarize_region(h[f[loc//3]]))*.5
        for i in rank_edit_addresses_v1(policy,"SPLIT",hh,gh,memory,_stats(hh,dv=1),
                limit=budget.per_kind,chunk=budget.score_chunk):
            row,corner=divmod(int(loc[i]),3)
            result.append(MaterialEditChoiceV1("SPLIT",MaterialEditPlanV1(splits=(
                MaterialSplitV1(int(f[row,corner]),((int(addresses[row]),corner),)),))))
    ids=torch.where(degree>0)[0];new=ids[s.vertex_lineage[ids,0]!=0]
    selected=[int(new[i]) for i in rank_edit_addresses_v1(policy,"EDIT",h[new],gh,memory,
        _stats(h[new],de=1),limit=1,chunk=budget.score_chunk)]
    for i in rank_edit_addresses_v1(policy,"EDIT",h[ids],gh,memory,_stats(h[ids],de=1),
            limit=budget.per_kind,chunk=budget.score_chunk):
        v=int(ids[i])
        if v not in selected and len(selected)<budget.per_kind:selected.append(v)
    patch=()
    if policy.region_shape is not None and budget.per_kind>=2 and selected:
        seed=selected[0]
        # Indexed one-ring, no Euclidean weld or source topology correspondence.
        incident=f[(f==seed).any(-1)]
        neighbor=incident.flatten().unique(sorted=True)
        neighbor=neighbor[neighbor!=seed]
        if len(neighbor):
            rank=rank_edit_addresses_v1(policy,'EDIT',h[neighbor],gh,memory,
                _stats(h[neighbor],de=1),limit=15,chunk=budget.score_chunk)
            patch=tuple(sorted([seed]+[int(neighbor[i]) for i in rank]))
    singles=selected[:budget.per_kind-int(bool(patch))]
    result.extend(MaterialEditChoiceV1('EDIT',edit_vertices=(v,)) for v in singles)
    if patch:result.append(MaterialEditChoiceV1('EDIT',edit_vertices=patch))
    return tuple(result)


def advance_material_edit_v1(policy,state,choice,memory,*,max_delta,realize,live_apply=None):
    """Replay cumulative plan on original P; preserve split-time displacement."""
    if choice.kind=='KEEP':
        raise ValueError('MATERIAL_EDIT_CONTINUATION_ACTION_DOMAIN')
    choice.validate(len(state.surface.bank.xyz)); p=state.plan; d=state.delta
    if state.transaction is not None:
        if not callable(live_apply):raise ValueError("MATERIAL_EDIT_TRANSACTION_EXECUTOR_REQUIRED")
        packed=None
        if choice.kind=="EDIT":
            packed=policy._displacement(choice,state.surface.bank.features,memory,max_delta)[list(choice.edit_vertices)].to(state.surface.bank.xyz)
        transaction=live_apply(state.transaction,choice,packed)
        return MaterialEditContinuationV1(p,d,transaction.surface,state.actions+(choice,),
            transaction=transaction,transaction_deltas=state.transaction_deltas+(() if packed is None else (packed,)))
    if p.add_records or any(c.kind=='ADD' for c in state.actions):
        if state.surface.coordinate_space!="ANATOMICAL_REFERENCE_V1" or choice.kind!="EDIT":
            raise ValueError('MATERIAL_EDIT_CONTINUATION_ACTION_DOMAIN')
        from dataclasses import replace
        s=state.surface
        displacement=policy._displacement(choice,s.bank.features,memory,max_delta).to(s.bank.xyz)
        accumulated=displacement if state.post_add_delta is None else state.post_add_delta+displacement
        x=s.bank.xyz+displacement
        if not bool(torch.isfinite(x).all()):
            raise ValueError("MATERIAL_EDIT_POST_ADD_NONFINITE")
        # Keep the same material address, corner lineage, routing and faces.
        # Every child is subsequently evaluated by the actual mechanics owner.
        surface=replace(s,bank=replace(s.bank,xyz=x))
        return MaterialEditContinuationV1(p,d,surface,state.actions+(choice,),accumulated)
    if choice.kind=='SPLIT':
        sources=[v.vertex for v in choice.plan.splits]
        d=torch.cat((d,d[sources]))
    elif choice.kind=='EDIT':
        displacement=policy._displacement(choice,state.surface.bank.features,memory,max_delta)
        d=d+displacement.to(d)
    p=MaterialEditPlanV1(p.splits+choice.plan.splits,p.delete_faces+choice.plan.delete_faces,p.add_records+choice.plan.add_records)
    surface=realize(p,d,choice.add_faces)
    return MaterialEditContinuationV1(p,d,surface,state.actions+(choice,))


def _cost(outcome,weights):
    if type(outcome) is not MaterialEditOutcomeV1 or set(outcome.terms)!=set(weights):
        raise ValueError('MATERIAL_EDIT_OUTCOME_SUPPORT_HOLD')
    terms=[]
    for k,w in weights.items():
        v=outcome.terms[k]
        if not isinstance(v,Tensor) or v.ndim!=0 or not v.is_floating_point() or not bool(torch.isfinite(v)) or bool(v<0):
            raise ValueError('MATERIAL_EDIT_OUTCOME_UNQUALIFIED_HOLD:'+k)
        terms.append(v*w)
    return torch.stack(terms).sum()


def _live_global_v8(state,policy):
    s=state.surface;h=s.bank.features
    if state.transaction is not None and state.transaction.allow_retirement:
        return policy.summarize_region(h[torch.bincount(s.retained_faces.flatten(),minlength=len(h))>0])
    return policy.summarize_region(h)


def _realized_action_logit_v1(policy,state,choice,child,memory):
    """Same realized-address score in counterfactual training and inference."""
    s=state.surface; h=s.bank.features; gh=_live_global_v8(state,policy)
    cs=child.surface
    addresses=face_addresses_v8(s) if state.transaction is not None else s.face_lineage[:,1]
    if choice.kind=='DELETE':
        requested=addresses.new_tensor(choice.plan.delete_faces)
        row=torch.where(torch.isin(addresses,requested))[0]
        local=policy.summarize_region(h[s.retained_faces[row]].reshape(-1,policy.width))
    elif choice.kind=='SPLIT':
        split=choice.plan.splits[0]
        row=torch.where(addresses==split.corners[0][0])[0]
        local=(h[split.vertex]+policy.summarize_region(h[s.retained_faces[row]].reshape(-1,policy.width)))*.5
    elif choice.kind=='EDIT':
        local=policy.summarize_region(h[list(choice.edit_vertices)])
    elif choice.kind=='ADD':
        faces=cs.retained_faces[len(s.retained_faces):] if state.transaction is not None else cs.retained_faces[cs.face_lineage[:,0]==1]
        local=policy.summarize_region(cs.bank.features[faces].reshape(-1,policy.width))
    else:
        raise ValueError("MATERIAL_EDIT_REALIZED_ACTION_KIND")
    stats=_stats(local[None],dv=abs(len(cs.bank.xyz)-len(h)),
        df=abs(len(cs.retained_faces)-len(s.retained_faces)),de=len(choice.edit_vertices))
    return score_edit_addresses_v1(policy,choice.kind,local[None],gh,memory,stats)[0]


@dataclass(frozen=True)
class MaterialEditInferenceV1:
    selected: MaterialEditContinuationV1
    trace: tuple[dict,...]
    realized_nodes: int
    stop_reason: str


@torch.no_grad()
def select_bounded_edit_path_v1(policy,initial,memory,*,budget,max_vertices,max_delta,
        realize,add_search,live_apply=None):
    """Greedy path of the trained rollout policy, with no counterfactual cost.

    All siblings at a visited node are realized for the SAME training logits.
    The winning child is continued; no other subtree or native target is
    evaluated. A malformed candidate or exhausted budget fails closed.
    Legacy ADD is terminal; V8 may continue with coordinate EDIT.
    Typed static candidate rejection excludes only that alternative.
    It is not scored as KEEP; malformed/unsupported outcomes still HOLD.
    The outer model owner also counts ADD previews against its realize budget.
    """
    from dataclasses import asdict
    budget.validate()
    if (policy.training or type(max_vertices) is not int or max_vertices<1
            or type(max_delta) not in (int,float) or not math.isfinite(max_delta) or max_delta<=0
            or type(initial) is not MaterialEditContinuationV1 or initial.actions):
        raise ValueError("MATERIAL_EDIT_INFERENCE_POLICY_DOMAIN")
    state=initial; nodes=1; trace=[]; stop="DEPTH_LIMIT"
    for depth in range(budget.depth):
        h=state.surface.bank.features; gh=_live_global_v8(state,policy)
        choices=search_existing_edits_v1(policy,state,memory,budget=budget,max_vertices=max_vertices)
        if budget.add_records and (state.transaction is not None or not state.plan.add_records): choices+=add_search(state)
        if nodes+len(choices)>budget.max_nodes:
            raise ValueError("MATERIAL_EDIT_ROLLOUT_NODE_BUDGET_HOLD")
        logits=[score_edit_addresses_v1(policy,"KEEP",gh[None],gh,memory,_stats(gh[None]))[0]]
        children=[state];accepted=[];rejected=[]
        for choice in choices:
            nodes+=1
            try:
                child=advance_material_edit_v1(policy,state,choice,memory,max_delta=max_delta,realize=realize,live_apply=live_apply)
            except MaterialEditCandidateRejectedV8 as exc:
                if state.transaction is None:raise
                rejected.append(dict(choice=asdict(choice),reason=str(exc)))
                continue
            children.append(child);accepted.append(choice)
            logits.append(_realized_action_logit_v1(policy,state,choice,child,memory))
        scores=torch.stack(logits)
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("MATERIAL_EDIT_SEARCH_NONFINITE")
        index=int(scores.argmax())
        row=dict(depth=depth,choices=[dict(kind="KEEP")]+[asdict(c) for c in accepted],
            logits=scores.detach().cpu().tolist(),selected_index=index)
        if state.transaction is not None:row["rejected_candidates"]=rejected
        trace.append(row)
        if index==0:
            stop="KEEP";break
        state=children[index]
        if state.actions[-1].kind=="ADD" and (not budget.continue_after_add
                or state.surface.coordinate_space!="ANATOMICAL_REFERENCE_V1"):
            stop="ADD_TERMINAL";break
    return MaterialEditInferenceV1(state,tuple(trace),nodes,stop)


def bounded_edit_rollout_v1(policy,initial,memory,*,budget,max_vertices,max_delta,edit_penalty,
        realize,add_search,evaluate,cost_weights,live_apply=None):
    """Bounded tree expectation, KEEP=stop; every realized node evaluated.

    Search/argmax indices are discrete. Nested expected costs retain gradients
    through both selected address scores and continuous outcomes. No partial
    tree on budget failure. V8 coordinate EDIT may follow ADD.
    """
    budget.validate()
    if (type(edit_penalty) not in (int,float) or not math.isfinite(edit_penalty) or edit_penalty<0
            or type(max_delta) not in (int,float) or not math.isfinite(max_delta) or max_delta<=0
            or not isinstance(cost_weights,Mapping) or not cost_weights
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in cost_weights.values())):
        raise ValueError('MATERIAL_EDIT_ROLLOUT_POLICY_DOMAIN')
    evaluated=0;attempted=1;rejected={}
    def visit(state,depth):
        nonlocal evaluated,attempted
        evaluated+=1
        if attempted>budget.max_nodes: raise ValueError('MATERIAL_EDIT_ROLLOUT_NODE_BUDGET_HOLD')
        cost=_cost(evaluate(state.surface),cost_weights)
        if depth==0 or (state.actions and state.actions[-1].kind=='ADD'
                and (not budget.continue_after_add or state.surface.coordinate_space!="ANATOMICAL_REFERENCE_V1")):
            return cost,state
        h=state.surface.bank.features; gh=_live_global_v8(state,policy); s=state.surface
        choices=search_existing_edits_v1(policy,state,memory,budget=budget,max_vertices=max_vertices)
        if budget.add_records and (state.transaction is not None or not state.plan.add_records): choices+=add_search(state)
        logits=[score_edit_addresses_v1(policy,'KEEP',gh[None],gh,memory,_stats(gh[None]))[0]]
        values=[cost]; terminals=[state]
        for choice in choices:
            if attempted>=budget.max_nodes: raise ValueError('MATERIAL_EDIT_ROLLOUT_NODE_BUDGET_HOLD')
            attempted+=1
            try:
                child=advance_material_edit_v1(policy,state,choice,memory,max_delta=max_delta,realize=realize,live_apply=live_apply)
            except MaterialEditCandidateRejectedV8 as exc:
                if state.transaction is None:raise
                code=str(exc);rejected[code]=rejected.get(code,0)+1
                continue
            logits.append(_realized_action_logit_v1(policy,state,choice,child,memory))
            future,terminal=visit(child,depth-1)
            values.append(future+edit_penalty);terminals.append(terminal)
        if len(logits)==1:return cost,state
        l=torch.stack(logits);q=torch.stack(values)
        _,loss,_=counterfactual_expected_cost_v1(l,q)
        return loss,terminals[int(l.detach().argmax())]
    loss,selected=visit(initial,budget.depth)
    return MaterialEditRolloutV1(loss,loss.detach(),selected,evaluated,tuple(sorted(rejected.items())),attempted)


@torch.no_grad()
def legal_add_face_rows_v1(surface, candidates, *, max_faces,max_subset_trials=64,new_vertex_start=None):
    """Select real pointer rows covering all opened slots, no duplicate faces.

    Empty result means this proposed record has no complete legal ADD in
    the emitted bank, not that native truth lacks a surface there.
    """
    f=surface.retained_faces; x=surface.bank.xyz
    if (type(max_faces) is not int or max_faces<1
            or type(max_subset_trials) is not int or not 1<=max_subset_trials<=512 or candidates.ndim!=2 or candidates.shape[-1]!=3
            or candidates.dtype!=torch.long or candidates.device!=f.device
            or bool(((candidates<0)|(candidates>=len(x))).any())):
        raise ValueError('MATERIAL_EDIT_ADD_SEARCH_DOMAIN')
    new=surface.vertex_lineage[:,0]==2
    if new_vertex_start is not None:
        if (surface.coordinate_space!="ANATOMICAL_REFERENCE_V1" or type(new_vertex_start) is not int
                or not 0<=new_vertex_start<=len(x)):
            raise ValueError("MATERIAL_EDIT_ADD_SEARCH_DOMAIN")
        new=torch.arange(len(x),device=x.device)>=new_vertex_start
        # Face-only repair can connect existing addresses. When opening
        # slots, allow old-only candidates too if needed to restore support.
        eligible=torch.arange(len(candidates),device=x.device)
    else:
        if not bool(new.any()) or not len(candidates):return ()
        eligible=torch.where(new[candidates].any(-1))[0]
    tri=x[candidates[eligible]].double()
    area=torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    eligible=eligible[area>1e-10]
    if surface.coordinate_space=="ANATOMICAL_REFERENCE_V1":
        return _bounded_add_face_subset_v8(f,candidates,eligible,new,len(x),
            max_faces=max_faces,max_trials=max_subset_trials)
    seen={tuple(r) for r in f.sort(-1).values.cpu().tolist()}
    selected=[]; covered=set()
    for row,face in zip(eligible.tolist(),candidates[eligible].cpu().tolist()):
        key=tuple(sorted(face))
        if key in seen:continue
        seen.add(key);selected.append(row);covered.update(face)
    if len(f)+len(selected)>max_faces or not set(torch.where(new)[0].tolist()).issubset(covered):return ()
    return tuple(selected)


def _bounded_add_face_subset_v8(retained,candidates,eligible,new,vertex_count,*,max_faces,max_trials):
    """Conflict-directed, deterministic subset search on pointer row IDs.

    Retained faces are immutable in this ADD transaction. Every legal
    solution must drop at least one selectable row in an overfull edge or
    duplicate face conflict. Branch on that conflict; keep all vertex
    addresses covered. Opposite winding alternatives are NOT deduplicated
    before solving. No native labels, invented faces, vertex weld or repair.
    The shared corner-fan court is authoritative for the final subset.
    Budget exhaustion is not proof of impossibility.
    """
    from collections import defaultdict
    from .material_corner_fans_v1 import measure_material_static_carrier_v1
    fixed=[tuple(r) for r in retained.detach().cpu().tolist()]
    ids=tuple(eligible.detach().cpu().tolist())
    rows=dict(zip(ids,map(tuple,candidates[eligible].detach().cpu().tolist())))
    # Exact duplicates of immutable retained faces can never participate.
    # Remove all in one pass, rather than consuming one trial per old face.
    fixed_keys={tuple(sorted(face)) for face in fixed}
    rows={i:face for i,face in rows.items() if tuple(sorted(face)) not in fixed_keys}
    ids=tuple(rows)
    if not ids or len(fixed)>=max_faces:return ()
    required=set(range(vertex_count))
    covered_fixed={v for face in fixed for v in face}
    # Use directed edge uses (unordered key, direction), and face keys.
    face_map=defaultdict(list);edge_map=defaultdict(list)
    def index(face,row):
        face_map[tuple(sorted(face))].append(row)
        for u,v in zip(face,face[1:]+face[:1]):
            edge_map[(min(u,v),max(u,v))].append((row,u<v))
    for face in fixed:index(face,-1)
    for row,face in rows.items():index(face,row)
    # A retained duplicate or same-direction retained edge cannot be fixed
    # by ADD alone. Fail closed rather than changing existing faces.
    for group in face_map.values():
        if group.count(-1)>1:return ()
    for group in edge_map.values():
        fixed_dirs=[d for r,d in group if r==-1]
        if len(fixed_dirs)>2 or (len(fixed_dirs)==2 and fixed_dirs[0]==fixed_dirs[1]):return ()
    # Store only removed rows per branch, not a full O(F) set per trial.
    # The maximum search depth is bounded by the trial budget.
    stack=[frozenset()];seen={stack[0]};trials=0
    while stack and trials<max_trials:
        removed=stack.pop();trials+=1
        active=tuple(r for r in ids if r not in removed)
        covered=covered_fixed|{v for r in active for v in rows[r]}
        if not required<=covered:continue
        conflict=None
        for group in face_map.values():
            live=[r for r in group if r==-1 or r not in removed]
            if len(live)>1:
                conflict=[r for r in live if r!=-1];break
        if conflict is None:
            for group in edge_map.values():
                live=[(r,d) for r,d in group if r==-1 or r not in removed]
                if len(live)>2:
                    conflict=[r for r,d in live if r!=-1];break
                if len(live)==2 and live[0][1]==live[1][1]:
                    conflict=[r for r,d in live if r!=-1];break
        if conflict is None and len(fixed)+len(active)>max_faces:
            conflict=sorted(active)
        if conflict is None:
            selected=tuple(sorted(active))
            if selected:
                combined=torch.cat((retained,candidates[list(selected)]))
                if measure_material_static_carrier_v1(combined,vertex_count)["static_topology_eligible"]:
                    return selected
            # A noncycle boundary fan may also be repaired by removing
            # candidate faces; keep bounded completeness within the budget.
            conflict=sorted(active)
        # Prefer retaining earlier pointer rows; DFS tries removing later
        # rows first. Never allocate an unbounded frontier of full sets.
        for row in sorted(set(conflict)):
            if len(seen)>=max_trials:break
            child=removed|{row}
            if child not in seen:seen.add(child);stack.append(child)
    return ()
