"""N03: native count, free pointer and teacher-prefix diagnostics.

All oracle counts are native-only measurements. No injected native face
prefix enters free pointer emission, and no diagnostic upgrades admission.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import torch
from models.rss_vnext.material_record_replay_v1 import replay_material_records_v1


@torch.no_grad()
def measure_record_counts_v8(opened,targets):
    predicted=(opened.count_logits.argmax(-1)+1).cpu()
    truth=targets.counts.cpu()
    if predicted.shape!=truth.shape or not len(truth):
        raise ValueError("FACTORY_NATIVE_COUNT_DIAGNOSTIC_DOMAIN")
    groups=[]
    for n in sorted(set(truth.tolist())):
        p=predicted[truth==n]
        groups.append(dict(native_count=n,records=len(p),exact=int((p==n).sum()),
            under=int((p<n).sum()),over=int((p>n).sum()),
            absolute_slot_error=int((p-n).abs().sum())))
    return dict(records=len(truth),exact=int((predicted==truth).sum()),
        missing_slots=int((truth-predicted).clamp_min(0).sum()),
        extra_slots=int((predicted-truth).clamp_min(0).sum()),
        native_slots=int(truth.sum()),predicted_slots=int(predicted.sum()),by_native_count=groups)


def _ratio(a,b):
    return a/b if b else None


@torch.no_grad()
def measure_oriented_faces_v8(actual,targets):
    """Same native flat address domain only, with multiplicity/winding."""
    expected=targets.face_addresses.cpu()
    got=actual.cpu()
    a=Counter(map(tuple,expected.tolist()));b=Counter(map(tuple,got.tolist()))
    shared=a&b
    cross=Counter(map(tuple,expected[targets.cross_record.cpu()].tolist()))
    within=a-cross
    count=len(targets.raw_vertex_ids)
    src=torch.bincount(expected[:,0],minlength=count)
    gen=torch.bincount(got[:,0],minlength=count)
    return dict(exact_oriented_multiset=a==b,expected_faces=len(expected),generated_faces=len(got),
        matched_faces=sum(shared.values()),oriented_recall=_ratio(sum(shared.values()),len(expected)),
        oriented_precision=_ratio(sum(shared.values()),len(got)),
        within_record_recall=_ratio(sum((shared&within).values()),sum(within.values())),
        cross_record_recall=_ratio(sum((shared&cross).values()),sum(cross.values())),
        owner_undercount=int((gen<src).sum()),owner_overcount=int((gen>src).sum()),
        owner_exact_count=int((gen==src).sum()),
        duplicate_excess=sum(max(0,n-a.get(k,0)) for k,n in b.items() if n>1))


@torch.no_grad()
def measure_teacher_prefix_v8(pointer,opened,targets,*,chunk=512):
    """Evaluate actual raw STOP and greedy pointers at native prefixes.
    This is a separate teacher-forced diagnosis, not a free rollout score.
    """
    if type(chunk) is not int or chunk<1 or not torch.equal(opened.offsets.cpu(),targets.record_offsets.cpu()):
        raise ValueError("FACTORY_NATIVE_PREFIX_DIAGNOSTIC_DOMAIN")
    h=opened.features;dev=h.device
    faces=targets.face_addresses.to(dev);offsets=targets.owner_offsets.to(dev)
    cross=targets.cross_record.to(dev);n=len(h);owners=faces[:,0]
    prev=torch.full_like(faces[:,1:],-1)
    if len(faces)>1:
        prev[1:]=torch.where((owners[1:]==owners[:-1])[:,None],faces[:-1,1:],prev[1:])
    last=torch.full((n,2),-1,dtype=torch.long,device=dev)
    active=offsets.diff()>0
    last[active]=faces[offsets[1:][active]-1,1:]
    keys=pointer._keys(opened)
    groups={k:dict(events=0,early_stop=0,first_correct=0,second_given_native_first_correct=0,
        both_greedy_correct=0,continue_and_both_correct=0) for k in ("within","cross")}
    for i in range(0,len(faces),chunk):
        sl=slice(i,i+chunk);u=owners[sl];v,w=faces[sl,1:].unbind(-1)
        c=pointer._context(h,u,prev[sl],torch.arange(i,i+len(u),device=dev)-offsets[u])
        stop=pointer.stop(c).squeeze(-1)>=0
        pv=pointer._pointer(pointer.first(c),u,u.new_full(u.shape,-1),opened,keys)
        pw=pointer._pointer(pointer.second(torch.cat((c,h[pv]),-1)),u,pv,opened,keys)
        tw=pointer._pointer(pointer.second(torch.cat((c,h[v]),-1)),u,v,opened,keys)
        first=pv==v;both=first&(pw==w)
        for name,mask in (("within",~cross[sl]),("cross",cross[sl])):
            g=groups[name]
            for key,value in (("events",mask),("early_stop",mask&stop),("first_correct",mask&first),
                ("second_given_native_first_correct",mask&(tw==w)),("both_greedy_correct",mask&both),
                ("continue_and_both_correct",mask&~stop&both)):
                g[key]+=int(value.sum())
    terminal=dict(events=n,false_continue=0,grammar_forced_stop=0,grammar_forced_stop_wrong_logit=0)
    for u in torch.arange(n,device=dev).split(chunk):
        stop=pointer.stop(pointer._context(h,u,last[u],offsets.diff()[u])).squeeze(-1)>=0
        forced=u+2>=n
        terminal["false_continue"]+=int((~stop&~forced).sum())
        terminal["grammar_forced_stop"]+=int(forced.sum())
        terminal["grammar_forced_stop_wrong_logit"]+=int((~stop&forced).sum())
    return dict(teacher_prefix=True,free_emission=False,face_events=groups,terminal_events=terminal)


@torch.no_grad()
def measure_native_record_opening_v8(opened,pointer,targets,*,max_faces,max_steps_per_owner,max_vertices,chunk=512):
    count=measure_record_counts_v8(opened,targets)
    # CPU FP64 uses the identical pointer replay implementation; only
    # count logits replaced here, never the actual coordinates/features.
    oracle_logits=torch.zeros_like(opened.count_logits)
    oracle_logits.scatter_(1,targets.counts.to(oracle_logits.device)[:,None]-1,1.)
    oracle=replace(opened,count_logits=oracle_logits)
    cpu=replace(oracle,**{k:getattr(oracle,k).detach().cpu().double()
        for k in ("count_logits","xyz","features","record_features")})
    scorer=deepcopy(pointer).cpu().double().eval()
    prefix=measure_teacher_prefix_v8(scorer,cpu.realize(),targets,chunk=chunk)
    report=dict(count=count,oracle_count_pointer=None,oracle_count_hold=None,
        teacher_prefix=prefix,oracle_count_teacher_forced=True,training_admission=False)
    try:
        replay=replay_material_records_v1(oracle,pointer,max_faces=max_faces,
            max_steps_per_owner=max_steps_per_owner,max_vertices=max_vertices,chunk=chunk)
    except ValueError as exc:
        if str(exc) not in ("MATERIAL_RECORD_REPLAY_VERTEX_BUDGET_HOLD","MATERIAL_POINTER_OWNER_BUDGET_HOLD",
                            "MATERIAL_POINTER_FACE_BUDGET_HOLD"):raise
        report["oracle_count_hold"]=str(exc)
    else:
        report["oracle_count_pointer"]=measure_oriented_faces_v8(replay.faces,targets)
    return report
