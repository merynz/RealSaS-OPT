"""F01–F03 structure-only diagnosis, without donor index transfer.

The empirical IID oracle fixes native P/J and samples the exact empirical
cell marginal with replacement. It does not use latent targets. Expected
occupancy recall is analytic, not a Monte Carlo estimate. Actual learned
support mass is evaluated on native unique cells, never used to constrain
the product sampler. All distances here concern record addresses, not mesh
or mechanics quality. No checkpoint, registry or teacher mutation.
"""
import math
import torch
from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1,MaterialRecordStructureV1
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1


@torch.no_grad()
def measure_cell_multiset_v8(native_cells,sampled_cells):
    if any(x.ndim!=2 or x.shape[1]!=3 or x.dtype!=torch.long or not len(x)
           for x in (native_cells,sampled_cells)) or native_cells.device!=sampled_cells.device:
        raise ValueError("FACTORY_FLOW_CELL_DIAGNOSTIC_DOMAIN")
    n=len(native_cells);m=len(sampled_cells)
    _,inverse=torch.unique(torch.cat((native_cells,sampled_cells)),dim=0,return_inverse=True)
    size=int(inverse.max())+1
    a=torch.bincount(inverse[:n],minlength=size)
    b=torch.bincount(inverse[n:],minlength=size)
    support=a>0
    return dict(native_record_count=n,sampled_record_count=m,native_unique_cells=int(support.sum()),
        sampled_unique_cells=int((b>0).sum()),unique_cell_recall=float((support&(b>0)).sum()/support.sum()),
        unique_cell_precision=float((support&(b>0)).sum()/(b>0).sum()),
        off_native_support_fraction=float(b[~support].sum()/m),
        multiset_l1=int((a-b).abs().sum()),native_multiplicity_recall=float(torch.minimum(a,b).sum()/n))


def _expected_unique_recall(p,draws):
    # Stable near p=0 and exact at p=1, independent of number of unique cells.
    return float((-torch.expm1(draws*torch.log1p(-p.clamp(0.,1.)))).mean())


@torch.no_grad()
def measure_flow_structure_v8(flow,memory,native_structure,*,seed,draws=8,chunk=256):
    if (type(flow) is not MaterialRecordFlowV1 or flow.training
            or type(native_structure) is not MaterialRecordStructureV1
            or type(seed) is not int or not 0<=seed<2**63-1
            or type(draws) is not int or not 1<=draws<=64):
        raise ValueError("FACTORY_FLOW_STRUCTURE_DIAGNOSTIC_DOMAIN")
    flow._memory(memory);flow._structure(native_structure)
    cells=native_structure.cells;p=len(cells);j=native_structure.joint_count
    unique,hist=torch.unique(cells,dim=0,return_counts=True)
    empirical=hist.double()/p
    rate,params=flow.structure_logits(memory,chunk=chunk)
    if flow.actor_structure is not None:
        from models.rss_vnext.material_anatomical_cell_distribution_v1 import AnatomicalCellDistributionV1
        prior=params[0].softmax(0)
        posterior=flow.actor_structure.count_posterior(rate,params,rate.new_tensor([p-1,j-1]))
        mode_prob=torch.stack([torch.cat([AnatomicalCellDistributionV1.log_prob(x,v).exp()
            for x in unique.split(4096)]) for v in params[1]])
        prob=(posterior[:,None]*mode_prob).sum(0)
        expected_recall=float((posterior[:,None]*(-torch.expm1(p*torch.log1p(-mode_prob.clamp(0.,1.))))).sum(0).mean())
        count_rate=(prior[:,None]*rate).sum(0)
        variance=(prior[:,None]*(rate+(rate-count_rate).square())).sum(0)
    else:
        if flow.anatomical:
            prob=torch.cat([flow.cell_distribution.log_prob(x,params).exp() for x in unique.split(4096)])
        else:
            prob=params.double().log_softmax(0)[flow._indices(unique)].exp()
        expected_recall=_expected_unique_recall(prob,p)
        count_rate=rate.double();variance=rate.double()
    # Numerical tolerance only; a genuine probability mass >1 is invalid.
    mass=float(prob.sum())
    if not math.isfinite(mass) or mass>1.+1e-8:
        raise ValueError("FACTORY_FLOW_STRUCTURE_DIAGNOSTIC_PROBABILITY")
    oracle=torch.Generator(device=cells.device).manual_seed(seed)
    learned=torch.Generator(device=memory.device).manual_seed(seed+1)
    rows=[]
    for i in range(draws):
        ix=torch.multinomial(empirical,p,replacement=True,generator=oracle)
        row=dict(draw=i,empirical_iid=measure_cell_multiset_v8(cells,unique[ix]),
            learned=None,learned_hold=None)
        try:
            sample=flow.sample_structure(memory,chunk=chunk,generator=learned)
        except ValueError as exc:
            if str(exc) not in ("MATERIAL_RECORD_FLOW_STRUCTURE_BUDGET_HOLD","MATERIAL_ANATOMICAL_CELL_PRECISION_HOLD"):raise
            row["learned_hold"]=str(exc)
        else:
            row["learned"]=dict(measure_cell_multiset_v8(cells,sample.cells),joint_count=sample.joint_count)
        rows.append(row)
    return dict(schema="BUSTED.FlowStructureDiagnostic.v8.1",native_cells_sha256=tensor_pin_v1(cells),
        native_record_count=p,native_joint_count=j,native_unique_cells=len(unique),
        predicted_count_mean=(count_rate+1).tolist(),predicted_count_variance=variance.tolist(),
        learned_cell_probability_conditioned_on_native_counts=flow.actor_structure is not None,
        empirical_iid_expected_unique_recall=_expected_unique_recall(empirical,p),
        learned_iid_expected_unique_recall_at_native_p=expected_recall,
        learned_native_support_mass=min(1.,mass),learned_off_native_support_mass=max(0.,1.-mass),
        native_structure_used_only_for_diagnostic=True,seed=seed,draws=rows,
        learned_hold_count=sum(r["learned_hold"] is not None for r in rows),
        geometry_quality_measured=False,training_admission=False,compiler_admission=False)


@torch.no_grad()
def sample_latent_on_native_structure_v8(flow,memory,native_structure,*,seed,steps,chunk=256):
    """Separate diagnostic Z|D* from p(D|M). No teacher Z, skin or faces."""
    if (type(flow) is not MaterialRecordFlowV1 or flow.training
            or type(seed) is not int or not 0<=seed<2**63):
        raise ValueError("FACTORY_FLOW_STRUCTURE_DIAGNOSTIC_DOMAIN")
    z=flow._integrate_structure_v1(native_structure,memory,steps=steps,chunk=chunk,
        generator=torch.Generator(device=memory.device).manual_seed(seed))
    return dict(latent=z,native_structure_teacher_forced=True,native_latent_teacher_forced=False,
        seed=seed,steps=steps,native_cells_sha256=tensor_pin_v1(native_structure.cells),
        training_admission=False,compiler_admission=False)
