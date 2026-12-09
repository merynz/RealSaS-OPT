from __future__ import annotations

"""Adaptive D and coupled rectified flow on the existing record latent ABI.

The condition is a projected observation/proposal bank, never a native teacher.
This core does not qualify or construct that bank. All sampled addresses are
actor-local; resource rejection is an explicit HOLD, not clipping.
"""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .material_component_bank_v1 import project_full_bank_kv_v1,read_projected_full_bank_v1
from .material_record_address_v1 import MaterialRecordPolicyV1
from .material_record_codec_v1 import MaterialRecordCodeV1
from .material_record_exchange_v1 import CoupledMaterialRecordLatentsV1, MaterialRecordExchangeV1


@dataclass(frozen=True)
class MaterialRecordStructureV1:
    cells: Tensor
    joint_count: int


class MaterialRecordFlowV1(nn.Module):
    """p(D|memory) p(Z|D,memory); bounded frame, variable multiplicity.

    D uses shifted Poisson counts and a conditional multinomial over cells.
    Counts outside declared execution budgets HOLD; no native vertex counts,
    faces, parents or weights condition the velocity. Multinomial independence
    given count and observation is a trial assumption, not an expressivity proof.
    """
    def __init__(self, *, width: int, surface_width: int, articulation_width: int,
                 heads: int, layers: int, policy: MaterialRecordPolicyV1,
                 record_cap: int, joint_cap: int, max_cells: int = 262144,
                 velocity_width: int | None = None, velocity_heads: int | None = None,
                 cell_mixture_components: int = 8, structure_modes: int = 0):
        super().__init__()
        policy.validate()
        if (min(width, surface_width, articulation_width, heads, layers, record_cap, joint_cap, max_cells) < 1
                or width % heads):
            raise ValueError('MATERIAL_RECORD_FLOW_CONFIG')
        self.width, self.surface_width, self.articulation_width = width, surface_width, articulation_width
        vw=width if velocity_width is None else velocity_width
        vh=heads if velocity_heads is None else velocity_heads
        if (type(vw) is not int or type(vh) is not int or min(vw,vh)<1 or vw%vh
                or type(cell_mixture_components) is not int or not 1<=cell_mixture_components<=128):
            raise ValueError("MATERIAL_RECORD_FLOW_VELOCITY_CAPACITY")
        self.velocity_width=vw
        # Keep the shared observation/pose/edit memory ABI at H width.
        # Widen only the velocity trunk, preserving every conditioning row.
        self.velocity_memory=nn.Identity() if vw==width else nn.Linear(width,vw)
        self.record_cap, self.joint_cap, self.policy = record_cap, joint_cap, policy
        self.anatomical = policy.coordinate_space == "ANATOMICAL_REFERENCE_V1"
        if type(structure_modes) is not int or not 0<=structure_modes<=16 or structure_modes==1 or (structure_modes and not self.anatomical):
            raise ValueError("MATERIAL_RECORD_FLOW_STRUCTURE_MODES")
        self.actor_structure=None
        if self.anatomical:
            from .material_anatomical_cell_distribution_v1 import AnatomicalCellDistributionV1,AnatomicalActorStructureDistributionV2
            if structure_modes:
                self.actor_structure=AnatomicalActorStructureDistributionV2(width,heads,structure_modes,
                    cell_mixture_components,record_cap,joint_cap)
                self.cell_distribution=None
            else:
                self.cell_distribution=AnatomicalCellDistributionV1(width,components=cell_mixture_components)
            # No enumerated cube or proposal-defined support in canonical mode.
            lo,sizes=[0,0,0],[0,0,0]
            lattice=torch.empty(0,3,dtype=torch.long)
        else:
            # Historical V7 lattice, unchanged.
            lo = [math.floor((-1.00001-o)/policy.cell_spacing) for o in policy.cell_origin]
            hi = [math.floor((1.00001-o)/policy.cell_spacing) for o in policy.cell_origin]
            sizes = [b-a+1 for a,b in zip(lo,hi)]
            if any(abs(v)>=2**53 for v in lo+hi) or math.prod(sizes)>max_cells:
                raise ValueError('MATERIAL_RECORD_FLOW_LATTICE_BUDGET_HOLD')
            lattice=torch.cartesian_prod(*(torch.arange(a,b+1) for a,b in zip(lo,hi))).reshape(-1,3)
        self.register_buffer('cell_min',torch.tensor(lo,dtype=torch.long),persistent=False)
        self.register_buffer('cell_sizes',torch.tensor(sizes,dtype=torch.long),persistent=False)
        self.register_buffer('lattice',lattice,persistent=False)
        self.count = None if self.actor_structure is not None else nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
        # Predict log-rate, not a linear count at potentially large actor sizes.
        if self.count is not None:
            with torch.no_grad():
                self.count[-1].bias.copy_(torch.tensor([.5*math.log(record_cap),.5*math.log(joint_cap)]))
        if not self.anatomical:
            self.cell_query = nn.Linear(3,width)
            self.cell_read = nn.MultiheadAttention(width,heads,batch_first=True)
            self.cell_score = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.s_in = nn.Linear(surface_width+3,vw)
        self.a_in = nn.Linear(articulation_width,vw)
        self.time = nn.Sequential(nn.Linear(3,vw),nn.SiLU(),nn.Linear(vw,vw))
        self.s_image = nn.MultiheadAttention(vw,vh,batch_first=True)
        self.a_image = nn.MultiheadAttention(vw,vh,batch_first=True)
        self.blocks = nn.ModuleList(MaterialRecordExchangeV1(vw,vh) for _ in range(layers))
        self.s_out = nn.Linear(vw,surface_width)
        self.a_out = nn.Linear(vw,articulation_width)

    def _memory(self, memory: Tensor):
        if (memory.ndim!=3 or memory.shape[0]!=1 or not memory.shape[1] or memory.shape[-1]!=self.width
                or not memory.is_floating_point() or not bool(torch.isfinite(memory).all())):
            raise ValueError('MATERIAL_RECORD_FLOW_MEMORY_DOMAIN')

    def _indices(self, cells: Tensor):
        if (cells.ndim!=2 or cells.shape[1]!=3 or cells.dtype!=torch.long or not len(cells)
                or cells.device!=self.cell_min.device):
            raise ValueError('MATERIAL_RECORD_FLOW_SUPPORT_DOMAIN')
        if self.anatomical:
            if bool(((cells<=-(2**53))|(cells>=2**53)).any()):
                raise ValueError('MATERIAL_RECORD_FLOW_SUPPORT_PRECISION_HOLD')
            return cells
        q=cells-self.cell_min
        if bool(((q<0)|(q>=self.cell_sizes)).any()):
            raise ValueError('MATERIAL_RECORD_FLOW_SUPPORT_FRAME_HOLD')
        return (q[:,0]*self.cell_sizes[1]+q[:,1])*self.cell_sizes[2]+q[:,2]

    def _centers(self,cells,like):
        return (cells.double()+.5).mul(self.policy.cell_spacing).add(cells.new_tensor(self.policy.cell_origin,dtype=torch.float64)).to(like)

    def _read(self,attention,q,memory,chunk,projected=None):
        if type(chunk) is not int or chunk<1:
            raise ValueError('MATERIAL_RECORD_FLOW_CHUNK')
        kv=project_full_bank_kv_v1(attention,memory) if projected is None else projected
        return read_projected_full_bank_v1(attention,q,kv,max_query_chunk=chunk)

    def structure_logits(self,memory,*,chunk=256):
        self._memory(memory)
        if self.actor_structure is not None:
            return self.actor_structure.parameters_from_memory(memory,chunk=chunk)
        rate=self.count(memory.mean(1))[0].float().exp().clamp_min(1e-6)
        if self.anatomical:
            if not bool(torch.isfinite(rate).all()):
                raise ValueError('MATERIAL_RECORD_FLOW_STRUCTURE_NONFINITE')
            return rate,self.cell_distribution.parameters_from_memory(memory)
        q=self.cell_query(self._centers(self.lattice,memory))[None]
        logits=self.cell_score(q+self._read(self.cell_read,q,memory,chunk))[0,:,0].float()
        if not bool(torch.isfinite(rate).all() and torch.isfinite(logits).all()):
            raise ValueError('MATERIAL_RECORD_FLOW_STRUCTURE_NONFINITE')
        return rate,logits

    def _structure(self,d):
        if (not isinstance(d,MaterialRecordStructureV1) or type(d.joint_count) is not int
                or not 1<=d.joint_count<=self.joint_cap or not 1<=len(d.cells)<=self.record_cap):
            raise ValueError('MATERIAL_RECORD_FLOW_STRUCTURE_BUDGET_HOLD')
        return self._indices(d.cells)

    def structure_loss(self,d,memory,*,chunk=256):
        indices=self._structure(d)
        rate,logits=self.structure_logits(memory,chunk=chunk)
        if self.actor_structure is not None:
            return self.actor_structure.nll(indices,d.joint_count,rate,logits)
        count=rate.new_tensor([len(indices)-1,d.joint_count-1])
        count_nll=rate-count*rate.log()+torch.lgamma(count+1)
        # Exact multinomial multiset NLL, including multiplicity coefficient.
        if self.anatomical:
            unique,hist=torch.unique(indices,dim=0,return_counts=True)
            hist=hist.double()
            logp=self.cell_distribution.log_prob(unique,logits)
            cell_nll=-(logp*hist).sum()-torch.lgamma(hist.sum()+1)+torch.lgamma(hist+1).sum()
        else:
            hist=torch.bincount(indices,minlength=len(logits)).double()
            cell_nll=-(logits.double().log_softmax(0)*hist).sum()-torch.lgamma(hist.sum()+1)+torch.lgamma(hist+1).sum()
        return dict(record_count_nll=count_nll[0],joint_count_nll=count_nll[1],
            cell_nll=cell_nll,structure_nll=count_nll.double().sum()+cell_nll)

    @torch.no_grad()
    def sample_structure(self,memory,*,chunk=256,generator=None):
        rate,logits=self.structure_logits(memory,chunk=chunk)
        mode=None
        if self.actor_structure is not None:
            mode=int(torch.multinomial(logits[0].softmax(0),1,generator=generator))
            rate=rate[mode]
        counts=torch.poisson(rate,generator=generator)+1
        if not bool(torch.isfinite(counts).all()) or not bool((counts>=1).all()) or bool((counts>counts.new_tensor([self.record_cap,self.joint_cap])).any()):
            raise ValueError('MATERIAL_RECORD_FLOW_STRUCTURE_BUDGET_HOLD')
        p,j=map(int,counts)
        if self.anatomical:
            if mode is not None:
                from .material_anatomical_cell_distribution_v1 import AnatomicalCellDistributionV1
                cells=AnatomicalCellDistributionV1.sample(logits[1][mode],p,generator=generator)
            else:
                cells=self.cell_distribution.sample(logits,p,generator=generator)
            return MaterialRecordStructureV1(cells,j)
        ix=torch.multinomial(logits.softmax(0),p,replacement=True,generator=generator).sort().values
        return MaterialRecordStructureV1(self.lattice[ix],j)

    def velocity(self,z,t,memory,*,chunk=256):
        return self._velocity(z,t,memory,chunk=chunk)

    def _velocity(self,z,t,memory,*,chunk,projected=None):
        self._memory(memory)
        s,a=z.surface.codes,z.articulation
        if a.ndim!=3:
            raise ValueError('MATERIAL_RECORD_FLOW_STATE_DOMAIN')
        self._structure(MaterialRecordStructureV1(z.surface.cells,a.shape[1]))
        if (s.shape!=(len(z.surface.cells),self.surface_width) or a.ndim!=3 or a.shape[0]!=1
                or a.shape[-1]!=self.articulation_width or s.device!=memory.device or a.device!=memory.device
                or s.dtype!=memory.dtype or a.dtype!=memory.dtype or not bool(torch.isfinite(s).all() and torch.isfinite(a).all())
                or t.numel()!=1 or not bool(torch.isfinite(t).all()) or bool((t<0).any() or (t>1).any())):
            raise ValueError('MATERIAL_RECORD_FLOW_STATE_DOMAIN')
        t=t.reshape(()).to(s)
        time=self.time(torch.stack((t,torch.sin(math.pi*t),torch.cos(math.pi*t)))[None])
        sh=self.s_in(torch.cat((s,self._centers(z.surface.cells,s)),-1))+time
        ah=self.a_in(a[0])+time
        keys=self.velocity_memory(memory) if projected is None else memory
        sh=sh+self._read(self.s_image,sh[None],keys,chunk,
            None if projected is None else projected[0])[0]
        ah=ah+self._read(self.a_image,ah[None],keys,chunk,
            None if projected is None else projected[1])[0]
        for block in self.blocks:
            sh,ah=block(sh,ah,chunk=chunk)
        return CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(z.surface.cells,self.s_out(sh)),self.a_out(ah)[None])

    def loss(self,clean,memory,*,chunk=256,generator=None):
        # Only D*, Z* endpoints; detach native encoder to keep target stationary.
        s,a=clean.surface.codes.detach(),clean.articulation.detach()
        cells=clean.surface.cells.detach()
        d=MaterialRecordStructureV1(cells,a.shape[1])
        structure=self.structure_loss(d,memory,chunk=chunk)
        e=torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=generator)
        f=torch.randn(a.shape,device=a.device,dtype=a.dtype,generator=generator)
        t=torch.rand((),device=s.device,dtype=s.dtype,generator=generator)
        pred=self.velocity(CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(cells,(1-t)*e+t*s),(1-t)*f+t*a),t,memory,chunk=chunk)
        ls=F.mse_loss(pred.surface.codes.float(),(s-e).float())
        la=F.mse_loss(pred.articulation.float(),(a-f).float())
        # Explicit per-record normalization for the support term; report exact
        # joint NLL separately. This weighted objective is not exact joint MLE.
        cell=structure['cell_nll'].float()/len(cells)
        total=ls+la+structure['record_count_nll']+structure['joint_count_nll']+cell
        return dict(loss=total,surface_flow=ls,articulation_flow=la,**structure,
            weighted_terms=dict(surface_flow=(ls,1.),articulation_flow=(la,1.),
                record_count=(structure['record_count_nll'],1.),
                joint_count=(structure['joint_count_nll'],1.),cell_support=(cell,1.)))

    @torch.no_grad()
    def generate(self,memory,*,steps:int,chunk=256,generator=None):
        if type(steps) is not int or not 1<=steps<=256:
            raise ValueError('MATERIAL_RECORD_FLOW_STEPS')
        d=self.sample_structure(memory,chunk=chunk,generator=generator)
        return self._integrate_structure_v1(d,memory,steps=steps,chunk=chunk,generator=generator)

    @torch.no_grad()
    def _integrate_structure_v1(self,d,memory,*,steps,chunk=256,generator=None):
        # Shared numerical integrator. The public product generator still
        # always samples D itself; only a separate diagnostic supplies D*.
        self._memory(memory);self._structure(d)
        if type(steps) is not int or not 1<=steps<=256:
            raise ValueError('MATERIAL_RECORD_FLOW_STEPS')
        s=torch.randn((len(d.cells),self.surface_width),device=memory.device,dtype=memory.dtype,generator=generator)
        a=torch.randn((1,d.joint_count,self.articulation_width),device=memory.device,dtype=memory.dtype,generator=generator)
        # Observation memory and checkpoint weights are fixed throughout
        # this synchronous no-grad integration. Do not store K/V on self.
        keys=self.velocity_memory(memory)
        projected=(project_full_bank_kv_v1(self.s_image,keys),
                   project_full_bank_kv_v1(self.a_image,keys))
        del keys
        for i in range(steps):
            v=self._velocity(CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(d.cells,s),a),
                s.new_tensor(i/steps),memory,chunk=chunk,projected=projected)
            s=s+v.surface.codes/steps
            a=a+v.articulation/steps
        if not bool(torch.isfinite(s).all() and torch.isfinite(a).all()):
            raise ValueError('MATERIAL_RECORD_FLOW_GENERATED_NONFINITE')
        return CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(d.cells,s),a)
