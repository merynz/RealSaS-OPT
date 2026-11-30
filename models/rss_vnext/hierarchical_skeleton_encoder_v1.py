from __future__ import annotations

"""BUSTED joint/chain/mechanical-group context.

One structural operator, separate learned stage instances. Graph incidence
is fixed by the actual parent graph; group IDs are existing causal local
addresses, including fallback groups, never semantic truth. Unknown (-1)
does not create a shared mechanical group. Overlapping path memberships
are normalized for feature messages only, not treated as skin targets.
"""
from typing import Sequence
import torch
from torch import Tensor, nn
from .skeleton_topological_chains_v1 import skeleton_topological_chains_v1

LEGACY = "LOCAL_JOINT_V1"
HIERARCHICAL = "JOINT_CHAIN_PART_V1"


class HierarchicalSkeletonEncoderV1(nn.Module):
    def __init__(self, width: int, *, include_groups: bool = True):
        super().__init__()
        if width < 1:
            raise ValueError("RSS_VNEXT_SKELETON_CONTEXT_WIDTH")
        self.width = width
        self.chain_map = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.group_map = (nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
                          if include_groups else None)
        self.fusion = nn.Sequential(nn.LayerNorm(3*width), nn.Linear(3*width, width),
                                    nn.GELU(), nn.Linear(width, width))
        # Small residual initialization; all trainable stages remain reachable.
        nn.init.normal_(self.fusion[-1].weight, std=0.01)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, joints: Tensor, parents: Sequence[int],
                group_ids: Tensor | None = None, *, allow_forest: bool = False) -> Tensor:
        if (joints.ndim != 3 or joints.shape[1] != len(parents)
                or joints.shape[-1] != self.width
                or not bool(torch.isfinite(joints).all())):
            raise ValueError("RSS_VNEXT_SKELETON_CONTEXT_DOMAIN")
        graph = skeleton_topological_chains_v1(parents,allow_forest=allow_forest)
        b, j, h = joints.shape
        # Linear in graph incidence, not a dense J x J attention matrix.
        js = torch.tensor([x for p in graph.paths for x in p],
                          dtype=torch.long, device=joints.device)
        cs = torch.tensor([c for c,p in enumerate(graph.paths) for _ in p],
                          dtype=torch.long, device=joints.device)
        count = joints.new_tensor([len(p) for p in graph.paths])
        chain = joints.new_zeros(b,len(graph.paths),h).index_add(1,cs,joints.index_select(1,js))
        # Linear projections may return FP16/BF16 under autocast while
        # incidence accumulators retain the input dtype.
        chain = self.chain_map(chain / count[None,:,None]).to(joints.dtype)
        incidence = joints.new_tensor([len(x) for x in graph.joint_memberships])
        chain_context = joints.new_zeros(b,j,h).index_add(1,js,chain.index_select(1,cs))
        chain_context = chain_context / incidence[None,:,None]
        group_context = torch.zeros_like(joints)
        if group_ids is not None:
            if self.group_map is None:
                raise ValueError("RSS_VNEXT_SKELETON_GROUP_CONTEXT_DISABLED")
            if (group_ids.shape != (j,) or group_ids.dtype != torch.long
                    or group_ids.device != joints.device or bool((group_ids < -1).any())):
                raise ValueError("RSS_VNEXT_SKELETON_GROUP_DOMAIN")
            known = torch.where(group_ids >= 0)[0]
            if known.numel():
                if allow_forest:
                    # Root identity is structural. Shared numeric group IDs
                    # cannot pool unrelated physical trees.
                    root_owner=[-1]*j
                    children=[[] for _ in parents]
                    roots=[]
                    for i,p in enumerate(parents):
                        if p==-1:roots.append(i)
                        else:children[p].append(i)
                    for root in roots:
                        stack=[root]
                        while stack:
                            node=stack.pop();root_owner[node]=root;stack.extend(children[node])
                    root_tensor=torch.tensor(root_owner,dtype=torch.long,device=joints.device)
                    address=torch.stack((root_tensor[known],group_ids[known]),dim=-1)
                    _,inv=torch.unique(address,dim=0,sorted=True,return_inverse=True)
                else:
                    _, inv = torch.unique(group_ids[known],sorted=True,return_inverse=True)
                n = int(inv.max())+1
                count_g = torch.bincount(inv,minlength=n).to(joints.dtype)
                pooled = joints.new_zeros(b,n,h).index_add(1,inv,joints.index_select(1,known))
                group = self.group_map(pooled/count_g[None,:,None]).to(joints.dtype)
                group_context = group_context.index_copy(1,known,group.index_select(1,inv))
        # No source labels, no ungenerated token inputs to AXIS prediction:
        # callers use a known role template or a complete evaluated rig.
        return joints + self.fusion(torch.cat((joints,chain_context,group_context),dim=-1))
