from __future__ import annotations

"""Native-address forest ABI candidate. No artificial deform root.

A root is parent=-1. Root ordinal is separate from joint ordinal, and
cross-tree relative paths are undefined. The legacy V6 grammar remains
unchanged until its causal masks, Compiler and mechanical runtime agree.
"""
from dataclasses import dataclass
import numpy as np

SCHEMA="RSSvNext.AXIS.NativeForestAddress.v1"

@dataclass(frozen=True)
class RigForestAddressV1:
    native_node_ids:tuple[int,...]
    parents:tuple[int,...]
    roots:tuple[int,...]
    root_owner:tuple[int,...]
    depth:tuple[int,...]

    @classmethod
    def from_native(cls,nodes,parents):
        n=np.asarray(nodes);p=np.asarray(parents)
        if (n.ndim!=1 or p.shape!=n.shape or not len(n) or
            n.dtype.kind not in "iu" or p.dtype.kind!="i" or
            (n<0).any() or len(np.unique(n))!=len(n)):
            raise ValueError("AXIS_FOREST_NATIVE_ADDRESS")
        roots=[];owner=[];depth=[]
        for i,j in enumerate(p):
            j=int(j)
            if j==-1:
                roots.append(i);owner.append(i);depth.append(0)
            elif 0<=j<i:
                owner.append(owner[j]);depth.append(depth[j]+1)
            else:
                raise ValueError("AXIS_FOREST_CAUSAL_PARENT")
        return cls(tuple(map(int,n)),tuple(map(int,p)),tuple(roots),tuple(owner),tuple(depth))

    def chain_path(self,start,end):
        if not (0<=start<len(self.parents) and 0<=end<len(self.parents)):
            raise ValueError("AXIS_FOREST_CHAIN_ADDRESS")
        if self.root_owner[start]!=self.root_owner[end]:
            raise ValueError("AXIS_FOREST_CROSS_ROOT_CHAIN")
        path=[];cur=end
        while cur!=-1 and cur!=start:
            path.append(cur);cur=self.parents[cur]
        if cur!=start:
            raise ValueError("AXIS_FOREST_NOT_ANCESTOR")
        return (start,*reversed(path))

    def parent_token_mask(self,joint_ordinal,*,pointer_capacity):
        """Token index 0 is the existing sentinel; j+1 addresses joint j.

        Root choice remains available for every new joint. All future and
        self pointers are masked. This candidate is not a product grammar.
        """
        if type(joint_ordinal) is not int or type(pointer_capacity) is not int or not 0<=joint_ordinal<pointer_capacity:
            raise ValueError("AXIS_FOREST_POINTER_CAPACITY")
        mask=np.zeros(pointer_capacity+1,dtype=bool)
        mask[:joint_ordinal+1]=True
        return mask

    def capacity(self,*,tokens_per_joint,auxiliary_event_reserve,pointer_limit=4096,sequence_limit=16384):
        if (type(tokens_per_joint) is not int or tokens_per_joint<1 or
            type(auxiliary_event_reserve) is not int or auxiliary_event_reserve<8):
            raise ValueError("AXIS_FOREST_CAPACITY_POLICY")
        n=len(self.parents);minimum=8+n*(2+tokens_per_joint)
        target=n*(2+tokens_per_joint)+auxiliary_event_reserve
        return dict(joints=n,roots=len(self.roots),max_depth=max(self.depth),
                    minimum_sequence=minimum,reserved_sequence=target,
                    pointer_capacity_required=n,within_architecture_maximum=n<=pointer_limit and target<=sequence_limit,
                    memory_qualified=False,grammar_qualified=False)
