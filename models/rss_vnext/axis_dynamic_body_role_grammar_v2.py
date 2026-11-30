from __future__ import annotations

"""Causal dynamic role candidates, preserving unknown and physical helpers."""
from collections.abc import Sequence
import torch
from torch import Tensor


def validate_body_role_template_v2(role_parents:Sequence[int])->None:
    if (
        not isinstance(role_parents,(list,tuple)) or not 1<=len(role_parents)<=256
        or any(type(p) is not int or (i==0 and p!=-1)
               or (i>0 and not 0<=p<i) for i,p in enumerate(role_parents))
    ):
        raise ValueError("AXIS_V2_ROLE_TEMPLATE_DOMAIN")


def _ancestors(parents,start):
    out=set()
    while start>=0:
        if start>=len(parents) or start in out:
            raise ValueError("AXIS_V2_ROLE_TREE_DOMAIN")
        out.add(start)
        start=parents[start]
    return out


def _reviewed_role_map(role_parents,joint_parents,joint_roles,*,allow_forest=False):
    validate_body_role_template_v2(role_parents)
    if len(joint_roles)!=len(joint_parents) or any(
        type(p) is not int or (i==0 and p!=-1)
        or (i>0 and not (-1 if allow_forest else 0)<=p<i) for i,p in enumerate(joint_parents)
    ):
        raise ValueError("AXIS_V2_ROLE_PHYSICAL_TREE")
    found={}
    for j,role in enumerate(joint_roles):
        if type(role) is not int or not -1<=role<len(role_parents):
            raise ValueError("AXIS_V2_ROLE_ADDRESS")
        if role>=0:
            if role in found:
                raise ValueError("AXIS_V2_ROLE_DUPLICATE")
            found[role]=j
    if allow_forest and found:
        # The reviewed anatomical role catalog is one connected anatomical
        # tree; independent physical roots may contain non-role helpers.
        def root(j):
            while joint_parents[j]>=0:
                j=joint_parents[j]
            return j
        if len({root(j) for j in found.values()})!=1:
            raise ValueError("AXIS_V2_ROLE_CROSS_ROOT")
    for role,j in found.items():
        actual=_ancestors(joint_parents,j)
        for parent in _ancestors(role_parents,role_parents[role]):
            if parent in found and found[parent] not in actual:
                raise ValueError("AXIS_V2_ROLE_ANCESTRY")
    return found


def candidate_dynamic_body_roles_v2(
    *,role_parents:Sequence[int],joint_parents:Sequence[int],
    joint_roles:Sequence[int],new_parent:int,allow_forest:bool=False,
)->tuple[int,...]:
    found=_reviewed_role_map(role_parents,joint_parents,joint_roles,allow_forest=allow_forest)
    if (
        type(new_parent) is not int
        or (not joint_parents and new_parent!=-1)
        or (joint_parents and not (-1 if allow_forest else 0)<=new_parent<len(joint_parents))
    ):
        raise ValueError("AXIS_V2_ROLE_NEW_PARENT")
    physical_ancestors=_ancestors(joint_parents,new_parent)
    permitted=[-1]
    if allow_forest and found:
        # A role is allowed only in the already established anatomy tree.
        anchor=next(iter(found.values()))
        root=anchor
        while joint_parents[root]>=0:
            root=joint_parents[root]
        if root not in physical_ancestors:
            return tuple(permitted)
    for role in range(len(role_parents)):
        if role in found:
            continue
        # A newly emitted joint cannot become ancestor of an earlier joint.
        if any(role in _ancestors(role_parents,role_parents[old]) for old in found):
            continue
        ancestors=_ancestors(role_parents,role_parents[role])
        if any(found[p] not in physical_ancestors for p in ancestors if p in found):
            continue
        # The required pelvis anchor must be grounded before any other role.
        # Missing intermediate roles remain legal; helpers are not roles.
        if role!=0 and 0 not in found:
            continue
        permitted.append(role)
    return tuple(permitted)


def source_body_path_mask_v2(
    *,joint_parents:Tensor,joint_roles:Tensor,role_parents:Sequence[int],allow_forest:bool=False,
)->Tensor:
    if (
        joint_parents.ndim!=1 or joint_roles.shape!=joint_parents.shape
        or joint_parents.dtype!=torch.long or joint_roles.dtype!=torch.long
        or joint_parents.device!=joint_roles.device
    ):
        raise ValueError("AXIS_V2_ROLE_SOURCE_ADDRESS")
    parents=joint_parents.tolist()
    found=_reviewed_role_map(role_parents,parents,joint_roles.tolist(),allow_forest=allow_forest)
    body=set()
    for j in found.values():
        body.update(_ancestors(parents,j))
    return torch.tensor([i in body for i in range(len(parents))],
                        dtype=torch.bool,device=joint_parents.device)
