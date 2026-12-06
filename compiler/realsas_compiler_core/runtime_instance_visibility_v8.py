"""Reversible presentation-only instance hiding using persisted fragment IDs.

Output is an ephemeral runtime graph for a renderer that consumes visibility
(e.g. CPU native UV compositor), not a new canonical mesh, revised .rss,
physical deletion or independent motion. Always derive from the full base
graph; do not restore from a previously masked graph.
"""
from dataclasses import replace
import re
from .graphics_runtime_v1 import validate_runtime_graphics_v1,runtime_graphics_hash_v1
from .types import QualificationError

_PATTERN=re.compile(r"SLR:([0-9a-f]{24}):[0-9a-f]{24}$")


def instance_fragment_groups_v8(graph):
    validate_runtime_graphics_v1(graph,canonical_mesh_hash=graph.canonical_mesh_binding_hash,
        face_count=len(graph.face_fragment_index))
    groups={}
    for i,fid in enumerate(graph.fragment_ids):
        match=_PATTERN.fullmatch(fid)
        if match is None:raise QualificationError("RUNTIME_INSTANCE_ADDRESS_REQUIRED")
        groups.setdefault(match[1],[]).append(i)
    return {k:tuple(v) for k,v in groups.items()}


def mask_runtime_instances_v8(base,*,hidden_instances):
    if "instance_visibility_override" in base.metadata:
        raise QualificationError("RUNTIME_INSTANCE_BASE_REQUIRED")
    groups=instance_fragment_groups_v8(base)
    if (type(hidden_instances) is not tuple or any(type(k) is not str or k not in groups for k in hidden_instances)
            or len(set(hidden_instances))!=len(hidden_instances)):
        raise QualificationError("RUNTIME_INSTANCE_SELECTION_DOMAIN")
    if not hidden_instances:return base
    hidden={i for k in hidden_instances for i in groups[k]}
    views=tuple(replace(v,visible_fragment_indices=tuple(i for i in v.visible_fragment_indices if i not in hidden))
        for v in base.views)
    result=replace(base,views=views,runtime_graphics_hash="",
        metadata=dict(base.metadata,instance_visibility_override=dict(
            base_runtime_graphics_hash=base.runtime_graphics_hash,hidden_instances=tuple(sorted(hidden_instances)),
            physical_removal=False,source_visibility_qualified=False)))
    result=replace(result,runtime_graphics_hash=runtime_graphics_hash_v1(result))
    validate_runtime_graphics_v1(result,canonical_mesh_hash=base.canonical_mesh_binding_hash,
        face_count=len(base.face_fragment_index))
    return result
