"""F08 native palette projection on the immutable full source forest.

A parent-first permutation is a new address order, never a graph repair.
Nonpalette ancestors are recorded; no role, DOF or constraint is inferred.
"""
import numpy as np


def project_native_palette_graph_v8(parent_ids, palette_node_ids, axis_nodes=None):
    parents, palette = np.asarray(parent_ids), np.asarray(palette_node_ids)
    if (parents.ndim != 1 or not len(parents) or parents.dtype.kind != 'i'
            or palette.ndim != 1 or not len(palette) or palette.dtype.kind not in 'iu'
            or np.any(parents < -1) or np.any(parents >= len(parents))
            or np.any(palette < 0) or np.any(palette >= len(parents))
            or len(np.unique(palette)) != len(palette)):
        raise ValueError('FACTORY_NATIVE_PALETTE_GRAPH_DOMAIN')
    par = parents.tolist(); pal = palette.tolist(); present = set(pal)
    children = [[] for _ in par]; order = []
    for node, parent in enumerate(par):
        if parent == -1:
            order.append(node)
        else:
            children[parent].append(node)
    for node in order:
        order.extend(children[node])
    if len(order) != len(par):
        raise ValueError('FACTORY_NATIVE_PALETTE_GRAPH_CYCLE')
    # Compute nearest palette ancestor for every scene row in one pass.
    nearest = [-1] * len(par)
    for node in order:
        p = par[node]
        nearest[node] = -1 if p == -1 else p if p in present else nearest[p]
    source_parents = [nearest[node] for node in pal]
    default_order = [node for node in order if node in present]
    axis = default_order if axis_nodes is None else list(axis_nodes)
    if (len(axis) != len(pal) or any(type(n) is not int for n in axis)
            or set(axis) != present):
        raise ValueError('FACTORY_NATIVE_PALETTE_AXIS_ADDRESS')
    idx = {n:i for i,n in enumerate(axis)}
    axis_parents = [-1 if nearest[n] == -1 else idx[nearest[n]] for n in axis]
    if any(p >= i for i,p in enumerate(axis_parents)):
        raise ValueError('FACTORY_NATIVE_PALETTE_AXIS_PARENT_ORDER')
    # Full intermediate node paths are evidence, not extra deformation joints.
    paths = []
    for node in pal:
        p = par[node]; skipped = []
        while p != -1 and p not in present:
            skipped.append(p); p = par[p]
        paths.append(skipped)
    return dict(source_palette=pal, source_parent_nodes=source_parents,
        axis_nodes=axis, axis_parents=axis_parents,
        palette_to_axis=[idx[n] for n in pal],
        source_nonpalette_ancestor_paths=paths,
        teacher_admission=False)
