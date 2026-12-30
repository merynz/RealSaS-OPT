"""Explicit, candidate-only deformation view of reflected source terminal markers.

The original F00 record and complete source graph remain authoritative.
This is not an alternate source snapshot, a graph repair, or a training gate.
Only a source-addressed negative-determinant, unweighted, unanimated leaf
can be removed from the *deformation view*. Its source node, parent and bind
remain in the projection evidence. The ordinary F00 join rejects this view.
"""
import hashlib
import json
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_source_gauge_v8 import _valid
from .native_reference_render_plan_v1 import array_digest_v1
from .native_palette_graph_v8 import project_native_palette_graph_v8

SCHEMA="BUSTED.NativeTerminalDeformationProjectionCandidate.v1"


def _need(ok, why):
    if not ok:
        raise ValueError("NATIVE_TERMINAL_PROJECTION_"+why)


def build_native_terminal_deformation_projection_candidate_v1(raw_candidate, *,
        source_gltf_bytes, excluded_native_nodes):
    """Use actual source scene bytes, never a node name or a proximity heuristic."""
    a,i=_valid(raw_candidate)
    _need(type(source_gltf_bytes) is bytes and
          hashlib.sha256(source_gltf_bytes).hexdigest()==i["source_asset_sha256"],"SOURCE_BYTES")
    g=json.loads(source_gltf_bytes)
    nodes=g.get("nodes");parents=np.asarray(a["parent_ids"],dtype=np.int64)
    pal=np.asarray(a["palette_node_ids"],dtype=np.int64)
    _need(isinstance(nodes,list) and len(nodes)==len(parents),"SOURCE_NODE_DOMAIN")
    declared=np.full(len(nodes),-1,dtype=np.int64)
    for node,v in enumerate(nodes):
        for child in v.get("children",[]):
            _need(type(child) is int and 0<=child<len(nodes) and declared[child]<0,"SOURCE_GRAPH")
            declared[child]=node
    _need(np.array_equal(declared,parents),"SOURCE_GRAPH")
    _need(type(excluded_native_nodes) is tuple and bool(excluded_native_nodes) and
          all(type(n) is int for n in excluded_native_nodes) and
          tuple(sorted(set(excluded_native_nodes)))==excluded_native_nodes and
          set(excluded_native_nodes).issubset(set(pal.tolist())),"EXCLUDED_DOMAIN")
    # glTF 2.0 animation-pointer routes are not inspected by the node-channel
    # court. Fail closed if such an extension exists; no unsupported inference.
    _need("KHR_animation_pointer" not in g.get("extensionsUsed",[]) and
          "KHR_animation_pointer" not in g.get("extensionsRequired",[]),"ANIMATION_POINTER_HOLD")
    target_nodes=set()
    for clip in g.get("animations",[]):
        for channel in clip.get("channels",[]):
            target=channel.get("target",{})
            _need(type(target.get("node")) is int and
                  0<=target["node"]<len(nodes) and target.get("path") in
                  ("rotation","translation","scale","weights"),"ANIMATION_TARGET_HOLD")
            target_nodes.add(target["node"])
    pidx={int(n):j for j,n in enumerate(pal)}
    supported=set(map(int,pal[np.unique(a["columns"])]))
    original_graph=project_native_palette_graph_v8(parents,pal)
    evidence=[]
    for n in excluded_native_nodes:
        j=pidx[n]
        _need(n not in supported and not nodes[n].get("children")
              and n not in target_nodes and not any(parents==n),"STRUCTURAL_LEAF_REQUIRED")
        _need("mesh" not in nodes[n] and "skin" not in nodes[n]
              and "camera" not in nodes[n] and not nodes[n].get("extensions"),"PHYSICAL_OWNER_HOLD")
        _need(float(np.linalg.det(a["default_world_raw"][n,:3,:3]))<0,"REFLECTION_REQUIRED")
        evidence.append(dict(native_node=n,source_parent=int(parents[n]),
            source_palette_column=j,source_default_world_sha256=array_digest_v1(a["default_world_raw"][n]),
            source_local_sha256=array_digest_v1(a["source_local"][n]),
            source_inverse_bind_sha256=array_digest_v1(a["inverse_bind"][j]),
            skin_entry_count=0,authored_channel_count=0,source_child_count=0,
            semantic_role_inferred=False))
    keep=pal[~np.isin(pal,excluded_native_nodes)]
    _need(len(keep)>0,"EMPTY_DEFORMATION_VIEW")
    identity=dict(schema=SCHEMA,source_candidate_sha256=raw_candidate["candidate_sha256"],
        source_asset_sha256=i["source_asset_sha256"],source_graph=original_graph,
        full_source_parent_sha256=array_digest_v1(parents),
        original_palette_sha256=array_digest_v1(pal),excluded_native_nodes=list(excluded_native_nodes),
        terminal_source_evidence=evidence,deformation_palette=keep.tolist(),
        original_source_graph_preserved=True,training_admission=False,teacher_admission=False)
    return dict(identity=identity,projection_sha256=digest_json(identity),
        source_gltf_bytes=source_gltf_bytes,teacher_admission=False)


def verify_native_terminal_deformation_projection_candidate_v1(raw_candidate, projection, *,
        expected_projection_sha256):
    _need(type(projection) is dict and set(projection)=={"identity","projection_sha256","source_gltf_bytes","teacher_admission"}
          and projection.get("teacher_admission") is False and
          projection["projection_sha256"]==expected_projection_sha256 and
          digest_json(projection["identity"])==expected_projection_sha256,"PROJECTION_PIN")
    actual=build_native_terminal_deformation_projection_candidate_v1(raw_candidate,
        source_gltf_bytes=projection["source_gltf_bytes"],
        excluded_native_nodes=tuple(projection["identity"]["excluded_native_nodes"]))
    _need(actual["identity"]==projection["identity"] and
          actual["projection_sha256"]==expected_projection_sha256,"PROJECTION_REPLAY")
    return actual
