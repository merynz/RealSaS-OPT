#!/usr/bin/env python3
"""Isolated Blender-native Quaternius structural probe.

Structural evidence only: no teacher admission, no dynamics simulation,
no inferred cloth stiffness, and no semantics promoted from object names.
Call through quaternius_humanoid_foundry_v1.py (one source per subprocess).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import bpy

SCHEMA = "BUSTED.QuaterniusStructuralProbe.v1"
AUX_PATTERNS = {
    "wing": ("wing", "feather"),
    "cape_cloak": ("cape", "cloak", "mantle"),
    "skirt_robe": ("skirt", "robe", "dress"),
    "hair": ("hair", "ponytail", "braid", "bang"),
    "tail": ("tail",),
    "jiggle_spring": ("spring", "jiggle", "soft", "physics"),
    "secondary": ("cloth", "secondary", "tentacle", "flap"),
}


def side(name: str) -> str | None:
    x = name.casefold()
    if "left" in x:
        return "L"
    if "right" in x:
        return "R"
    if re.search(r"(?:^|[._\- ])l(?:$|[._\- ])", x):
        return "L"
    if re.search(r"(?:^|[._\- ])r(?:$|[._\- ])", x):
        return "R"
    return None


def bone_kind(name: str) -> str | None:
    x = re.sub(r"[^a-z0-9]+", "", name.casefold())
    kinds = {
        "torso": ("hips", "pelvis", "spine", "chest", "abdomen", "torso"),
        "upper_arm": ("upperarm", "uparm", "shoulder", "humerus"),
        "forearm": ("forearm", "lowerarm", "elbow"),
        "hand": ("hand", "wrist"),
        "upper_leg": ("thigh", "upperleg", "upleg", "femur"),
        "lower_leg": ("shin", "calf", "lowerleg", "knee"),
        "foot": ("foot", "ankle"),
        "head": ("head", "neck"),
    }
    for kind, aliases in kinds.items():
        if any(alias in x for alias in aliases):
            return kind
    return None


def structural_body(bone_names: list[str]) -> dict:
    side_types = {"L": set(), "R": set()}
    torso = False
    head = False
    for name in bone_names:
        kind = bone_kind(name)
        s = side(name)
        torso |= kind == "torso"
        head |= kind == "head"
        if s and kind:
            side_types[s].add(kind)
    pair_arm = all("upper_arm" in side_types[s] and
                   ("forearm" in side_types[s] or "hand" in side_types[s])
                   for s in ("L", "R"))
    pair_leg = all("upper_leg" in side_types[s] and
                   ("lower_leg" in side_types[s] or "foot" in side_types[s])
                   for s in ("L", "R"))
    return {
        "torso_bone_name_evidence": torso,
        "head_bone_name_evidence": head,
        "bilateral_arm_name_evidence": pair_arm,
        "bilateral_leg_name_evidence": pair_leg,
        "limb_name_sets": {s: sorted(v) for s, v in side_types.items()},
        "humanoid_pattern_name_evidence": torso and pair_arm and pair_leg,
        "name_pattern_is_ground_truth": False,
    }


def scan() -> dict:
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    all_bones = [bone.name for a in armatures for bone in a.data.bones]
    source_attachments = []
    for obj in bpy.data.objects:
        if obj.parent and obj.parent_type == "BONE":
            source_attachments.append({
                "object": obj.name, "parent_armature": obj.parent.name,
                "parent_bone": obj.parent_bone,
                "evidence": "BLENDER_OBJECT_PARENT_BONE",
            })
    mesh_rows = []
    skinned_meshes = 0
    for obj in meshes:
        mesh = obj.data
        armature_modifiers = [
            m.object.name if m.object else None
            for m in obj.modifiers if m.type == "ARMATURE"
        ]
        nonempty_weighted_vertices = sum(
            bool(v.groups) for v in mesh.vertices
        )
        has_skin = bool(armature_modifiers and obj.vertex_groups and
                        nonempty_weighted_vertices)
        if has_skin:
            skinned_meshes += 1
        mesh_rows.append({
            "name": obj.name, "vertices": len(mesh.vertices),
            "polygons": len(mesh.polygons),
            "uv_layers": len(mesh.uv_layers),
            "material_slots": len(obj.material_slots),
            "vertex_group_count": len(obj.vertex_groups),
            "weighted_vertex_count": nonempty_weighted_vertices,
            "armature_modifier_targets": armature_modifiers,
            "has_armature_skin_data": has_skin,
            "parent_type": obj.parent_type if obj.parent else None,
            "parent_name": obj.parent.name if obj.parent else None,
            "parent_bone": obj.parent_bone if obj.parent_type == "BONE" else None,
        })
    bones = []
    constraint_types = Counter()
    for armature in armatures:
        for bone in armature.data.bones:
            pose = armature.pose.bones.get(bone.name)
            constraints = []
            if pose:
                constraints = [c.type for c in pose.constraints]
                constraint_types.update(constraints)
            bones.append({
                "armature": armature.name, "name": bone.name,
                "parent": bone.parent.name if bone.parent else None,
                "use_deform": bool(bone.use_deform),
                "head_local": list(bone.head_local),
                "tail_local": list(bone.tail_local),
                "constraints": constraints,
            })
    names_for_hints = [b["name"] for b in bones] + [m["name"] for m in mesh_rows]
    auxiliary = {}
    for family, patterns in AUX_PATTERNS.items():
        matched_bones = sorted(set(
            b["name"] for b in bones
            if any(x in b["name"].casefold() for x in patterns)
        ))
        matched_meshes = sorted(set(
            m["name"] for m in mesh_rows
            if any(x in m["name"].casefold() for x in patterns)
        ))
        auxiliary[family] = {
            "bone_name_matches": matched_bones,
            "mesh_name_matches": matched_meshes,
            "confirmed_semantic_family": False,
            "confirmed_dynamic_behavior": False,
        }
    action_rows = [{
        "name": a.name,
        "frame_range": [float(a.frame_range[0]), float(a.frame_range[1])],
    } for a in bpy.data.actions]
    pattern = structural_body(all_bones)
    if pattern["humanoid_pattern_name_evidence"] and skinned_meshes:
        status = "HUMANOID_STRUCTURAL_CANDIDATE"
    elif pattern["humanoid_pattern_name_evidence"]:
        status = "HUMANOID_SKIN_REVIEW"
    elif not armatures and source_attachments:
        status = "AUXILIARY_ATTACHMENT_REVIEW"
    else:
        status = "MORPHOLOGY_REVIEW"
    return {
        "schema": SCHEMA, "status": status,
        "blender_version": bpy.app.version_string,
        "mesh_count": len(meshes),
        "armature_count": len(armatures),
        "skinned_mesh_count": skinned_meshes,
        "action_bank_count": len(action_rows),
        "action_bank": action_rows,
        "source_bone_count": len(bones),
        "bone_parent_graph": bones,
        "mesh_structures": mesh_rows,
        "direct_bone_parent_attachments": source_attachments,
        "pose_constraint_types": dict(constraint_types),
        "auxiliary_name_hints": auxiliary,
        "humanoid_structural_name_probe": pattern,
        "source_graph_inspected": True,
        "source_skin_values_transport_qualified": False,
        "authored_ik_runtime_verified": False,
        "motion_pose_replay_qualified": False,
        "secondary_motion_physics_qualified": False,
        "garment_body_clearance_qualified": False,
        "rights_qualified": False, "training_admission": False,
        "unverified_evidence": [
            "Mesh/bone names alone cannot establish semantic ownership",
            "Actions are an authored action bank, not motion/pose parity truth",
            "Parenting and constraints are observed, not tested in simulation",
            "Skin weights and animation must be source-transported and checked",
        ],
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    source = args.source.resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = source.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(source))
    else:
        raise ValueError("UNSUPPORTED_SOURCE_EXTENSION")
    result = scan()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({
        "status": result["status"],
        "mesh_count": result["mesh_count"],
        "armature_count": result["armature_count"],
        "action_bank_count": result["action_bank_count"],
    }))


if __name__ == "__main__":
    main()
