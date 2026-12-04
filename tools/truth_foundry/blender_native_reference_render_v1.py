"""F05 Blender RGBA candidate worker on the existing source triangle apparatus.

The caller must load the bound source materials in owner order and verify the
appearance policy independently. No normal/depth/semantic teacher is asserted.
The result is not a registry row. Run in the repository's Blender environment.
"""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import bpy
from mathutils import Matrix
from tools.observation import blender_controlled_8view_v2 as controlled
from .blender_source_ray_appearance_measure_v1 import _build_triangle_soup, _transparent_material
from .native_reference_render_plan_v1 import reference_soup_inputs_v1, verify_reference_render_plan_v1


def render_native_reference_rgba_candidate_v1(*, plan, arrays, level, owners, output):
    plan=verify_reference_render_plan_v1(plan,arrays)
    payload,selected=reference_soup_inputs_v1(plan,arrays,level)
    # This is a disposable worker scene. Refuse other visible geometry instead
    # of hiding arbitrary meshes and silently changing the source inventory.
    owners=tuple(owners)
    if any(o.type!="MESH" for o in owners) or len(set(owners))!=len(owners):
        raise ValueError("FACTORY_REFERENCE_RENDER_OWNER_DOMAIN")
    scene=bpy.context.scene
    if any(o.type in {"MESH","CURVE","SURFACE","META","FONT","VOLUME","POINTCLOUD","CURVES"}
           and not o.hide_render and o not in owners for o in scene.objects):
        raise ValueError("FACTORY_REFERENCE_RENDER_FOREIGN_VISIBLE_GEOMETRY")
    if any(o.instance_type!="NONE" and not o.hide_render for o in scene.objects):
        raise ValueError("FACTORY_REFERENCE_RENDER_UNSUPPORTED_INSTANCE")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    controlled.configure(plan["base"]["height"])
    scene.render.resolution_x=plan["base"]["width"]
    scene.render.resolution_y=plan["base"]["height"]
    scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1.
    hidden={o:o.hide_render for o in owners}
    old_camera=scene.camera
    soup=();cam=None;data=None;transparent=None
    try:
        for o in owners: o.hide_render=True
        transparent=_transparent_material()
        soup,mapping=_build_triangle_soup(payload,owners,transparent,selected_face_ids=selected)
        if set(mapping)!=set(selected):
            raise ValueError("FACTORY_REFERENCE_RENDER_FACE_COVERAGE")
        data=bpy.data.cameras.new("BUSTED_NativeReferenceCamera")
        data.type="ORTHO";data.sensor_fit="HORIZONTAL"
        cam=bpy.data.objects.new(data.name,data)
        scene.collection.objects.link(cam);scene.camera=cam
        rows=[]
        for i,c in enumerate(plan["base"]["cameras"]):
            r,u,d,o=(c[k] for k in ("right","up","forward","origin"))
            cam.matrix_world=Matrix(tuple((r[j],u[j],-d[j],o[j]) for j in range(3))+((0.,0.,0.,1.),))
            data.ortho_scale=c["ortho_width"]
            data.clip_start=c["clip_start"];data.clip_end=c["clip_end"]
            bpy.context.view_layer.update()
            path=output/f"V{i}.png"
            scene.render.filepath=str(path)
            bpy.ops.render.render(write_still=True)
            rows.append(dict(view=c["view"],file=path.name,sha256=sha256(path.read_bytes()).hexdigest()))
        return dict(schema="BUSTED.NativeReferenceRGBACandidate.v1",
            base_sha256=plan["base_sha256"],recipe_sha256=plan["jobs"][level]["recipe_sha256"],
            selected_faces_sha256=plan["jobs"][level]["selected_faces_sha256"],views=rows,
            teacher_admission=False,normal_depth_semantic_owner_status="NOT_MEASURED")
    finally:
        scene.camera=old_camera
        if cam is not None: bpy.data.objects.remove(cam,do_unlink=True)
        if data is not None: bpy.data.cameras.remove(data)
        for obj in soup:
            mesh=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.meshes.remove(mesh)
        if transparent is not None: bpy.data.materials.remove(transparent)
        for obj,value in hidden.items(): obj.hide_render=value
        bpy.context.view_layer.update()
