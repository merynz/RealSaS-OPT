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



def _normal_material_copy(material):
    """Camera-space geometric normal emission, preserving explicit alpha graph.

    Deliberately restricted to a single directly connected Principled surface.
    Other shader graphs cannot be approximated by dropping material opacity.
    The produced pass is a geometric flat-normal candidate, not a normal-map
    or smooth-shading equivalence claim.
    """
    if not material.use_nodes:
        raise ValueError("FACTORY_NORMAL_MATERIAL_GRAPH_REQUIRED")
    copied=material.copy()
    try:
        tree=copied.node_tree
        outputs=[n for n in tree.nodes if n.type=="OUTPUT_MATERIAL" and n.is_active_output]
        bsdfs=[n for n in tree.nodes if n.type=="BSDF_PRINCIPLED"]
        if (len(outputs)!=1 or len(bsdfs)!=1 or len(outputs[0].inputs["Surface"].links)!=1
                or outputs[0].inputs["Surface"].links[0].from_node!=bsdfs[0]
                or outputs[0].inputs["Volume"].is_linked or outputs[0].inputs["Displacement"].is_linked):
            raise ValueError("FACTORY_NORMAL_UNSUPPORTED_MATERIAL_GRAPH")
        bsdf=bsdfs[0];alpha=bsdf.inputs["Alpha"]
        geom=tree.nodes.new("ShaderNodeNewGeometry")
        convert=tree.nodes.new("ShaderNodeVectorTransform")
        convert.vector_type="NORMAL";convert.convert_from="WORLD";convert.convert_to="CAMERA"
        tree.links.new(geom.outputs["True Normal"],convert.inputs["Vector"])
        scale=tree.nodes.new("ShaderNodeVectorMath");scale.operation="SCALE"
        scale.inputs["Scale"].default_value=.5
        tree.links.new(convert.outputs["Vector"],scale.inputs[0])
        offset=tree.nodes.new("ShaderNodeVectorMath");offset.operation="ADD"
        offset.inputs[1].default_value=(.5,.5,.5)
        tree.links.new(scale.outputs["Vector"],offset.inputs[0])
        emission=tree.nodes.new("ShaderNodeEmission")
        tree.links.new(offset.outputs["Vector"],emission.inputs["Color"])
        transparent=tree.nodes.new("ShaderNodeBsdfTransparent")
        mix=tree.nodes.new("ShaderNodeMixShader")
        if getattr(material,"blend_method",None)=="OPAQUE":
            mix.inputs[0].default_value=1.
        elif alpha.is_linked:
            tree.links.new(alpha.links[0].from_socket,mix.inputs[0])
        else:
            mix.inputs[0].default_value=float(alpha.default_value)
        tree.links.new(transparent.outputs[0],mix.inputs[1])
        tree.links.new(emission.outputs[0],mix.inputs[2])
        tree.links.new(mix.outputs[0],outputs[0].inputs["Surface"])
        return copied
    except Exception:
        bpy.data.materials.remove(copied)
        raise


def _render_normal_candidate(scene,soup,mapping,output,index):
    # Replace only selected soup material slots, never native source materials.
    saved={};copies={};old=scene.view_settings.view_transform
    try:
        for mesh,_,material_index,_ in mapping.values():
            key=(mesh,material_index)
            if key in saved:continue
            material=mesh.materials[material_index];saved[key]=material
            if material not in copies:copies[material]=_normal_material_copy(material)
            mesh.materials[material_index]=copies[material]
        # Linear encoding: avoid Standard/sRGB transform on vector channels.
        scene.view_settings.view_transform="Raw"
        path=output/f"N{index}.png"
        scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
        return dict(file=path.name,sha256=sha256(path.read_bytes()).hexdigest())
    finally:
        for (mesh,index),material in saved.items():mesh.materials[index]=material
        for material in copies.values():bpy.data.materials.remove(material)
        scene.view_settings.view_transform=old

def render_native_reference_rgba_candidate_v1(*, plan, arrays, level, owners, output,
        render_geometry_normals=False, source_observation=None):
    if type(render_geometry_normals) is not bool:
        raise ValueError("FACTORY_REFERENCE_NORMAL_POLICY")
    plan=verify_reference_render_plan_v1(plan,arrays)
    return _render_reference_views(plan=plan,arrays=arrays,level=level,owners=owners,
        output=output,render_geometry_normals=render_geometry_normals,cameras=plan["base"]["cameras"],
        source_observation=source_observation)


def render_native_supplemental_rgba_candidate_v8(*,plan,arrays,level,supplemental,
        visible_face_rows,estimated_bytes,max_bytes,min_random_area_gain,owners,output,
        render_geometry_normals=True, source_observation=None):
    """Use the existing material renderer, with a distinct extra-view receipt."""
    from .native_reference_render_plan_v1 import select_supplemental_views_v8
    if type(render_geometry_normals) is not bool:
        raise ValueError("FACTORY_REFERENCE_NORMAL_POLICY")
    selection=select_supplemental_views_v8(supplemental=supplemental,plan=plan,
        arrays=arrays,level=level,visible_face_rows=visible_face_rows,
        estimated_bytes=estimated_bytes,max_bytes=max_bytes,min_random_area_gain=min_random_area_gain)
    by_name={c["view"]:c for c in supplemental["identity"]["cameras"]}
    receipt=_render_reference_views(plan=plan,arrays=arrays,level=level,owners=owners,
        output=output,render_geometry_normals=render_geometry_normals,
        cameras=[by_name[n] for n in selection["selected_views"]],source_observation=source_observation)
    receipt.update(schema="BUSTED.NativeSupplementalRGBACandidate.v8",
        supplemental_plan_sha256=supplemental["plan_sha256"],selection=selection)
    actual=sum((Path(output)/r["file"]).stat().st_size
        for k in ("views","normal_views") for r in receipt[k])
    if actual>max_bytes:
        raise ValueError("FACTORY_SUPPLEMENTAL_ACTUAL_BYTE_BUDGET_HOLD")
    receipt["actual_png_bytes"]=actual
    return receipt


def _render_reference_views(*,plan,arrays,level,owners,output,render_geometry_normals,cameras,
        source_observation=None):
    payload,selected=reference_soup_inputs_v1(plan,arrays,level)
    source_mode="observation_identity" in plan["base"]
    if source_mode!=(source_observation is not None) or (source_mode and render_geometry_normals):
        raise ValueError("FACTORY_REFERENCE_OBSERVATION_POLICY_REQUIRED")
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
    soup=();cam=None;data=None;transparent=None;adapter=None
    try:
        for o in owners: o.hide_render=True
        if source_mode:
            from .blender_native_reference_observation_v8 import SourceObservationAdapterV8
            adapter=SourceObservationAdapterV8(plan,arrays,source_observation)
            adapter.prepare(scene)
        else:
            transparent=_transparent_material()
            soup,mapping=_build_triangle_soup(payload,owners,transparent,selected_face_ids=selected)
            if set(mapping)!=set(selected):
                raise ValueError("FACTORY_REFERENCE_RENDER_FACE_COVERAGE")
        data=bpy.data.cameras.new("BUSTED_NativeReferenceCamera")
        data.type="ORTHO";data.sensor_fit="HORIZONTAL"
        cam=bpy.data.objects.new(data.name,data)
        scene.collection.objects.link(cam);scene.camera=cam
        rows=[];normal_rows=[]
        for i,c in enumerate(cameras):
            r,u,d,o=(c[k] for k in ("right","up","forward","origin"))
            # Explicit quaternion avoids the Euler chart singularity when a
            # source-up side view lies almost exactly on a cardinal axis.
            # This does not change the requested camera basis or tolerance.
            if source_mode:
                cam.rotation_mode="QUATERNION"
                cam.location=o
                cam.rotation_quaternion=Matrix(tuple((r[j],u[j],-d[j]) for j in range(3))).to_quaternion()
                cam.scale=(1.,1.,1.)
            else:
                cam.matrix_world=Matrix(tuple((r[j],u[j],-d[j],o[j]) for j in range(3))+((0.,0.,0.,1.),))
            data.ortho_scale=c["ortho_width"]
            data.clip_start=c["clip_start"];data.clip_end=c["clip_end"]
            bpy.context.view_layer.update()
            view_fields={}
            if adapter is not None:
                view_fields=adapter.build_view(selected,c)
                bpy.context.view_layer.update()
                view_fields["camera_projection_max_error"]=adapter.verify_projection(scene,cam,c)
                scene.cycles.seed=100+i
                view_fields.update(pixel_filter_type=scene.cycles.pixel_filter_type,
                    filter_width=float(scene.cycles.filter_width),samples=int(scene.cycles.samples),seed=int(scene.cycles.seed))
                scene.view_settings.view_transform="Standard"
            path=output/f"V{i}.png"
            scene.render.filepath=str(path)
            bpy.ops.render.render(write_still=True)
            rows.append(dict(view=c["view"],file=path.name,sha256=sha256(path.read_bytes()).hexdigest(),**view_fields))
            if adapter is not None:
                adapter.use_normal(scene)
                path=output/f"N{i}.png";scene.render.filepath=str(path)
                bpy.ops.render.render(write_still=True)
                normal_rows.append(dict(view=c["view"],file=path.name,sha256=sha256(path.read_bytes()).hexdigest(),**view_fields))
                adapter.close_view();scene.view_settings.view_transform="Standard"
            elif render_geometry_normals:
                normal_rows.append(dict(view=c["view"],**_render_normal_candidate(scene,soup,mapping,output,i)))
        receipt=dict(schema="BUSTED.NativeReferenceRGBACandidate.v1",
            base_sha256=plan["base_sha256"],recipe_sha256=plan["jobs"][level]["recipe_sha256"],
            selected_faces_sha256=plan["jobs"][level]["selected_faces_sha256"],views=rows,
            teacher_admission=False,normal_depth_semantic_owner_status=(
                "FLAT_GEOMETRIC_NORMAL_RENDER_CANDIDATE_ONLY" if render_geometry_normals else "NOT_MEASURED"),
            normal_views=normal_rows,normal_policy=(
                "CAMERA_X_RIGHT_Y_UP_Z_TOWARD_CAMERA_GEOMETRY_TRUE_NORMAL_LINEAR_RGB_V1"
                if render_geometry_normals else None))
        if adapter is not None:
            identity=plan["base"]["observation_identity"]
            receipt.update(observation_policy_sha256=plan["base"]["appearance_policy_sha256"],
                rgb_policy=identity["rgb_policy"],normal_policy=identity["normal_policy"],
                normal_depth_semantic_owner_status="SOURCE_OBSERVATION_RENDER_CANDIDATE_ONLY",
                source_address_independently_qualified=False,normal_transport_independently_qualified=False,
                source_transmittance_qualified=False,source_scope_changed=False,
                render_filter=dict(type=scene.cycles.pixel_filter_type,width=float(scene.cycles.filter_width),
                    samples=int(scene.cycles.samples),adaptive_sampling=bool(scene.cycles.use_adaptive_sampling),
                    denoising=bool(scene.cycles.use_denoising),transparent_max_bounces=int(scene.cycles.transparent_max_bounces)))
        return receipt
    finally:
        if adapter is not None:
            adapter.close();scene.view_settings.view_transform="Standard"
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
