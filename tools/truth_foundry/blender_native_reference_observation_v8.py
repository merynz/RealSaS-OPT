"""R15E raw glTF address adapter for the existing F05 Blender renderer.

No new pose, native mesh, teacher or admission. Only the explicitly supported
base-color parameter domain. Geometry and source-normal observation are
different policies; neither is an independent qualification.
"""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import numpy as np

from .native_reference_observation_v8 import (
    SOURCE_VERTEX, _need, _array_pin, material_specs_v8,
    native_reference_observation_identity_v8, observation_view_faces_v8,
    observation_policy_sha256_v8, embedded_glb_observation_images_v1,
)


def source_observation_renderer_pin_v8():
    here = Path(__file__).resolve().parent
    files = (Path(__file__), here / "native_reference_observation_v8.py",
        here / "blender_native_reference_render_v1.py",
        here / "native_reference_render_plan_v1.py",
        here.parent / "observation" / "blender_controlled_8view_v2.py")
    return observation_policy_sha256_v8({p.name: sha256(p.read_bytes()).hexdigest() for p in files})


def _read(path, pin, remaining):
    _need(remaining > 0, "SOURCE_BYTE_BUDGET")
    with Path(path).open("rb") as file:
        data = file.read(remaining + 1)
    _need(len(data) <= remaining and sha256(data).hexdigest() == pin, "SOURCE_BYTE_DRIFT")
    return data


def _resource(uri):
    p = PurePosixPath(uri)
    _need(type(uri) is str and uri and not p.is_absolute() and ".." not in p.parts
        and not any(c in uri for c in (":", "\\", "?", "#", "%")), "RESOURCE_URI_HOLD")
    return p


def _material_graph(spec, image, *, normal):
    import bpy
    m = bpy.data.materials.new("BUSTED_ReferenceObservation")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    def node(kind):
        return t.nodes.new(kind)
    def link(a, b):
        t.links.new(a, b)
    def scalar_mul(a, b):
        n = node("ShaderNodeMath"); n.operation = "MULTIPLY"
        for i, v in enumerate((a, b)):
            if isinstance(v, (float, int)): n.inputs[i].default_value = v
            else: link(v, n.inputs[i])
        return n.outputs[0]
    def vector_mul(a, b):
        n = node("ShaderNodeVectorMath"); n.operation = "MULTIPLY"
        for i, v in enumerate((a, b)):
            if isinstance(v, (tuple, list)): n.inputs[i].default_value = v[:3]
            else: link(v, n.inputs[i])
        return n.outputs[0]
    try:
        out = node("ShaderNodeOutputMaterial")
        em = node("ShaderNodeEmission")
        tr = node("ShaderNodeBsdfTransparent")
        mix = node("ShaderNodeMixShader")
        factor = spec["factor"]
        vc = node("ShaderNodeVertexColor"); vc.layer_name = "BUSTED_SourceColor"
        rgb = vector_mul(vc.outputs["Color"], factor)
        alpha = scalar_mul(vc.outputs["Alpha"], factor[3])
        if image is not None:
            tex = node("ShaderNodeTexImage"); tex.image = image
            tex.interpolation = "Linear"; tex.extension = "REPEAT"
            uv = node("ShaderNodeUVMap"); uv.uv_map = "UVMap"
            link(uv.outputs["UV"], tex.inputs["Vector"])
            rgb = vector_mul(rgb, tex.outputs["Color"])
            alpha = scalar_mul(alpha, tex.outputs["Alpha"])
        if spec["alpha_mode"] == "OPAQUE":
            mix.inputs[0].default_value = 1.
        elif spec["alpha_mode"] == "MASK":
            lt = node("ShaderNodeMath"); lt.operation = "LESS_THAN"
            lt.inputs[1].default_value = spec["alpha_cutoff"]
            link(alpha, lt.inputs[0])
            inv = node("ShaderNodeMath"); inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.; link(lt.outputs[0], inv.inputs[1])
            link(inv.outputs[0], mix.inputs[0])
        else:
            link(alpha, mix.inputs[0])
        if normal:
            nv = node("ShaderNodeVertexColor"); nv.layer_name = "BUSTED_ObservationNormal"
            dec = node("ShaderNodeVectorMath"); dec.operation = "MULTIPLY_ADD"
            dec.inputs[1].default_value = (2., 2., 2.)
            dec.inputs[2].default_value = (-1., -1., -1.)
            link(nv.outputs["Color"], dec.inputs[0])
            unit = node("ShaderNodeVectorMath"); unit.operation = "NORMALIZE"
            link(dec.outputs["Vector"], unit.inputs[0])
            enc = node("ShaderNodeVectorMath"); enc.operation = "MULTIPLY_ADD"
            enc.inputs[1].default_value = (.5, .5, .5)
            enc.inputs[2].default_value = (.5, .5, .5)
            link(unit.outputs["Vector"], enc.inputs[0]); rgb = enc.outputs["Vector"]
        link(rgb, em.inputs["Color"])
        link(tr.outputs[0], mix.inputs[1]); link(em.outputs[0], mix.inputs[2])
        link(mix.outputs[0], out.inputs["Surface"])
        return m
    except Exception:
        bpy.data.materials.remove(m)
        raise


class SourceObservationAdapterV8:
    def __init__(self, plan, arrays, observation):
        identity = plan["base"]["observation_identity"]
        _need(type(observation) is dict and set(observation) == {
            "source", "vertex_color", "reference_vertex_normals"}, "INPUT_FIELDS")
        self.arrays = arrays
        self.identity = identity
        self.color = np.asarray(observation["vertex_color"])
        self.normals = observation["reference_vertex_normals"]
        expected = native_reference_observation_identity_v8(arrays=arrays,
            source_asset_sha256=plan["base"]["source_asset_sha256"], dependencies=identity["dependencies"],
            vertex_color=self.color, normal_kind=identity["normal_kind"],
            reference_vertex_normals=self.normals,
            source_address_evidence_sha256=identity["source_address_evidence_sha256"],
            normal_transport_evidence_sha256=identity["normal_transport_evidence_sha256"],
            rgb_policy=identity["rgb_policy"],material_workflow_sha256=identity.get("material_workflow_sha256"))
        _need(identity == expected, "INPUT_BINDING_DRIFT")
        _need(plan["base"]["renderer_sha256"] == source_observation_renderer_pin_v8(), "RENDERER_CODE_DRIFT")
        self.source = Path(observation["source"]).resolve(strict=True)
        _need(self.source.suffix.lower() in (".gltf", ".glb"), "GLTF_FORMAT_HOLD")
        self.temp = None
        self.images = {}
        self.base_materials = []
        self.normal_materials = []
        self.obj = None

    def prepare(self, scene):
        import bpy
        # Reopen actual immutable source bytes; external glTF or single-BIN
        # GLB embedded images are transported without re-encoding.
        remaining = 512 * 1024**2
        raw = _read(self.source, self.identity["source_asset_sha256"], remaining)
        remaining -= len(raw)
        embedded = None
        if self.source.suffix.lower() == ".glb":
            _need(not self.identity["dependencies"], "EMBEDDED_GLB_DEPENDENCY_HOLD")
            doc, embedded = embedded_glb_observation_images_v1(raw)
        else:
            doc = json.loads(raw)
        specs = material_specs_v8(doc,rgb_policy=self.identity["rgb_policy"],
            material_workflow_sha256=self.identity.get("material_workflow_sha256"))
        refs = {r["uri"] for r in (*doc.get("buffers", []), *doc.get("images", []))
            if r.get("uri") is not None and not r["uri"].startswith("data:")}
        _need(refs == (set(self.identity["dependencies"]) if embedded is None else set(embedded)), "DEPENDENCY_SET_DRIFT")
        needed = {m["uri"] for m in specs if m["uri"] is not None}
        has_color = any("COLOR_0" in p.get("attributes", {})
            for mesh in doc.get("meshes", []) for p in mesh.get("primitives", []))
        _need(has_color or np.all(self.color == 1), "FOREIGN_VERTEX_COLOR")
        self.temp = TemporaryDirectory(prefix="busted-f05-observation-")
        for uri in sorted(refs):
            rel = _resource(uri)
            if embedded is None:
                path = (self.source.parent / rel).resolve(strict=True)
                _need(path.is_relative_to(self.source.parent), "RESOURCE_ESCAPE")
                data = _read(path, self.identity["dependencies"][uri], remaining)
            else:
                data = embedded[uri]
                _need(len(data) <= remaining, "SOURCE_BYTE_BUDGET")
            remaining -= len(data)
            if uri in needed:
                out = Path(self.temp.name) / rel
                out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(data)
                image = bpy.data.images.load(str(out), check_existing=False)
                self.images[uri] = image
                image.colorspace_settings.name = "sRGB"
                image.alpha_mode = "STRAIGHT"
        self.double_sided = np.array([m["double_sided"] for m in specs], dtype=bool)
        for spec in specs:
            image = self.images.get(spec["uri"])
            _need(spec["uri"] is None or image is not None, "MISSING_IMAGE")
            self.base_materials.append(_material_graph(spec, image, normal=False))
            self.normal_materials.append(_material_graph(spec, image, normal=True))
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 1.
        scene.cycles.samples = 256
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = False
        scene.cycles.transparent_max_bounces = 64

    def build_view(self, selected, camera):
        import bpy
        _need(self.obj is None, "UNCLOSED_VIEW")
        ids, gn = observation_view_faces_v8(self.arrays, selected, camera, self.double_sided)
        x = np.asarray(self.arrays["reference_vertices_source_world"])
        f = np.asarray(self.arrays["faces"])
        loops = f[ids].reshape(-1)
        mesh = bpy.data.meshes.new("BUSTED_ReferenceSourceAddress")
        try:
            mesh.from_pydata(x.tolist(), [], f[ids].tolist())
            mesh.update()
            _need(len(mesh.vertices) == len(x) and len(mesh.polygons) == len(ids)
                and np.array_equal(np.array([l.vertex_index for l in mesh.loops]), loops),
                "BLENDER_FACE_ADDRESS_DRIFT")
            for m in self.base_materials: mesh.materials.append(m)
            mesh.polygons.foreach_set("material_index",
                np.asarray(self.arrays["face_material_privileged"][ids], np.int32))
            uv = self.arrays["triangle_uv"][ids].reshape(-1, 2).copy()
            uv[:, 1] = 1. - uv[:, 1]
            mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
            ca = mesh.color_attributes.new(name="BUSTED_SourceColor", type="FLOAT_COLOR", domain="CORNER")
            ca.data.foreach_set("color", self.color[loops].astype(np.float32).ravel())
            b = np.stack((camera["right"], camera["up"], -np.asarray(camera["forward"])))
            n = (np.asarray(self.normals)[loops] if self.identity["normal_kind"] == SOURCE_VERTEX
                 else np.repeat(gn, 3, axis=0))
            encoded = np.column_stack((np.clip(.5 + .5*(n @ b.T), 0., 1.), np.ones(len(n))))
            na = mesh.color_attributes.new(name="BUSTED_ObservationNormal", type="FLOAT_COLOR", domain="CORNER")
            na.data.foreach_set("color", encoded.astype(np.float32).ravel())
            self.obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.scene.collection.objects.link(self.obj)
            return dict(render_face_count=int(len(ids)), render_face_ids_sha256=_array_pin(ids),
                native_selected_face_count=int(len(selected)))
        except Exception:
            if self.obj is not None: self.close_view()
            else: bpy.data.meshes.remove(mesh)
            raise

    def verify_projection(self, scene, camera, row):
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Vector
        x = np.asarray(self.arrays["reference_vertices_source_world"])
        points = x[np.linspace(0, len(x)-1, min(len(x), 17), dtype=np.int64)]
        b = np.stack((row["right"], row["up"], -np.asarray(row["forward"])))
        q = (points - np.asarray(row["origin"])) @ b.T
        expected = q[:, :2] / np.array([row["ortho_width"], row["ortho_height"]]) + .5
        actual = np.array([tuple(world_to_camera_view(scene, camera, Vector(v)))[:2] for v in points])
        error = float(np.max(abs(actual-expected)))
        _need(np.isfinite(error) and error <= 2e-5, "CAMERA_PROJECTION_DRIFT")
        return error

    def use_normal(self, scene):
        for i, mat in enumerate(self.normal_materials): self.obj.data.materials[i] = mat
        scene.view_settings.view_transform = "Raw"

    def close_view(self):
        import bpy
        if self.obj is not None:
            mesh = self.obj.data
            bpy.data.objects.remove(self.obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
            self.obj = None

    def close(self):
        import bpy
        self.close_view()
        for material in self.base_materials + self.normal_materials:
            bpy.data.materials.remove(material)
        for image in self.images.values():
            bpy.data.images.remove(image)
        if self.temp is not None:
            self.temp.cleanup()
