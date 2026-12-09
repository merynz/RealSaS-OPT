"""Executed only inside Blender. No imported rest coordinates used as source IDs."""
import bpy
import hashlib
import json
import sys
import numpy as np
from pathlib import Path

ATTR = '_BUSTED_SOURCE_ROW'
path, dest, tagged = sys.argv[sys.argv.index('--')+1:]
tagged = tagged == 'TAGGED'
dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
if bpy.app.version[:3] != (4,0,2):
    raise RuntimeError('BLENDER_VERSION_HOLD: '+bpy.app.version_string)
bpy.ops.import_scene.gltf(filepath=path, merge_vertices=False)
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
helpers = {b.custom_shape.name for o in bpy.data.objects if o.type=='ARMATURE' for b in o.pose.bones if b.custom_shape}
arrays, objects, graphs, material_graphs = {}, [], [], {}
def graph(mat):
    p=dict(blend_method=mat.blend_method, alpha_threshold=float(mat.alpha_threshold), direct_base_color_image_sha256=None)
    if not mat.use_nodes or mat.node_tree is None: return p
    nodes=mat.node_tree.nodes; links=mat.node_tree.links
    p["nodes"]=[dict(name=x.name,type=x.type) for x in nodes]
    p["links"]=[dict(source=l.from_node.name,source_socket=l.from_socket.name,target=l.to_node.name,target_socket=l.to_socket.name) for l in links]
    b=[x for x in nodes if x.type=="BSDF_PRINCIPLED"]
    if len(b)!=1:return p
    for field in ("Base Color","Alpha"):
        socket=b[0].inputs.get(field)
        if socket is None:continue
        p[field+"_links"]=[dict(node=l.from_node.name,socket=l.from_socket.name) for l in socket.links]
        if field=="Base Color" and len(socket.links)==1:
            tex=socket.links[0].from_node
            if tex.type=="TEX_IMAGE" and tex.image is not None and socket.links[0].from_socket.name=="Color":
                im=tex.image;p["base_image_name"]=im.name;p["base_image_colorspace"]=im.colorspace_settings.name
                p["base_image_interpolation"]=tex.interpolation;p["base_image_extension"]=tex.extension
                p["base_vector_links"]=[dict(node=l.from_node.name,type=l.from_node.type,socket=l.from_socket.name,uv_map=getattr(l.from_node,"uv_map",None)) for l in tex.inputs["Vector"].links]
                if im.packed_file: data=bytes(im.packed_file.data)
                else:
                    path=Path(bpy.path.abspath(im.filepath));data=path.read_bytes() if path.is_file() else None
                if data is not None:p["direct_base_color_image_sha256"]=hashlib.sha256(data).hexdigest()
    return p
def xyz(mesh):
    a = np.empty(len(mesh.vertices)*3, dtype=np.float32); mesh.vertices.foreach_get('co',a); return a.reshape(-1,3)
def faces(mesh):
    mesh.calc_loop_triangles(); a=np.empty(len(mesh.loop_triangles)*3,dtype=np.int32); mesh.loop_triangles.foreach_get('vertices',a); return a.reshape(-1,3).astype(np.int64)
def row(mesh):
    a=mesh.attributes.get(ATTR)
    if a is None or a.domain!='POINT' or a.data_type!='FLOAT' or len(a.data)!=len(mesh.vertices):
        raise ValueError('EXPLICIT_SOURCE_ROW_ATTRIBUTE_MISSING_OR_DOMAIN')
    v=np.empty(len(a.data),dtype=np.float32); a.data.foreach_get('value',v); return v
for o in sorted(bpy.context.scene.objects, key=lambda o:o.name):
    g=dict(name=o.name,type=o.type,parent=o.parent.name if o.parent else None,world=[list(r) for r in o.matrix_world])
    if o.type=='ARMATURE':
        g['bones']=[dict(name=b.name,parent=b.parent.name if b.parent else None,rest=[list(r) for r in b.bone.matrix_local],pose=[list(r) for r in b.matrix]) for b in o.pose.bones]
    graphs.append(g)
    if o.type!='MESH' or o.name in helpers: continue
    k=f'o{len(objects):04d}'; ev=o.evaluated_get(deps); mesh=ev.to_mesh(preserve_all_data_layers=True,depsgraph=deps)
    try:
        f0,f1=faces(o.data),faces(mesh)
        if len(o.data.vertices)!=len(mesh.vertices) or not np.array_equal(f0,f1): raise ValueError('EVALUATED_TOPOLOGY_HOLD')
        m=np.asarray(ev.matrix_world,dtype=np.float64); pos=xyz(mesh).astype(np.float64)@m[:3,:3].T+m[:3,3]
        arrays[k+'_faces']=f1; arrays[k+'_xyz']=pos
        if tagged:
            a,b=row(o.data),row(mesh)
            if not np.array_equal(a,b): raise ValueError('EVALUATED_ROW_DRIFT')
            arrays[k+'_rows']=b
        if not len(mesh.uv_layers): raise ValueError('UV_LAYER_MISSING_HOLD')
        layer=mesh.uv_layers[0]; loop_uv=np.empty(len(mesh.loops)*2,dtype=np.float32);layer.data.foreach_get('uv',loop_uv)
        loops=np.empty(len(mesh.loop_triangles)*3,dtype=np.int32);mesh.loop_triangles.foreach_get('loops',loops)
        arrays[k+'_triangle_uv']=loop_uv.reshape(-1,2)[loops.reshape(-1,3)]
        arrays[k+'_triangle_material_slot']=np.array([tri.material_index for tri in mesh.loop_triangles],dtype=np.int64)
        names=[]
        for mat in mesh.materials:
            if mat is None:raise ValueError('EMPTY_MATERIAL_SLOT_HOLD')
            names.append(mat.name)
            if mat.name not in material_graphs:material_graphs[mat.name]=graph(mat)
        objects.append(dict(name=o.name,key=k,vertices=len(pos),faces=len(f1),material_names=names,uv_layer_index=0,uv_layer_name=layer.name,uv_layers=[x.name for x in mesh.uv_layers]))
    finally: ev.to_mesh_clear()
if not objects: raise ValueError('EMPTY_ACTOR')
np.savez_compressed(dest/'ADDRESS_EVIDENCE.npz',**arrays)
(dest/'ADDRESS_REPORT.json').write_text(json.dumps(dict(blender_version=bpy.app.version_string,tagged=tagged,objects=objects,graph=graphs,materials=material_graphs,helper_names=sorted(helpers),teacher_admission=False),indent=2))
