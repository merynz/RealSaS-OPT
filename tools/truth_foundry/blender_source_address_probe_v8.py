"""Executed only inside Blender. No imported rest coordinates used as source IDs."""
import bpy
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
arrays, objects, graphs = {}, [], []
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
        objects.append(dict(name=o.name,key=k,vertices=len(pos),faces=len(f1)))
    finally: ev.to_mesh_clear()
if not objects: raise ValueError('EMPTY_ACTOR')
np.savez_compressed(dest/'ADDRESS_EVIDENCE.npz',**arrays)
(dest/'ADDRESS_REPORT.json').write_text(json.dumps(dict(blender_version=bpy.app.version_string,tagged=tagged,objects=objects,graph=graphs,helper_names=sorted(helpers),teacher_admission=False),indent=2))
