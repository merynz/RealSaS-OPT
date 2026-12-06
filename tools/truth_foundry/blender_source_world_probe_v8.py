"""Independent Blender empty-object forest evaluation, not glTF importer bone frames."""
import bpy, json, sys
from pathlib import Path
from mathutils import Matrix, Quaternion, Vector
import numpy as np

src,dest=map(Path,sys.argv[sys.argv.index('--')+1:]);dest.mkdir(parents=True,exist_ok=True)
if bpy.app.version[:3]!=(4,0,2):raise RuntimeError('BLENDER_VERSION_HOLD:'+bpy.app.version_string)
bpy.ops.wm.read_factory_settings(use_empty=True)
doc=json.loads(src.read_text());nodes=doc['nodes'];n=len(nodes)
objs=[];local=[];parents=np.full(n,-1,dtype=np.int64)
for j,node in enumerate(nodes):
    for child in node.get('children',[]):
        if type(child) is not int or not 0<=child<n or parents[child]!=-1:raise ValueError('PARENT_DOMAIN')
        parents[child]=j
    if 'matrix' in node:
        if set(node)&{'translation','rotation','scale'}:raise ValueError('AMBIGUOUS_TRS')
        m=Matrix(np.asarray(node['matrix'],dtype=np.float64).reshape(4,4).T.tolist())
    else:
        x,y,z,w=node.get('rotation',[0,0,0,1]);q=Quaternion((w,x,y,z));q.normalize()
        m=Matrix.LocRotScale(Vector(node.get('translation',[0,0,0])),q,Vector(node.get('scale',[1,1,1])))
    o=bpy.data.objects.new('BUSTED_NODE_%08d'%j,None);bpy.context.scene.collection.objects.link(o)
    o['busted_source_node_id']=j;objs.append(o);local.append(m)
# The launcher independently validates the input forest before calling Blender.
for j,o in enumerate(objs):
    if parents[j]!=-1:o.parent=objs[int(parents[j])]
    o.matrix_parent_inverse=Matrix.Identity(4);o.matrix_basis=local[j]
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
ids=[];pp=[];world=[];basis=[];input_local=[]
for o in bpy.context.scene.objects:
    ev=o.evaluated_get(deps);j=int(ev['busted_source_node_id']);ids.append(j)
    pp.append(-1 if ev.parent is None else int(ev.parent['busted_source_node_id']))
    world.append(np.asarray(ev.matrix_world,dtype=np.float64));basis.append(np.asarray(ev.matrix_basis,dtype=np.float64));input_local.append(np.asarray(local[j],dtype=np.float64))
np.savez_compressed(dest/'WORLD_EVIDENCE.npz',node_ids=np.array(ids,dtype=np.int64),parent_ids=np.array(pp,dtype=np.int64),world=np.stack(world),local=np.stack(basis),input_local=np.stack(input_local))
(dest/'WORLD_REPORT.json').write_text(json.dumps(dict(blender_version=bpy.app.version_string,nodes=len(ids),evaluator='BLENDER_EMPTY_OBJECT_FOREST_RAW_GLTF_BASIS',importer_bone_frame_join=False,teacher_admission=False),indent=2))
