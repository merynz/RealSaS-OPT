#!/usr/bin/env python3
"""Blender-side original-source glTF beauty/alpha renderer, 1024 native pixels.

Invoked: blender --background --factory-startup --python this.py -- config.json
It does NOT silently equate imported Blender vertex/pose identity to the
indexed numeric NPZ; such cross-representation parity needs a later court.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import zipfile

import bpy
from mathutils import Matrix, Vector


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix('.json.partial');t.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');os.replace(t,path)


def safe_extract(path,dest):
    with zipfile.ZipFile(path) as z:
        infos=z.infolist()
        if len(infos)>40000 or sum(x.file_size for x in infos)>8*1024**3:
            raise ValueError('SOURCE_ZIP_OVERSIZE')
        for info in infos:
            p=PurePosixPath(info.filename.replace('\\','/'))
            if p.is_absolute() or '..' in p.parts or not p.parts or info.file_size>3*1024**3:
                raise ValueError('SOURCE_ZIP_UNSAFE_PATH')
            # Forbid UNIX symlinks inside archive.
            if (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('SOURCE_ZIP_SYMLINK')
        z.extractall(dest)
    candidates=list(dest.rglob('scene.gltf'))
    if not candidates:
        candidates=list(dest.rglob('*.gltf'))+list(dest.rglob('*.glb'))
    if len(candidates)!=1:
        raise ValueError('SOURCE_GLTF_SCENE_AMBIGUOUS:'+str(len(candidates)))
    return candidates[0]


def render(config):
    archive=Path(config['archive'])
    if digest(archive)!=config['expected_sha256']:
        raise ValueError('SOURCE_ZIP_SHA256_MISMATCH')
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    resolution=int(config['resolution'])
    cams=config['cams']
    with tempfile.TemporaryDirectory(prefix='busted_native_gltf_') as tmp:
        scene_file=safe_extract(archive,Path(tmp))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(scene_file))
        scene=bpy.context.scene
        scene.render.engine='CYCLES'
        scene.cycles.samples=16
        scene.render.resolution_x=resolution
        scene.render.resolution_y=resolution
        scene.render.resolution_percentage=100
        scene.render.film_transparent=True
        scene.render.image_settings.file_format='PNG'
        scene.render.image_settings.color_mode='RGBA'
        scene.render.image_settings.color_depth='8'
        scene.view_settings.view_transform='Standard'
        scene.view_settings.look='Medium High Contrast'
        try:scene.view_settings.view_settings='Default'
        except Exception:pass
        world=bpy.data.worlds.new('SourceNativeTruthWorld')
        scene.world=world
        world.use_nodes=True
        bg=world.node_tree.nodes.get('Background')
        if bg: bg.inputs['Color'].default_value=(0.8,0.8,0.8,1);bg.inputs['Strength'].default_value=0.65
        lamp_data=bpy.data.lights.new('TeacherKey','AREA')
        lamp=bpy.data.objects.new('TeacherKey',lamp_data)
        scene.collection.objects.link(lamp)
        lamp_data.energy=1600.0;lamp_data.shape='DISK';lamp_data.size=6.0
        lamp.location=(4,-5,8)
        lamp.rotation_euler=(Vector((0,0,0))-lamp.location).to_track_quat('-Z','Y').to_euler()
        cam_data=bpy.data.cameras.new('BUSTED_VirtualSource1024')
        cam_obj=bpy.data.objects.new('BUSTED_VirtualSource1024',cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera=cam_obj
        cam_data.type='ORTHO'
        records=[]
        for c in cams:
            if c.get('name') not in ('front','right','back','left','top','threequarter'):continue
            f=Vector(c['forward']);u=Vector(c['up']);r=Vector(c['right'])
            if abs(f.dot(r))>1e-4 or abs(f.dot(u))>1e-4 or abs(r.dot(u))>1e-4:
                raise ValueError('SOURCE_CAMERA_FRAME_NOT_ORTHONORMAL')
            M=Matrix(((r.x,u.x,-f.x),(r.y,u.y,-f.y),(r.z,u.z,-f.z)))
            cam_obj.rotation_euler=M.to_quaternion().to_euler()
            cam_obj.location=Vector(c['eye'])
            cam_data.ortho_scale=float(c['ortho_scale'])
            scene.render.filepath=str(output/(str(c['name'])+'.png'))
            bpy.ops.render.render(write_still=True)
            records.append({'view':c['name'],'image':str(c['name'])+'.png',
                            'width':resolution,'height':resolution,
                            'sha256':digest(scene.render.filepath),'camera':c,
                            'source_authored_camera':False})
        report={'schema':'BUSTED.First328NativeBeautyRender.v1',
                'archive_sha256':config['expected_sha256'],
                'blender_version':bpy.app.version_string,
                'source_geometry_parity':'NOT_PROVEN_NUMERIC_NPZ_VS_BLENDER_IMPORT',
                'rendered_pose':'IMPORTED_SCENE_INITIAL_CURRENT_POSE_NOT_PROVEN_NATIVE_REST',
                'camera_authority':'EXISTING_V7_VIRTUAL_SOURCE_CAM_REPROJECTED_AT_1024',
                'RGB_ALPHA_IS_FROM_NATIVE_MATERIALS':True,
                'renders':records}
        write(output/'RENDER_RECEIPT.json',report)
    return report


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if len(args)!=1:raise SystemExit('USAGE: blender --background --python script.py -- config.json')
    render(json.loads(Path(args[0]).read_text('utf-8')))
