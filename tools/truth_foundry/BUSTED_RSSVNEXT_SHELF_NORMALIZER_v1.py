#!/usr/bin/env python3
"""BUSTED RSS.vNext source-native scene normalization, WITHOUT minting teacher truth.

Read-only GLB / VRM 0/1 source inspection; optional compact diagnostic point preview.
Preserves exact native index addresses. No source geometry or rig mutation.
Python 3.10+, numpy and Pillow required only for preview; baseline needs stdlib.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import traceback

SCHEMA = 'BUSTED.RSSvNext.SourceShelfInspection.v1_1'
SOURCE_FRAME = {'up': '+Y', 'gltf_handedness': 'right', 'unit': 'meter_if_source_conformant'}
# Canonical coordinate convention BUSTED source-foundry: +Z vertical, +Y nominal forward.
# These are *proposals* based on VRM spec and require orientation QA before teacher admission.
CFRAME_VRM0 = [[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]
CFRAME_VRM1 = [[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]]
STATES = {'NATIVE_PRESENT', 'DERIVABLE_AFTER_COMPUTE', 'REQUIRES_REVIEW',
          'UNOBSERVED', 'NOT_APPLICABLE', 'SOURCE_MISSING', 'INVALID_SOURCE'}

# Key, domain, owner, meaning. Native evidence != training labels. No synthetic teacher claims.
SHELVES = [
('SRC.asset_identity','SOURCE','INTAKE','Stable model, character, version and source digest'),
('SRC.source_bytes','SOURCE','INTAKE','Actual source file opened, integrity and binary container'),
('SRC.source_rights','SOURCE','INTAKE','Specific version rights, NoAI, third-party and license evidence'),
('SRC.alias_family','SOURCE','INTAKE','Deduplicated character identity vs variants, packs and components'),
('SRC.source_lineage','SOURCE','INTAKE','Original path, file type and processing provenance'),
('SCN.scenes_roots','SCENE','IRIS','All source scenes, roots and default scene'),
('SCN.graph_parent_child','SCENE','IRIS','Exact native node index / parent / children'),
('SCN.active_visibility','SCENE','IRIS','Source visibility flags and conditional visibility'),
('SCN.instances_ownership','SCENE','IRIS','Mesh-node, primitive, skin and material ownership'),
('SCN.world_transform_recipe','SCENE','IRIS','TRS/matrix hierarchy reconstructible without flattening'),
('CRD.source_axis_unit','COORD','IRIS_TESSA','Source coordinate convention and unit provenance'),
('CRD.canonical_basis','COORD','IRIS_TESSA','Canonical +Z-up transform, non-destructive'),
('CRD.forward_anatomical','COORD','IRIS_TESSA','Forward evidence and morphology confirmation'),
('CRD.root_pivot_origin','COORD','IRIS_TESSA','Root, hips, feet and origin choices'),
('CRD.rest_pose','COORD','AXIS','Rest pose at authored node transforms'),
('CRD.bind_pose','COORD','AXIS_MIRA','Bind inverse matrices and source indexing'),
('CRD.camera_calibration','COORD','GRAPHICS','Original camera transforms and view calibration'),
('CMP.native_components','COMPONENT','IRIS_TESSA','Mesh nodes and primitive addressable units'),
('CMP.semantic_taxonomy','COMPONENT','IRIS_SLR','Verified body, cloth, hair, prop, wing and tail roles'),
('CMP.structural_separability','COMPONENT','IRIS_SLR','Physical/geometric separability without name-only labels'),
('CMP.layer_depth_order','COMPONENT','IRIS_SLR','Independent visible layering and directed occlusion'),
('CMP.component_geometry_map','COMPONENT','TESSA','Component-to-face/vertex native indices'),
('CMP.attachment_ownership','COMPONENT','MECHANICS','Garment/socket owner and directed relation'),
('CMP.semantic_surface_region','COMPONENT','IRIS_SLR','True per-face source semantic labels, not per-bone names'),
('GEO.native_indexed_positions','GEOMETRY','TESSA','Position vertex buffer and exact source accessor'),
('GEO.native_triangle_faces','GEOMETRY','TESSA','Triangle primitive + index buffer references'),
('GEO.uv_attribute_sets','GEOMETRY','GRAPHICS','TEXCOORD sets, original vertex correspondence'),
('GEO.normals_tangents','GEOMETRY','TESSA','Normal/tangent source attributes'),
('GEO.topology_connectedness','GEOMETRY','TESSA','Actual welded connectivity, not node count'),
('GEO.boundary_nonmanifold','GEOMETRY','TESSA','Boundary and non-manifold surface evidence'),
('GEO.watertight_sdf_sign','GEOMETRY','IRIS','Qualified oriented closed solid only'),
('GEO.udf_surface_queries','GEOMETRY','IRIS','Source indexed surface for unsigned distance'),
('GEO.topology_motion_quality','GEOMETRY','TESSA','Pose-conditioned quality and motion-preference evidence'),
('GEO.source_to_mstar','GEOMETRY','TESSA','Exact original face/barycentric to M* mapping'),
('GRF.material_instances','GRAPHICS','GRAPHICS','Material assignment per native primitive'),
('GRF.texture_images','GRAPHICS','GRAPHICS','Texture and image payload addresses'),
('GRF.uv_sampler_bindings','GRAPHICS','GRAPHICS','UV set, sampler, texture and material bindings'),
('GRF.alpha_mode_rgba','GRAPHICS','GRAPHICS','Opaque, mask, blend modes and alpha source'),
('GRF.vrm_mtoon_material_properties','GRAPHICS','GRAPHICS','VRM0 authored MToon, render queue and shader parameters'),
('GRF.render_state','GRAPHICS','GRAPHICS','Double-sided, blending, alpha cutoff and renderer state'),
('GRF.morph_expressions','GRAPHICS','GRAPHICS','Blendshape groups, targets, expressions'),
('GRF.first_hit_ray_barycentric','GRAPHICS','GRAPHICS','Indexed face hit, distance and barycentric later'),
('GRF.first_hit_rgb_alpha','GRAPHICS','GRAPHICS','Source-authored appearance, full shader and alpha parity later'),
('GRF.multiview_cameras','GRAPHICS','GRAPHICS','2-view input, 6/8 canonical construction plan'),
('GRF.motion_visibility','GRAPHICS','GRAPHICS','Pose-driven opacity, layering and occlusion later'),
('RIG.native_skeleton','RIG','AXIS','Native skin joint index/hierarchy'),
('RIG.humanoid_template','RIG','AXIS','VRM humanoid mapping & anatomical assessment'),
('RIG.auxiliary_chains','RIG','AXIS','Hair, cloth, wing, tail, garment chain ownership'),
('RIG.joint_frames_rest','RIG','AXIS','Native joint rest frames and parent transforms'),
('RIG.joint_limits','RIG','AXIS','Authored joint DOF/limits, absent != unrestricted truth'),
('RIG.kinematic_constraints','RIG','AXIS_MECHANICS','Authored look-at, node constraints, IK'),
('RIG.chain_to_bone','RIG','AXIS_MIRA','TailorRig chain/auxiliary semantics to bone IDs'),
('SKN.vertex_joint_weights','SKIN','MIRA','Actual JOINTS_0/WEIGHTS_0 and extra sets'),
('SKN.inverse_bind_matrices','SKIN','MIRA','Source inverse bind matrices accessor'),
('SKN.skin_mesh_face_binding','SKIN','MIRA','Source skin ownership and mesh primitive mapping'),
('SKN.posed_deformation','SKIN','MIRA','Independent source posed geometry vs skin, only with poses'),
('SKN.weight_codec_fsq','SKIN','MIRA','Later source-compatible FSQ-codes, not authored'),
('SKN.skin_bone_bleeding','SKIN','MIRA','Chain-aware contamination needs measured validation'),
('MOT.native_clip_channels','MOTION','AXIS','Animation samplers/channels/path/target IDs'),
('MOT.native_clip_timeline','MOTION','AXIS','Times/accessor/interpolation in original source'),
('MOT.clip_boundary_continuity','MOTION','AXIS','First/last pose and velocity loop validation'),
('MOT.clip_rest_bind_compat','MOTION','AXIS','Pose vs canonical skeleton and skin acceptance'),
('MOT.source_pose_samples','MOTION','AXIS_MIRA','Native sampled posed vertices/joint matrices'),
('MOT.retarget_clip_library','MOTION','AXIS','External motion library identity and mapping later'),
('MOT.contact_dynamics','MOTION','MECHANICS','Ground/hand/weapon contact from verified motion'),
('MEC.sockets_directed_attachment','MECHANICS','MECHANICS','Source socket/parent constraint and holding evidence'),
('MEC.attachment_face_anchor','MECHANICS','MECHANICS','Face+barycentric native stable anchor'),
('MEC.spring_bone','MECHANICS','MECHANICS','Authored VRM spring group and source bone indices'),
('MEC.collider_shapes','MECHANICS','MECHANICS','Native source collider groups/radii and owners'),
('MEC.physics_material_mass','MECHANICS','MECHANICS','Source mass/friction/rigidbody parameters'),
('MEC.ik_controllers','MECHANICS','MECHANICS','Named IK program and target hierarchy'),
('MEC.xpbd_constraints','MECHANICS','MECHANICS','Verified XPBD constraints only, never invented'),
('MEC.attachment_interventions','MECHANICS','MECHANICS','Source contact and intervention pairing'),
('SUP.source_query_ids','SUPERVISION','ALL','Original indexed source references and full lineage'),
('SUP.domain_masks','SUPERVISION','ALL','Per-task qualification mask; UNKNOWN never positive'),
('SUP.teacher_abi_binding','SUPERVISION','ALL','M* reindex, AXIS order, camera, source SHA parity'),
('SUP.teacher_admission','SUPERVISION','ALL','Independent verification required; do not mint here'),
]
SHELF_BY_ID = {x[0]:x for x in SHELVES}

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def parse_glb(path):
    b=Path(path).read_bytes()
    if len(b)<20 or b[:4]!=b'glTF':raise ValueError('NOT_GLB_MAGIC')
    version,total=struct.unpack_from('<II',b,4)
    if version!=2 or total!=len(b):raise ValueError('GLB_HEADER_VERSION_OR_LENGTH')
    at=12; chunks=[]
    while at+8<=len(b):
        ln,kind=struct.unpack_from('<I4s',b,at);at+=8
        if ln%4 or at+ln>len(b):raise ValueError('INVALID_GLB_CHUNK_LENGTH')
        chunks.append((kind, at, ln));at+=ln
    if at!=len(b) or not chunks or chunks[0][0]!=b'JSON':raise ValueError('GLB_CHUNK_CONTRACT')
    doc=json.loads(b[chunks[0][1]:chunks[0][1]+chunks[0][2]])
    binary=next(((a,ln) for kind,a,ln in chunks if kind==b'BIN\x00'),None)
    return doc, b, binary

def jptr(*path):
    def token(t):return str(t).replace('~','~0').replace('/','~1')
    return '/'+'/'.join(token(x) for x in path)

def shelf(status, pointers=(), note='', authority='SOURCE_NATIVE', ready=False):
    assert status in STATES,status
    return {'status':status,'source_pointers':list(pointers),'note':note,'authority':authority,
            'teacher_qualified':bool(ready)}

def norm_name(value):
    return re.sub(r'[^a-z0-9]+','_',str(value).strip().lower()).strip('_')[:90]

def native_frame(fmt):
    if fmt=='VRM0':return CFRAME_VRM0, 'VRM0_GLTF_NEG_Z_FORWARD__ANATOMY_QA_REQUIRED'
    if fmt=='VRM1':return CFRAME_VRM1, 'VRM1_GLTF_POS_Z_FORWARD__ANATOMY_QA_REQUIRED'
    return None, 'UNKNOWN_SOURCE_FORWARD__MANUAL_QA_REQUIRED'

def get_vrm_fields(doc):
    ex=doc.get('extensions',{})
    if 'VRMC_vrm' in ex:
        vrm=ex['VRMC_vrm'];return ('VRM1',vrm.get('humanoid',{}).get('humanBones',{}),
            vrm.get('expressions',{}),doc.get('extensions',{}).get('VRMC_springBone',{}),
            vrm.get('lookAt',{}),doc.get('extensions',{}).get('VRMC_node_constraint',{}))
    if 'VRM' in ex:
        vrm=ex['VRM'];return ('VRM0',vrm.get('humanoid',{}).get('humanBones',[]),
            vrm.get('blendShapeMaster',{}),vrm.get('secondaryAnimation',{}),
            vrm.get('firstPerson',{}),{})
    return ('GLTF2',{}, {}, {}, {}, {})

def valid_ref(idx,arr):return isinstance(idx,int) and not isinstance(idx,bool) and 0<=idx<len(arr)

def component_role_candidates(name):
    """Search only review candidate tags, NEVER training semantic truth."""
    pats={
      'hair':r'(?i)(hair|bang|pony|fringe|髪|ヘア)',
      'garment':r'(?i)(cloth|dress|skirt|coat|cape|shirt|jacket|hood|shoe|wear|uniform|服|スカート|ワンピ)',
      'weapon':r'(?i)(sword|blade|bow|gun|shield|staff|weapon|刀|剣|武器)',
      'wing':r'(?i)(wing|feather|羽|翼)',
      'tail':r'(?i)(tail|しっぽ|尻尾)',
      'accessory':r'(?i)(accessory|glasses|hat|horn|earring|ring|belt|飾り|メガネ|帽子)',
      'body':r'(?i)(body|skin|face|head|arm|leg|torso|体|顔|頭)'}
    return [k for k,pat in pats.items() if re.search(pat,name)]

def validate_accessor(doc,blob,binary,i,problems):
    a=doc['accessors'][i]; out={'id':f'accessor:{i}','count':a.get('count'),
       'type':a.get('type'),'component_type':a.get('componentType'),
       'normalized':bool(a.get('normalized',False)),'byte_offset':a.get('byteOffset',0),
       'buffer_view':a.get('bufferView'), 'sparse':bool(a.get('sparse')),
       'min':a.get('min'),'max':a.get('max')}
    comp_bytes={5120:1,5121:1,5122:2,5123:2,5125:4,5126:4}
    shape={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT2':4,'MAT3':9,'MAT4':16}
    c=a.get('componentType');t=a.get('type'); count=a.get('count',0)
    if c not in comp_bytes or t not in shape or not isinstance(count,int) or count<0:
        problems.append(f'ACCESSOR_DESCRIPTOR_BAD:{i}');return out
    vi=a.get('bufferView')
    if vi is None:
        if not a.get('sparse'):problems.append(f'ACCESSOR_NO_STORAGE:{i}')
        return out
    views=doc.get('bufferViews',[])
    if not valid_ref(vi,views):problems.append(f'ACCESSOR_VIEW_BAD:{i}');return out
    v=views[vi];step=comp_bytes[c]*shape[t];stride=v.get('byteStride',step)
    start=v.get('byteOffset',0)+a.get('byteOffset',0)
    end=start+(count-1)*stride+step if count else start
    if stride<step or end>v.get('byteOffset',0)+v.get('byteLength',0):
        problems.append(f'ACCESSOR_RANGE_BAD:{i}')
    buf=v.get('buffer',0)
    if not valid_ref(buf,doc.get('buffers',[])):
        problems.append(f'ACCESSOR_BUFFER_BAD:{i}')
    elif buf==0 and binary and end>binary[1]:
        problems.append(f'ACCESSOR_BIN_OVERRUN:{i}')
    return out

def inspect(path, model_id=None, original=None, expected_sha=None, expected_rights=None):
    path=Path(path)
    digest=sha256_file(path)
    doc,blob,binary=parse_glb(path)
    nodes=doc.get('nodes',[]);meshes=doc.get('meshes',[]);skins=doc.get('skins',[])
    mats=doc.get('materials',[]);images=doc.get('images',[]);tex=doc.get('textures',[])
    views=doc.get('bufferViews',[]);accessors=doc.get('accessors',[])
    animations=doc.get('animations',[])
    fmt,human,expressions,secondary,lookat,nodeconst=get_vrm_fields(doc)
    problems=[]
    if expected_sha and digest.lower()!=expected_sha.lower():problems.append('SOURCE_SHA_MISMATCH')
    if not binary:problems.append('NO_EMBEDDED_BIN')
    for i in range(len(accessors)):validate_accessor(doc,blob,binary,i,problems)
    parents={}
    for i,n in enumerate(nodes):
        if 'matrix' in n and any(k in n for k in ['translation','rotation','scale']):problems.append(f'NODE_BOTH_MATRIX_TRS:{i}')
        for c in n.get('children',[]):
            if not valid_ref(c,nodes):problems.append(f'NODE_CHILD_BAD:{i}:{c}');continue
            if c in parents:problems.append(f'NODE_MULTI_PARENT:{c}')
            parents[c]=i
    for i in range(len(nodes)):
        seen=set();n=i
        while n in parents:
            if n in seen:problems.append(f'GRAPH_CYCLE:{i}');break
            seen.add(n);n=parents[n]
    node_rows=[]
    for i,n in enumerate(nodes):
        ni={'source_id':f'node:{i}','source_pointer':jptr('nodes',i),
           'name':n.get('name',f'node_{i}'),'parent':f'node:{parents[i]}' if i in parents else None,
           'children':[f'node:{x}' for x in n.get('children',[])],
           'mesh':f'mesh:{n["mesh"]}' if isinstance(n.get('mesh'),int) else None,
           'skin':f'skin:{n["skin"]}' if isinstance(n.get('skin'),int) else None,
           'source_transform':{k:n[k] for k in ('matrix','translation','rotation','scale') if k in n},
           'name_role_review_candidates':component_role_candidates(n.get('name','')),
           'explicit_visibility_flag':n.get('extensions',{}).get('KHR_node_visibility'),
           'extensions':list(n.get('extensions',{}))}
        for k,arr in [('mesh',meshes),('skin',skins)]:
            if k in n and not valid_ref(n[k],arr):problems.append(f'NODE_{k.upper()}_BAD:{i}')
        node_rows.append(ni)
    comp=[];tri_count=0;attr_sets=set();has_skin_attr=False;has_indices=False;has_geometry=False
    for mi,m in enumerate(meshes):
        for pi,p in enumerate(m.get('primitives',[])):
            attrs=p.get('attributes',{});mode=p.get('mode',4)
            owners=[f'node:{i}' for i,n in enumerate(nodes) if n.get('mesh')==mi]
            cid=f'mesh:{mi}/primitive:{pi}'
            if 'POSITION' in attrs:has_geometry=True
            if any(k.startswith('JOINTS_') for k in attrs) and any(k.startswith('WEIGHTS_') for k in attrs):has_skin_attr=True
            if 'indices' in p:has_indices=True
            if mode==4 and 'POSITION' in attrs:
                count=(accessors[p['indices']].get('count',0) if valid_ref(p.get('indices'),accessors) else accessors[attrs['POSITION']].get('count',0) if valid_ref(attrs['POSITION'],accessors) else 0)
                tri_count+=count//3
            for k,v in attrs.items():
                attr_sets.add(k)
                if not valid_ref(v,accessors):problems.append(f'PRIMITIVE_ATTRIBUTE_INVALID:{mi}:{pi}:{k}')
            if 'indices' in p and not valid_ref(p['indices'],accessors):problems.append(f'PRIMITIVE_INDEX_BAD:{mi}:{pi}')
            material_index=p.get('material')
            if material_index is not None and not valid_ref(material_index,mats):problems.append(f'PRIMITIVE_MATERIAL_BAD:{mi}:{pi}')
            comp.append({'source_id':cid,'mesh_name':m.get('name',f'mesh_{mi}'),
                'primitive_pointer':jptr('meshes',mi,'primitives',pi),
                'owner_node_ids':owners,'skin_ids':[f'skin:{nodes[int(q[5:])].get("skin")}' for q in owners if isinstance(nodes[int(q[5:])].get('skin'),int)],
                'material_id':f'material:{material_index}' if material_index is not None else None,
                'native_triangle_mode':mode,'index_accessor':f'accessor:{p["indices"]}' if 'indices' in p else None,
                'attribute_accessors':{k:f'accessor:{v}' for k,v in attrs.items()},
                'morph_target_accessor_sets':[{k:f'accessor:{v}' for k,v in target.items()} for target in p.get('targets',[])],
                'role_review_candidates':component_role_candidates(m.get('name','')),
                'semantic_verified':False,'surface_separability_verified':False})
    skel=[]
    for si,s in enumerate(skins):
        joints=s.get('joints',[])
        for j in joints:
            if not valid_ref(j,nodes):problems.append(f'SKIN_JOINT_INVALID:{si}:{j}')
        ibm=s.get('inverseBindMatrices')
        if ibm is not None and not valid_ref(ibm,accessors):problems.append(f'SKIN_IBM_INVALID:{si}')
        if valid_ref(ibm,accessors) and accessors[ibm].get('count')!=len(joints):problems.append(f'SKIN_IBM_COUNT_MISMATCH:{si}')
        skel.append({'id':f'skin:{si}','source_pointer':jptr('skins',si),
             'name':s.get('name'),'joints':[f'node:{i}' for i in joints],
             'joint_native_names':[nodes[i].get('name',f'node_{i}') if valid_ref(i,nodes) else 'INVALID' for i in joints],
             'skeleton_root':f'node:{s["skeleton"]}' if isinstance(s.get('skeleton'),int) else None,
             'inverse_bind_matrices_accessor':f'accessor:{ibm}' if ibm is not None else None})
    if fmt=='VRM0':
        hb=[{'bone':x.get('bone'),'node':f'node:{x.get("node")}',
             'source_pointer':jptr('extensions','VRM','humanoid','humanBones',i),
             'native_properties':x} for i,x in enumerate(human)]
    elif fmt=='VRM1':
        hb=[{'bone':k,'node':f'node:{v.get("node")}',
             'source_pointer':jptr('extensions','VRMC_vrm','humanoid','humanBones',k),
             'native_properties':v} for k,v in human.items()]
    else:hb=[]
    for x in hb:
        v=int(x['node'].split(':')[-1]) if x['node'].split(':')[-1].isdigit() else -1
        if not valid_ref(v,nodes):problems.append(f'HUMANOID_BONE_BAD:{x["bone"]}')
    human_keys={x['bone'] for x in hb}
    essential={'hips','spine','head','leftUpperArm','rightUpperArm','leftLowerArm','rightLowerArm','leftUpperLeg','rightUpperLeg','leftLowerLeg','rightLowerLeg'}
    missing_essential=sorted(essential-human_keys)
    anim=[]
    for ai,a in enumerate(animations):
        channels=[]
        for ci,c in enumerate(a.get('channels',[])):
            samp=c.get('sampler');target=c.get('target',{})
            if not valid_ref(samp,a.get('samplers',[])):problems.append(f'ANIMATION_SAMPLER_INVALID:{ai}:{ci}');continue
            z=a['samplers'][samp];inp=z.get('input');out=z.get('output')
            if not valid_ref(inp,accessors) or not valid_ref(out,accessors):problems.append(f'ANIMATION_ACCESSOR_INVALID:{ai}:{ci}')
            channels.append({'source_pointer':jptr('animations',ai,'channels',ci),
                'target_node':f'node:{target["node"]}' if 'node' in target else None,
                'path':target.get('path'),'interpolation':z.get('interpolation','LINEAR'),
                'time_accessor':f'accessor:{inp}' if inp is not None else None,
                'value_accessor':f'accessor:{out}' if out is not None else None,
                'authored_time_min_max':accessors[inp].get('min'), 'authored_time_max':accessors[inp].get('max')}) if valid_ref(inp,accessors) else None
        anim.append({'source_id':f'animation:{ai}','name':a.get('name',f'animation_{ai}'),
                     'source_pointer':jptr('animations',ai),'channels':channels})
    material_rows=[]
    for i,m in enumerate(mats):
        slots=[]
        for path_segments,obj in [(['pbrMetallicRoughness','baseColorTexture'],m.get('pbrMetallicRoughness',{}).get('baseColorTexture')),
             (['pbrMetallicRoughness','metallicRoughnessTexture'],m.get('pbrMetallicRoughness',{}).get('metallicRoughnessTexture')),
             (['normalTexture'],m.get('normalTexture')),
             (['occlusionTexture'],m.get('occlusionTexture')),
             (['emissiveTexture'],m.get('emissiveTexture'))]:
            if obj:
                slots.append({'source_pointer':jptr('materials',i,*path_segments), 'texture':f'texture:{obj.get("index")}',
                        'texcoord':obj.get('texCoord',0),'texture_transform':obj.get('extensions',{}).get('KHR_texture_transform')})
        material_rows.append({'id':f'material:{i}','name':m.get('name'),
            'pointer':jptr('materials',i),'alpha_mode':m.get('alphaMode','OPAQUE'),
            'alpha_cutoff':m.get('alphaCutoff',0.5),'double_sided':m.get('doubleSided',False),
            'pbr':m.get('pbrMetallicRoughness',{}),'extensions':list(m.get('extensions',{})),'texture_slots':slots})
    map_cand=[]
    for i,t in enumerate(tex):
        map_cand.append({'id':f'texture:{i}', 'pointer':jptr('textures',i),
            'source_image':f'image:{t["source"]}' if 'source' in t else None,
            'sampler':f'sampler:{t["sampler"]}' if 'sampler' in t else None})
    image_rows=[{'id':f'image:{i}', 'pointer':jptr('images',i),
        'name':im.get('name'), 'mime_type':im.get('mimeType'),'buffer_view':im.get('bufferView'),
        'uri':im.get('uri')} for i,im in enumerate(images)]
    # VRM0 secondaryAnimation has authored spring/collider groups. Not equivalent to XPBD truth.
    spr=secondary.get('boneGroups',secondary.get('springs',[])) if isinstance(secondary,dict) else []
    col=secondary.get('colliderGroups',secondary.get('colliders',[])) if isinstance(secondary,dict) else []
    scn=doc.get('scenes',[])
    scene_rows=[{'id':f'scene:{i}','name':s.get('name'),'root_node_ids':[f'node:{n}' for n in s.get('nodes',[])],
         'pointer':jptr('scenes',i)} for i,s in enumerate(scn)]
    transform,orient_note=native_frame(fmt)
    hard_bad=bool(problems)
    sp={key:shelf('UNOBSERVED',note='No source-native proof; never train on this shelf') for key,_,_,_ in SHELVES}
    def mark(key,status,paths=(),note=''):
        sp[key]=shelf(status,paths,note)
    mark('SRC.asset_identity','NATIVE_PRESENT', ['/source_identity'], 'Model ID and source digest bound')
    mark('SRC.source_bytes','INVALID_SOURCE' if hard_bad else 'NATIVE_PRESENT',['/source/sha256','/source/glb_version'], 'Original binary opened and parsed')
    mark('SRC.source_rights','REQUIRES_REVIEW' if not expected_rights else 'REQUIRES_REVIEW', ['/rights'], 'External rights evidence must be separately verified per source version')
    mark('SRC.alias_family','REQUIRES_REVIEW',['/source_identity'], 'Same character/pack may have multiple model versions')
    mark('SRC.source_lineage','NATIVE_PRESENT',['/source/original_file'], 'Original file path preserved')
    mark('SCN.scenes_roots','NATIVE_PRESENT' if scn else 'UNOBSERVED',['/native/scenes'] if scn else [])
    mark('SCN.graph_parent_child','NATIVE_PRESENT' if nodes else 'UNOBSERVED',['/native/nodes'] if nodes else [])
    mark('SCN.active_visibility','REQUIRES_REVIEW',['/native/nodes'], 'glTF base format has no global authoring visibility state; extensions may')
    mark('SCN.instances_ownership','NATIVE_PRESENT' if comp else 'UNOBSERVED',['/native/components'] if comp else [])
    mark('SCN.world_transform_recipe','DERIVABLE_AFTER_COMPUTE',['/native/nodes'], 'Preserve TRS/matrix; compose only in source replayer')
    mark('CRD.source_axis_unit','NATIVE_PRESENT',['/source_frame'], 'VRM/glTF conventions; authored metric scale subject to QA')
    mark('CRD.canonical_basis','REQUIRES_REVIEW',['/canonicalization'],orient_note)
    mark('CRD.forward_anatomical','REQUIRES_REVIEW',['/canonicalization','/native/humanoid_bones'],'Confirm front via source silhouette and bone topology')
    mark('CRD.root_pivot_origin','REQUIRES_REVIEW',['/native/scenes','/native/humanoid_bones'],'Do not silently center/scale to pelvis')
    mark('CRD.rest_pose','NATIVE_PRESENT' if nodes else 'UNOBSERVED',['/native/nodes'] if nodes else [])
    mark('CRD.bind_pose','NATIVE_PRESENT' if any(x['inverse_bind_matrices_accessor'] for x in skel) else 'REQUIRES_REVIEW',['/native/skins'])
    mark('CRD.camera_calibration','NATIVE_PRESENT' if doc.get('cameras') else 'UNOBSERVED',['/native/cameras'] if doc.get('cameras') else [])
    mark('CMP.native_components','NATIVE_PRESENT' if comp else 'UNOBSERVED',['/native/components'])
    mark('CMP.semantic_taxonomy','REQUIRES_REVIEW',['/native/components'], 'Name role candidates cannot label faces for SLR')
    mark('CMP.structural_separability','DERIVABLE_AFTER_COMPUTE' if comp else 'UNOBSERVED',['/native/components'],'Need source-indexed connectivity/penetration analysis; separate object != separable surface')
    mark('CMP.layer_depth_order','DERIVABLE_AFTER_COMPUTE' if comp else 'UNOBSERVED',['/native/components'],'Requires camera-conditioned depth/visibility receipt')
    mark('CMP.component_geometry_map','NATIVE_PRESENT' if comp else 'UNOBSERVED',['/native/components'],'Primitive-to-accessor mapping native; not validated connected components')
    mark('CMP.attachment_ownership','REQUIRES_REVIEW',['/native/nodes','/native/skins'],'Parent hierarchy is not automatically physical attachment')
    mark('CMP.semantic_surface_region','REQUIRES_REVIEW',['/native/materials','/native/components'], 'Material groups alone do not verify body/cloth role')
    mark('GEO.native_indexed_positions','NATIVE_PRESENT' if has_geometry else 'UNOBSERVED',['/native/components'])
    mark('GEO.native_triangle_faces','NATIVE_PRESENT' if tri_count else 'REQUIRES_REVIEW',['/native/components'], 'Triangle mode/indices referenced, do not triangulate here')
    mark('GEO.uv_attribute_sets','NATIVE_PRESENT' if any(x.startswith('TEXCOORD_') for x in attr_sets) else 'UNOBSERVED',['/native/components'])
    mark('GEO.normals_tangents','NATIVE_PRESENT' if ('NORMAL' in attr_sets or 'TANGENT' in attr_sets) else 'UNOBSERVED',['/native/components'])
    for k in ('GEO.topology_connectedness','GEO.boundary_nonmanifold','GEO.udf_surface_queries'):
        mark(k,'DERIVABLE_AFTER_COMPUTE' if tri_count else 'UNOBSERVED',['/native/components'], 'No computation in shelf normalization')
    mark('GEO.watertight_sdf_sign','REQUIRES_REVIEW',['/native/components'], 'Never mark signed SDF qualified before watertight/orientation/solid test')
    mark('GEO.topology_motion_quality','DERIVABLE_AFTER_COMPUTE' if animations else 'REQUIRES_REVIEW',['/native/animations'], 'Independent pose/intervention needed')
    mark('GEO.source_to_mstar','REQUIRES_REVIEW',['/native/components'], 'Original face index preserved; M* not built here')
    mark('GRF.material_instances','NATIVE_PRESENT' if mats else 'UNOBSERVED',['/native/materials'])
    mark('GRF.texture_images','NATIVE_PRESENT' if images else 'UNOBSERVED',['/native/images','/native/textures'])
    mark('GRF.uv_sampler_bindings','NATIVE_PRESENT' if tex else 'UNOBSERVED',['/native/materials','/native/textures'])
    mark('GRF.alpha_mode_rgba','NATIVE_PRESENT' if mats else 'UNOBSERVED',['/native/materials'],'Alpha mode authored; source pixel alpha parity not proved')
    mark('GRF.vrm_mtoon_material_properties','NATIVE_PRESENT' if doc.get('extensions',{}).get('VRM',{}).get('materialProperties') else 'UNOBSERVED',['/native/vrm_material_properties'])
    mark('GRF.render_state','NATIVE_PRESENT' if mats else 'UNOBSERVED',['/native/materials','/native/vrm_material_properties'])
    mark('GRF.morph_expressions','NATIVE_PRESENT' if expressions else 'UNOBSERVED',['/native/expressions'])
    mark('GRF.first_hit_ray_barycentric','DERIVABLE_AFTER_COMPUTE' if tri_count else 'UNOBSERVED',['/native/components'],'Exact native face+UV addresses available; ray hit not computed')
    mark('GRF.first_hit_rgb_alpha','DERIVABLE_AFTER_COMPUTE' if mats and tri_count else 'REQUIRES_REVIEW',['/native/materials','/native/textures'],'Source shading and transparency parity must be measured')
    mark('GRF.multiview_cameras','DERIVABLE_AFTER_COMPUTE' if comp else 'UNOBSERVED',['/canonicalization'],'No external/generated views claimed as source observations')
    mark('GRF.motion_visibility','DERIVABLE_AFTER_COMPUTE' if animations else 'REQUIRES_REVIEW',['/native/animations','/native/materials'])
    mark('RIG.native_skeleton','NATIVE_PRESENT' if skel else 'UNOBSERVED',['/native/skins','/native/nodes'])
    mark('RIG.humanoid_template','NATIVE_PRESENT' if hb else 'REQUIRES_REVIEW',['/native/humanoid_bones'], 'Authored humanoid map is a source claim; anatomy still needs QA')
    mark('RIG.auxiliary_chains','REQUIRES_REVIEW',['/native/nodes','/native/springs'], 'Extra native bone names and chain links; role verification pending')
    mark('RIG.joint_frames_rest','NATIVE_PRESENT' if skel else 'UNOBSERVED',['/native/nodes','/native/skins'])
    mark('RIG.joint_limits','NATIVE_PRESENT' if fmt=='VRM0' and any('limit' in str(x).lower() for x in human) else 'UNOBSERVED',['/native/humanoid_bones'] if hb else [])
    mark('RIG.kinematic_constraints','NATIVE_PRESENT' if nodeconst or (fmt=='VRM1' and lookat) else 'REQUIRES_REVIEW' if lookat else 'UNOBSERVED',['/native/lookat','/native/node_constraints'], 'VRM0 firstPerson look-at is not evidence of full IK')
    mark('RIG.chain_to_bone','DERIVABLE_AFTER_COMPUTE' if skel else 'UNOBSERVED',['/native/skins','/native/springs'], 'Actual TailorRig semantic chain assignment later')
    mark('SKN.vertex_joint_weights','NATIVE_PRESENT' if has_skin_attr else 'UNOBSERVED',['/native/components'])
    mark('SKN.inverse_bind_matrices','NATIVE_PRESENT' if any(s['inverse_bind_matrices_accessor'] for s in skel) else 'UNOBSERVED',['/native/skins'])
    mark('SKN.skin_mesh_face_binding','NATIVE_PRESENT' if has_skin_attr and skel else 'REQUIRES_REVIEW',['/native/components','/native/skins'])
    mark('SKN.posed_deformation','DERIVABLE_AFTER_COMPUTE' if animations and has_skin_attr else 'REQUIRES_REVIEW',['/native/animations','/native/skins'], 'Rest skin alone not independent deformation teacher')
    mark('SKN.weight_codec_fsq','DERIVABLE_AFTER_COMPUTE' if has_skin_attr else 'UNOBSERVED',['/native/components'], 'FSQ targets need canonical AXIS joint order')
    mark('SKN.skin_bone_bleeding','DERIVABLE_AFTER_COMPUTE' if has_skin_attr else 'UNOBSERVED',['/native/components'], 'Not inferable from weight existence')
    mark('MOT.native_clip_channels','NATIVE_PRESENT' if anim else 'UNOBSERVED',['/native/animations'] if anim else [])
    mark('MOT.native_clip_timeline','NATIVE_PRESENT' if anim else 'UNOBSERVED',['/native/animations'] if anim else [])
    for k in ('MOT.clip_boundary_continuity','MOT.clip_rest_bind_compat','MOT.source_pose_samples','MOT.contact_dynamics'):
        mark(k,'DERIVABLE_AFTER_COMPUTE' if anim else 'UNOBSERVED',['/native/animations'] if anim else [],'No source clip means no clip teacher')
    mark('MOT.retarget_clip_library','REQUIRES_REVIEW',['/native/humanoid_bones'], 'External library mapping is not source native')
    mark('MEC.sockets_directed_attachment','REQUIRES_REVIEW',['/native/nodes'], 'Node parenting can suggest owner, not socket/contact by itself')
    mark('MEC.attachment_face_anchor','DERIVABLE_AFTER_COMPUTE' if tri_count else 'UNOBSERVED',['/native/components'], 'Actual held/holder semantics missing unless intervention')
    mark('MEC.spring_bone','NATIVE_PRESENT' if spr else 'UNOBSERVED',['/native/springs'])
    mark('MEC.collider_shapes','NATIVE_PRESENT' if col else 'UNOBSERVED',['/native/colliders'])
    mark('MEC.physics_material_mass','UNOBSERVED',[], 'VRM springs do not provide full rigidbody mass/friction teacher')
    mark('MEC.ik_controllers','UNOBSERVED',[], 'Humanoid bone hierarchy not an IK program')
    mark('MEC.xpbd_constraints','UNOBSERVED',[], 'Cannot claim verified XPBD constraints from spring metadata')
    mark('MEC.attachment_interventions','REQUIRES_REVIEW',['/native/nodes'], 'Source contact and intervened motion unobserved')
    mark('SUP.source_query_ids','NATIVE_PRESENT',['/source/sha256','/native/accessors','/native/components'], 'Native address stable under sidecar; never silently remesh')
    mark('SUP.domain_masks','REQUIRES_REVIEW',['/shelves'], 'Per-task gates must be produced by independent truth workers')
    mark('SUP.teacher_abi_binding','REQUIRES_REVIEW',['/native/humanoid_bones','/native/components'], 'No source→M*/AXIS proof yet')
    mark('SUP.teacher_admission','UNOBSERVED',[], 'Requires separate audit; this normalizer NEVER admits training teacher')
    if hard_bad:
        for k in sp:sp[k]['teacher_qualified']=False
    norm={
        'schema':SCHEMA,
        'source_identity':{'provider':'VROID' if fmt.startswith('VRM') else 'GLTF','model_id':str(model_id or path.stem),
           'asset_key':f'vroid:{model_id or path.stem}' if fmt.startswith('VRM') else f'glb:{model_id or path.stem}',
           'character_id':(original or {}).get('character_id'), 'version_id':(original or {}).get('version_id'),
           'model_url':(original or {}).get('model_url')},
        'source':{'original_file':str(path),'sha256':digest,'expected_sha256':expected_sha,
            'source_sha_match':expected_sha is None or digest.lower()==expected_sha.lower(),
            'byte_size':len(blob),'glb_version':2,'vrm_format':fmt, 'extensions':list(doc.get('extensions',{})),
            'extensions_required':doc.get('extensionsRequired',[]), 'generator':doc.get('asset',{}).get('generator')},
        'rights':{'incoming_evidence':expected_rights or {},'training_use_verified':False,
            'noai_restriction_verified':None,'third_party_rights_verified':None},
        'source_frame':SOURCE_FRAME,
        'canonicalization':{'canonical_up':'+Z','nominal_canonical_forward':'+Y','candidate_source_to_canonical':transform,
            'basis_reason':orient_note,'direction_verified_by_render':False,'scale_verified':False,
            'geometry_rewritten':False,'native_vertex_indices_preserved':True,'native_skin_indices_preserved':True},
        'native':{'scenes':scene_rows,'default_scene':doc.get('scene'),'nodes':node_rows,
            'components':comp,'accessors':[validate_accessor(doc,blob,binary,i,[]) for i in range(len(accessors))],
            'skins':skel,'humanoid_bones':hb,'humanoid_primary_chain_missing':missing_essential,
            'materials':material_rows,'textures':map_cand,'images':image_rows,
            'vrm_material_properties':doc.get('extensions',{}).get('VRM',{}).get('materialProperties',[]),
            'samplers':[{'id':f'sampler:{i}','pointer':jptr('samplers',i),'native':x} for i,x in enumerate(doc.get('samplers',[]))],
            'animations':anim,'expressions':expressions,'springs':spr,'colliders':col,
            'lookat':lookat,'node_constraints':nodeconst,'cameras':doc.get('cameras',[])},
        'summary':{'nodes':len(nodes),'meshes':len(meshes),'native_primitive_count':len(comp),'triangle_primitive_faces_estimate':tri_count,
            'skins':len(skins),'humanoid_bone_links':len(hb),'animations':len(anim),
            'materials':len(mats),'images':len(images),'spring_chain_count':len(spr),'collider_group_count':len(col),
            'morph_target_primitive_count':sum(bool(x['morph_target_accessor_sets']) for x in comp)},
        'shelves':sp,
        'evidence_gates':{'source_file_opened':True,'source_structural_integrity':not hard_bad,
            'native_primitive_index_preserved':True,'source_structural_indexed':not hard_bad,'native_asset_normalized':False,
            'source_anatomy_verified':False,'semantic_face_truth_verified':False,'source_pose_replay_verified':False,
            'source_rgba_render_verified':False,'source_to_mstar_reindex_verified':False,
            'training_admission':False},
        'diagnostics':{'errors':sorted(set(problems)), 'warnings':('PRIMARY_HUMANOID_BONES_MISSING' if missing_essential else '',
                    'NO_NATIVE_ANIMATION' if not anim else '', 'SOURCE_COORDINATE_QA_REQUIRED')}
    }
    return norm

def empty_shelf(model_id, provider, reason, record=None):
    x={'schema':SCHEMA,'source_identity':{'provider':provider,'model_id':model_id},
       'status':'SOURCE_MISSING','reason':reason,'existing_source_record':record,
       'shelves':{k:shelf('SOURCE_MISSING',note=reason) for k,_,_,_ in SHELVES},
       'evidence_gates':{'source_file_opened':False,'source_structural_indexed':False,'native_asset_normalized':False,'training_admission':False}}
    return x

def write_json(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)

def output_flat_row(x, source_path=''):
    si=x['source_identity'];su=x.get('summary',{});g=x.get('evidence_gates',{})
    return {'asset_key':si.get('asset_key',f'{si.get("provider","")}:{si.get("model_id","")}'),
        'provider':si.get('provider'),'model_id':si.get('model_id'),'character_id':si.get('character_id'),
        'source_path':source_path,'source_sha256':x.get('source',{}).get('sha256',''),
        'source_opened':g.get('source_file_opened',False),
        'native_asset_normalized':g.get('native_asset_normalized',False),
        'review_status':'STRUCTURAL_INVALID' if x.get('diagnostics',{}).get('errors') else 'ANATOMY_SEMANTIC_RIGHTS_REVIEW',
        'nodes':su.get('nodes',''),'meshes':su.get('meshes',''),'primitives':su.get('native_primitive_count',''),
        'skins':su.get('skins',''),'humanoid_bones':su.get('humanoid_bone_links',''),
        'animations':su.get('animations',''),'materials':su.get('materials',''),
        'spring_chains':su.get('spring_chain_count',''),'collider_groups':su.get('collider_group_count',''),
        'native_source_status':x.get('source',{}).get('vrm_format',''),
        'shelf_native_count':sum(s['status']=='NATIVE_PRESENT' for s in x['shelves'].values()),
        'shelf_derivable_count':sum(s['status']=='DERIVABLE_AFTER_COMPUTE' for s in x['shelves'].values()),
        'shelf_review_count':sum(s['status']=='REQUIRES_REVIEW' for s in x['shelves'].values()),
        'shelf_missing_count':sum(s['status'] in ('UNOBSERVED','SOURCE_MISSING') for s in x['shelves'].values()),
        'teacher_admission':False, 'sidecar_path':''}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root',type=Path,required=True,help='Folder holding raw_vrm/{model_id}.vrm files')
    ap.add_argument('--manifest',type=Path,default=None,help='download_manifest.jsonl')
    ap.add_argument('--output-root',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--source-only',action='store_true',help='No unavailable/missing placeholders')
    args=ap.parse_args()
    args.output_root.mkdir(parents=True,exist_ok=True)
    if args.manifest:
        records=[json.loads(x) for x in args.manifest.open(encoding='utf-8') if x.strip()]
    else:
        records=[{'model_id':p.stem,'file':str(p)} for p in sorted(args.source_root.rglob('*.vrm'))]
    write_json(args.output_root/'SHELF_REGISTRY_v1.json',{'schema':'BUSTED.RSSvNext.ShelfRegistry.v1',
        'shelves':[{'id':k,'domain':d,'owner':o,'description':v} for k,d,o,v in SHELVES],
        'status_values':sorted(STATES),'policy':{'missing_not_zero':True,'source_immutable':True,
            'derived_not_supervision':True,'source_shape_index_not_student_shape':True,
            'unverified_teacher_mask_default':False}})
    rows=[];details=[]
    for nr,rec in enumerate(records):
        if args.limit and nr>=args.limit:break
        model_id=str(rec['model_id'])
        file_rel=rec.get('file') or f'raw_vrm/{model_id}.vrm'
        src=(args.source_root / file_rel) if not Path(file_rel).is_absolute() else Path(file_rel)
        if not src.exists():src=args.source_root / f'{model_id}.vrm'
        sidecar=args.output_root/'per_asset'/f'{model_id}.json'
        if args.resume and sidecar.exists():
            try:
                x=json.loads(sidecar.read_text())
                source=x.get('source',{})
                expected=rec.get('sha256')
                if (x.get('schema')==SCHEMA and x.get('source_identity',{}).get('model_id')==model_id
                      and ((not expected and not src.exists()) or
                           (src.exists() and source.get('sha256') and source.get('sha256')==expected
                            and source.get('byte_size')==src.stat().st_size))):
                    r=output_flat_row(x,str(src));r['sidecar_path']=str(sidecar.relative_to(args.output_root));rows.append(r);continue
            except Exception:pass
        if src.exists():
            try:
                x=inspect(src,model_id,rec,rec.get('sha256'),
                       {'ai_training_evidence':rec.get('ai_training_evidence'),
                        'training_admission_record':rec.get('training_admission')})
            except Exception as e:
                x=empty_shelf(model_id,'VROID','BINARY_OPEN_OR_PARSE_FAILED',{'exception':str(e),'traceback':traceback.format_exc(limit=3),
                          'path':str(src),'sha256_expected':rec.get('sha256')})
        elif args.source_only:continue
        else:x=empty_shelf(model_id,'VROID','SOURCE_BINARY_NOT_AVAILABLE_IN_CURRENT_RUN',
                            {'status':rec.get('status'),'original_path':file_rel})
        write_json(sidecar,x)
        r=output_flat_row(x,str(src));r['sidecar_path']=str(sidecar.relative_to(args.output_root));rows.append(r)
        if nr % 100==0: print(f'[NORMALIZE] {nr+1}/{len(records)} source_opened={sum(t["source_opened"] for t in rows)}',flush=True)
    csvp=args.output_root/'SOURCE_SHELF_ASSIGNMENTS_v1.csv'
    if rows:
        with csvp.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'schema':'BUSTED.RSSvNext.ShelfRunSummary.v1','model_records_seen':len(rows),
        'real_source_files_opened':sum(x['source_opened'] for x in rows),
        'native_normalized':sum(x['native_asset_normalized'] for x in rows),
        'unavailable_or_not_mounted':sum(not x['source_opened'] for x in rows),
        'teacher_admitted':0,'shelf_count':len(SHELVES),'root':str(args.output_root)}
    write_json(args.output_root/'SUMMARY.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()