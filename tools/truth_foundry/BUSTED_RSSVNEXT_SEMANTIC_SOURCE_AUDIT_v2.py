#!/usr/bin/env python3
"""Source-byte semantic evidence court for RSS.vNext / VRM/GLB. Read-only.

This tool extracts authored bone semantics and surface-granular *name evidence* but
NEVER promotes role guesses to verified surface semantics or teacher masks.
It binds material/mesh/primitive/owner identities to original glTF pointers.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from collections import Counter

from BUSTED_RSSVNEXT_SHELF_NORMALIZER_v1 import parse_glb, get_vrm_fields, inspect

SCHEMA = "BUSTED.RSSvNext.SourceSemanticEvidence.v2"
# Order matters. Subcategories win over generic body/garment terms.
ROLE_PATTERNS = (
    ("EYE", r"eye(?:iris|white|highlight|pupil|sclera|lash|line)?|iris|pupil|eyeball|瞳|目|まつげ"),
    ("FACE", r"face|mouth|lip|brow|eyebrow|nose|cheek|tongue|teeth|顔|眉|口|舌"),
    ("HAIR", r"hair|bang|pony(?:tail)?|fringe|髪|ヘア|前髪|後髪"),
    ("FOOTWEAR", r"shoe|boot|sneaker|靴|ブーツ"),
    ("TOP_GARMENT", r"top(?:s)?|shirt|blouse|jacket|coat|hoodie|vest|服上|上着|シャツ"),
    ("BOTTOM_GARMENT", r"bottom(?:s)?|trouser|pants|skirt|shorts|jeans|スカート|ズボン"),
    ("ONE_PIECE_GARMENT", r"dress|gown|onepiece|ワンピ"),
    ("TAIL", r"(?:^|[^a-z])tail(?:$|[^a-z])|neko.?tail|しっぽ|尻尾"),
    ("WING", r"wing|feather|翼|羽"),
    ("HORN", r"horn|角"),
    ("WEAPON", r"sword|weapon|blade|shield|gun|bow|staff|武器|剣|刀|銃"),
    ("ACCESSORY", r"accessory|accs?|hat|cap|glasses|headring|belt|tie|necklace|earring|リボン|メガネ|眼鏡|帽子|飾り"),
    ("GARMENT_GENERIC", r"cloth|clothes|fabric|uniform|outfit|garment|服|衣装"),
    ("BODY_CONTAINER", r"body|torso|skin|arm|leg|chest|体|肌|胴"),
)

def role_candidates(s):
    out=[]
    for role,regex in ROLE_PATTERNS:
        if re.search(regex,s or "",flags=re.I): out.append(role)
    return out

def original_pointer(*tokens):
    return "/"+"/".join(str(t).replace("~","~0").replace("/","~1") for t in tokens)

def get_first_person_annotations(doc):
    ex=doc.get('extensions',{})
    v0=ex.get('VRM',{}).get('firstPerson',{}).get('meshAnnotations',[])
    v1=ex.get('VRMC_vrm',{}).get('firstPerson',{}).get('meshAnnotations',[])
    out=[]
    for i,item in enumerate(v0 if v0 else v1):
        if not isinstance(item,dict):continue
        out.append({'source_pointer':original_pointer('extensions','VRM' if v0 else 'VRMC_vrm','firstPerson','meshAnnotations',i),
           'mesh_index':item.get('mesh'),'first_person_flag':item.get('firstPersonFlag',item.get('type')),
           'native':item})
    return out

def audit_asset(path, *, expected_sha=None, model_id=None):
    path=Path(path)
    blob=path.read_bytes()
    sha=hashlib.sha256(blob).hexdigest()
    doc,raw,binary=parse_glb(path)
    base=inspect(path,model_id=model_id or path.stem,expected_sha=expected_sha)
    meshes=doc.get('meshes',[]); materials=doc.get('materials',[])
    nodes=doc.get('nodes',[]);accessors=doc.get('accessors',[])
    ex=doc.get('extensions',{})
    format_,human,expr,spring,lookat,constr=get_vrm_fields(doc)
    component_map=[]; source_name_counts=Counter(); roles=Counter(); unknown=[]
    for mi,m in enumerate(meshes):
        mname=m.get('name','') or ''
        owners=[{'node_index':ni,'name':n.get('name'),'skin_index':n.get('skin'),'node_pointer':original_pointer('nodes',ni)}
           for ni,n in enumerate(nodes) if n.get('mesh')==mi]
        for pi,p in enumerate(m.get('primitives',[])):
            mj=p.get('material')
            mat=materials[mj] if isinstance(mj,int) and 0<=mj<len(materials) else {}
            matname=mat.get('name','') or ''
            matroles=role_candidates(matname)
            meshroles=role_candidates(mname)
            # The complete original text is authoritative; the role translation is just a candidate.
            # Material labels preferred over mesh labels due to VRoid often merging body + garments in one mesh.
            raw_candidates=matroles or meshroles
            # A meaningful specific label is not made ambiguous by a generic word
            # such as _CLOTH, _SKIN or a broad mesh container name.
            candidates=[r for r in raw_candidates if r not in ('GARMENT_GENERIC','BODY_CONTAINER')]
            if not candidates:
                candidates=raw_candidates[:]
            # Source naming like Face_00_SKIN identifies a face-labelled material,
            # while TOPS_01_CLOTH identifies a garment, not two semantic objects.
            origin='MATERIAL_NAME' if matroles else ('MESH_NAME' if meshroles else 'NONE')
            ambiguous=len(candidates)>1
            if origin=='MESH_NAME' and candidates==['BODY_CONTAINER']:
                # A body mesh can hold clothing, skin, shoes, accessories; don't label the face as body.
                candidates=[];origin='NONE'
            # Cross role tags can include e.g. 'FACE'+'EYE' or 'SKIN'+'TOP': unresolved by default.
            first=candidates[0] if len(candidates)==1 else None
            indices=p.get('indices')
            idxdesc=accessors[indices] if isinstance(indices,int) and 0<=indices<len(accessors) else None
            count=idxdesc.get('count') if idxdesc else None
            attrs=p.get('attributes',{})
            morph_names=(m.get('extras',{}) or {}).get('targetNames',[])
            entry={
                'primitive_address':f'mesh:{mi}/primitive:{pi}',
                'primitive_pointer':original_pointer('meshes',mi,'primitives',pi),
                'mesh_index':mi,'mesh_name_authored':mname,'mesh_pointer':original_pointer('meshes',mi),
                'material_index':mj,'material_name_authored':matname,
                'material_pointer':original_pointer('materials',mj) if mj is not None else None,
                'owner_nodes':owners,'draw_mode':p.get('mode',4),
                'index_accessor':indices,'triangle_index_count':count,'material_role_name_candidates':matroles,
                'mesh_role_name_candidates':meshroles,'all_raw_role_name_candidates':raw_candidates,'candidate_roles':candidates,
                'role_name_source':origin,'role_name_ambiguous':ambiguous,
                'candidate_role_for_manual_qa':first,
                'authored_surface_semantic_class_verified':False,
                'source_geometry_address_available':attrs.get('POSITION') is not None and p.get('mode',4)==4,
                'native_position_accessor':attrs.get('POSITION'),
                'native_texcoord_accessors':{k:v for k,v in attrs.items() if k.startswith('TEXCOORD_')},
                'native_joint_weight_accessors':{k:v for k,v in attrs.items() if k.startswith(('JOINTS_','WEIGHTS_'))},
                'morph_target_accessor_sets':p.get('targets',[]),
                'authored_morph_names':morph_names,
                'source_name_strings':{'material':matname,'mesh':mname},
                'source_annotated_extras':{'material':mat.get('extras'),'mesh':m.get('extras'),'primitive':p.get('extras')},
                'slr_teacher_eligible':False,
                'notes':'Labels are authored strings but their role interpretation is unverified. Native primitive/address is a trusted structural partition, NOT a guaranteed standalone semantic/geometric component.'
            }
            component_map.append(entry)
            if matname:source_name_counts['material_named']+=1
            if mname:source_name_counts['mesh_named']+=1
            if first:roles[first]+=1
            else:unknown.append(entry['primitive_address'])
    bone_map=[]
    if format_=='VRM0':
        for i,item in enumerate(human):
            bone_map.append({'authored_role':item.get('bone'),'native_node':item.get('node'),
                'pointer':original_pointer('extensions','VRM','humanoid','humanBones',i),
                'authority':'VRM_AUTHOR_DECLARED_STANDARD_BONE_ROLE',
                'surface_semantics_qualified':False})
    elif format_=='VRM1':
        for key,value in human.items():
            bone_map.append({'authored_role':key,'native_node':value.get('node'),
                'pointer':original_pointer('extensions','VRMC_vrm','humanoid','humanBones',key),
                'authority':'VRM_AUTHOR_DECLARED_STANDARD_BONE_ROLE',
                'surface_semantics_qualified':False})
    fps=get_first_person_annotations(doc)
    masks={
        'source_bone_semantics_native':bool(bone_map),
        'source_primitive_material_partition_native':bool(component_map),
        'source_material_name_provenance_native':source_name_counts['material_named']>0,
        'source_surface_semantic_authored_strings_present':any(e['candidate_roles'] for e in component_map),
        'source_surface_semantic_annotations_verified':False,
        'source_semantic_taxonomy_qualified':False,
        'source_slr_layering_qualified':False,
        'source_first_person_visibility_tags_native':bool(fps),
        'source_expressions_native':bool(expr),
        'source_humanoid_anatomy_verified':False,
        'source_sha_matched':expected_sha is None or sha==expected_sha,
        'source_structural_errors':bool(base['diagnostics']['errors']),
        'source_teacher_eligible':False,
    }
    return {
        'schema':SCHEMA,'asset_key':base['source_identity']['asset_key'],
        'source':{'path':str(path),'sha256':sha,'byte_count':len(blob),'format':format_},
        'status':'SOURCE_OPENED__SEMANTIC_ROLE_QA_REQUIRED' if not base['diagnostics']['errors'] else 'SOURCE_STRUCTURAL_INVALID',
        'real_source_opened':True,
        'semantics':{
            'VRM_humanoid_bone_role_map':bone_map,
            'primitive_surface_name_evidence':component_map,
            'first_person_mesh_annotations':fps,
            'native_expressions':expr,
            'native_spring_bone_groups':spring,
            'native_look_at':lookat,
            'native_node_constraints':constr,
            'source_role_qa_candidates_by_primitive':dict(roles),
            'primitive_no_single_role_candidate':unknown,
            'material_semantic_coverage':{'primitives_total':len(component_map),
                'material_name_evidence_primitives':source_name_counts['material_named'],
                'one_unambiguous_role_name_candidate':sum(x['candidate_role_for_manual_qa'] is not None for x in component_map),
                'multi_role_name_candidate':sum(x['role_name_ambiguous'] for x in component_map),
                'no_single_role_name_candidate':len(unknown)},
            'semantic_status':'AUTHORED_BONE_SEMANTICS_AND_SURFACE_NAME_EVIDENCE__FACE_ROLE_NOT_VERIFIED',
        },
        'admission_gates':masks,
        'source_structural_problems':base['diagnostics']['errors'],
        'truth_policy':{'bone_role_map':'AUTHORED_NATIVE_ROLE_NOT_ANATOMY_PROOF',
             'source_material_and_mesh_names':'AUTHORED_STRINGS_ONLY',
             'face_and_component_semantic_role':'REVIEW_UNTIL_VERIFIED',
             'slr_layering':'NO_AUTOMATIC_SUPERVISION',
             'teacher_labels':'ALL_FALSE'}
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('sources',nargs='+')
    ap.add_argument('--output-root',required=True)
    ap.add_argument('--expected-sha-roster',default=None)
    a=ap.parse_args(); outroot=Path(a.output_root);outroot.mkdir(parents=True,exist_ok=True)
    sha_map={}
    if a.expected_sha_roster:
        for line in Path(a.expected_sha_roster).read_text().splitlines():
            if line.strip():
                obj=json.loads(line);sha_map[str(obj.get('model_id'))]=obj.get('sha256')
    rows=[]; errors=[]
    for arg in a.sources:
        if '*' in arg:
            import glob
            sources=[Path(q) for q in sorted(glob.glob(arg))]
        else:
            sources=[Path(arg)]
        for src in sources:
            try:
                audit=audit_asset(src, expected_sha=sha_map.get(src.stem))
                file=outroot/'per_asset'/f'{src.stem}.semantic_source_v2.json';file.parent.mkdir(parents=True,exist_ok=True)
                file.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
                summary=audit['semantics']['material_semantic_coverage']
                rows.append({'asset_key':audit['asset_key'],'source_sha256':audit['source']['sha256'],
                   'source_opened':True,'format':audit['source']['format'],
                   **summary,'bone_semantic_map_native':len(audit['semantics']['VRM_humanoid_bone_role_map']),
                   'first_person_visibility_tags':len(audit['semantics']['first_person_mesh_annotations']),
                   'role_name_counts':json.dumps(audit['semantics']['source_role_qa_candidates_by_primitive'],ensure_ascii=False,sort_keys=True),
                   'surface_semantic_truth_verified':False,'slr_teacher_eligible':False,'audit_sidecar':str(file)})
            except Exception as e:
                errors.append({'source':str(src),'error':str(e)})
    if rows:
        with (outroot/'SEMANTIC_SOURCE_EVIDENCE_ROSTER_v2.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    (outroot/'SUMMARY.json').write_text(json.dumps({'sources_opened':len(rows),'errors':errors,
         'total_primitive_addresses':sum(r['primitives_total'] for r in rows),
         'sources_with_name_role_evidence':sum(bool(json.loads(r['role_name_counts'])) for r in rows),
         'sources_with_verified_face_semantics':0,
         'sources_teacher_admitted':0},indent=2),encoding='utf-8')
    print((outroot/'SUMMARY.json').read_text())

if __name__=='__main__':main()