"""Opt-in pure single-skin, full typed-scene and native morph source-only writers.

Existing pinned native parser, accessors, animation sampler and typed v3 reader.
No admission, rights clearance, source edits or frame/pose normalization.
"""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from copy import deepcopy
import io,json,struct,math,re
import numpy as np
from tools.truth_foundry.native_source_scene_v8 import (
    read_native_source_scene_v8,pinned_native_gltf_snapshot_v8,SourceGLTF,
    _checked_accessor,_local,_read,_resource)
from tools.truth_foundry.native_source_animation_v8 import evaluate_native_gltf_animation_v8,_sample,validated_native_trs_tracks_v8
from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE,MAX_PACKET_BYTES,MAX_MOTION_JOINT_STATES
from models.rss_vnext.mars_typed_source_operator_v1 import load_mars_typed_source_v1,_BASE,_MORPH,_HOST,MAX_SCOPES,MAX_SKIN_ENTRIES,MAX_CONTROLS,MAX_MORPH_ENTRIES
from scipy.sparse import csr_matrix
from tools.corpus.gltf_bind_scene_v1 import WIDTHS,DTYPES
SCHEMA='MARS_SINGLE_SKIN_SOURCE_WRITE_REQUEST_V1'
TYPED_SCENE_SCHEMA='MARS_TYPED_SCENE_SOURCE_WRITE_REQUEST_V1'
MORPH_SCENE_SCHEMA='MARS_TYPED_MORPH_SOURCE_WRITE_REQUEST_V1'
ROLES=('pelvis','lumbar','chest','neck','head','clavicle_l','shoulder_l','elbow_l','wrist_l','clavicle_r','shoulder_r','elbow_r','wrist_r','hip_l','knee_l','ankle_l','hip_r','knee_r','ankle_r')
def H(b):return sha256(b).hexdigest()
def need(ok,why):
    if not ok:raise ValueError('MARS_SINGLE_SKIN_WRITER_'+why)
def hexpin(x):return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def jsonbytes(x):return json.dumps(x,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
def npzbytes(q):
    o=io.BytesIO();np.savez_compressed(o,**q);return o.getvalue()
# --- source-only preflight: no source binary decoding or old native importer until checks pass.
MIB=1024**2
MAX_WRITER_PRIMITIVES=1024
MAX_AUX_MEMBERS=8192
MAX_NAME_CHARS=1024
def strict_source_json(source,source_sha,max_bytes,dependencies):
    # Use existing source byte pin/budget reader; only validate raw JSON framing
    # here, no buffer/mesh/accessor parser. Existing parser still owns decode.
    data=_read(source,source_sha,max_bytes)
    suffix=Path(source).suffix.lower()
    need(suffix in ('.glb','.gltf'),'SOURCE_FORMAT')
    bin_span=None
    if suffix=='.glb':
        need(len(data)>=20,'SOURCE_GLB_HEADER')
        magic,version,total,jlen,kind=struct.unpack_from('<IIIII',data)
        need(magic==0x46546C67 and version==2 and total==len(data) and kind==0x4E4F534A
             and jlen%4==0 and 0<jlen<=len(data)-20,'SOURCE_GLB_HEADER')
        # JSON first, whitespace padding only, no second JSON chunk; reader
        # still validates all remaining chunk types and actual buffer bytes.
        payload=data[20:20+jlen];offset=20+jlen
        while offset<len(data):
            need(offset+8<=len(data),'SOURCE_GLB_CHUNK')
            n,k=struct.unpack_from('<II',data,offset);offset+=8
            need(n%4==0 and offset+n<=len(data) and k!=0x4E4F534A,'SOURCE_GLB_CHUNK')
            if k==0x004E4942:
                need(bin_span is None,"SOURCE_GLB_MULTIPLE_BIN_HOLD");bin_span=(offset,n)
            offset+=n
    else:payload=data
    def pairs(items):
        x={}
        for k,v in items:
            need(k not in x,'SOURCE_DUPLICATE_JSON_KEY');x[k]=v
        return x
    def fp(s):
        v=float(s);need(math.isfinite(v),'SOURCE_NONFINITE_JSON');return v
    def bad(s):raise ValueError('MARS_SINGLE_SKIN_WRITER_SOURCE_NONFINITE_JSON')
    try:doc=json.loads(payload.decode('utf-8-sig'),object_pairs_hook=pairs,parse_float=fp,parse_constant=bad)
    except (UnicodeError,json.JSONDecodeError,RecursionError) as exc:raise ValueError('MARS_SINGLE_SKIN_WRITER_SOURCE_JSON') from exc
    need(type(doc) is dict and type(doc.get('asset')) is dict and doc['asset'].get('version')=='2.0','SOURCE_SCHEMA')
    # Do not allow declared sizes to understate physical per-buffer reads by
    # SourceGLTF. URI-free data is exactly the single GLB BIN at buffer0;
    # buffer URIs use exact declared bytes, not GLB padding semantics.
    buffers=doc.get('buffers');need(type(buffers) is list and 0<len(buffers)<=256,'BUFFER_DOMAIN')
    for b in buffers:need(type(b) is dict and type(b.get('byteLength')) is int and 0<b['byteLength']<=max_bytes,'BUFFER_DOMAIN')
    need(sum(b['byteLength'] for b in buffers)<=max_bytes,'DECLARED_BUFFER_BUDGET_HOLD')
    no_uri=[i for i,b in enumerate(buffers) if b.get('uri') is None]
    need((not no_uri and bin_span is None) or (suffix=='.glb' and no_uri==[0] and bin_span is not None),'SOURCE_EMBEDDED_BUFFER_SCOPE_HOLD')
    if no_uri:
        offset,n=bin_span;declared=buffers[0]['byteLength']
        need(0<=n-declared<=3 and not any(data[offset+declared:offset+n]),'SOURCE_GLB_LOGICAL_BIN_LENGTH_HOLD')
    root=Path(source).resolve(strict=True).parent;seen_names=set();seen_paths=set()
    for i,b in enumerate(buffers):
        uri=b.get('uri');declared=b['byteLength']
        if uri is None:continue
        need(type(uri) is str and bool(uri),'SOURCE_BUFFER_URI_DOMAIN')
        if uri.startswith('data:'):
            # Existing reader decodes Base64 data URI. Validate alphabet,
            # ending padding and exact decoded length WITHOUT decoding or
            # allocating a second full binary buffer in preflight.
            sep=uri.find(',');need(sep>0 and uri[:sep].lower().endswith(';base64'),'SOURCE_INLINE_ENCODING_HOLD')
            count=len(uri)-sep-1;pad=2 if uri.endswith('==') else (1 if uri.endswith('=') else 0)
            need(count>0 and count%4==0 and re.compile(r'[A-Za-z0-9+/]*={0,2}').fullmatch(uri,sep+1) is not None,'SOURCE_INLINE_ENCODING_HOLD')
            need((count//4)*3-pad==declared,'SOURCE_INLINE_LOGICAL_LENGTH_HOLD')
        else:
            name=_resource(uri);need(name in dependencies,'DEPENDENCY_SET_DRIFT')
            resolved=(root/name).resolve(strict=True)
            need(resolved.is_relative_to(root) and resolved.is_file(),'RESOURCE_ESCAPE')
            need(name not in seen_names and resolved not in seen_paths,'SOURCE_DUPLICATE_EXTERNAL_BUFFER_HOLD')
            seen_names.add(name);seen_paths.add(resolved)
            need(resolved.stat().st_size==declared,'SOURCE_EXTERNAL_LOGICAL_LENGTH_HOLD')
    return doc
def _verify_snapshot_external_buffer_lengths(source,doc):
    # Authoritative physical lengths from the byte-pinned immutable copy.
    # Later existing native/animation readers reopen identical pinned bytes,
    # so an original-path stat race cannot understate their actual read size.
    root=Path(source).parent.resolve(strict=True);seen=set()
    for b in doc['buffers']:
        uri=b.get('uri')
        if uri is None or uri.startswith('data:'):continue
        name=_resource(uri);target=(root/name).resolve(strict=True)
        need(target.is_relative_to(root) and target.is_file() and target not in seen,'SOURCE_DUPLICATE_EXTERNAL_BUFFER_HOLD')
        seen.add(target)
        need(target.stat().st_size==b['byteLength'],'SOURCE_EXTERNAL_LOGICAL_LENGTH_HOLD')
def _resource_budget(nv,nf,n,K,scopes,S,rawslots,auxdata,aux_members,node_name_bytes,
                      max_bytes,declared_buffers,request_origin_bytes,max_replay_queries,max_combined_bytes,max_work_bytes,*,mixed=False,track_work=0,morph_packet_extra=0):
    # Python integer arithmetic only: no shape allocation, integer overflow,
    # or NumPy narrow casts. Counts are validated against shared reader caps.
    vals=(nv,nf,n,K,scopes,S,rawslots,auxdata,aux_members,node_name_bytes,max_bytes,declared_buffers,request_origin_bytes,max_replay_queries,max_combined_bytes,max_work_bytes)
    need(all(type(v) is int and v>=0 for v in vals),'RESOURCE_INTEGER_DOMAIN')
    need(0<nv<=131072 and 0<nf<=262144 and 0<n<=16384 and (0<=K<=4096 if mixed else 0<K<=4096)
         and 0<scopes<=MAX_SCOPES and 1<=S<=257 and rawslots<=MAX_SKIN_ENTRIES
         and aux_members<=MAX_AUX_MEMBERS and node_name_bytes<=4*MAX_NAME_CHARS*n
         and 1<=max_bytes<=128*MIB and declared_buffers<=max_bytes and request_origin_bytes<=17*MIB
         and 1<=max_replay_queries<=10_000_000 and 1<=max_combined_bytes<=384*MIB
         and 1<=max_work_bytes<=1024*MIB,'RESOURCE_LIMITS')
    need(S*n<=min(262144,MAX_MOTION_JOINT_STATES) and S*(nv+nf)<=max_replay_queries,'REPLAY_BUDGET_HOLD')
    # Conservative raw NPY-member upper bound for existing typed v3 arrays,
    # original sidecar attrs plus row IDs, headers, source names and metadata.
    locals_bytes=S*n*128
    membership_bytes=nv*scopes
    packet_upper=nv*100 + membership_bytes + nf*48 + n*20 + K*160 + S*24 + locals_bytes + rawslots*12 + scopes*160 + MIB + morph_packet_extra
    aux_upper=auxdata+nv*12+nf*12+node_name_bytes+aux_members*1024+MIB
    need(packet_upper<=MAX_PACKET_BYTES,'PACKET_RAW_BUDGET_HOLD')
    # Count pinned input byte reserve AND combined candidate payload, rather
    # than letting compressed packet/sidecar hide large uncompressed arrays.
    combined_upper=max_bytes+request_origin_bytes+packet_upper+aux_upper
    need(combined_upper<=max_combined_bytes,'COMBINED_BYTE_BUDGET_HOLD')
    # Conservative accounting for downstream allocations/copies, not a
    # promise of measured interpreter peak RSS. Source JSON parser itself is
    # bounded by pinned source bytes; caps here protect later writer work.
    scratch=8192*32*16*8 + 8192*32*8*4
    work_upper=4*max_bytes+2*declared_buffers+4*request_origin_bytes+4*packet_upper+3*aux_upper+128*rawslots+300*nv+200*nf+4*locals_bytes+scratch+track_work
    need(work_upper<=max_work_bytes,'WORK_BYTE_BUDGET_HOLD')
    return {'vertex_rows':nv,'faces':nf,'graph_nodes':n,'skin_slots':K,'scope_count':scopes,'state_count':S,'raw_slot_entries_upper':rawslots,'membership_bytes':membership_bytes,'packet_raw_upper':packet_upper,'aux_raw_upper':aux_upper,'combined_bytes_upper':combined_upper,'work_bytes_upper':work_upper,'max_combined_bytes':max_combined_bytes,'max_work_bytes':max_work_bytes}
def _source_preflight(doc,r,max_bytes,max_vertices,max_faces,max_replay_queries,max_combined_bytes,max_work_bytes,request_origin_bytes,*,mixed=False,morph=False):
    nodes=doc.get('nodes');skins=doc.get('skins',[]) if mixed else doc.get('skins');meshes=doc.get('meshes');scenes=doc.get('scenes');access=doc.get('accessors');buffers=doc.get('buffers');views=doc.get('bufferViews')
    need(all(type(x) is list for x in (nodes,skins,meshes,scenes,access,buffers,views)) and 0<len(nodes)<=16384,'SOURCE_LAYOUT')
    need((len(skins)<=1 if mixed else len(skins)==1) and not doc.get('extensionsRequired'),'ONLY_ONE_STANDARD_SKIN')
    need(0<len(buffers)<=256,'BUFFER_DOMAIN')
    lengths=[]
    for b in buffers:
        need(type(b) is dict and type(b.get('byteLength')) is int and 0<b['byteLength']<=max_bytes,'BUFFER_DOMAIN')
        lengths.append(b['byteLength'])
    need(sum(lengths)<=max_bytes,'DECLARED_BUFFER_BUDGET_HOLD')
    for v in views:
        need(type(v) is dict and type(v.get('buffer')) is int and 0<=v['buffer']<len(lengths),'BUFFER_VIEW_DOMAIN')
        o=v.get('byteOffset',0);n=v.get('byteLength')
        need(type(o) is int and type(n) is int and o>=0 and n>0 and o+n<=lengths[v['buffer']],'DECLARED_BUFFER_VIEW_BOUNDS_HOLD')
    # Validate every declared readable extent using integer arithmetic before
    # binary decode. Physical GLB padding never widens a declared buffer.
    for a in views:
        stride=a.get('byteStride')
        need(stride is None or (type(stride) is int and 4<=stride<=252 and stride%4==0),'BUFFER_VIEW_STRIDE_HOLD')
    def extent(vi,count,width,ct,offset,*,sparse=False):
        need(type(vi) is int and 0<=vi<len(views) and type(offset) is int and offset>=0,'ACCESSOR_VIEW_DOMAIN')
        v=views[vi];sz=np.dtype(DTYPES[ct]).itemsize;stride=v.get('byteStride',width*sz)
        need((not sparse or 'byteStride' not in v) and stride>=width*sz and offset%sz==0 and (v.get('byteOffset',0)+offset)%sz==0 and offset+(count-1)*stride+width*sz<=v['byteLength'],'ACCESSOR_DECLARED_EXTENT_HOLD')
    for a in access:
        need(type(a) is dict,'ACCESSOR_DOMAIN');cnt=a.get('count');ty=a.get('type');ct=a.get('componentType');norm=a.get('normalized',False)
        need(type(cnt) is int and 0<cnt<=1_000_000 and type(ty) is str and ty in WIDTHS and type(ct) is int and ct in DTYPES and type(norm) is bool and (not norm or ct in (5120,5121,5122,5123)) and (ty!='MAT4' or ct==5126),'ACCESSOR_DOMAIN')
        width=WIDTHS[ty];offset=a.get('byteOffset',0)
        if 'bufferView' in a:extent(a['bufferView'],cnt,width,ct,offset)
        else:need(type(offset) is int and offset==0,'ACCESSOR_VIEW_DOMAIN')
        if 'sparse' in a:
            sp=a['sparse'];need(type(sp) is dict and type(sp.get('count')) is int and 0<sp['count']<=cnt and type(sp.get('indices')) is dict and type(sp.get('values')) is dict,'SPARSE_DOMAIN')
            ix=sp['indices'];vv=sp['values'];ic=ix.get('componentType');need(type(ic) is int and ic in (5121,5123,5125),'SPARSE_DOMAIN')
            extent(ix.get('bufferView'),sp['count'],1,ic,ix.get('byteOffset',0),sparse=True)
            extent(vv.get('bufferView'),sp['count'],width,ct,vv.get('byteOffset',0),sparse=True)
    n=len(nodes);parents=[-1]*n;max_name=0
    for k,node in enumerate(nodes):
        need(type(node) is dict and type(node.get('children',[])) is list and type(node.get('name','')) is str and len(node.get('name',''))<=MAX_NAME_CHARS,'NODE_DOMAIN')
        max_name=max(max_name,len(node.get('name','')))
        for j in node.get('children',[]):
            need(type(j) is int and 0<=j<n and parents[j]==-1,'GRAPH_PARENT')
            parents[j]=k
    # Bound recursive source evaluator depth before it enters old world FK.
    depths={}
    for k in range(n):
        chain=[];j=k;vis=set()
        while j>=0 and j not in depths:
            need(j not in vis and len(chain)<512,'GRAPH_DEPTH_OR_CYCLE_HOLD')
            vis.add(j);chain.append(j);j=parents[j]
        d=depths.get(j,0)
        for j in reversed(chain):
            d+=1;need(d<=512,'GRAPH_DEPTH_OR_CYCLE_HOLD');depths[j]=d
    need(r['scene_index']<len(scenes) and type(scenes[r['scene_index']]) is dict,'SCENE_INDEX')
    roots=scenes[r['scene_index']].get('nodes',[])
    need(type(roots) is list and roots and all(type(k) is int and 0<=k<n and parents[k]==-1 for k in roots),'SELECTED_SCENE_ROOT_PARENT_HOLD')
    active=set();stack=list(roots)
    while stack:
        k=stack.pop();need(k not in active,'SCENE_GRAPH')
        active.add(k);stack.extend(nodes[k].get('children',[]))
    need(all(parents[k]<0 or parents[k] in active for k in active),'ACTIVE_ANCESTOR_SCOPE_HOLD')
    selected=[i for i in sorted(active) if 'mesh' in nodes[i]]
    need(selected and len(selected)<=MAX_SCOPES,'SCOPE_BUDGET_HOLD')
    if mixed:
        need(all(not nodes[i].get('extensions') and ('skin' not in nodes[i] or type(nodes[i]['skin']) is int and nodes[i]['skin']==0) for i in selected),'RIGID_OR_MULTI_SKIN_SCOPE_HOLD')
        need(all('skin' not in node or ('mesh' in node and type(node['skin']) is int and node['skin']==0 and len(skins)==1) for node in nodes),'SKIN_WITHOUT_MESH_HOLD')
        need(all('mesh' not in node or type(node['mesh']) is int and 0<=node['mesh']<len(meshes) for node in nodes),'MESH_ADDRESS')
        for node in nodes:
            need(not node.get('extensions'),'GRAPH_EXTENSION_HOLD')
            for tag,width in (('matrix',16),('translation',3),('rotation',4),('scale',3)):
                if tag in node:
                    v=node[tag];need(type(v) is list and len(v)==width and all(type(x) in (int,float) and math.isfinite(x) for x in v),'NODE_TRANSFORM_DOMAIN_HOLD')
        need(len(skins)==int(any('skin' in nodes[i] for i in selected)),'SELECTED_SKIN_INVENTORY_HOLD')
    else:
        need(all(type(nodes[i].get('skin')) is int and nodes[i]['skin']==0 and not nodes[i].get('extensions') for i in selected),'RIGID_OR_MULTI_SKIN_SCOPE_HOLD')
    K=0
    if skins:
        need(type(skins[0]) is dict and type(skins[0].get('joints')) is list and 0<len(skins[0]['joints'])<=4096 and all(type(k) is int and k in active for k in skins[0]['joints']),'PALETTE_SCOPE_HOLD')
        K=len(skins[0]['joints']);need(len(set(skins[0]['joints']))==K,'PALETTE_SCOPE_HOLD')
        if mixed:
            # Every skin joint must share a raw common root. An optional
            # glTF skeleton is a raw ancestor-or-self of all palette joints,
            # never inferred anatomy/physical-control authority.
            common=None
            for j in skins[0]['joints']:
                path=set()
                while j>=0:path.add(j);j=parents[j]
                common=path if common is None else common.intersection(path)
            need(bool(common),'SKIN_COMMON_ROOT_HOLD')
            if 'skeleton' in skins[0]:
                sk=skins[0]['skeleton'];need(type(sk) is int and sk in active and sk in common,'SKIN_SKELETON_ANCESTOR_HOLD')
    def desc(i):
        need(type(i) is int and 0<=i<len(access) and type(access[i]) is dict,'ACCESSOR_DOMAIN')
        a=access[i];cnt=a.get('count');ty=a.get('type');ct=a.get('componentType')
        need(type(cnt) is int and 0<cnt<=max(max_vertices,max_faces*3,1_000_000) and type(ty) is str and ty in WIDTHS and type(ct) is int and ct in DTYPES and type(a.get('normalized',False)) is bool,'ACCESSOR_DOMAIN')
        return cnt,ty,ct,a.get('normalized',False)
    if mixed and skins:
        n_ib,t_ib,ct_ib,norm_ib=desc(skins[0].get('inverseBindMatrices'))
        need(n_ib==K and t_ib=='MAT4' and ct_ib==5126 and not norm_ib,'PALETTE_IBM_HOLD')
    nv=nf=rawslots=auxdata=aux_members=prims=attr_count=0
    control_counts={};target_count=basis_rows=curve_count=key_count=value_count=0
    if morph:need(all('weights' not in nodes[k] or 'mesh' in nodes[k] for k in active),'MORPH_DEFAULT_NODE_WITHOUT_MESH_HOLD')
    for i in selected:
        mid=nodes[i]['mesh'];need(type(mid) is int and 0<=mid<len(meshes) and type(meshes[mid]) is dict,'MESH_ADDRESS')
        m=meshes[mid];ps=m.get('primitives')
        need(type(ps) is list and ps and all(type(pr) is dict for pr in ps),'MESH_PRIMITIVES')
        if morph:
            counts=[len(pr.get('targets',[])) if type(pr.get('targets',[])) is list else -1 for pr in ps]
            need(len(set(counts))==1 and 0<=counts[0]<=MAX_CONTROLS,'MORPH_TARGET_COUNT_HOLD')
            nc=counts[0]
            for obj in (nodes[i],m):
                if 'weights' in obj:
                    v=obj['weights'];need(nc>0 and type(v) is list and len(v)==nc and all(type(x) in (int,float) and math.isfinite(x) for x in v),'MORPH_DEFAULT_HOLD')
            if nc:control_counts[i]=nc;target_count+=nc*len(ps)
            need(sum(control_counts.values())<=MAX_CONTROLS and target_count<=MAX_CONTROLS,'MORPH_CONTROL_BUDGET_HOLD')
        else:
            need(not nodes[i].get('weights') and not m.get('weights') and not any(pr.get('targets') for pr in ps),'MORPH_SCOPE_HOLD')
            if mixed:need('weights' not in nodes[i] and 'weights' not in m and all('targets' not in pr for pr in ps),'MORPH_SCOPE_HOLD')
        for pr in ps:
            prims+=1;need(prims<=MAX_WRITER_PRIMITIVES,'PRIMITIVE_BUDGET_HOLD')
            a=pr.get('attributes');need(type(a) is dict and 'POSITION' in a and all(type(k) is str for k in a),'ATTRIBUTE_DOMAIN')
            if mixed:
                allowed={'POSITION','NORMAL','TANGENT'}|{f'{k}_{j}' for k in ('TEXCOORD','COLOR','JOINTS','WEIGHTS') for j in range(8)}
                need(set(a)<=allowed and len(a)<=len(allowed),'ATTRIBUTE_PROFILE_HOLD');attr_count+=len(a)
            cnt,ty,ct,norm=desc(a['POSITION']);need(cnt<=max_vertices and ty=='VEC3' and ct==5126 and not norm,'POSITION_DOMAIN')
            if morph:
                for t in pr.get('targets',[]):
                    need(type(t) is dict and bool(t) and set(t) <= {'POSITION','NORMAL'},'MORPH_TARGET_DOMAIN_HOLD')
                    need(set(t)<=set(a),'MORPH_BASE_ATTRIBUTE_HOLD')
                    for j in t.values():
                        mc,mt,mct,mnorm=desc(j);need(mc==cnt and mt=='VEC3' and mct==5126 and not mnorm,'MORPH_BASIS_ACCESSOR_HOLD')
                    basis_rows+=cnt;need(basis_rows<=MAX_MORPH_ENTRIES,'MORPH_BASIS_BUDGET_HOLD')
            icnt=cnt
            if 'indices'in pr:
                icnt,ity,ict,inorm=desc(pr['indices']);need(ity=='SCALAR' and ict in (5121,5123,5125) and not inorm,'INDEX_DOMAIN')
            need(pr.get('mode',4)==4 and not pr.get('extensions') and icnt%3==0,'FACE_DOMAIN')
            nv+=cnt;nf+=icnt//3;need(nv<=max_vertices and nf<=max_faces,'GEOMETRY_BUDGET_HOLD')
            sj={k for k in a if k.startswith('JOINTS_')};sw={k for k in a if k.startswith('WEIGHTS_')}
            if mixed and 'skin' not in nodes[i]:
                need(not sj and not sw,'RIGID_SKIN_ATTRIBUTE_AMBIGUITY_HOLD')
            else:
                need(sj and len(sj)<=8 and sj=={f'JOINTS_{j}' for j in range(len(sj))} and sw=={f'WEIGHTS_{j}' for j in range(len(sj))},'RAW_SLOT_DOMAIN')
            for k in range(len(sj)):
                jn,jt,jc,jnorm=desc(a[f'JOINTS_{k}']);wn,wt,wc,wnorm=desc(a[f'WEIGHTS_{k}'])
                need(jn==wn==cnt and jt==wt=='VEC4' and jc in (5121,5123) and not jnorm and ((wc==5126 and not wnorm) or (wc in (5121,5123) and wnorm)),'RAW_SLOT_DOMAIN')
                rawslots+=cnt*4;auxdata+=cnt*4*12;aux_members+=2
            for k in a:
                typ=None
                if k=='NORMAL':typ=('VEC3',)
                elif k=='TANGENT':typ=('VEC4',)
                elif k.startswith(('TEXCOORD_','COLOR_')):
                    prefix,num=k.rsplit('_',1);need(num in tuple(str(i) for i in range(8)),'AUX_LANE_ADDRESS')
                    typ=('VEC2',) if prefix=='TEXCOORD' else ('VEC3','VEC4')
                if typ is None:continue
                ac,ty,ct,norm=desc(a[k])
                allowed=(ct==5126 and not norm) or (k.startswith(('TEXCOORD_','COLOR_')) and ct in (5121,5123) and norm)
                need(ac==cnt and ty in typ and allowed,'AUX_LANE_SEMANTIC_HOLD')
                auxdata+=cnt*WIDTHS[ty]*8;aux_members+=1
    need(type(doc.get('animations',[])) is list and len(doc.get('animations',[]))==len(r['clips']),'ALL_CLIPS_SCOPE_REQUIRED')
    S=1+sum(len(row['times_seconds']) for row in r['clips'])
    track_work=0
    if mixed:
        for clip in doc.get('animations',[]):
            need(type(clip) is dict and not clip.get('extensions') and type(clip.get('name','')) is str and len(clip.get('name',''))<=MAX_NAME_CHARS and type(clip.get('channels')) is list and 0<len(clip['channels'])<=min((4 if morph else 3)*n,65536 if morph else 49152) and type(clip.get('samplers')) is list,'ANIMATION_CLIP_DOMAIN_HOLD')
            rows=0; bytes_=0;seen=set()
            for ch in clip['channels']:
                need(type(ch) is dict and type(ch.get('target')) is dict and not ch.get('extensions') and not ch['target'].get('extensions'),'ANIMATION_CHANNEL_DOMAIN_HOLD')
                target=ch['target'];k=target.get('node');kind=target.get('path');sid=ch.get('sampler')
                need(type(k) is int and 0<=k<n and ((morph and kind=='weights' and k in control_counts and 'matrix' not in nodes[k]) or (kind in ('translation','rotation','scale') and 'matrix' not in nodes[k])) and (k,kind) not in seen,'ANIMATION_CHANNEL_DOMAIN_HOLD');seen.add((k,kind))
                need(type(sid) is int and 0<=sid<len(clip['samplers']),'ANIMATION_SAMPLER_ADDRESS_HOLD');sa=clip['samplers'][sid]
                need(type(sa) is dict and not sa.get('extensions') and sa.get('interpolation','LINEAR') in ('LINEAR','STEP','CUBICSPLINE'),'ANIMATION_SAMPLER_DOMAIN_HOLD')
                ni,ti,ci,no=desc(sa.get('input'));nv0,tv,cv,nov=desc(sa.get('output'));width=4 if kind=='rotation' else (1 if kind=='weights' else 3)
                multiple=3 if sa.get('interpolation')=='CUBICSPLINE' else 1
                if morph and multiple==3:need(ni>=2,'MORPH_PROFILE_CUBIC_KEY_COUNT_HOLD')
                if kind=='weights':
                    nc=control_counts[k];need(ti==tv=='SCALAR' and ci==cv==5126 and not no and not nov and nv0==ni*multiple*nc,'MORPH_CURVE_ACCESSOR_HOLD')
                    curve_count+=nc;key_count+=ni*nc;value_count+=nv0
                else:
                    need(ti=='SCALAR' and tv==('VEC4' if width==4 else 'VEC3') and ci==cv==5126 and not no and not nov and nv0==ni*multiple,'ANIMATION_ACCESSOR_DOMAIN_HOLD')
                rows+=ni+nv0;bytes_+=(ni+nv0*width)*32;need(rows<=1_000_000,'ANIMATION_KEY_BUDGET_HOLD')
            track_work=max(track_work,bytes_)
    morph_packet_extra=0
    if morph:
        C=sum(control_counts.values());need(C>0 and curve_count<=MAX_CONTROLS,'MORPH_PROFILE_CONTROL_HOLD')
        need(S*basis_rows<=max_replay_queries and S*C<=max_replay_queries,'MORPH_REPLAY_BUDGET_HOLD')
        # Float64 basis and scalar curve arrays, packed source indices/addresses/offsets, retained coefficients and curve lookup tables.
        morph_packet_extra=basis_rows*64+target_count*128+C*(128+8*S+8*len(r['clips']))+curve_count*128+8*(key_count+value_count)+MIB
        need(morph_packet_extra<=MAX_PACKET_BYTES,'MORPH_PACKET_BUDGET_HOLD')
    metadata_upper=4096+n*256+prims*4096+attr_count*512+len(r['clips'])*8192+target_count*512 if mixed else 0
    plan=_resource_budget(nv,nf,n,K,len(selected),S,rawslots,auxdata+metadata_upper,aux_members+4,n*max(1,max_name)*4,max_bytes,sum(lengths),request_origin_bytes,max_replay_queries,max_combined_bytes,max_work_bytes,mixed=mixed,track_work=track_work,morph_packet_extra=morph_packet_extra)
    if mixed:plan.update(track_work_upper=track_work,metadata_upper=metadata_upper)
    if morph:plan.update(morph_control_count=C,morph_target_count=target_count,morph_basis_rows=basis_rows,morph_curve_count=curve_count,morph_key_count=key_count,morph_value_count=value_count,morph_packet_extra=morph_packet_extra,morph_replay_basis_queries=S*basis_rows,morph_replay_control_queries=S*C)
    return selected,active,plan
def _array_member_upper(arrays):
    # NPY headers are small for supported scalar dtypes/rank; reserve 512
    # per member before np.savez, then independently check emitted ZIP bytes.
    return sum(int(a.nbytes)+512 for a in arrays.values())

def strict_request(data,pin,origin,*,mixed=False,morph=False):
    need(type(data) is bytes and 0<len(data)<=1_000_000 and hexpin(pin) and H(data)==pin,'REQUEST_PIN')
    def pairs(items):
        x={}
        for k,v in items:need(k not in x,'DUPLICATE_KEY');x[k]=v
        return x
    def bad(v):raise ValueError('MARS_SINGLE_SKIN_WRITER_NONFINITE_JSON')
    try:q=json.loads(data,object_pairs_hook=pairs,parse_constant=bad)
    except (UnicodeError,json.JSONDecodeError) as e:raise ValueError('MARS_SINGLE_SKIN_WRITER_REQUEST_JSON') from e
    fields={'schema','source_purpose','source_sha256','dependencies','source_origin_sha256','actor_key','family_key','scene_index','reference_policy','clips','rights_status','teacher_admission','training_admission','production_admission','legal_control_claim'}
    need(isinstance(q,dict) and set(q)==fields and q['schema']==(MORPH_SCENE_SCHEMA if morph else TYPED_SCENE_SCHEMA if mixed else SCHEMA) and q['source_purpose']==SOURCE_PURPOSE,'REQUEST_SCHEMA')
    need(type(origin) is bytes and 0<len(origin)<=16_000_000 and hexpin(q['source_origin_sha256']) and H(origin)==q['source_origin_sha256'],'ORIGIN_PIN')
    need(hexpin(q['source_sha256']) and type(q['dependencies']) is dict and all(type(k) is str and hexpin(v) for k,v in q['dependencies'].items()),'SOURCE_PINS')
    actor=q['actor_key']; fam=q['family_key']
    need(type(actor) is str and 0<len(actor)<=120 and actor not in ('.','..') and all(c.isalnum() or c in '._-' for c in actor) and type(fam) is str and 0<len(fam)<=200,'ACTOR_SCOPE')
    need(type(q['scene_index']) is int and q['scene_index']>=0 and q['reference_policy']=='ORIGINAL_AUTHORED_DEFAULT_STATE_ONLY','REFERENCE_SCOPE')
    need(q['rights_status']=='HOLD_UNREVIEWED_TRAINING_AND_EDITABLE_OUTPUT_RIGHTS' and all(q[k] is False for k in ('teacher_admission','training_admission','production_admission','legal_control_claim')),'AUTHORITY_ESCALATION')
    clips=q['clips'];need(type(clips) is list and len(clips)<=(128 if mixed else 64),'CLIP_BUDGET')
    for i,row in enumerate(clips):
        need(type(row) is dict and set(row)=={'clip_index','times_seconds'} and type(row['clip_index']) is int and row['clip_index']==i,'CLIP_SCOPE')
        t=row['times_seconds'];need(type(t) is list and 1<=len(t)<=8 and all(type(v) in (int,float) and 0<=v<=1e9 and np.isfinite(v) for v in t) and all(b>a for a,b in zip(t,t[1:])),'CLIP_TIME')
    need(1+sum(len(r['times_seconds']) for r in clips)<=257,'STATE_BUDGET')
    return q
def forest_order(parent):
    seen=set();order=[];active=set()
    def visit(k):
        need(k not in active,'GRAPH_CYCLE')
        if k in seen:return
        active.add(k);p=int(parent[k]);need(-1<=p<len(parent),'GRAPH_PARENT')
        if p>=0:visit(p)
        active.remove(k);seen.add(k);order.append(k)
    for k in range(len(parent)):visit(k)
    return np.asarray(order,np.int32)
def world_at(local,parent,order):
    w=np.empty_like(local)
    for k in order:
        p=parent[k];w[k]=local[k] if p<0 else w[p]@local[k]
    return w
def evaluated_locals_from_validated_tracks(g,clip,nodes,times,default,max_key_rows=1_000_000,*,tracks_verified=None,allow_finite_singular=False):
    # Existing public evaluator already checks full track/range domain before
    # this function is called. Use exactly its _sample and _local primitives.
    if tracks_verified is None:
        tracks=[]
        for ch in clip['channels']:
            k=ch['target']['node'];kind=ch['target']['path'];s=clip['samplers'][ch['sampler']]
            keys=_checked_accessor(g,s['input'],max_key_rows)[:,0].astype(np.float64)
            vals=_checked_accessor(g,s['output'],max_key_rows).astype(np.float64)
            interp=s.get('interpolation','LINEAR')
            if interp=='CUBICSPLINE':vals=vals.reshape(len(keys),3,vals.shape[1])
            tracks.append((k,kind,keys,vals,interp))
    else:
        tracks=[(k,kind,keys,vals,interp) for (k,kind),(keys,vals,interp) in tracks_verified.items()]
    result=[]
    for t in times:
        changed={};local=default.copy()
        for k,kind,keys,vals,interp in tracks:
            if k not in changed:changed[k]=deepcopy(nodes[k])
            changed[k][kind]=_sample(keys,vals,float(t),interp,kind=='rotation').tolist()
        for k,row in changed.items():local[k]=_local(row,allow_finite_singular=allow_finite_singular)
        result.append(local)
    return np.asarray(result)
def raw_typed_scene_catalog_v1(g, doc, selected, active, *, max_vertices, max_faces):
    nodes=doc['nodes'];skins=doc.get('skins',[])
    parent=np.array([g.parents.get(i,-1) for i in range(len(nodes))],np.int32)
    default=np.stack([_local(n,allow_finite_singular=True) for n in nodes]);order=forest_order(parent)
    # Reject unsupported graph-local extensions rather than claiming their transforms.
    need(all(not nodes[i].get('extensions') for i in range(len(nodes))),'GRAPH_EXTENSION_HOLD')
    w0=world_at(default,parent,order)
    if skins:
        palette=np.asarray(skins[0]['joints'],np.int32)
        IBM=_checked_accessor(g,skins[0]['inverseBindMatrices'],4096).reshape(-1,4,4).transpose(0,2,1).astype(np.float64)
        need(np.all(IBM[:,3]==[0,0,0,1]) and np.all(np.linalg.slogdet(IBM[:,:3,:3])[0]!=0),'PALETTE_IBM_HOLD')
    else:palette=np.empty(0,np.int32);IBM=np.empty((0,4,4),np.float64)
    records=[];X=[];F=[];M=[];nv=nf=0
    for i in selected:
        node=nodes[i];mesh=doc['meshes'][node['mesh']]
        for pi,pr in enumerate(mesh['primitives']):
            at=pr['attributes'];x=_checked_accessor(g,at['POSITION'],max_vertices)
            f=(_checked_accessor(g,pr['indices'],max_faces*3).reshape(-1) if 'indices' in pr else np.arange(len(x),dtype=np.int64))
            need(f.dtype.kind in 'iu' and len(f)>0 and len(f)%3==0 and np.all((f>=0)&(f<len(x))),'FACE_DOMAIN')
            f=f.reshape(-1,3).astype(np.int32)
            need(np.all(f[:,0]!=f[:,1]) and np.all(f[:,0]!=f[:,2]) and np.all(f[:,1]!=f[:,2]) and np.array_equal(np.unique(f),np.arange(len(x))),'UNSUPPORTED_OR_UNUSED_SOURCE_ROWS_HOLD')
            mat=pr.get('material',-1);need(type(mat) is int and -1<=mat<len(doc.get('materials',[])),'MATERIAL_ADDRESS')
            records.append(dict(node=i,mesh=node['mesh'],primitive=pi,skin=node.get('skin'),vertex_start=nv,vertex_count=len(x),face_start=nf,face_count=len(f),material=mat,attributes=dict(at)))
            X.append(x.astype(np.float64));F.append(f+nv);M.append(np.full(len(f),mat,np.int32));nv+=len(x);nf+=len(f)
    return dict(vertices=np.concatenate(X),faces=np.concatenate(F),material_ids=np.concatenate(M),source_local=default,default_world_raw=w0,parent_ids=parent,palette_node_ids=palette,inverse_bind=IBM,primitive_records=records)

def raw_typed_morph_catalog_v1(g, doc, records, plan, *, max_vertices):
    # Raw occurrence target domain; one source node-target control shared across
    # every primitive of that node, never per-primitive invented control.
    ca=[];cd=[];ta=[];tc=[];pa=[];na=[];bo=[0];br=[];bp=[];bn=[];lookup={};by_node={}
    for pr in records:
        node=doc['nodes'][pr['node']];mesh=doc['meshes'][pr['mesh']];prim=mesh['primitives'][pr['primitive']];ts=prim.get('targets',[])
        if not ts:continue
        if pr['node'] not in by_node:
            by_node[pr['node']]=[]
            defaults=node.get('weights',mesh.get('weights',[0.]*len(ts)))
            for i,v in enumerate(defaults):
                col=len(ca);lookup[pr['node'],i]=col;by_node[pr['node']].append(col)
                ca.append([pr['node'],i]);cd.append(v)
        for j,t in enumerate(ts):
            ta.append([pr['node'],pr['primitive'],j]);tc.append(lookup[pr['node'],j]);pa.append(t.get('POSITION',-1));na.append(t.get('NORMAL',-1))
            n=pr['vertex_count'];br.append(np.arange(pr['vertex_start'],pr['vertex_start']+n,dtype=np.int64));bo.append(bo[-1]+n)
            # Explicit absent basis is zero only with accessor address -1; a
            # present true zero-valued lane retains its nonnegative accessor.
            bp.append(_checked_accessor(g,pa[-1],max_vertices).astype(np.float64) if pa[-1]>=0 else np.zeros((n,3),np.float64))
            bn.append(_checked_accessor(g,na[-1],max_vertices).astype(np.float64) if na[-1]>=0 else np.zeros((n,3),np.float64))
    need(len(ca)==plan['morph_control_count'] and len(ta)==plan['morph_target_count'] and bo[-1]==plan['morph_basis_rows'],'MORPH_PLAN_DRIFT')
    q=dict(morph_control_addresses=np.asarray(ca,np.int32),morph_control_default=np.asarray(cd,np.float64),morph_target_addresses=np.asarray(ta,np.int32),morph_target_control=np.asarray(tc,np.int32),morph_target_position_accessor=np.asarray(pa,np.int32),morph_target_normal_accessor=np.asarray(na,np.int32),morph_basis_offsets=np.asarray(bo,np.int64),morph_basis_vertex_rows=np.concatenate(br),morph_basis_position=np.concatenate(bp),morph_basis_normal=np.concatenate(bn))
    return q,by_node

def validated_typed_morph_clip_v1(g, clip, nodes, times, default, by_node, q, clip_index, curve_store):
    # Existing native TRS validator and scalar _sample; strict combined authored
    # clip hull is measured from BOTH domains, not from a truncated TRS clip.
    trs_channels=[ch for ch in clip['channels'] if ch['target']['path']!='weights']
    trs_clip={**clip,'channels':trs_channels}
    trs=validated_native_trs_tracks_v8(g,trs_clip,nodes,times,enforce_trs_hull=False)
    keys_all=[vals[0] for vals in trs.values()];morph_tracks={}
    for ch in clip['channels']:
        if ch['target']['path']!='weights':continue
        node=ch['target']['node'];ids=by_node[node];sam=clip['samplers'][ch['sampler']];interp=sam.get('interpolation','LINEAR')
        key=_checked_accessor(g,sam['input'],1_000_000)[:,0].astype(np.float64)
        values=_checked_accessor(g,sam['output'],1_000_000).astype(np.float64)
        need(len(key)>0 and key[0]>=0 and np.all(np.diff(key)>0),'MORPH_CURVE_TIME_HOLD')
        mult=3 if interp=='CUBICSPLINE' else 1
        need(values.shape==(len(key)*mult*len(ids),1),'MORPH_CURVE_ACCESSOR_HOLD')
        # glTF SCALAR weight output = key-major, then in/value/out for cubic,
        # then node control index. Retain one exact scalar track per control.
        values=values.reshape(len(key),mult,len(ids));keys_all.append(key)
        for j,col in enumerate(ids):
            v=values[:,:,j:j+1] if mult==3 else values[:,0,j:j+1]
            need(col not in morph_tracks,'MORPH_CURVE_DUPLICATE_HOLD')
            morph_tracks[col]=(key,v,interp)
            curve_store['ids'][clip_index,col]=len(curve_store['interpolation'])
            curve_store['interpolation'].append(interp);curve_store['times'].append(key)
            curve_store['values'].append(v.reshape(-1));curve_store['ti'].append(curve_store['ti'][-1]+len(key));curve_store['vi'].append(curve_store['vi'][-1]+v.size)
    need(keys_all and times[0]>=min(float(k[0]) for k in keys_all) and times[-1]<=max(float(k[-1]) for k in keys_all),'ANIMATION_CLIP_TIME_HOLD')
    local=evaluated_locals_from_validated_tracks(g,trs_clip,nodes,times,default,tracks_verified=trs,allow_finite_singular=True)
    coeff=np.repeat(q['morph_control_default'][None,:],len(times),axis=0)
    for k,t in enumerate(times):
        for col,(key,v,interp) in morph_tracks.items():coeff[k,col]=_sample(key,v,float(t),interp,False).item()
    return local,coeff,trs,morph_tracks

def build_source_only_writer_v1(source,*,request_bytes,request_sha256,source_origin_bytes,max_bytes=64*1024**2,max_vertices=131072,max_faces=262144,max_replay_queries=10_000_000,max_combined_bytes=384*MIB,max_work_bytes=1024*MIB):
    """Return unchanged pure single-skin candidate bytes."""
    return _build_scene_writer(source,request_bytes=request_bytes,request_sha256=request_sha256,source_origin_bytes=source_origin_bytes,max_bytes=max_bytes,max_vertices=max_vertices,max_faces=max_faces,max_replay_queries=max_replay_queries,max_combined_bytes=max_combined_bytes,max_work_bytes=max_work_bytes,mixed=False,morph=False)

def build_typed_scene_source_writer_v1(source,*,request_bytes,request_sha256,source_origin_bytes,max_bytes=64*1024**2,max_vertices=131072,max_faces=262144,max_replay_queries=10_000_000,max_combined_bytes=384*MIB,max_work_bytes=1024*MIB):
    """Opt-in full active scene, direct native rigid and single-skin only; no arbitrary selection."""
    return _build_scene_writer(source,request_bytes=request_bytes,request_sha256=request_sha256,source_origin_bytes=source_origin_bytes,max_bytes=max_bytes,max_vertices=max_vertices,max_faces=max_faces,max_replay_queries=max_replay_queries,max_combined_bytes=max_combined_bytes,max_work_bytes=max_work_bytes,mixed=True,morph=False)

def build_typed_morph_source_writer_v1(source,*,request_bytes,request_sha256,source_origin_bytes,max_bytes=64*1024**2,max_vertices=131072,max_faces=262144,max_replay_queries=10_000_000,max_combined_bytes=384*MIB,max_work_bytes=1024*MIB):
    """Private full valid active scene source-only morph profile; no selected subset."""
    return _build_scene_writer(source,request_bytes=request_bytes,request_sha256=request_sha256,source_origin_bytes=source_origin_bytes,max_bytes=max_bytes,max_vertices=max_vertices,max_faces=max_faces,max_replay_queries=max_replay_queries,max_combined_bytes=max_combined_bytes,max_work_bytes=max_work_bytes,mixed=True,morph=True)

def _build_scene_writer(source,*,request_bytes,request_sha256,source_origin_bytes,max_bytes,max_vertices,max_faces,max_replay_queries,max_combined_bytes,max_work_bytes,mixed,morph):
    r=strict_request(request_bytes,request_sha256,source_origin_bytes,mixed=mixed,morph=morph)
    need(type(max_bytes) is int and 1<=max_bytes<=128*1024**2 and type(max_vertices) is int and 3<=max_vertices<=131072 and type(max_faces) is int and 1<=max_faces<=262144 and type(max_replay_queries) is int and 1<=max_replay_queries<=10_000_000 and type(max_combined_bytes) is int and 1<=max_combined_bytes<=384*MIB and type(max_work_bytes) is int and 1<=max_work_bytes<=1024*MIB,'BUDGET')
    actor=r['actor_key'];dep=r['dependencies'];sha=r['source_sha256']
    # This is a real pinned HOLD marker, not an independently approved rights
    # review. Existing raw reader takes a syntactic review SHA and still returns
    # all rights/training/admission fields false.
    hold=jsonbytes({'schema':'SOURCE_RIGHTS_HOLD_V1','source_sha256':sha,'source_origin_sha256':r['source_origin_sha256'],'status':r['rights_status'],'training_authorized':False,'editable_output_authorized':False})
    # Strict source JSON and arithmetic resource/scope preflight BEFORE the
    # existing source parser and any mesh/aux/dense membership allocations.
    pre_doc=strict_source_json(source,sha,max_bytes,dep)
    selected,active,plan=_source_preflight(pre_doc,r,max_bytes,max_vertices,max_faces,max_replay_queries,max_combined_bytes,max_work_bytes,len(request_bytes)+len(source_origin_bytes),mixed=mixed,morph=morph)
    with pinned_native_gltf_snapshot_v8(source,source_sha256=sha,dependencies=dep,max_bytes=max_bytes) as (p,doc):
        need(doc==pre_doc,'SOURCE_JSON_PARSER_DRIFT');del pre_doc
        _verify_snapshot_external_buffer_lengths(p,doc)
        g=SourceGLTF(p);nodes=doc['nodes'];skins=doc.get('skins',[])
        # Existing native pure-skin candidate provides geometry/address/graph
        # cross-check and identity for strict public animation evaluator.
        if mixed:
            a=raw_typed_scene_catalog_v1(g,doc,selected,active,max_vertices=max_vertices,max_faces=max_faces)
            records=a['primitive_records'];vertices=a['vertices'];faces=a['faces'];base=None
            palette=a['palette_node_ids'];IBM=a['inverse_bind'];parent=a['parent_ids'];order=forest_order(parent);n=len(parent);K=len(palette);nv=len(vertices);nf=len(faces)
        else:
            base=read_native_source_scene_v8(source,source_sha256=sha,dependencies=dep,manifest_sha256=request_sha256,
              actor_key=actor,family_key=r['family_key'],split='UNSEEN_TEST',rights_review_sha256=H(hold),scene_index=r['scene_index'],max_bytes=max_bytes,max_vertices=max_vertices,max_faces=max_faces)
            a=base['arrays'];ident=base['identity']
            need(all(base[k] is False for k in ('source_rights_qualified','family_split_approved','default_pose_independently_replayed','teacher_admission')),'NATIVE_AUTHORITY')
            need(ident['skin_input_gauge']=='COMMON_RAW_MESH_LOCAL_LBS','RAW_GAUGE_REQUIRED')
            need(np.all(a['support']) and np.array_equal(np.unique(a['faces']),np.arange(len(a['bind_vertices']))),'UNSUPPORTED_OR_UNUSED_SOURCE_ROWS_HOLD')
            palette=a['palette_node_ids'];IBM=a['inverse_bind'];parent=a['parent_ids'].astype(np.int32);order=forest_order(parent);n=len(parent);K=len(palette)
            vertices=a['bind_vertices'].astype(np.float64);faces=a['faces'].astype(np.int32);nv=len(vertices);nf=len(faces)
            records=ident['primitive_records']
        need(nv==plan["vertex_rows"] and nf==plan["faces"] and n==plan["graph_nodes"] and K==plan["skin_slots"],"RESOURCE_PLAN_DRIFT")
        state_count=1+sum(len(c["times_seconds"]) for c in r["clips"])
        need(state_count*n<=262144 and state_count*(nv+nf)<=max_replay_queries,"REPLAY_BUDGET_HOLD")
        ptr_parts=[np.array([0],np.int64)];col_parts=[];val_parts=[];nnz=0;vertex_address=[];face_address=[];aux={};auxmeta=[];raw_blocks=[];row_offset=0
        all_lanes={'NORMAL','TANGENT','TEXCOORD_0','TEXCOORD_1','COLOR_0','COLOR_1'}
        operators=[];rigid_nodes=[]
        for pr in records:
            attrs=pr['attributes'];all_lanes.update(k for k in attrs if k.startswith(('TEXCOORD_','COLOR_')))
        need(len(all_lanes)<=20,'AUX_LANE_BUDGET')
        for j,pr in enumerate(records):
            off=pr['vertex_start'];cnt=pr['vertex_count']; fcnt=pr['face_count'];attrs=pr['attributes']
            need(off==row_offset and (pr['skin'] in (None,0) if mixed else pr['skin']==0),'OCCURRENCE_SCOPE')
            row_offset+=cnt; vertex_address.append(np.c_[np.full(cnt,pr["node"],np.int32),np.full(cnt,pr["primitive"],np.int32),np.arange(cnt,dtype=np.int32)]);face_address.append(np.c_[np.full(fcnt,pr["node"],np.int32),np.full(fcnt,pr["primitive"],np.int32),np.arange(fcnt,dtype=np.int32)])
            order_sets=sorted(int(x.split('_')[1]) for x in attrs if x.startswith('JOINTS_'))
            is_skin=pr['skin']==0
            operators.append(np.full(cnt,0 if is_skin else 2,np.int8));rigid_nodes.append(np.full(cnt,-1 if is_skin else pr['node'],np.int32))
            if not is_skin:
                need(mixed and not order_sets,'RIGID_SKIN_ATTRIBUTE_AMBIGUITY_HOLD')
                ptr_parts.append(np.full(cnt,nnz,np.int64));raw_blocks.append((vertices[off:off+cnt],None,None,pr['node']))
            else:
                J=[];V=[]
                for k in order_sets:
                    js=_checked_accessor(g,attrs['JOINTS_'+str(k)],max_vertices);vs=_checked_accessor(g,attrs['WEIGHTS_'+str(k)],max_vertices)
                    need(js.shape==vs.shape==(cnt,4) and js.dtype.kind in 'iu' and vs.dtype.kind=='f','RAW_SLOT_DOMAIN')
                    J.append(js);V.append(vs)
                    aux[f'p{j}_JOINTS_{k}']=js;aux[f'p{j}_WEIGHTS_{k}']=vs
                J=np.concatenate(J,axis=1);V=np.concatenate(V,axis=1).astype(np.float64);need(np.all((J>=0)&(J<K)) and np.all(V>=0),'RAW_SLOT_DOMAIN')
                cc=np.sum(V>0,axis=1);need(np.all(cc>0),'ZERO_SUPPORT_HOLD')
                sorted_positive=np.sort(np.where(V>0,J,K),axis=1)
                need(not np.any((sorted_positive[:,1:]==sorted_positive[:,:-1])&(sorted_positive[:,1:]<K)),'DUPLICATE_POSITIVE_SLOT_HOLD')
                pp=nnz+np.cumsum(cc,dtype=np.int64);ptr_parts.append(pp);nnz=int(pp[-1]);col_parts.append(J[V>0].astype(np.int32));val_parts.append(V[V>0]);raw_blocks.append((vertices[off:off+cnt],J,V,None))
            lanes={}
            for k in sorted(all_lanes):
                if k in attrs:
                    v=_checked_accessor(g,attrs[k],max_vertices);need(len(v)==cnt,'AUX_ADDRESS')
                    if k.startswith("COLOR_"):need(np.all((v>=0)&(v<=1)),"COLOR_VALUE_DOMAIN_HOLD")
                    key=f'p{j}_{k}';aux[key]=v;lanes[k]={'present':True,'key':key,'accessor':attrs[k],'rows':cnt}
                else:lanes[k]={'present':False,'rows':0}
            auxmeta.append({'node':pr['node'],'primitive':pr['primitive'],'vertex_start':off,'vertex_count':cnt,'lanes':lanes,'raw_slot_accessor_ids':{k:attrs[k] for k in attrs if k.startswith(('JOINTS_','WEIGHTS_'))}})
        A=np.concatenate(vertex_address);F=np.concatenate(face_address);ptr=np.concatenate(ptr_parts);cols=np.concatenate(col_parts) if col_parts else np.empty(0,np.int32);rawvals=np.concatenate(val_parts) if val_parts else np.empty(0,np.float64);ops=np.concatenate(operators);rigid=np.concatenate(rigid_nodes)
        need(len(A)==nv and len(F)==nf and len(ptr)==nv+1,'OCCURRENCE_ALIGNMENT')
        if not mixed:
            c=csr_matrix((rawvals,cols,ptr),shape=(nv,K));d=csr_matrix((a['weights'],a['columns'],a['indptr']),shape=(nv,K));need((c-d).nnz==0,'NATIVE_WEIGHT_SEMANTIC_DRIFT')
        need(np.array_equal(A[faces][:,:,:2],np.broadcast_to(F[:,None,:2],(nf,3,2))),'FACE_PRIMITIVE')
        default=a['source_local'];w0=world_at(default,parent,order);need(np.max(abs(w0-a['default_world_raw']),initial=0)<1e-10,'DEFAULT_WORLD_DRIFT')
        if morph:
            mq,by_node=raw_typed_morph_catalog_v1(g,doc,records,plan,max_vertices=max_vertices)
            cstore=dict(ids=np.full((len(r['clips']),len(mq['morph_control_default'])), -1,np.int32),interpolation=[],times=[],values=[],ti=[0],vi=[0])
            coeffs=[mq['morph_control_default'].copy()]
        def direct(w,coeff=None):
            m=w[palette]@IBM; out=[]; offset=0
            if morph:
                xx=vertices.copy();need(coeff is not None,'MORPH_COEFFICIENT_DRIFT')
                bo=mq['morph_basis_offsets'];br=mq['morph_basis_vertex_rows'];bp=mq['morph_basis_position']
                for ti,ci in enumerate(mq['morph_target_control']):
                    slc=slice(bo[ti],bo[ti+1]);xx[br[slc]]+=coeff[ci]*bp[slc]
                need(np.isfinite(xx).all(),'MORPH_NONFINITE')
            for x,j,v,node in raw_blocks:
                if morph:x=xx[offset:offset+len(x)];offset+=len(x)
                if j is None:
                    out.append(x@w[node,:3,:3].T+w[node,:3,3]);continue
                for lo in range(0,len(x),8192):
                    sl=slice(lo,lo+8192);h=np.c_[x[sl],np.ones(len(x[sl]))];out.append(np.einsum('nkab,nb,nk->na',m[j[sl]],h,v[sl]/v[sl].sum(1,keepdims=True))[:,:3])
            return np.concatenate(out)
        ref=direct(w0,mq['morph_control_default'] if morph else None);states=[[-1.,0.]];locals_=[default];worlds=[w0];animated=set();clips=[]
        for cr,clip in zip(r['clips'],doc.get('animations',[])):
            k=cr['clip_index'];times=np.asarray(cr['times_seconds'],np.float64)
            # Do not change existing evaluator's strict source key-time hull.
            if morph:
                local,cf,tracks,mtracks=validated_typed_morph_clip_v1(g,clip,nodes,times,default,by_node,mq,k,cstore)
                coeffs.extend(cf);w=np.asarray([world_at(z,parent,order) for z in local]);ev=None;diff=None
                need(np.isfinite(w).all(),'MOTION_WORLD_DRIFT')
            elif mixed:
                tracks=validated_native_trs_tracks_v8(g,clip,nodes,times)
                local=evaluated_locals_from_validated_tracks(g,clip,nodes,times,default,tracks_verified=tracks,allow_finite_singular=True)
                w=np.asarray([world_at(z,parent,order) for z in local])
                need(np.isfinite(w).all(),'MOTION_WORLD_DRIFT')
                ev=None;diff=None
            else:
                ev=evaluate_native_gltf_animation_v8(source,raw_candidate=base,clip_index=k,times=times,max_bytes=max_bytes)
                local=evaluated_locals_from_validated_tracks(g,clip,nodes,times,default)
                w=np.asarray([world_at(z,parent,order) for z in local])
                diff=float(np.max(abs(w-ev['world']),initial=0));need(diff<1e-10 and ev['teacher_admission'] is False,'MOTION_WORLD_DRIFT')
            for ch in clip['channels']:
                if not morph or ch['target']['path']!='weights':animated.add(ch['target']['node'])
            states.extend([[k,float(t)] for t in times]);locals_.extend(local);worlds.extend(w)
            if morph:
                clips.append({'clip_index':k,'name':clip.get('name'),'times_seconds':times.tolist(),'raw_validated_trs_track_count':len(tracks),'raw_validated_morph_scalar_track_count':len(mtracks),'independent_evaluator_review_required':True})
            elif mixed:
                clips.append({'clip_index':k,'name':clip.get('name'),'times_seconds':times.tolist(),'raw_validated_trs_track_count':len(tracks),'independent_evaluator_review_required':True})
            else:
                clips.append({'clip_index':k,'name':clip.get('name'),'times_seconds':times.tolist(),'native_evaluator_sha256':ev['candidate_sha256'],'world_max_abs':diff})
        states=np.asarray(states,np.float64);locals_=np.asarray(locals_,np.float64);S=len(states)
        scope_nodes=sorted(set(A[:,0]));need(len(scope_nodes)==plan["scope_count"] and nv*len(scope_nodes)==plan["membership_bytes"],"SCOPE_PLAN_DRIFT");sc=np.searchsorted(scope_nodes,F[:,0]).astype(np.int32);mem=np.zeros((nv,len(scope_nodes)),bool);mem[faces.ravel(),np.repeat(sc,3)]=True
        need(np.all(mem.sum(1)==1),'SCOPE_MEMBERSHIP')
        q=dict(contract_version=np.array(3),policy=np.array('SOURCE_SUPERVISION_RESEARCH_ONLY_NO_IMAGE_INFERENCE'),morph_composition=np.array('SOURCE_BIND_PLUS_TYPED_MORPH_THEN_NATIVE_OPERATOR'),source_sha256=np.array(sha),source_vertex_address=A,source_face_address=F,faces=faces,face_material_source_id=a['material_ids'].astype(np.int32),source_bind_xyz=vertices,reference_world_xyz=ref,reference_state_index=np.array(0),source_states=states,source_local_states=locals_,source_parent=parent,source_topological_order=order,source_skin_palette=palette.astype(np.int32),source_inverse_bind=IBM,source_skin_indptr=ptr,source_skin_columns=cols,source_skin_raw_values=rawvals,operator_kind=ops,rigid_source_node=rigid,rigid_host_node=np.full(nv,-1,np.int32),scope_names=np.array([f'SOURCE_NODE_{k}_RAW_SCOPE' for k in scope_nodes]),face_scope=sc,vertex_scope_membership=mem,source_historical_transform=np.eye(4),source_role_candidate_names=np.array(ROLES),role_candidate_nodes=np.full(19,-1,np.int32),role_candidate_known=np.zeros(19,bool),role_ancestry_conflict=np.zeros(19,bool),role_teacher_mask=np.zeros(19,bool),face_slr_candidate=np.full(nf,-1,np.int32),face_teacher_mask=np.zeros(nf,bool),source_skin_teacher_mask=np.zeros(nv,bool),teacher_admission=np.array(False),training_admission=np.array(False),production_admission=np.array(False),source_skin_slot_skin_id=np.zeros(K,np.int32),source_skin_slot_index=np.arange(K,dtype=np.int32),source_vertex_skin_id=np.where(ops==0,0,-1).astype(np.int32),morph_control_addresses=np.empty((0,2),np.int32),morph_control_default=np.empty(0),morph_control_curve_ids=np.empty((len(clips),0),np.int32),morph_target_addresses=np.empty((0,3),np.int32),morph_target_control=np.empty(0,np.int32),morph_target_position_accessor=np.empty(0,np.int32),morph_target_normal_accessor=np.empty(0,np.int32),morph_basis_offsets=np.array([0],np.int64),morph_basis_vertex_rows=np.empty(0,np.int64),morph_basis_position=np.empty((0,3)),morph_basis_normal=np.empty((0,3)),morph_curve_time_offsets=np.array([0],np.int64),morph_curve_value_offsets=np.array([0],np.int64),morph_curve_times=np.empty(0),morph_curve_values=np.empty(0),morph_curve_interpolation=np.empty(0,dtype='U16'),morph_control_coefficients=np.empty((S,0)),source_animated_local_nodes=np.asarray(sorted(animated),np.int32),rigid_graph_host_node=np.full(nv,-1,np.int32),rigid_graph_mesh_nodes=np.empty(0,np.int32),rigid_graph_hosts=np.empty(0,np.int32),rigid_graph_path_offsets=np.array([0],np.int64),rigid_graph_path_nodes=np.empty(0,np.int32))
        if morph:
            need(len(cstore['interpolation'])==plan['morph_curve_count'] and cstore['ti'][-1]==plan['morph_key_count'] and cstore['vi'][-1]==plan['morph_value_count'],'MORPH_CURVE_PLAN_DRIFT')
            q.update(mq,morph_control_curve_ids=cstore['ids'],morph_curve_time_offsets=np.asarray(cstore['ti'],np.int64),morph_curve_value_offsets=np.asarray(cstore['vi'],np.int64),morph_curve_times=np.concatenate(cstore['times']) if cstore['times'] else np.empty(0),morph_curve_values=np.concatenate(cstore['values']) if cstore['values'] else np.empty(0),morph_curve_interpolation=np.asarray(cstore['interpolation'],dtype='U16'),morph_control_coefficients=np.asarray(coeffs,np.float64))
        need(set(q)==set(_BASE+_MORPH+_HOST),'TYPED_FIELDS')
        need(_array_member_upper(q)<=plan["packet_raw_upper"] and _array_member_upper(q)<=MAX_PACKET_BYTES,"PACKET_PREFLIGHT_DRIFT")
        packet=npzbytes(q);manifest=jsonbytes({'schema':'MARS_TYPED_SOURCE_OPERATOR_V1','source_only':True,'teacher_admission':False,'training_admission':False,'production_admission':False,'legal_control_claim':False,'actors':{actor:{'version':3,'source_sha256':sha,'sha256':H(packet),'bytes':len(packet),'file':'INDEXED_SOURCE_OPERATOR.npz'}}})
        aux.update(source_vertex_address=A,source_face_address=F,source_sha256=np.array(sha),source_node_names=np.array([node.get('name','') for node in nodes]))
        need(_array_member_upper(aux)<=plan["aux_raw_upper"],"AUX_PREFLIGHT_DRIFT")
        sidecar=npzbytes(aux)
        meta_dict={'schema':'MARS_RAW_APPEARANCE_SIDECAR_CANDIDATE_V1','source_sha256':sha,'packet_sha256':H(packet),'source_request_sha256':request_sha256,'sidecar_sha256':H(sidecar),'primitive_records':auxmeta,'teacher_admission':False}
        if mixed:
            meta_dict.update(source_scope_policy='ALL_ACTIVE_SCENE_MESH_PRIMITIVES',raw_occurrence_catalog=records,raw_mesh_node_inventory=[{'node':i,'mesh':node['mesh'],'skin':node.get('skin'),'active':i in active} for i,node in enumerate(nodes) if 'mesh' in node])
            meta_dict['raw_skin_skeleton']={'present':bool(skins and 'skeleton' in skins[0]),'raw_node':skins[0]['skeleton'] if skins and 'skeleton' in skins[0] else None}
        if morph:
            defaults_meta=[]
            for ni,cols0 in by_node.items():
                node=nodes[ni];mesh=doc['meshes'][node['mesh']]
                defaults_meta.append({'raw_node':ni,'node_weights_present':'weights' in node,'mesh_weights_present':'weights' in mesh,'default_source':'NODE_WEIGHTS' if 'weights' in node else 'MESH_WEIGHTS' if 'weights' in mesh else 'IMPLICIT_SOURCE_ZERO','control_count':len(cols0)})
            meta_dict.update(raw_morph_basis_in_typed_packet=True,morph_control_and_target_domain='EXACT_RAW_NODE_AND_PRIMITIVE_TARGET_OCCURRENCES',raw_morph_defaults=defaults_meta,posed_normal_direction_evidence=False)
        meta=jsonbytes(meta_dict)
        need(max_bytes+len(request_bytes)+len(source_origin_bytes)+len(packet)+len(manifest)+len(sidecar)+len(meta)<=max_combined_bytes,"SERIALIZED_BYTE_BUDGET_HOLD")
        # Reload actual unchanged typed owner before returning byte candidates.
        # All sourced motion states, exact native rows and all face P1.
        with TemporaryDirectory(prefix='mars-single-skin-writer-') as d:
            p=Path(d);(p/'MANIFEST.json').write_bytes(manifest);(p/'INDEXED_SOURCE_OPERATOR.npz').write_bytes(packet)
            op=load_mars_typed_source_v1(p,actor,source_manifest_sha256=H(manifest),purpose=SOURCE_PURPOSE)
            nmax=0.;pmax=0.;idx=np.arange(nf,dtype=np.int32);bary=np.broadcast_to([.2,.3,.5],(nf,3)).copy()
            for j,w in enumerate(worlds):
                y=direct(w,q['morph_control_coefficients'][j] if morph else None);yy=op.posed_vertices(j,frame='source',pose_scope_sha256=op.source_binding.pose_scope_sha256,frame_scope_sha256=op.frame_scope_sha256('source'))
                zz=op.surface_points(idx,bary,pose_index=j,frame='source',face_corner_scope_sha256=op.source_binding.face_corner_scope_sha256,pose_scope_sha256=op.source_binding.pose_scope_sha256,frame_scope_sha256=op.frame_scope_sha256('source'))
                nmax=max(nmax,float(np.max(np.linalg.norm(y-yy,axis=1),initial=0)))
                pmax=max(pmax,float(np.max(np.linalg.norm(zz-np.einsum('ni,nij->nj',bary,y[faces]),axis=1),initial=0)))
            need(nmax<1e-10 and pmax<1e-10,'TYPED_REPLAY_DRIFT')
            scope=op.source_binding.source_scope_sha256; frame=str(op.mars_frame_status)
        receipt={'schema':'MARS_SINGLE_SKIN_SOURCE_WRITE_CANDIDATE_RECEIPT_V1','source_only':True,'source_sha256':sha,'source_origin_sha256':r['source_origin_sha256'],'request_sha256':request_sha256,'rights_hold_sha256':H(hold),'native_candidate_sha256':None if mixed else base['candidate_sha256'],'packet_sha256':H(packet),'manifest_sha256':H(manifest),'source_scope_sha256':scope,'sidecar_sha256':H(sidecar),'sidecar_meta_sha256':H(meta),'source_frame_status':frame,'source_scope_policy':'EXPLICIT_SELECTED_SCENE_ALL_ACTIVE_SKINNED_MESHES_OR_HOLD','inactive_mesh_nodes':[i for i,n0 in enumerate(nodes) if 'mesh' in n0 and i not in active],'reference_policy':r['reference_policy'],'reference_state_index':0,'graph_nodes':n,'palette':K,'vertices':nv,'faces':nf,'states':S,'clips':clips,'native_replay_max_l2':nmax,'P1_replay_max_l2':pmax,'native_comparisons':nv*S,'P1_comparisons':nf*S,'source_rights_qualified':False,'teacher_admission':False,'training_admission':False,'production_admission':False,'legal_control_claim':False,'independent_evaluator_review_required':True,'RGB_actual_pose_pairs':0,'resource_budget':plan}
        if mixed:
            receipt.update(schema='MARS_TYPED_SCENE_SOURCE_WRITE_CANDIDATE_RECEIPT_V1',source_scope_policy='EXPLICIT_SELECTED_SCENE_ALL_ACTIVE_MESHES_OR_HOLD',raw_skin_rows=int(np.count_nonzero(ops==0)),raw_rigid_native_rows=int(np.count_nonzero(ops==2)),raw_positive_skin_entries=len(rawvals),full_scene_occurrence_catalog_sha256=H(jsonbytes(records)),native_candidate_sha256=None,typed_direct_source_trs_only=True)
        if morph:
            receipt.update(schema='MARS_TYPED_MORPH_SOURCE_WRITE_CANDIDATE_RECEIPT_V1',typed_direct_source_trs_only=False,typed_pre_operator_morph=True,morph_control_count=len(q['morph_control_addresses']),morph_target_count=len(q['morph_target_addresses']),morph_basis_rows=len(q['morph_basis_vertex_rows']),morph_curve_count=len(q['morph_curve_interpolation']),morph_coeff_min=float(q['morph_control_coefficients'].min()),morph_coeff_max=float(q['morph_control_coefficients'].max()),morph_position_absmax=float(abs(q['morph_basis_position']).max()),morph_normal_absmax=float(abs(q['morph_basis_normal']).max()),posed_normal_direction_evidence=False)
        rb=jsonbytes(receipt)
        if mixed:
            need(len(meta)+len(rb)+len(manifest)+len(hold)<=plan['metadata_upper'],'METADATA_PREFLIGHT_DRIFT')
            need(max_bytes+len(request_bytes)+len(source_origin_bytes)+len(packet)+len(manifest)+len(sidecar)+len(meta)+len(hold)+len(rb)<=max_combined_bytes,'SERIALIZED_BYTE_BUDGET_HOLD')
        return {'INDEXED_SOURCE_OPERATOR.npz':packet,'MANIFEST.json':manifest,'RAW_AUXILIARY_SOURCE.npz':sidecar,'RAW_AUXILIARY_SOURCE.json':meta,'RIGHTS_HOLD.json':hold,'RECEIPT.json':rb}
