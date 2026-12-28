from pathlib import Path
from tempfile import TemporaryDirectory
import base64,json,struct,hashlib,copy,tempfile
from models.rss_vnext import mars_single_skin_source_writer_v1 as w
from models.rss_vnext.mars_single_skin_source_writer_v1 import _resource_budget,MIB
import numpy as np
from models.rss_vnext.mars_single_skin_source_writer_v1 import (build_source_only_writer_v1,strict_request,H,jsonbytes,SCHEMA,SOURCE_PURPOSE)
def source_doc(unused=False):
 views=[];access=[];buf=bytearray()
 def acc(a,typ,componentType):
  arr=np.asarray(a);pad=(-len(buf))%4;buf.extend(b'\0'*pad);off=len(buf);b=arr.tobytes(order='C');buf.extend(b)
  views.append({'buffer':0,'byteOffset':off,'byteLength':len(b)})
  access.append({'bufferView':len(views)-1,'componentType':componentType,'count':len(arr),'type':typ})
  return len(access)-1
 pos=acc(np.array([[0,0,0],[1,0,0],[0,1,0]]+([[2,2,0]] if unused else []),'<f4'),'VEC3',5126)
 joints=acc(np.array([[1,0,0,0],[1,0,0,0],[0,1,0,0]]+([[0,1,0,0]] if unused else []),'u1'),'VEC4',5121)
 weights=acc(np.array([[.25,.75,0,0],[.5,.5,0,0],[1,0,0,0]]+([[.5,.5,0,0]] if unused else []),'<f4'),'VEC4',5126)
 uv=acc(np.array([[0,0],[1,0],[0,1]]+([[1,1]] if unused else []),'<f4'),'VEC2',5126)
 ix=acc(np.array([0,1,2],'<u2'),'SCALAR',5123)
 ib=acc(np.tile(np.eye(4,dtype='<f4').reshape(1,16),(2,1)),'MAT4',5126)
 t=acc(np.array([.25,.75],'<f4'),'SCALAR',5126)
 tr=acc(np.array([[0,0,0],[.1,.2,.3]],'<f4'),'VEC3',5126)
 doc={'asset':{'version':'2.0'},'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':access,
      'nodes':[{'name':'root','children':[1]},{'name':'child'},{'mesh':0,'skin':0,'name':'mesh'}],
      'scenes':[{'nodes':[0,2]}],'scene':0,'meshes':[{'primitives':[{'attributes':{'POSITION':pos,'JOINTS_0':joints,'WEIGHTS_0':weights,'TEXCOORD_0':uv},'indices':ix}]}],
      'skins':[{'joints':[0,1],'inverseBindMatrices':ib}],
      'animations':[{'name':'actual_synthetic','samplers':[{'input':t,'output':tr,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':1,'path':'translation'}}]}]}
 return doc,bytes(buf),{'pos':pos,'joints':joints,'weights':weights}
def source_bytes(doc,buf,format):
 d=copy.deepcopy(doc)
 if format=='GLB':
  x=json.dumps(d,separators=(',',':')).encode();x+=b' '*((-len(x))%4);b=buf+b'\0'*((-len(buf))%4)
  return struct.pack('<4sII',b'glTF',2,12+8+len(x)+8+len(b))+struct.pack('<I4s',len(x),b'JSON')+x+struct.pack('<I4s',len(b),b'BIN\0')+b
 if format=='INLINE':d['buffers'][0]['uri']='data:application/octet-stream;base64,'+base64.b64encode(buf).decode()
 elif format=='EXTERNAL':d['buffers'][0]['uri']='asset.bin'
 return jsonbytes(d)
def request(raw,origin,deps):
 return {'schema':SCHEMA,'source_purpose':SOURCE_PURPOSE,'source_sha256':H(raw),'dependencies':deps,'source_origin_sha256':H(origin),'actor_key':'synthetic','family_key':'synthetic','scene_index':0,'reference_policy':'ORIGINAL_AUTHORED_DEFAULT_STATE_ONLY','clips':[{'clip_index':0,'times_seconds':[.25,.5,.75]}],'rights_status':'HOLD_UNREVIEWED_TRAINING_AND_EDITABLE_OUTPUT_RIGHTS','teacher_admission':False,'training_admission':False,'production_admission':False,'legal_control_claim':False}
def run(doc,buf,fmt='GLB',modify_req=None,modify_bytes=None,wrong_origin=False,wrong_pin=False,dependencies_override=None,max_replay_queries=10000000):
 origin=b'Synthetic generated data-free model; no real source rights claim.'
 with TemporaryDirectory() as x:
  p=Path(x);raw=source_bytes(doc,buf,fmt);source=p/('asset.glb' if fmt=='GLB' else 'asset.gltf');source.write_bytes(raw)
  deps={}
  if fmt=='EXTERNAL':(p/'asset.bin').write_bytes(buf);deps={'asset.bin':H(buf)}
  if dependencies_override is not None:deps=dependencies_override
  r=request(raw,origin,deps)
  if modify_req is not None:r=modify_req(r)
  rb=jsonbytes(r)
  if modify_bytes is not None:rb=modify_bytes(rb)
  return build_source_only_writer_v1(source,request_bytes=rb,request_sha256='0'*64 if wrong_pin else H(rb),source_origin_bytes=b'wrong' if wrong_origin else origin,max_bytes=100000,max_vertices=100,max_faces=100,max_replay_queries=max_replay_queries)
def _expect_hold(fn,why):
 try:fn()
 except (ValueError,RuntimeError,FileNotFoundError) as e:
  assert why in str(e),(why,str(e));return str(e)
 raise AssertionError('unexpected success '+why)


def test_exact_source_payload_and_contract():
    doc,b,ids=source_doc();res={}
    for f in ['GLB','INLINE','EXTERNAL']:
     out=run(doc,b,f);q=dict(np.load(__import__('io').BytesIO(out['INDEXED_SOURCE_OPERATOR.npz']),allow_pickle=False));receipt=json.loads(out['RECEIPT.json']);aux=json.loads(out['RAW_AUXILIARY_SOURCE.json'])
     assert q['source_skin_columns'].tolist()==[1,0,1,0,0] and q['source_skin_raw_values'].tolist()==[.25,.75,.5,.5,1.]
     assert receipt['states']==4 and receipt['teacher_admission'] is False and receipt['source_frame_status']=='HOLD_NO_VERIFIED_SOURCE_TO_MARS'
     assert aux['primitive_records'][0]['lanes']['TEXCOORD_0']['present'] and not aux['primitive_records'][0]['lanes']['COLOR_0']['present']
     res[f]='PASS exact raw unsorted positive slots, strict clip states, no false UV/color'
    res['request_pin']=_expect_hold(lambda:run(doc,b,wrong_pin=True),'REQUEST_PIN')
    res['origin_pin']=_expect_hold(lambda:run(doc,b,wrong_origin=True),'ORIGIN_PIN')
    res['source_pin']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'source_sha256':'0'*64}),'BYTE_DRIFT')
    res['rights_claim']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'training_admission':True}),'AUTHORITY_ESCALATION')
    res['reference_override']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'reference_policy':'force_T_pose'}),'REFERENCE_SCOPE')
    res['clip_hull']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'clips':[{'clip_index':0,'times_seconds':[0,.75]}]}),'ANIMATION_CLIP_TIME_HOLD')
    res['missing_clip']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'clips':[]}),'ALL_CLIPS_SCOPE_REQUIRED')
    res['duplicate_times']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'clips':[{'clip_index':0,'times_seconds':[.3,.3]}]}),'CLIP_TIME')
    res['forged_dep']=_expect_hold(lambda:run(doc,b,'EXTERNAL',dependencies_override={'asset.bin':'0'*64}),'BYTE_DRIFT')
    res['missing_dep']=_expect_hold(lambda:run(doc,b,'EXTERNAL',dependencies_override={}),'DEPENDENCY_SET_DRIFT')
    res['duplicate_json']=_expect_hold(lambda:run(doc,b,modify_bytes=lambda v:v[:-2]+b',"scene_index":0}\n'),'DUPLICATE_KEY')
    m=copy.deepcopy(doc);m['skins'].append(copy.deepcopy(m['skins'][0]));res['multi_skin']=_expect_hold(lambda:run(m,b),'ONLY_ONE_STANDARD_SKIN')
    m=copy.deepcopy(doc);m['nodes'][2].pop('skin');res['rigid']=_expect_hold(lambda:run(m,b),'RIGID_OR_MULTI_SKIN_SCOPE_HOLD')
    m=copy.deepcopy(doc);m['meshes'][0]['primitives'][0]['targets']=[{'POSITION':ids['pos']}];res['morph']=_expect_hold(lambda:run(m,b),'MORPH_SCOPE_HOLD')
    bb=bytearray(b);v=doc['bufferViews'][doc['accessors'][ids['joints']]['bufferView']];bb[v['byteOffset']]=0
    res['duplicate_positive_slot']=_expect_hold(lambda:run(doc,bytes(bb)),'DUPLICATE_POSITIVE_SLOT_HOLD')
    # Explicit absent UV passes with presence=false, not positive numeric target.
    m=copy.deepcopy(doc);m['meshes'][0]['primitives'][0]['attributes'].pop('TEXCOORD_0');out=run(m,b);assert not json.loads(out['RAW_AUXILIARY_SOURCE.json'])['primitive_records'][0]['lanes']['TEXCOORD_0']['present'];res['missing_UV_mask']='PASS absent only'
    u,ub,_=source_doc(unused=True)
    res['unused_vertex']=_expect_hold(lambda:run(u,ub),'UNSUPPORTED_OR_UNUSED_SOURCE_ROWS_HOLD')
    res['replay_budget']=_expect_hold(lambda:run(doc,b,max_replay_queries=1),'REPLAY_BUDGET_HOLD')
    res['invalid_budget']=_expect_hold(lambda:run(doc,b,max_replay_queries=True),'BUDGET')
    res['huge_time']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'clips':[{'clip_index':0,'times_seconds':[10**100]}]}),'CLIP_TIME')
    res['boolean_scene']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'scene_index':True}),'REFERENCE_SCOPE')
    res['path_actor']=_expect_hold(lambda:run(doc,b,modify_req=lambda r:{**r,'actor_key':'../x'}),'ACTOR_SCOPE')
    # Missing source material or normals is typed source-only, masks all false.
    assert len(res)==25


def test_preflight_scope_semantics_and_resource_arithmetic():
    D,B,ids=source_doc();writer=w.build_source_only_writer_v1
    origin=b'data-free independent source witness, rights HOLD';out={}
    def run(raw,fmt='GLTF',**kw):
     with tempfile.TemporaryDirectory() as t:
      p=Path(t)/('fixture.glb' if fmt=='GLB' else 'fixture.gltf');p.write_bytes(raw);rb=jsonbytes(request(raw,origin,{}))
      return writer(p,request_bytes=rb,request_sha256=H(rb),source_origin_bytes=origin,max_bytes=2*MIB,max_vertices=4096,max_faces=4096,**kw)
    def reject(label,fn,expected):
     try:fn()
     except ValueError as e:
      assert expected in str(e),(label,expected,str(e));out[label]=str(e);return
     raise AssertionError('unexpected pass '+label)
    # Five independent observed failures now reject.
    m=copy.deepcopy(D);m['nodes'].append({'name':'inactive_parent','children':[0],'translation':[4,0,0]})
    reject('inactive_parent',lambda:run(source_bytes(m,B,'INLINE')),'SELECTED_SCENE_ROOT_PARENT_HOLD')
    raw=source_bytes(D,B,'INLINE').replace(b'"scene": 0,',b'"scene": 1, "scene": 0,',1)
    reject('duplicate_source_key_gltf',lambda:run(raw),'SOURCE_DUPLICATE_JSON_KEY')
    # GLB duplicate JSON member with legal chunk length and physical buffer intact.
    raw=source_bytes(D,B,'GLB');jlen=struct.unpack_from('<I',raw,12)[0];j=raw[20:20+jlen].rstrip();j=j.replace(b'"scene":0,',b'"scene":1,"scene":0,',1);assert j.count(b'"scene":')==2;j+=b' '*((-len(j))%4);rest=raw[20+jlen:];dup=struct.pack('<4sII',b'glTF',2,20+len(j)+len(rest))+struct.pack('<I4s',len(j),b'JSON')+j+rest
    reject('duplicate_source_key_glb',lambda:run(dup,'GLB'),'SOURCE_DUPLICATE_JSON_KEY')
    raw=source_bytes(D,B,'INLINE').replace(b'"scene": 0,',b'"scene": 0, "extras":{"nonfinite":1e999},',1)
    reject('nonfinite_source_json',lambda:run(raw),'SOURCE_NONFINITE_JSON')
    m=copy.deepcopy(D);m['meshes'][0]['primitives'][0]['attributes']['COLOR_0']=m['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0']
    reject('invalid_COLOR_VEC2',lambda:run(source_bytes(m,B,'INLINE')),'AUX_LANE_SEMANTIC_HOLD')
    m=copy.deepcopy(D);m['nodes'] += [copy.deepcopy(m['nodes'][2]) for _ in range(256)];m['scenes'][0]['nodes'] += list(range(3,259));sh=[];oldzeros=np.zeros;oldreader=w.read_native_source_scene_v8
    def spy(shape,*a,**k):
     if isinstance(shape,tuple) and len(shape)==2 and shape[1]>=257:sh.append(shape)
     return oldzeros(shape,*a,**k)
    def fail_old(*a,**k):raise AssertionError('old importer called before preflight')
    np.zeros=spy;w.read_native_source_scene_v8=fail_old
    try:reject('scope257_no_allocation',lambda:run(source_bytes(m,B,'INLINE')),'SCOPE_BUDGET_HOLD')
    finally:np.zeros=oldzeros;w.read_native_source_scene_v8=oldreader
    assert not sh;out['scope257_dense_allocations_observed']=len(sh)
    m=copy.deepcopy(D);m['buffers'][0]['byteLength']=1
    reject('declared_buffer_overread',lambda:run(source_bytes(m,B,'INLINE')),'SOURCE_INLINE_LOGICAL_LENGTH_HOLD')
    # Additional strict extents/types.
    m=copy.deepcopy(D);m['bufferViews'][0]['byteStride']=1
    reject('invalid_stride',lambda:run(source_bytes(m,B,'INLINE')),'BUFFER_VIEW_STRIDE_HOLD')
    m=copy.deepcopy(D);m['accessors'][ids['pos']]['byteOffset']=4
    reject('accessor_declared_extent',lambda:run(source_bytes(m,B,'INLINE')),'ACCESSOR_DECLARED_EXTENT_HOLD')
    m=copy.deepcopy(D);m['meshes'][0]['primitives'][0]['attributes']['NORMAL']=m['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0']
    reject('normal_bad_width',lambda:run(source_bytes(m,B,'INLINE')),'AUX_LANE_SEMANTIC_HOLD')
    m=copy.deepcopy(D);m['meshes'][0]['primitives'][0]['attributes']['TANGENT']=ids['pos']
    reject('tangent_bad_width',lambda:run(source_bytes(m,B,'INLINE')),'AUX_LANE_SEMANTIC_HOLD')
    m=copy.deepcopy(D);m['meshes'][0]['primitives'][0]['attributes']['COLOR_0']=ids['joints']
    reject('color_invalid_unsigned_not_normalized',lambda:run(source_bytes(m,B,'INLINE')),'AUX_LANE_SEMANTIC_HOLD')
    # Valid inactive unrelated node inventory remains supported.
    m=copy.deepcopy(D);m['nodes'].append({'mesh':0,'skin':0,'name':'inactive'})
    v=run(source_bytes(m,B,'INLINE'));r=json.loads(v['RECEIPT.json']);assert r['inactive_mesh_nodes']==[3];out['inactive_unrelated']='PASS exact reported absent selected scene'
    # Validate arithmetic without huge arrays.
    args=dict(nv=131072,nf=262144,n=16384,K=4096,scopes=256,S=16,rawslots=131072*32,auxdata=128*MIB,aux_members=8000,node_name_bytes=16384*1024*4,max_bytes=128*MIB,declared_buffers=128*MIB,request_origin_bytes=17*MIB,max_replay_queries=10_000_000,max_combined_bytes=384*MIB,max_work_bytes=1024*MIB)
    reject('worst_case_combined_arithmetic',lambda:_resource_budget(**args),'COMBINED_BYTE_BUDGET_HOLD')
    small=dict(nv=3,nf=1,n=3,K=2,scopes=1,S=4,rawslots=12,auxdata=200,aux_members=10,node_name_bytes=30,max_bytes=2*MIB,declared_buffers=1000,request_origin_bytes=100,max_replay_queries=10_000_000,max_combined_bytes=384*MIB,max_work_bytes=1024*MIB)
    plan=_resource_budget(**small);assert plan['membership_bytes']==3;out['small_resource_arithmetic']=plan
    reject('bool_arithmetic',lambda:_resource_budget(**{**small,'nv':True}),'RESOURCE_INTEGER_DOMAIN')
    reject('float_arithmetic',lambda:_resource_budget(**{**small,'rawslots':3.0}),'RESOURCE_INTEGER_DOMAIN')
    reject('huge_python_int',lambda:_resource_budget(**{**small,'nv':10**100}),'RESOURCE_LIMITS')
    reject('combined_byte_low',lambda:run(source_bytes(D,B,'INLINE'),max_combined_bytes=1*MIB),'COMBINED_BYTE_BUDGET_HOLD')
    reject('work_byte_low',lambda:run(source_bytes(D,B,'INLINE'),max_work_bytes=1*MIB),'WORK_BYTE_BUDGET_HOLD')
    reject('bool_budget',lambda:run(source_bytes(D,B,'INLINE'),max_work_bytes=True),'BUDGET')
    assert len(out)==22


def test_preflight_physical_buffer_and_glb_framing():
    writer=w.build_source_only_writer_v1
    origin=b'data-free source-only rights HOLD';D,B,ids=source_doc();out={}
    def glb(doc,bins):
     j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4);chunks=struct.pack('<I4s',len(j),b'JSON')+j
     for b in bins:
      b=b+b'\0'*((-len(b))%4);chunks+=struct.pack('<I4s',len(b),b'BIN\0')+b
     return struct.pack('<4sII',b'glTF',2,12+len(chunks))+chunks
    def run(raw,fmt='GLTF',external=None):
     with TemporaryDirectory() as t:
      t=Path(t);p=t/('fixture.glb' if fmt=='GLB' else 'fixture.gltf');p.write_bytes(raw);deps={}
      if external is not None:(t/'asset.bin').write_bytes(external);deps={'asset.bin':H(external)}
      rb=jsonbytes(request(raw,origin,deps))
      return writer(p,request_bytes=rb,request_sha256=H(rb),source_origin_bytes=origin,max_bytes=200000,max_vertices=100,max_faces=100)
    def reject(label,fn,expected):
     try:fn()
     except ValueError as e:assert expected in str(e),(label,expected,str(e));out[label]=str(e);return
     raise AssertionError('unexpected pass '+label)
    # Original independent repeated external-buffer proof: no parser reads.
    m=copy.deepcopy(D);m['buffers'][0]['uri']='asset.bin';m['buffers'] += [{'byteLength':1,'uri':'asset.bin'} for _ in range(15)];external=B+b'\0'*(65536-len(B));old=Path.read_bytes;reads=[]
    def spy(p):
     b=old(p)
     if p.name=='asset.bin':reads.append(len(b))
     return b
    Path.read_bytes=spy
    try:reject('external_repeated_underdeclared',lambda:run(jsonbytes(m),external=external),'SOURCE_EXTERNAL_LOGICAL_LENGTH_HOLD')
    finally:Path.read_bytes=old
    assert not reads;out['external_repeated_reads_before_HOLD']=0
    # Equal actual sizes still reject repeated normalized references.
    m=copy.deepcopy(D);m['buffers'][0]['uri']='asset.bin';m['buffers'].append({'byteLength':len(B),'uri':'asset%2Ebin'})
    reject('external_normalized_duplicate',lambda:run(jsonbytes(m),external=B),'SOURCE_DUPLICATE_EXTERNAL_BUFFER_HOLD')
    m=copy.deepcopy(D);m['buffers'][0]['uri']='asset.bin'
    reject('external_single_padding',lambda:run(jsonbytes(m),external=B+b'\0'),'SOURCE_EXTERNAL_LOGICAL_LENGTH_HOLD')
    # Even after preliminary stat, exact immutable snapshot length checked.
    with TemporaryDirectory() as t:
     t=Path(t);(t/'asset.bin').write_bytes(B+b'\0')
     reject('verified_snapshot_length',lambda:w._verify_snapshot_external_buffer_lengths(t/'fixture.gltf',m),'SOURCE_EXTERNAL_LOGICAL_LENGTH_HOLD')
    # Original independent duplicate BIN proof and URI-less scope.
    m=copy.deepcopy(D);m['buffers'].append({'byteLength':4})
    reject('GLB_duplicate_BIN',lambda:run(glb(m,[B,b'\0'*4]),'GLB'),'SOURCE_GLB_MULTIPLE_BIN_HOLD')
    reject('GLB_two_uri_less_one_BIN',lambda:run(glb(m,[B]),'GLB'),'SOURCE_EMBEDDED_BUFFER_SCOPE_HOLD')
    reject('GLB_missing_BIN',lambda:run(glb(D,[]),'GLB'),'SOURCE_EMBEDDED_BUFFER_SCOPE_HOLD')
    # Exact GLB logical length and only zero alignment padding.
    m=copy.deepcopy(D);m['buffers'][0]['byteLength']=len(B)+1
    # One legal declared extra byte and 3 alignment zero bytes; no view overread.
    v=run(glb(m,[B+b'\0']),'GLB');assert json.loads(v['RECEIPT.json'])['teacher_admission'] is False;out['GLB_zero_padding']='PASS legal alignment padding'
    reject('GLB_nonzero_padding',lambda:run(glb(m,[B+b'\0'+b'\1'*3]),'GLB'),'SOURCE_GLB_LOGICAL_BIN_LENGTH_HOLD')
    reject('GLB_extra_BIN_bytes',lambda:run(glb(D,[B+b'\0'*4]),'GLB'),'SOURCE_GLB_LOGICAL_BIN_LENGTH_HOLD')
    # All-URI GLB with no BIN remains legal narrow profile, plus external source exact.
    m=copy.deepcopy(D);m['buffers'][0]['uri']='asset.bin';v=run(glb(m,[]),'GLB',external=B);assert json.loads(v['RECEIPT.json'])['teacher_admission'] is False;out['GLB_all_URI_no_BIN']='PASS'
    reject('GLB_unclaimed_BIN',lambda:run(glb(m,[B]),'GLB',external=B),'SOURCE_EMBEDDED_BUFFER_SCOPE_HOLD')
    # Inline exact decoded lengths and standard base64 validation.
    m=copy.deepcopy(D);raw=source_bytes(m,B,'INLINE');doc=json.loads(raw);doc['buffers'][0]['byteLength']-=1
    reject('inline_underdeclared',lambda:run(jsonbytes(doc)),'SOURCE_INLINE_LOGICAL_LENGTH_HOLD')
    doc=json.loads(raw);doc['buffers'][0]['uri']=doc['buffers'][0]['uri'][:-1]+'!'
    reject('inline_invalid_base64',lambda:run(jsonbytes(doc)),'SOURCE_INLINE_ENCODING_HOLD')
    # Declared view extent validation still independently required even when exact physical buffer length valid.
    m=copy.deepcopy(D);m['bufferViews'][0]['byteLength']=len(B)+1
    reject('declared_view_overread_exact_buffer',lambda:run(source_bytes(m,B,'INLINE')),'DECLARED_BUFFER_VIEW_BOUNDS_HOLD')
    assert len(out)==16
