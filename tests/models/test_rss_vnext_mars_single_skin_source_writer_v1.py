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


def test_full_typed_scene_mixed_source_contract():
    import io
    D,B,ids=source_doc();out={}
    def inputs(doc,raw=None,external=None,fmt='GLB',req_edit=None):
     with TemporaryDirectory() as x:
      p=Path(x);origin=b'Synthetic typed source-only; rights HOLD'
      raw=source_bytes(doc,B,fmt) if raw is None else raw
      path=p/('asset.glb' if fmt=='GLB' else 'asset.gltf');path.write_bytes(raw);deps={}
      if external is not None:(p/'asset.bin').write_bytes(external);deps={'asset.bin':H(external)}
      r=request(raw,origin,deps);r['schema']=w.TYPED_SCENE_SCHEMA
      if req_edit:req_edit(r)
      rb=jsonbytes(r)
      return w.build_typed_scene_source_writer_v1(path,request_bytes=rb,request_sha256=H(rb),source_origin_bytes=origin,max_bytes=200000,max_vertices=4096,max_faces=4096)
    def parse(r):
     q=dict(np.load(io.BytesIO(r['INDEXED_SOURCE_OPERATOR.npz']),allow_pickle=False));m=json.loads(r['RAW_AUXILIARY_SOURCE.json']);rc=json.loads(r['RECEIPT.json'])
     assert not any(rc[k] for k in ('source_rights_qualified','teacher_admission','training_admission','production_admission','legal_control_claim'))
     assert not any(q[k].any() for k in ('role_teacher_mask','face_teacher_mask','source_skin_teacher_mask'))
     assert rc['source_frame_status']=='HOLD_NO_VERIFIED_SOURCE_TO_MARS'
     return q,m,rc
    def result(n,fn):
     try:out[n]=fn()
     except Exception as ex:out[n]={'status':'UNEXPECTED_FAIL','error':repr(ex)};raise
     
    def reject(n,fn,match):
     try:fn()
     except ValueError as x:
      assert match in str(x),(n,match,str(x));out[n]={'status':'HOLD','reason':str(x)};return
     raise AssertionError('unexpected accept '+n)
    def mixed():
     M=copy.deepcopy(D);pr=copy.deepcopy(M['meshes'][0]['primitives'][0])
     pr['attributes'].pop('JOINTS_0');pr['attributes'].pop('WEIGHTS_0');M['meshes'].append({'primitives':[pr]})
     M['nodes'].append({'name':'rigid_native','mesh':1,'translation':[2,0,0]});M['nodes'][1]['children']=[3]
     return M
    def positive():
     q,m,rc=parse(inputs(mixed()))
     assert q['operator_kind'].tolist()==[0,0,0,2,2,2]
     assert q['source_vertex_skin_id'].tolist()==[0,0,0,-1,-1,-1]
     assert np.all(np.diff(q['source_skin_indptr'])[-3:]==0)
     assert np.array_equal(q['source_bind_xyz'][:3],q['source_bind_xyz'][3:])
     assert q['source_vertex_address'][:3,0].tolist()==[2]*3 and q['source_vertex_address'][3:,0].tolist()==[3]*3
     assert rc['raw_skin_rows']==rc['raw_rigid_native_rows']==3
     assert len(m['raw_occurrence_catalog'])==2
     assert rc['native_replay_max_l2']<1e-12
     return {'status':'PASS','typed_skin':3,'rigid':3,'raw_positive_entries':int(q['source_skin_indptr'][-1])}
    result('synthetic_mixed_shared_accessors_preserve_occurrence',positive)
    def rigid_only():
     M=mixed();M['nodes'][2].pop('mesh');M['nodes'][2].pop('skin');M.pop('skins')
     q,m,rc=parse(inputs(M));assert len(q['source_skin_palette'])==len(q['source_skin_columns'])==len(q['source_inverse_bind'])==0
     assert np.all(q['operator_kind']==2) and np.all(np.diff(q['source_skin_indptr'])==0) and rc['raw_rigid_native_rows']==3
     return {'status':'PASS','skin_slots':0,'rigid_rows':3,'states':rc['states']}
    result('pure_rigid_zero_skin_namespace',rigid_only)
    def singular():
     M=mixed();M['nodes'][3]['scale']=[0,1,1]
     # Raw authored singular rigid native parent action; source position x collapse only. No inverse/gauge.
     q,m,rc=parse(inputs(M));assert np.all(q['source_local_states'][:,3,0,0]==0)
     assert rc['native_replay_max_l2']<1e-12 and q['operator_kind'][-1]==2
     return {'status':'PASS','singular_local_retained':True,'states':rc['states']}
    result('finite_singular_native_operator',singular)
    def dynamic():
     M=mixed();M['animations'][0]['channels'][0]['target']['node']=3
     q,m,rc=parse(inputs(M));assert np.array_equal(q['source_animated_local_nodes'],[3]);assert not np.array_equal(q['source_local_states'][0,3],q['source_local_states'][-1,3])
     assert np.all(q['operator_kind'][3:]==2) and np.all(q['rigid_host_node']==-1)
     return {'status':'PASS','dynamic_own_local_preserved':True}
    result('dynamic_rigid_child_no_host_collapse',dynamic)
    def inactive():
     M=mixed();M['nodes'].append({'mesh':1,'name':'inactive'})
     q,m,rc=parse(inputs(M));assert rc['inactive_mesh_nodes']==[4] and len(q['source_vertex_address'])==6 and len(q['source_parent'])==5
     assert [a['node'] for a in m['raw_mesh_node_inventory'] if not a['active']]==[4]
     return {'status':'PASS','inactive_inventory':[4],'graph_retained':5}
    result('inactive_mesh_inventory',inactive)
    M=mixed();M['nodes'][3]['mesh']=0;reject('rigid_with_skin_attributes',lambda:inputs(M),'RIGID_SKIN_ATTRIBUTE_AMBIGUITY_HOLD')
    M=mixed();M['nodes'][3]['skin']=0;reject('skin_node_missing_weight_attributes',lambda:inputs(M),'RAW_SLOT_DOMAIN')
    M=mixed();M['skins']*=2;reject('multi_skin',lambda:inputs(M),'ONLY_ONE_STANDARD_SKIN')
    M=mixed();M['meshes'][1]['primitives'][0]['targets']=[{'POSITION':ids['pos']}];reject('morph',lambda:inputs(M),'MORPH_SCOPE_HOLD')
    M=mixed();M['animations'][0]['channels'][0]['target']['path']='weights';reject('morph_animation',lambda:inputs(M),'ANIMATION_CHANNEL_DOMAIN_HOLD')
    M=mixed();M['nodes'][3]['scale']=[1,1];reject('malformed_TRS',lambda:inputs(M),'NODE_TRANSFORM_DOMAIN_HOLD')
    M=mixed();M['meshes'][1]['primitives'][0]['attributes']['_CUSTOM']=ids['pos'];reject('unsupported_attribute',lambda:inputs(M),'ATTRIBUTE_PROFILE_HOLD')
    M=mixed();M['animations'][0]['channels']*=2;reject('duplicate_track',lambda:inputs(M),'ANIMATION_CHANNEL_DOMAIN_HOLD')
    M=mixed();M['animations'][0]['samplers'][0]['output']=ids['pos'];reject('malformed_animation_extent',lambda:inputs(M),'ANIMATION_ACCESSOR_DOMAIN_HOLD')
    M=mixed();reject('prior_clip_hull',lambda:inputs(M,req_edit=lambda r:r['clips'][0].update(times_seconds=[0.,.75])),'ANIMATION_CLIP_TIME_HOLD')
    M=mixed();reject('selection_not_supported',lambda:inputs(M,req_edit=lambda r:r.update(included_mesh_nodes=[2])),'REQUEST_SCHEMA')
    M=mixed();reject('old_schema_not_accepted_by_new_entry',lambda:inputs(M,req_edit=lambda r:r.update(schema=w.SCHEMA)),'REQUEST_SCHEMA')
    M=mixed();reject('authority_not_supported',lambda:inputs(M,req_edit=lambda r:r.update(teacher_admission=True)),'AUTHORITY_ESCALATION')
    # Physical budget checks unchanged. No oversized allocation.
    M=mixed();M['buffers'][0]['uri']='asset.bin';M['buffers'] += [{'byteLength':1,'uri':'asset.bin'} for _ in range(15)]
    raw=jsonbytes(M);external=B+b'\0'*(65536-len(B));read=[];orig=Path.read_bytes
    def spy(p):
     q=orig(p)
     if p.name=='asset.bin':read.append(len(q))
     return q
    Path.read_bytes=spy
    try:reject('repeated_external_overread',lambda:inputs(M,raw=raw,fmt='EXTERNAL',external=external),'SOURCE_EXTERNAL_LOGICAL_LENGTH_HOLD')
    finally:Path.read_bytes=orig
    assert not read;out['repeated_external_overread']['external_reads']=len(read)
    M=mixed();M['nodes']+=[copy.deepcopy(M['nodes'][3]) for _ in range(255)];M['scenes'][0]['nodes']+=list(range(4,259));reject('scope_budget',lambda:inputs(M),'SCOPE_BUDGET_HOLD')
    assert len(out)==20

    def pos(label,skeleton=None,explicit=False):
     d=mixed()
     if explicit:d['skins'][0]['skeleton']=skeleton
     q,meta,rec=parse(inputs(d));assert meta['raw_skin_skeleton']=={'present':explicit,'raw_node':skeleton if explicit else None}
     assert rec['raw_rigid_native_rows']==3
     out[label]={'status':'PASS','raw_skeleton':meta['raw_skin_skeleton']}
    def neg(label,mut,reason):
     d=mixed();mut(d)
     try:inputs(d)
     except ValueError as e:assert reason in str(e),(label,reason,str(e));out[label]={'status':'HOLD','reason':str(e)};return
     raise AssertionError('unexpected PASS '+label)
    pos('absent_preserved')
    pos('explicit_joint_root',0,True)
    # Ancestor above common palette root, in selected source graph.
    d=mixed();d['nodes'].append({'children':[0],'name':'raw_superroot'});d['scenes'][0]['nodes']=[4,2];d['skins'][0]['skeleton']=4
    q,m,r=parse(inputs(d));assert m['raw_skin_skeleton']=={'present':True,'raw_node':4};out['explicit_ancestor_above_joint_root']={'status':'PASS','raw_skeleton':m['raw_skin_skeleton']}
    for label,v in [('unrelated_rigid',3),('outside',999),('bool',False),('null',None),('descendant_not_all',1)]:
     neg(label,lambda d,v=v:d['skins'][0].update(skeleton=v),'SKIN_SKELETON_ANCESTOR_HOLD')
    def disjoint(d):d['nodes'][0].pop('children');d['scenes'][0]['nodes'].append(1)
    neg('disjoint_palette_roots',disjoint,'SKIN_COMMON_ROOT_HOLD')
    assert len(out)==29


def test_full_valid_typed_morph_source_contract():
    from models.rss_vnext.mars_typed_source_operator_v1 import load_mars_typed_source_v1
    out={}
    def fixture(mode='CUBICSPLINE',only_morph=False,rigid=False,static=False):
     d,buf,ids=source_doc();raw=bytearray(buf)
     def acc(a,ty='SCALAR',ct=5126):
      a=np.asarray(a);raw.extend(b'\0'*((-len(raw))%4));off=len(raw);b=a.tobytes();raw.extend(b);d['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(b)));d['accessors'].append(dict(bufferView=len(d['bufferViews'])-1,componentType=ct,count=len(a),type=ty));return len(d['accessors'])-1
     delta=np.array([[.2,0,0],[0,.3,0],[0,0,.4]],dtype='<f4');normal=np.ones((3,3),dtype='<f4')*.125
     a=acc(delta,'VEC3');b=acc(normal,'VEC3');a2=acc(-delta,'VEC3')
     p=d['meshes'][0]['primitives'][0];p['attributes']['NORMAL']=acc(np.tile(np.array([0,0,1],'<f4'),(3,1)),'VEC3');p['targets']=[{'POSITION':a},{'NORMAL':b}]
     p2=copy.deepcopy(p);p2['targets'][0]['POSITION']=a2;d['meshes'][0]['primitives'].append(p2)
     d['meshes'][0]['weights']=[.7,.8];d['nodes'][2]['weights']=[.2,-.1];d['nodes'][0]['scale']=[2,3,4]
     if rigid:
      d['nodes'][2].pop('skin');d.pop('skins');d['nodes'][2]['scale']=[2,3,4]
      for p in d['meshes'][0]['primitives']:p['attributes'].pop('JOINTS_0');p['attributes'].pop('WEIGHTS_0')
     times=acc(np.array([0,2],'<f4'));v0=np.array([.1,-.2],'<f4');v1=np.array([.9,.4],'<f4');out0=np.array([.5,-.3],'<f4');in1=np.array([-.2,.6],'<f4')
     vals=np.array([[[0,0],v0,out0],[in1,v1,[0,0]]],'<f4') if mode=='CUBICSPLINE' else np.array([v0,v1],'<f4')
     vals_id=acc(vals.reshape(-1,1));clip=d['animations'][0]
     if only_morph:clip['channels']=[]
     clip['samplers'].append({'input':times,'output':vals_id,'interpolation':mode});clip['channels'].append({'sampler':1,'target':{'node':2,'path':'weights'}})
     if static:d['animations']=[]
     d['buffers'][0]['byteLength']=len(raw)
     return d,bytes(raw),dict(delta=delta,normal=normal,v0=v0,v1=v1,out0=out0,in1=in1,ids=ids,delta_id=a,normal_id=b,vals_id=vals_id)
    def run_morph(d,raw,reqfunc=None,max_replay_queries=10_000_000):
     with TemporaryDirectory() as t:
      p=Path(t);source=source_bytes(d,raw,'GLB');f=p/'source.glb';f.write_bytes(source);origin=b'Synthetic typed source only, rights HOLD';req=request(source,origin,{});req['schema']=w.MORPH_SCENE_SCHEMA;req['clips']=[{'clip_index':0,'times_seconds':[0.,.25,.5,.75,1.,2.]}] if d['animations'] else []
      if reqfunc:reqfunc(req)
      rb=jsonbytes(req);r=w.build_typed_morph_source_writer_v1(f,request_bytes=rb,request_sha256=H(rb),source_origin_bytes=origin,max_bytes=200000,max_vertices=100,max_faces=100,max_replay_queries=max_replay_queries)
      for k,v in r.items():(p/k).write_bytes(v)
      op=load_mars_typed_source_v1(p,'synthetic',source_manifest_sha256=H(r['MANIFEST.json']),purpose=w.SOURCE_PURPOSE)
      q=dict(np.load(p/'INDEXED_SOURCE_OPERATOR.npz',allow_pickle=False));meta=json.loads(r['RAW_AUXILIARY_SOURCE.json']);assert meta['raw_morph_defaults'][0]['default_source']=='NODE_WEIGHTS';y=np.array([op.posed_vertices(s) for s in range(len(q['source_states']))]);rec=json.loads(r['RECEIPT.json'])
      assert not any(rec[x] for x in ('source_rights_qualified','teacher_admission','training_admission','production_admission','legal_control_claim','posed_normal_direction_evidence'))
      return q,y,rec
    def expected(mode,t,a):
     if t==2:return a['v1'].astype(float)
     if mode=='STEP':return a['v0'].astype(float)
     u=t/2
     if mode=='LINEAR':return (1-u)*a['v0'].astype(float)+u*a['v1'].astype(float)
     # Independent polynomial coefficients in normalized interval, no shared _sample.
     y0=a['v0'].astype(float);y1=a['v1'].astype(float);m0=2*a['out0'].astype(float);m1=2*a['in1'].astype(float)
     return y0+m0*u+(3*(y1-y0)-2*m0-m1)*u*u+(2*(y0-y1)+m0+m1)*u*u*u
    def pos(mode,only_morph=False,rigid=False,static=False):
     d,raw,a=fixture(mode,only_morph,rigid,static);q,y,rec=run_morph(d,raw)
     assert q['morph_control_addresses'].tolist()==[[2,0],[2,1]]
     assert q['morph_target_addresses'].tolist()==[[2,0,0],[2,0,1],[2,1,0],[2,1,1]] and q['morph_target_control'].tolist()==[0,1,0,1]
     assert q['morph_control_default'].tolist()==[.2,-.1]
     assert q['morph_target_position_accessor'][1]==q['morph_target_position_accessor'][3]==-1
     assert q['morph_target_normal_accessor'][0]==q['morph_target_normal_accessor'][2]==-1
     coeff=np.array([np.array([.2,-.1])]+[expected(mode,float(t),a) for c,t in q['source_states'][1:]])
     ce=float(abs(coeff-q['morph_control_coefficients']).max());assert ce<1e-14
     # True source skin actions have common nonuniform root scale; morph must
     # precede both weighted transforms. Explicitly calculate without typed FK.
     S=np.array([2.,3.,4.]);J=np.array([[1,0],[1,0],[0,1]]);W=np.array([[.25,.75],[.5,.5],[1,0]])
     X=np.array([[0,0,0],[1,0,0],[0,1,0]],float);truth=[];wrong=[]
     for s,(c,t) in enumerate(q['source_states']):
      dv=np.concatenate([a['delta'],-a['delta']]).astype(float)*coeff[s,0]
      x=np.tile(X,(2,1));tchild=np.zeros(3) if c<0 or only_morph or static else np.array([.1,.2,.3],'<f4').astype(float)*np.clip((t-.25)/.5,0,1)*S
      trans=np.zeros_like(x) if rigid else np.tile(np.sum(W*(J==1),axis=1,keepdims=True)*tchild,(2,1))
      truth.append((x+dv)*S+trans);wrong.append(x*S+trans+dv)
     err=float(abs(y-np.asarray(truth)).max());wrongerr=float(abs(y-np.asarray(wrong)).max())
     assert err<1e-12 and wrongerr>.1
     return dict(status='PASS',mode=mode,states=rec['states'],controls=rec['morph_control_count'],target_count=rec['morph_target_count'],basis_rows=rec['morph_basis_rows'],curve_count=rec['morph_curve_count'],coeff_max=ce,native_direct_max=err,wrong_post_operator_max=wrongerr,rigid=rigid,only_morph=only_morph,static=static)
    for label,args in [('CUBIC_shared_node_two_primitives',('CUBICSPLINE',)),('LINEAR_shared_node_two_primitives',('LINEAR',)),('STEP_shared_node_two_primitives',('STEP',)),('morph_only_clip',('CUBICSPLINE',True)),('rigid_morph_before_direct',('CUBICSPLINE',True,True)),('nonzero_default_no_tracks',('LINEAR',True,False,True))]:
     out[label]=pos(*args);print(label,out[label],flush=True)
    def reject(label,mut,reason,reqfunc=None):
     d,b,a=fixture();d,b=mut(d,b,a)
     try:run_morph(d,b,reqfunc=reqfunc)
     except ValueError as x:assert reason in str(x),(label,reason,str(x));out[label]={'status':'HOLD','reason':str(x)};print(label,out[label]);return
     raise AssertionError('unexpected accept '+label)
    def edit(f):
     return lambda d,b,a:(f(d,a) or d,b)
    # Edit raw array in place for malformed zero-W control; lengths remain exact.
    def zero_w(d,b,a):
     rid=a['ids']['weights'];view=d['bufferViews'][d['accessors'][rid]['bufferView']];raw=bytearray(b);off=view['byteOffset'];raw[off:off+16]=b'\0'*16;return d,bytes(raw)
    reject('zero_W_skin_no_quarantine_fallback',zero_w,'ZERO_SUPPORT_HOLD')
    reject('inconsistent_primitive_targets',edit(lambda d,a:d['meshes'][0]['primitives'][1]['targets'].pop() and None),'MORPH_TARGET_COUNT_HOLD')
    reject('bad_NODE_default_shape',edit(lambda d,a:d['nodes'][2].update(weights=[.2])),'MORPH_DEFAULT_HOLD')
    reject('bad_mesh_default_even_override',edit(lambda d,a:d['meshes'][0].update(weights=[.2])),'MORPH_DEFAULT_HOLD')
    reject('tangent_target_unsupported',edit(lambda d,a:d['meshes'][0]['primitives'][0]['targets'][0].update(TANGENT=a['delta_id'])),'MORPH_TARGET_DOMAIN_HOLD')
    reject('bad_basis_shape',edit(lambda d,a:d['meshes'][0]['primitives'][0]['targets'][0].update(POSITION=a['vals_id'])),'MORPH_BASIS_ACCESSOR_HOLD')
    reject('bad_cubic_scalar_count',edit(lambda d,a:d['animations'][0]['samplers'][1].update(output=a['delta_id'])),'MORPH_CURVE_ACCESSOR_HOLD')
    reject('duplicate_weight_channel',edit(lambda d,a:d['animations'][0]['channels'].append(copy.deepcopy(d['animations'][0]['channels'][-1]))),'ANIMATION_CHANNEL_DOMAIN_HOLD')
    reject('weight_target_without_control',edit(lambda d,a:d['animations'][0]['channels'][-1]['target'].update(node=1)),'ANIMATION_CHANNEL_DOMAIN_HOLD')
    reject('multi_skin',edit(lambda d,a:d['skins'].append(copy.deepcopy(d['skins'][0]))),'ONLY_ONE_STANDARD_SKIN')
    reject('selected_faces_not_supported',edit(lambda d,a:None),'REQUEST_SCHEMA',reqfunc=lambda r:r.update(selected_face_ids=[0]))
    reject('combined_hull_exceeded',edit(lambda d,a:None),'ANIMATION_CLIP_TIME_HOLD',reqfunc=lambda r:r['clips'][0].update(times_seconds=[0.,2.01]))
    reject('invalid_raw_skin_skeleton_morph_profile',edit(lambda d,a:d['skins'][0].update(skeleton=999)),'SKIN_SKELETON_ANCESTOR_HOLD')
    d,b,a=fixture()
    try:run_morph(d,b,max_replay_queries=70)
    except ValueError as ex:
     assert 'MORPH_REPLAY_BUDGET_HOLD' in str(ex),str(ex);out['morph_replay_budget']={'status':'HOLD','reason':str(ex)};print('morph_replay_budget',out['morph_replay_budget'])
    else:raise AssertionError('unbounded morph row replay')
    reject('missing_base_normal',edit(lambda d,a:(d['meshes'][0]['primitives'][0]['attributes'].pop('NORMAL'),None)[1]),'MORPH_BASE_ATTRIBUTE_HOLD')
    reject('animated_weight_node_matrix',edit(lambda d,a:d['nodes'][2].update(matrix=np.eye(4).reshape(-1).tolist())),'ANIMATION_CHANNEL_DOMAIN_HOLD')
    def one_cubic_key(d,b,a):
        q=d['animations'][0]['samplers'][1];d['accessors'][q['input']]['count']=1;d['accessors'][q['output']]['count']=6
        return d,b
    reject('single_cubic_key',one_cubic_key,'MORPH_PROFILE_CUBIC_KEY_COUNT_HOLD')
    reject('active_nonmesh_node_weights',edit(lambda d,a:d['nodes'][0].update(weights=[0.])),'MORPH_DEFAULT_NODE_WITHOUT_MESH_HOLD')
    assert len(out)==24
