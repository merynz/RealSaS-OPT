import hashlib,json
import pytest
from tools.truth_foundry.native_palette_graph_v8 import project_native_palette_graph_v8
from tools.truth_foundry.native_source_channel_ownership_v1 import source_channel_ownership_v1

def case():
    nodes=[{'children':[1,4]},{'children':[2,3]},{},{},{}]
    ch=[{'target':{'node':n,'path':p},'sampler':0} for n,p in [(1,'rotation'),(2,'translation'),(4,'rotation'),(3,'weights')]]
    source=dict(nodes=nodes,animations=[dict(channels=ch,samplers=[dict(input=0,output=1)])]);raw=json.dumps(source).encode()
    b=dict(source_asset_sha256=hashlib.sha256(raw).hexdigest(),source_graph=project_native_palette_graph_v8([-1,0,1,1,0],[0,2,3]))
    return source,raw,b

def test_folded_fanout_and_unknown():
    _,raw,b=case();r=source_channel_ownership_v1(raw,b);a,c,d,e=r['rows'];assert a['native_local_actions']==[1,2] and a['status']=='FOLDED_ANCESTOR_LOCAL';assert c['native_local_actions']==[1] and c['status']=='DIRECT_PALETTE_LOCAL';assert d['status']=='OUTSIDE_PALETTE_PROJECTION' and e['status']=='UNMAPPED_CHANNEL_KIND';assert not r['legal_dof_qualified']

def test_bad_hash_graph():
    _,raw,b=case();
    with pytest.raises(ValueError,match='ASSET_PIN'):source_channel_ownership_v1(raw+b' ',b)
    b['source_graph']['axis_parents'][1]=-1
    with pytest.raises(ValueError,match='GRAPH_PIN'):source_channel_ownership_v1(raw,b)

def test_duplicate_channel():
    s,_,b=case();s['animations'][0]['channels'].append(s['animations'][0]['channels'][0]);raw=json.dumps(s).encode();b['source_asset_sha256']=hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError,match='DUPLICATE'):source_channel_ownership_v1(raw,b)
