from pathlib import Path
import sys, tempfile, json, struct, hashlib, unittest
sys.path.insert(0,str(Path(__file__).parent))
from BUSTED_RSSVNEXT_SEMANTIC_SOURCE_AUDIT_v2 import audit_asset

def glb(doc, payload=b'\0'*36):
    js=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode()
    js+=b' ' * ((4-len(js)%4)%4)
    payload+=b'\0'*((4-len(payload)%4)%4)
    return (b'glTF'+struct.pack('<II',2,12+8+len(js)+8+len(payload))+
        struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(payload),b'BIN\0')+payload)

class TestNativeSemanticEvidence(unittest.TestCase):
    def synthetic(self,where):
        doc={'asset':{'version':'2.0'},'scenes':[{'nodes':[0]}],'scene':0,
             'nodes':[{'name':'Root','mesh':0}],
             'meshes':[{'name':'BodyContainer','primitives':[
                 {'mode':4,'material':0,'attributes':{'POSITION':0}},
                 {'mode':4,'material':1,'attributes':{'POSITION':0}}]}],
             'materials':[{'name':'N00_001_FaceMouth_00_FACE'},
                          {'name':'F00_000_HairBack_00_HAIR'}],
             'buffers':[{'byteLength':36}], 'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':36}],
             'accessors':[{'bufferView':0,'byteOffset':0,'componentType':5126,'count':3,'type':'VEC3'}],
             'extensions':{'VRM':{'humanoid':{'humanBones':[{'bone':'head','node':0}]},
                 'firstPerson':{'meshAnnotations':[{'mesh':0,'firstPersonFlag':'Both'}]}}}}
        Path(where).write_bytes(glb(doc))

    def test_native_labels_source_addresses_and_teacher_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'123.vrm';self.synthetic(p)
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            x=audit_asset(p,expected_sha=sha)
            self.assertTrue(x['admission_gates']['source_sha_matched'])
            self.assertFalse(x['admission_gates']['source_teacher_eligible'])
            self.assertFalse(x['admission_gates']['source_semantic_taxonomy_qualified'])
            self.assertEqual(x['semantics']['primitive_surface_name_evidence'][0]['candidate_roles'],['FACE'])
            self.assertEqual(x['semantics']['primitive_surface_name_evidence'][1]['candidate_roles'],['HAIR'])
            self.assertEqual(x['semantics']['primitive_surface_name_evidence'][0]['primitive_pointer'],'/meshes/0/primitives/0')
            self.assertEqual(x['semantics']['VRM_humanoid_bone_role_map'][0]['authored_role'],'head')
            self.assertEqual(len(x['semantics']['first_person_mesh_annotations']),1)
            self.assertFalse(x['semantics']['primitive_surface_name_evidence'][0]['slr_teacher_eligible'])

    def test_digest_mismatch_never_teacher(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'123.vrm';self.synthetic(p)
            x=audit_asset(p,expected_sha='0'*64)
            self.assertFalse(x['admission_gates']['source_sha_matched'])
            self.assertFalse(x['admission_gates']['source_teacher_eligible'])
            self.assertTrue(x['admission_gates']['source_structural_errors'])

if __name__=='__main__':unittest.main()