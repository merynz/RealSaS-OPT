# Source-native normalization regression checks.
from pathlib import Path
import json
import struct
import tempfile
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from BUSTED_RSSVNEXT_SHELF_NORMALIZER_v1 import inspect, SHELVES, SCHEMA


def tiny_glb():
    payload = {
        'asset': {'version':'2.0'},
        'scenes':[{'nodes':[0]}], 'scene':0,
        'nodes':[{'name':'Root'}],
        'buffers':[{'byteLength':0}],
        'extensions':{'VRM': {'humanoid': {'humanBones':[]},
                              'secondaryAnimation': {'boneGroups':[{'bones':[0]}],
                                                     'colliderGroups':[{'node':0,'colliders':[{'radius':0.1}]}]}}}
    }
    b=json.dumps(payload,separators=(',',':')).encode();b+=b' ' * ((-len(b))%4)
    bin_part=b'\x00'*4
    head=b'glTF'+struct.pack('<II',2,12+8+len(b)+8+len(bin_part))
    return head+struct.pack('<I4s',len(b),b'JSON')+b+struct.pack('<I4s',len(bin_part),b'BIN\x00')+bin_part

class TestNativeSourceShelves(unittest.TestCase):
    def test_shelves_and_no_teacher(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'1.vrm';f.write_bytes(tiny_glb());original=f.read_bytes()
            out=inspect(f,model_id='1')
            self.assertEqual(out['schema'],SCHEMA)
            self.assertEqual(len(SHELVES),77)
            self.assertEqual(out['summary']['spring_chain_count'],1)
            self.assertEqual(out['summary']['collider_group_count'],1)
            self.assertEqual(out['shelves']['MEC.spring_bone']['status'],'NATIVE_PRESENT')
            self.assertEqual(out['shelves']['MEC.xpbd_constraints']['status'],'UNOBSERVED')
            self.assertFalse(out['evidence_gates']['training_admission'])
            self.assertTrue(out['evidence_gates']['source_structural_indexed'])
            self.assertFalse(out['evidence_gates']['native_asset_normalized'])
            self.assertFalse(any(s['teacher_qualified'] for s in out['shelves'].values()))
            self.assertEqual(f.read_bytes(),original)
    def test_source_digest_mismatch_does_not_admit(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'2.vrm';f.write_bytes(tiny_glb())
            out=inspect(f,model_id='2',expected_sha='0'*64)
            self.assertIn('SOURCE_SHA_MISMATCH',out['diagnostics']['errors'])
            self.assertFalse(out['evidence_gates']['native_asset_normalized'])
            self.assertFalse(out['evidence_gates']['training_admission'])

if __name__=='__main__':unittest.main()