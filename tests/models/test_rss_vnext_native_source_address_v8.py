import copy
import unittest
import numpy as np
from tools.truth_foundry.native_source_address_v8 import (
    tag_scene, audit_rows, ATTR, source_corner_addresses, audit_corner_uv)

class TestAddress(unittest.TestCase):
    def setUp(self):
        self.doc = dict(nodes=[{'mesh':0}], meshes=[{'primitives':[{'attributes':{'POSITION':0},'indices':1}]}], buffers=[{'uri':'original.bin','byteLength':48}],bufferViews=[],accessors=[{'count':4},{'count':6}])
        self.records=[dict(node=0,mesh=0,primitive=0,vertex_start=0,vertex_count=4,attributes={'POSITION':0})]
        self.f=np.array([[0,1,2],[0,2,3]])
        self.x=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,0,0]])
    def test_tag_nonmutation(self):
        before=copy.deepcopy(self.doc); d,b=tag_scene(self.doc,self.records,4)
        self.assertEqual(before,self.doc); self.assertEqual(d['meshes'][0]['primitives'][0]['attributes'][ATTR],2)
        np.testing.assert_array_equal(np.frombuffer(b,'<f4'),[1,2,3,4])
        self.assertEqual(d['buffers'][0],before['buffers'][0]); self.assertEqual(d['accessors'][:2],before['accessors'])
    def test_reordered_and_cyclic_faces(self):
        order=np.array([3,2,0,1]); inv=np.argsort(order)
        r,y=audit_rows(order+1,inv[self.f[::-1]][:,[1,2,0]],self.x[order],self.f,self.x)
        self.assertTrue(r['evaluated_xyz_within_tolerance']); self.assertFalse(r['teacher_admission']); np.testing.assert_array_equal(y,self.x)
    def test_duplicate_or_fractional_missing_rows(self):
        for a in ([1,2,2,4],[1,2,3,0],[1,2,3,3.5],[1,2,3]):
            with self.assertRaises(ValueError):audit_rows(a,self.f,self.x,self.f,self.x)
    def test_winding_drift(self):
        with self.assertRaisesRegex(ValueError,'ORIENTED_FACE_DRIFT'):audit_rows(np.arange(1,5),self.f[:,::-1],self.x,self.f,self.x)
    def test_pose_drift_not_identity_drift(self):
        r,_=audit_rows(np.arange(1,5),self.f,self.x+1,self.f,self.x)
        self.assertTrue(r['explicit_row_bijection']);self.assertFalse(r['evaluated_xyz_within_tolerance'])
    def test_shared_instance_hold(self):
        self.doc['nodes'].append({'mesh':0})
        with self.assertRaisesRegex(ValueError,'SHARED_MESH_INSTANCE'):tag_scene(self.doc,self.records,4)
    def test_attribute_collision(self):
        self.doc['meshes'][0]['primitives'][0]['attributes'][ATTR]=0
        with self.assertRaisesRegex(ValueError,'PRIMITIVE_ATTRIBUTE_DRIFT'):tag_scene(self.doc,self.records,4)
    def test_duplicate_faces_hold(self):
        f=np.array([[0,1,2],[1,2,0]])
        with self.assertRaisesRegex(ValueError,'DUPLICATE_FACE'):audit_rows(np.arange(1,5),f,self.x,f,self.x)

class TestCornerAddresses(unittest.TestCase):
    def test_cyclic_and_reordered_corners(self):
        sf=np.array([[0,1,2],[0,2,3]])
        sc=np.array([[10,11,12],[20,21,22]])
        uv=np.arange(12,dtype=np.float64).reshape(2,3,2)/16
        order=np.array([3,2,0,1]); inv=np.argsort(order)
        f=inv[sf[::-1]][:,[1,2,0]]
        expected=uv[::-1][:,[1,2,0]]
        report,face,corners=audit_corner_uv(order+1,f,sf,sc,uv,np.array([True,True]),expected,4)
        np.testing.assert_array_equal(face,[1,0]); np.testing.assert_array_equal(corners,sc[::-1][:,[1,2,0]])
        self.assertTrue(report['uv_within_tolerance']); self.assertFalse(report['corner_provenance_qualified'])
        bad=expected.copy();bad[0,0,0]+=.1
        report,*_=audit_corner_uv(order+1,f,sf,sc,uv,np.array([True,True]),bad,4)
        self.assertFalse(report['uv_within_tolerance'])
        report,*_=audit_corner_uv(order+1,f,sf,sc,uv,np.array([True,False]),bad,4)
        self.assertTrue(report['uv_within_tolerance'])
        report,*_=audit_corner_uv(order+1,f,sf,sc,uv,np.array([False,False]),bad,4)
        self.assertFalse(report['uv_within_tolerance']); self.assertIsNone(report['max_uv_abs'])
        with self.assertRaisesRegex(ValueError,'ORIENTED_FACE_DRIFT'):
            source_corner_addresses(order+1,f[:,::-1],sf,sc,4)
    def test_duplicate_corner_id(self):
        f=np.array([[0,1,2],[0,2,3]])
        with self.assertRaisesRegex(ValueError,'CORNER_ID_DOMAIN'):
            source_corner_addresses(np.arange(1,5),f,f,np.array([[1,2,3],[1,4,5]]),4)
