"""Real source-native numerical and pixel-address regressions; no claims from labels."""
from __future__ import annotations
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

TOOL=Path(__file__).resolve().parents[2]/'tools'/'corpus'/'first328_native_truth_foundry_v1.py'
_spec=importlib.util.spec_from_file_location('first328_native_truth_foundry_v1',TOOL)
module=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)


class First328NativeTests(unittest.TestCase):
    def test_source_budget_default_matches_colab_and_keeps_30m_asset_timeout(self):
        import inspect
        sig = inspect.signature(module.run)
        self.assertEqual(sig.parameters['time_budget_minutes'].default,300)
        self.assertEqual(sig.parameters['source_timeout_seconds'].default,1800)
        notebook=Path(__file__).resolve().parents[2]/'notebooks'/'BUSTED_FIRST328_NATIVE_TRUTH_FOUNDRY_RUNALL_v1.ipynb'
        cells=json.loads(notebook.read_text(encoding='utf-8'))['cells']
        driver=''.join(cells[5]['source'])
        self.assertIn("'--time-budget-minutes','300'",driver)
        self.assertIn("'--source-timeout-seconds','1800'",driver)
        embedded=''.join(''.join(cells[2]['source']).splitlines(keepends=True)[1:])
        worker=TOOL.read_text(encoding='utf-8')
        self.assertEqual(embedded,worker)

    def test_orthographic_triangle_id_barycentric(self):
        # Minimal front-facing 3D triangle with exact native vertex identity.
        tri=np.array([[0,1,2]],dtype=np.int64)
        uv=np.array([[0.,0.],[1.,0.],[0.,1.]],dtype=np.float32)
        xy=np.array([[0.,0.],[4.,0.],[0.,4.]],dtype=np.float64)
        z=np.array([1.,1.,1.],dtype=np.float64)
        depth=np.full((4,4),np.inf,dtype=np.float32)
        face=np.full((4,4),-1,dtype=np.int32)
        part=np.full((4,4),-1,dtype=np.int32)
        bary=np.full((4,4,3),np.nan,dtype=np.float32)
        tex=np.full((4,4,2),np.nan,dtype=np.float32)
        module._numba_kernel()(xy,z,tri,uv,np.array([12],dtype=np.int32),
                np.array([34],dtype=np.int32),depth,face,part,bary,tex)
        self.assertEqual(int(face[0,0]),34)
        self.assertEqual(int(part[0,0]),12)
        self.assertAlmostEqual(float(np.sum(bary[0,0])),1.0,places=6)
        np.testing.assert_allclose(tex[0,0],bary[0,0,1:3],atol=1e-6)
        self.assertTrue(np.isinf(depth[3,3]))


    def test_scene_graph_never_promoted_without_bound_original_hash(self):
        scene={'source_id':'SK190','source_archive_sha256':'a'*64,
               'source_scene':{'verified_archive':True,'graph':{'nodes':[{'name':'Bone'}]}}}
        mismatch=module.scene_authority(scene,'SK190','b'*64)
        self.assertFalse(mismatch['original_scene_verified'])
        self.assertIsNone(mismatch['source_scene'])
        matching=module.scene_authority(scene,'SK190','a'*64)
        self.assertTrue(matching['original_scene_verified'])
        self.assertEqual(matching['source_scene']['graph']['nodes'][0]['name'],'Bone')

    def test_exact_source_triangle_part_domain_and_skin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            origin=root/'BUSTED_NATIVE_SOURCE_TRUTH_v7'/'per_asset'/'Q001'
            origin.mkdir(parents=True)
            face=np.array([[0,1,2]],dtype=np.int32)
            v=np.array([[0,0,0],[1,0,0],[0,0,1]],dtype=np.float32)
            np.savez_compressed(origin/'SOURCE_SURFACE.npz',
                n00000_p000_positions_local=v,n00000_p000_triangles=face,
                n00000_p000_texcoord_0=np.array([[0,0],[1,0],[0,1]],dtype=np.float32),
                n00000_p000_normal_local=np.array([[0,-1,0]]*3,dtype=np.float32),
                n00000_p000_skin_joints_local=np.zeros((3,4),dtype=np.int32),
                n00000_p000_skin_weights=np.array([[1,0,0,0]]*3,dtype=np.float32),
                n00000_p000_component_ids=np.zeros(1,dtype=np.int32),
                n00000_p000_boundary_edges=np.array([[0,1],[1,2],[2,0]],dtype=np.int32),
                n00000_p000_nonmanifold_edges=np.zeros((0,2),dtype=np.int32))
            np.savez_compressed(origin/'SOURCE_REST_POSE.npz',
                glTF_to_canonical_zup=np.eye(4),
                n00000_p000_rest_world_canonical_zup=v)
            (origin/'SOURCE_RECEIPT.json').write_text(json.dumps({
                'source_id':'Q001','source_archive_sha256':'a'*64,
                'source_pointer':{'parts':[{'array_prefix':'n00000_p000',
                'source_address':{'node':2,'mesh':3,'primitive':0}}]},
                'cams':[]}))
            out=root/'output'/'per_source'/'Q001'
            r=module.source_one(root,root/'output','Q001',resolution=64,render_rgba=False)
            self.assertEqual(r['indexed_parts'],1)
            self.assertEqual(r['indexed_faces'],1)
            self.assertEqual(r['native_archive'],'NATIVE_ARCHIVE_NOT_FOUND_OR_SHA_MISMATCH')
            self.assertFalse(r['teacher_admitted'])
            p=json.loads((out/'geometry'/'PART_INDEX.json').read_text())
            self.assertEqual(p['parts'][0]['source_address']['node'],2)
            with np.load(out/'geometry'/'indexed'/'n00000_p000.npz') as z:
                np.testing.assert_array_equal(z['faces'],face)
                self.assertEqual(z['skin_weights'].shape,(3,4))
            self.assertEqual(r['geometry_rays']['status'],'MISSING_SOURCE_CAMERA_LEDGER')


    def test_resumes_completed_source_without_rewriting_and_detects_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            origin=root/'BUSTED_NATIVE_SOURCE_TRUTH_v7'/'per_asset'/'Q001'
            origin.mkdir(parents=True)
            v=np.array([[0,0,0],[1,0,0],[0,0,1]],np.float32)
            np.savez_compressed(origin/'SOURCE_SURFACE.npz',
                n00000_p000_positions_local=v,
                n00000_p000_triangles=np.array([[0,1,2]],np.int32),
                n00000_p000_texcoord_0=np.zeros((3,2),np.float32),
                n00000_p000_normal_local=np.zeros((3,3),np.float32))
            np.savez_compressed(origin/'SOURCE_REST_POSE.npz',
                glTF_to_canonical_zup=np.eye(4),
                n00000_p000_rest_world_canonical_zup=v)
            (origin/'SOURCE_RECEIPT.json').write_text(json.dumps({
                'source_id':'Q001','source_archive_sha256':'a'*64,
                'source_pointer':{'parts':[]},'cams':[]}))
            output=root/'truth'
            roster=root/'roster.json'
            sources=[{'source_id':'Q001','source_uuid':'0'*32,
                      'source_url':'https://example.org/model',
                      'morphology_lane':'HUMANOID_CORE_RIG_CANDIDATE',
                      'rights_source_state':'EXAMPLE_LICENSE_UNKNOWN'}]
            for i in range(327):
                sources.append({'source_id':f'Q{i+2:03d}',
                                'source_uuid':f'{i+1:032x}',
                                'source_url':'https://example.org/model',
                                'morphology_lane':'UNKNOWN',
                                'rights_source_state':'UNKNOWN'})
            roster.write_text(json.dumps({'sources':sources}))
            first=module.run(root,output,roster,resolution=64,render_rgba=False,
                             limit=1,source_timeout_seconds=60)
            self.assertTrue(first['complete'])
            self.assertEqual(first['attempted_this_run'],1)
            report=output/'per_source'/'Q001'/'TRUTH_REPORT.json'
            original=report.read_bytes()
            second=module.run(root,output,roster,resolution=64,render_rgba=False,
                              limit=1,source_timeout_seconds=60)
            self.assertEqual(second['attempted_this_run'],0)
            self.assertEqual(second['reused_this_run'],1)
            self.assertEqual(report.read_bytes(),original)
            self.assertIsNone(module.completed_receipt(root,output,'Q001',
                resolution=1024,source_record=module.source_record_for(sources[0])))
            report.unlink()
            self.assertIsNone(module.completed_receipt(root,output,'Q001',
                resolution=64,source_record=module.source_record_for(sources[0])))

    def test_source_archive_lookup_is_direct_and_sha_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            inbox=root/'BUSTED_HAND_PICKED_NATIVE_INBOX'
            inbox.mkdir()
            archive=inbox/'R809__sketchfab_gltf.zip'
            archive.write_bytes(b'R809 expected immutable native source bytes')
            expected=module.sha(archive)
            scene={'source_scene':{'archive_path':str(archive)}}
            path,status=module.find_source_archive(root,'R809',
                {'source_archive_sha256':expected},scene)
            self.assertEqual(path,archive.resolve())
            self.assertEqual(status,'SOURCE_HASH_VERIFIED')
            path,status=module.find_source_archive(root,'R809',
                {'source_archive_sha256':'0'*64},scene)
            self.assertIsNone(path)
            self.assertEqual(status,'NATIVE_ARCHIVE_NOT_FOUND_OR_SHA_MISMATCH')


if __name__=='__main__':unittest.main()
