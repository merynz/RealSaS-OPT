from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from models.iris.vnext.contracts_v1 import IRISVNextConfigV1
from models.iris.vnext.coordinate_contract_v1 import (
    iris_xyz_to_tessa_v1,
    tessa_xyz_to_iris_v1,
    triplane_cell_center_xy_tessa_v1,
)
from models.iris.vnext.presentation_evidence_v1 import (
    PRESENTATION_KIND_PAIR,
    build_role_free_presentation_evidence_v1,
)
from models.iris.vnext.structure_v5 import IRISVNextStructuralizationBridgeV5


class CoordinateContractV1Test(unittest.TestCase):
    def test_round_trip_domain_conversion(self):
        xyz_iris = torch.tensor(
            [[[-1.0, -0.25, 1.0], [0.5, 0.0, -0.75]]], dtype=torch.float32
        )
        xyz_tessa = iris_xyz_to_tessa_v1(xyz_iris)
        self.assertLessEqual(float(xyz_tessa.abs().max()), 0.5)
        self.assertTrue(torch.equal(tessa_xyz_to_iris_v1(xyz_tessa), xyz_iris))

    def test_align_corners_false_carrier_centers_use_tessa_units(self):
        xy = triplane_cell_center_xy_tessa_v1(
            64, 64, device=torch.device("cpu"), dtype=torch.float32
        )
        expected = 0.5 * (1.0 - 1.0 / 64.0)
        self.assertAlmostEqual(float(xy[..., 0].max()), expected, places=7)
        self.assertAlmostEqual(float(xy[..., 0].min()), -expected, places=7)
        self.assertAlmostEqual(float(xy[..., 1].max()), expected, places=7)
        self.assertAlmostEqual(float(xy[..., 1].min()), -expected, places=7)

    def test_v5_scene_source_positions_share_tessa_domain(self):
        cfg = IRISVNextConfigV1()
        dummy = SimpleNamespace(iris_config=cfg)
        planes = torch.zeros(1, 3, cfg.plane_channels, 64, 64)
        source = IRISVNextStructuralizationBridgeV5.scene_source(dummy, planes)
        pos = source[..., cfg.plane_channels : cfg.plane_channels + 2]
        expected = 0.5 * (1.0 - 1.0 / 64.0)
        self.assertLessEqual(float(pos.abs().max()), expected + 1.0e-7)
        self.assertAlmostEqual(float(pos[..., 0].min()), -expected, places=7)
        self.assertAlmostEqual(float(pos[..., 0].max()), expected, places=7)

    def test_pair_endpoint_conversion_prepares_q_domain(self):
        xyz_a = torch.tensor([[[0.5, -0.25, 0.0]]], dtype=torch.float32)
        xyz_b = torch.tensor([[[-0.5, 0.25, 0.125]]], dtype=torch.float32)
        evidence = build_role_free_presentation_evidence_v1(
            xyz=xyz_a,
            kind_id=torch.tensor([[PRESENTATION_KIND_PAIR]], dtype=torch.long),
            token_valid_mask=torch.tensor([[True]]),
            paired_xyz=xyz_b,
            paired_xyz_valid=torch.tensor([[True]]),
        )
        a_iris, b_iris, valid = (
            IRISVNextStructuralizationBridgeV5.presentation_endpoint_query_xyz_iris_v1(
                evidence
            )
        )
        self.assertTrue(bool(valid.item()))
        self.assertTrue(
            torch.equal(a_iris, torch.tensor([[[1.0, -0.5, 0.0]]]))
        )
        self.assertTrue(
            torch.equal(b_iris, torch.tensor([[[-1.0, 0.5, 0.25]]]))
        )


    def test_active_sampler_axes_cell_addresses_and_coordinate_gradients(self):
        from models.iris.vnext.scene_core_v1 import LocalEvidenceFieldV1
        from models.iris.vnext.coordinate_contract_v1 import triplane_addressed_scene_tokens_v1
        h,w=6,8
        uv=2*triplane_cell_center_xy_tessa_v1(h,w,device=torch.device("cpu"),dtype=torch.float64)
        u,v=uv.unbind(-1)
        planes=torch.stack((u+2*v,3*u+5*v,7*u+11*v))[None,:,None].requires_grad_()
        q=torch.tensor([[[.13,-.27,.31]]],dtype=torch.float64,requires_grad=True)
        x,y,z=q.unbind(-1)
        expected=torch.stack((x+2*y,3*x+5*z,7*y+11*z),dim=-1)
        got=LocalEvidenceFieldV1.sample_triplanes(planes,q)
        torch.testing.assert_close(got,expected,atol=1e-12,rtol=1e-12)
        got.sum().backward()
        torch.testing.assert_close(q.grad,torch.tensor([[[4.,9.,16.]]],dtype=q.dtype))
        torch.testing.assert_close(planes.grad.sum(),torch.tensor(3.,dtype=q.dtype))
        tokens=triplane_addressed_scene_tokens_v1(planes).reshape(1,3,h,w,6)
        torch.testing.assert_close(tokens[0,...,0],planes[0,:,0])
        torch.testing.assert_close(tokens[0,...,1:3],uv[None].expand(3,-1,-1,-1)*.5)
        torch.testing.assert_close(tokens[0,...,3:],torch.eye(3,dtype=q.dtype)[:,None,None].expand(-1,h,w,-1))

    def test_reference_third_plane_transpose_is_coordinate_conjugacy_not_padding_parity(self):
        from models.iris.vnext.scene_core_v1 import LocalEvidenceFieldV1
        import torch.nn.functional as F
        planes=torch.arange(3*8*8,dtype=torch.float32).reshape(1,3,1,8,8)
        q=torch.tensor([[[.2,-.3,.4],[-.4,.1,.2]]])
        ref_third=F.grid_sample(planes[:,2].transpose(-1,-2),
            q[...,[2,1]][:,:,None,:],mode="bilinear",padding_mode="zeros",align_corners=False)
        own=LocalEvidenceFieldV1.sample_triplanes(planes,q)
        torch.testing.assert_close(own[...,2],ref_third[:,0,:,0])

    def test_border_extension_and_reduced_precision_are_explicit(self):
        from models.iris.vnext.scene_core_v1 import LocalEvidenceFieldV1
        n=8
        # Same x ramp on the first two planes, y ramp on the third.
        uv=2*triplane_cell_center_xy_tessa_v1(n,n,device=torch.device("cpu"),dtype=torch.float32)
        planes=uv[...,0][None,None,None].expand(1,3,1,n,n).contiguous()
        point=torch.tensor([[[1.,0.,0.]]],requires_grad=True)
        actual=LocalEvidenceFieldV1.sample_triplanes(planes,point)
        torch.testing.assert_close(actual,torch.tensor([[[.875,.875,0.]]]))
        actual.sum().backward()
        self.assertEqual(point.grad[0,0,0].item(),0.)
        q=torch.tensor([[[.1234,-.2345,.3456]]])
        got=LocalEvidenceFieldV1.sample_triplanes(planes.bfloat16(),q)
        self.assertEqual(got.dtype,torch.float32)
        torch.testing.assert_close(got,LocalEvidenceFieldV1.sample_triplanes(planes,q))
        with self.assertRaisesRegex(ValueError,"QUERY_COORDINATE_INVALID"):
            LocalEvidenceFieldV1.sample_triplanes(planes,torch.tensor([[[float("nan"),0.,0.]]]))
        with self.assertRaisesRegex(ValueError,"QUERY_COORDINATE_INVALID"):
            LocalEvidenceFieldV1.sample_triplanes(planes,torch.tensor([[[float("inf"),0.,0.]]]))

    def test_address_policy_rejects_legacy_unaddressed_scene(self):
        from dataclasses import replace
        cfg=IRISVNextConfigV1()
        with self.assertRaisesRegex(ValueError,"TRIPLANE_ADDRESS_POLICY_INVALID"):
            replace(cfg,triplane_address_policy="UNADDRESSED").validate()


if __name__ == "__main__":
    unittest.main()
