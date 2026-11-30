import numpy as np
import torch
import pytest
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
from models.rss_vnext.experts.axis.rig_program_decode_v6 import _center
from models.rss_vnext.experts.axis.rig_coordinate_lattice_v1 import RigCoordinateLatticeV1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_geometry_v1

def test_opt_in_coordinate_policy_shared_decoder_and_quantizer():
    cfg=AXISRigProgramConfigV6(scene_dim=8,coord_bins=1024,coord_min=-256.,coord_max=256.,coordinate_policy="CORE_TAIL_V1")
    x=torch.tensor([[0.,.4,-.7],[127.492,-2.,1.5]],dtype=torch.float64)
    tokens=cfg.quantize_coordinates(x)
    np.testing.assert_array_equal(tokens.numpy(),RigCoordinateLatticeV1().encode(x.numpy()))
    out,_=axis_joint_geometry_v1(coord_indices=tokens,parents=(-1,0),coord_min=cfg.coord_min,
        coord_max=cfg.coord_max,coord_bins=cfg.coord_bins,coordinate_config=cfg)
    expected=torch.tensor([[_center(cfg,int(i)) for i in row] for row in tokens],dtype=torch.float32)
    torch.testing.assert_close(out,expected,rtol=0,atol=0)
    assert AXISRigProgramConfigV6.from_dict(cfg.to_dict())==cfg
    with pytest.raises(ValueError,match="COORDINATE_RANGE"):cfg.quantize_coordinates(torch.tensor([257.]))

def test_linear_config_serialization_unchanged():
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    assert "coordinate_policy" not in cfg.to_dict()
    assert AXISRigProgramConfigV6.from_dict(cfg.to_dict())==cfg
    with pytest.raises(ValueError,match="POLICY_CONFIG"):AXISRigProgramConfigV6(scene_dim=8,coordinate_policy="CORE_TAIL_V1")
