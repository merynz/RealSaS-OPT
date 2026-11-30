import pytest
import torch
from models.rss_vnext.native_indexed_chain_deformation_v1 import native_chain_groups_v1,native_rotation_probes_v1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_geometry_v1,surface_bone_segment_geodesic_v1
from models.rss_vnext.surface_intrinsic_geodesic_v2 import surface_intrinsic_geodesic_v2
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6

def test_forest_independent_chain_probes():
    p=(-1,0,-1,2,-1,4)
    with pytest.raises(ValueError):native_chain_groups_v1(p,"cpu")
    assert native_chain_groups_v1(p,"cpu",allow_forest=True).tolist()==list(range(6))
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[4.,0.,0.],[5.,0.,0.],[8.,0.,0.],[9.,0.,0.]])
    m=native_rotation_probes_v1(x,p,42,allow_forest=True)
    for j in (0,2,4):
        torch.testing.assert_close(m[0,:,j,:3,:3]@x[j]+m[0,:,j,:3,3],x[j].expand(3,3))

def test_forest_geodesic_opt_in_and_coordinate_replay():
    cfg=AXISRigProgramConfigV6(scene_dim=8,root_policy="NATIVE_FOREST_V1")
    bins=torch.tensor([[128,128,128],[150,128,128],[200,128,128]])
    p=(-1,0,-1)
    j,parents=axis_joint_geometry_v1(coord_indices=bins,parents=p,coord_min=-1.,coord_max=1.,coord_bins=256,coordinate_config=cfg)
    assert parents==p
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    for fn in (surface_bone_segment_geodesic_v1,surface_intrinsic_geodesic_v2):
        with pytest.raises(ValueError):fn(vertex_xyz=v,faces=f,joint_xyz=j,joint_parents=p)
        d=fn(vertex_xyz=v,faces=f,joint_xyz=j,joint_parents=p,allow_forest=True)
        assert d.shape==(3,3) and torch.isfinite(d).all()
