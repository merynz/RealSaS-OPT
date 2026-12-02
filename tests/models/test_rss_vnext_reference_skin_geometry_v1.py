import numpy as np
import torch
from models.rss_vnext.reference_skin_geometry_v1 import indexed_bone_distances, random_skin_poses, skin_pose_transforms


def test_indexed_components_and_path():
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,0,0],[-1,0,0],[-1,1,0]],float)
    f = np.array([[0,1,2],[3,4,5]])
    j = np.array([[0,0,0],[1,0,0]],float)
    d = indexed_bone_distances(v,f,j,[-1,0])
    np.testing.assert_allclose(d[:,0],[0,1,2**.5,0,1,2**.5])
    assert d.shape == (6,2)
    v[3:] += [.01,0,0]
    d = indexed_bone_distances(v,f,j,[-1,0])
    assert abs(d[4,0]-1.01) < 1e-12
    v[1] = v[0]
    d = indexed_bone_distances(v,f,j,[-1,0]); assert d[1,0] == 0


def test_fk_and_pose_seed():
    rest = torch.tensor([[[0.,0,0],[1,0,0],[2,0,0]]],dtype=torch.float64)
    local = torch.eye(3,dtype=rest.dtype).repeat(1,1,3,1,1)
    identity = skin_pose_transforms(rest,[-1,0,1],local)
    torch.testing.assert_close(identity,torch.eye(4,dtype=rest.dtype).expand_as(identity))
    local[0,0,1] = torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]],dtype=rest.dtype)
    t = skin_pose_transforms(rest,[-1,0,1],local)
    homogeneous = torch.cat((rest,torch.ones_like(rest[...,:1])),-1)
    posed = (t @ homogeneous[:,None,:,:,None]).squeeze(-1)[...,:3]
    torch.testing.assert_close(posed,torch.tensor([[[[0.,0,0],[1,0,0],[1,1,0]]]],dtype=rest.dtype))
    def probe(seed): return random_skin_poses(rest,[-1,0,1],max_angle_degrees=15,generator=torch.Generator().manual_seed(seed))
    a = probe(7); torch.testing.assert_close(a,probe(7)); assert not torch.equal(a,probe(8))
    r=a[...,:3,:3]; torch.testing.assert_close(r.transpose(-1,-2)@r,torch.eye(3,dtype=rest.dtype).expand_as(r))
    posed=(a @ homogeneous[:,None,:,:,None]).squeeze(-1)[...,:3]
    torch.testing.assert_close((posed[:,:,1:]-posed[:,:,:-1]).norm(dim=-1),torch.ones(1,3,2,dtype=rest.dtype))
