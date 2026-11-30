"""CPU tensor reference parity; CUDA cases are explicitly skipped without a device."""
import numpy as np
import pytest
import trimesh

from tools.truth_foundry.scope_intersection_tensor_v1 import unexpected_intersection_pairs_tensor_v1
from compiler.realsas_compiler_core.dynamic_geometry_integrity_v2 import unexpected_intersection_pairs
from compiler.realsas_compiler_core.types import QualificationError


@pytest.fixture(params=['cpu','cuda'])
def device(request):
    torch=pytest.importorskip('torch')
    if request.param=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


@pytest.mark.parametrize('tolerance',[0.,1e-9])
@pytest.mark.parametrize('batch_size',[17,8192])
def test_scope_intersection_tensor_parity(device,tolerance,batch_size):
    rng=np.random.default_rng(42)
    scenes=[]
    for mesh in (trimesh.creation.box(),trimesh.creation.icosphere(subdivisions=1)):
        v,f=np.asarray(mesh.vertices),np.asarray(mesh.faces)
        scenes.extend([(v,f),(np.r_[v,v+[.3,.1,.2]],np.r_[f,f+len(v)])])
    for n in (3,12,50):
        scenes.append((rng.normal(size=(n*3,3)),np.arange(n*3).reshape(-1,3)))
    for v,f in scenes:
        args=dict(vertices=v,faces=f,tolerance=tolerance,max_candidate_pairs=2000000)
        assert unexpected_intersection_pairs_tensor_v1(**args,batch_size=batch_size,device=device)==unexpected_intersection_pairs(**args)


def test_scope_intersection_budget_never_returns_partial(device):
    v=np.array([[0.,0,0],[1.,0,0],[0.,1,0]])
    args=dict(vertices=np.tile(v,(3,1)),faces=np.arange(9).reshape(-1,3),max_candidate_pairs=1)
    with pytest.raises(QualificationError,match='BUDGET_HOLD'):
        unexpected_intersection_pairs(**args)
    with pytest.raises(ValueError,match='BUDGET_HOLD'):
        unexpected_intersection_pairs_tensor_v1(**args,device=device)
