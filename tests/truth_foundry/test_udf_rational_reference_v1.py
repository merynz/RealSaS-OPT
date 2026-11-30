import numpy as np
from tools.truth_foundry.native_scope_udf_replay_v1 import normalized_triangle_union_reference_v1

def test_rational_reference_retains_skinny_face_and_degenerate_faces():
    # Interior query of a thin but nonzero-area triangle.
    skinny=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1e-12,0.]])
    q=np.array([[.75,2e-13,0.],[.75,2e-13,.125],[.25,-.25,0.]])
    expected=[0.,.125,.25]
    for budget in (1,17,32768):
        assert np.allclose(normalized_triangle_union_reference_v1(q,skinny[None],pair_budget=budget),expected,atol=1e-15,rtol=0)
    collapsed=np.array([[[0.,0.,0.],[1.,0.,0.],[.5,0.,0.]],[[2.,0.,0.]]*3])
    q=np.array([[.5,.25,0.],[2.,0.,.125]])
    assert np.allclose(normalized_triangle_union_reference_v1(q,collapsed),[.25,.125],atol=1e-15,rtol=0)

def test_rational_and_regular_union():
    t=np.array([[[0.,0.,0.],[1.,0.,0.],[1.,1e-12,0.]],[[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]]])
    q=np.array([[.75,2e-13,0.],[.1,.1,1.]])
    assert np.allclose(normalized_triangle_union_reference_v1(q,t),0.,atol=1e-15,rtol=0)
