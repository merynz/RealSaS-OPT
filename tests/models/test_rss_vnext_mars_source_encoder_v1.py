"""Synthetic source material occurrence chart tests (no private assets)."""
import numpy as np
import pytest

from models.rss_vnext.mars_source_encoder_v1 import encode_material_occurrences_v1
from models.rss_vnext.mars_source_core_v1 import decode_occurrence_coordinates


def array(x):
    return np.array(x, dtype=np.float32)


def face(x):
    return np.array(x, dtype=np.int64).reshape(-1, 3)


def test_material_occurrence_order_and_exact_class_escape():
    # Equal XYZ at rows 0 and 3 are distinct material occurrences. Row 1 is
    # close enough to collide under Q8. Preserve all three rows exactly.
    x = array([[.001, 0, 0], [.00101, 0, 0], [.03, .03, 0], [.001, 0, 0]])
    f = face([[0, 1, 2], [3, 2, 1], [3, 0, 2]])
    r = encode_material_occurrences_v1(x, f)
    p = r.npz_arrays()
    np.testing.assert_array_equal(p["faces"], f)
    assert p["faces"].dtype == np.uint16
    assert r.diagnostics.unique_position_classes == 3
    assert r.diagnostics.escape_classes >= 2
    assert {0, 1, 3}.issubset(set(p["escape_row"]))
    y = r.material.coordinates.decode()
    np.testing.assert_array_equal(y[[0, 1, 3]], x[[0, 1, 3]])
    assert len(np.unique(y, axis=0)) == 3
    assert y.shape == x.shape and np.array_equal(y[0], y[3])
    assert not np.array_equal(y[0], y[1])


@pytest.mark.parametrize("bits", [8, 10])
def test_boundary_policy_exact_upper_lower_and_interior(bits):
    below_zero = np.nextafter(np.float32(0), np.float32(-1))
    # Exact +.5 belongs to the last cell rather than invalid cell 64;
    # -0 subnormal is on the preceding mathematical cell.
    x = array([[-.5, .5, 0], [below_zero, 0, .5], [0, -.5, .5],
               [.015625, -.015625, -.5], [.49999997, -.49999997, .032]])
    f = face([])
    r = encode_material_occurrences_v1(x, f, bits=bits)
    p = r.npz_arrays()
    assert p["cell"].dtype == np.uint8
    assert p["offset"].dtype == (np.uint8 if bits == 8 else np.uint16)
    np.testing.assert_array_equal(p["cell"][:4],
        [[0,63,32], [31,32,63], [32,0,63], [33,31,0]])
    assert p["offset"][0,1] == (2**bits - 1)
    assert p["offset"][0,0] == 0
    y = r.material.coordinates.decode()
    np.testing.assert_array_equal(y[[0,2,3]], x[[0,2,3]].astype(np.float64))
    assert y[1,0]==0 and p["offset"][1,0]==2**bits-1
    # Authoritative cell of a decoded adjacent edge does not move.
    assert p["cell"][4,0] == 63 and y[4,0] == .5
    np.testing.assert_array_equal(y, decode_occurrence_coordinates(
        p["cell"], p["offset"], bits, p["escape_row"], p["escape_xyz"],
        material=True))


@pytest.mark.parametrize("bits", [8, 10])
def test_degenerate_and_thin_faces_protected(bits):
    # A collinear source triangle and a near-thin nondegenerate triangle.
    x = array([[.011234, .01321, 0], [.020001,.01321,0],
               [.034321,.01321,0],[.025,.013215,.000001],
               [.011234,.01321,0], [.015,.02,.043]])
    f = face([[0,1,2],[0,2,3],[4,5,2]])
    r = encode_material_occurrences_v1(x, f, bits=bits)
    d = r.diagnostics
    y = r.material.coordinates.decode()
    np.testing.assert_array_equal(y[f[0]],x[f[0]])
    # The equal-coordinate row 4 must also receive the exact escape.
    np.testing.assert_array_equal(y[4],x[4])
    assert set([0,1,2,4]).issubset(set(r.npz_arrays()["escape_row"]))
    assert d.source_degenerate == 1 and d.new_degenerate == 0
    assert d.max_normal_angle <= 5 and d.max_relative_area <= .1
    xf=x.astype(np.float64)[f]; yf=y[f]
    a=np.cross(xf[:,1]-xf[:,0],xf[:,2]-xf[:,0]);b=np.cross(yf[:,1]-yf[:,0],yf[:,2]-yf[:,0])
    an=np.linalg.norm(a,axis=1);bn=np.linalg.norm(b,axis=1)
    valid=an>1e-14
    assert np.all(abs(bn[valid]-an[valid]) <= .1*an[valid])
    assert np.all((a[valid]*b[valid]).sum(1)/(an[valid]*bn[valid]) >= np.cos(np.deg2rad(5)))


def test_quantization_does_not_use_source_for_unescaped_coordinates():
    x=array([[.123456,.23456,.03456],[.2,.1,.03],[-.2,-.3,.13]])
    f=face([[0,1,2]])
    r=encode_material_occurrences_v1(x, f)
    assert len(r.npz_arrays()["escape_row"])==0
    assert not np.array_equal(r.material.coordinates.decode(),x)
    assert r.diagnostics.max_position_error > 0.
    p=r.npz_arrays()
    expected=(p["cell"].astype(float)+p["offset"].astype(float)/255)/64-.5
    np.testing.assert_array_equal(r.material.coordinates.decode(),expected)


def test_determinism_and_packet_independence():
    x=array([[0,0,0],[.015,.02,.03],[.1,.2,.3]])
    f=face([[0,2,1]])
    r=encode_material_occurrences_v1(x, f)
    q=encode_material_occurrences_v1(x.copy(order="F"), f.copy(order="F"))
    for k,v in r.npz_arrays().items():
        np.testing.assert_array_equal(v,q.npz_arrays()[k])
        with pytest.raises(ValueError):
            v.setflags(write=True)
    before=r.material.coordinates.decode().copy()
    x[:]=.125;f[:]=0
    np.testing.assert_array_equal(r.material.coordinates.decode(),before)
    np.testing.assert_array_equal(r.material.faces,[[0,2,1]])


@pytest.mark.parametrize("bad", [
    np.array([[0,0,0]], dtype=np.float64),
    np.array([[0,0,0]], dtype=np.float16),
    np.array([[0,0,0]], dtype=np.int32),
    array([[np.nan,0,0]]),
    array([[np.inf,0,0]]),
    array([[np.nextafter(np.float32(.5),np.float32(1)),0,0]]),
    array([[np.nextafter(np.float32(-.5),np.float32(-1)),0,0]]),
    array([[0,0]]),
    np.empty((0,3),dtype=np.float32),
])
def test_invalid_vertex_sources_rejected(bad):
    with pytest.raises(ValueError,match="MARS_M_ENCODER_VERTEX"):
        encode_material_occurrences_v1(bad, face([]))


@pytest.mark.parametrize("bad", [
    np.array([[0.,0.,0.]]),
    np.array([[True,True,True]]),
    np.array([[0,0,-1]],dtype=np.int64),
    np.array([[0,0,2]],dtype=np.uint64),
    np.array([[0,0,2**64-1]],dtype=np.uint64),
    np.array([0,0,0],dtype=np.int32),
])
def test_invalid_faces_rejected_before_cast(bad):
    with pytest.raises(ValueError,match="MARS_M_ENCODER_FACE"):
        encode_material_occurrences_v1(array([[0,0,0],[.01,0,0]]),bad)


@pytest.mark.parametrize("bits",[True,7,9,12,8.,np.int64(8)])
def test_invalid_bits_rejected(bits):
    with pytest.raises(ValueError,match="MARS_M_ENCODER_OFFSET_BITS"):
        encode_material_occurrences_v1(array([[0,0,0]]),face([]),bits=bits)

@pytest.mark.parametrize("bits",[8,10])
def test_distinct_classes_at_shared_cell_boundary_escape(bits):
    tiny = np.nextafter(np.float32(0), np.float32(-1))
    x=array([[tiny,0,0],[0,0,0],[tiny,0,0]])
    r=encode_material_occurrences_v1(x,face([]),bits=bits)
    np.testing.assert_array_equal(r.npz_arrays()["cell"][:,0],[31,32,31])
    np.testing.assert_array_equal(r.npz_arrays()["escape_row"],[0,1,2])
    np.testing.assert_array_equal(r.material.coordinates.decode(),x.astype(np.float64))
    assert r.diagnostics.initial_new_collision_classes==2


def test_face_chunking_preserves_one_global_escape_closure(monkeypatch):
    import models.rss_vnext.mars_source_encoder_v1 as encoder

    x=array([[.001,0,0],[.00101,0,0],[.03,.03,0],
             [.001,0,0],[.05,.01,.02],[.016,.01,0]])
    f=face([[0,1,2],[3,2,1],[3,0,2],[3,4,5],[0,5,1]])
    expected=encode_material_occurrences_v1(x,f)
    monkeypatch.setattr(encoder,"_MAX_FACE_BLOCK",1)
    blocked=encode_material_occurrences_v1(x,f)
    for key, value in expected.npz_arrays().items():
        np.testing.assert_array_equal(value,blocked.npz_arrays()[key])
    assert expected.diagnostics==blocked.diagnostics


def test_face_resource_bound_fail_closed(monkeypatch):
    import models.rss_vnext.mars_source_encoder_v1 as encoder
    monkeypatch.setattr(encoder,"MAX_MATERIAL_FACES",1)
    with pytest.raises(ValueError,match="FACE_DOMAIN"):
        encode_material_occurrences_v1(array([[0,0,0]]),face([[0,0,0],[0,0,0]]))


@pytest.mark.parametrize("bits",[8,10])
def test_explicit_escape_default_parity_and_raw_signed_zero_class(bits):
    tiny=np.nextafter(np.float32(0),np.float32(-1))
    x=array([[tiny,0,.5],[0,0,.5],[.123456,-0.,.03456],[.123456,0.,.03456],
             [-.5,.5,0],[.49999997,-.49999997,.032]])
    f=face([])
    a=encode_material_occurrences_v1(x,f,bits=bits)
    b=encode_material_occurrences_v1(x,f,bits=bits,required_escape_rows=np.empty(0,np.uint64))
    assert a.diagnostics==b.diagnostics
    for name,v in a.npz_arrays().items():
        assert v.dtype==b.npz_arrays()[name].dtype and v.tobytes()==b.npz_arrays()[name].tobytes()
    np.testing.assert_array_equal(a.npz_arrays()['escape_row'],[0,1])
    e=encode_material_occurrences_v1(x,f,bits=bits,required_escape_rows=np.array([5,3,4],np.uint32))
    e2=encode_material_occurrences_v1(x,f,bits=bits,required_escape_rows=np.array([4,3,5],np.int64))
    assert e.diagnostics==e2.diagnostics
    for name,v in e.npz_arrays().items():assert v.tobytes()==e2.npz_arrays()[name].tobytes()
    p=e.npz_arrays()
    np.testing.assert_array_equal(p['escape_row'],np.arange(len(x)))
    assert p['escape_xyz'].tobytes()==x.tobytes() # each signed zero retained, no welding
    assert np.signbit(p['escape_xyz'][2,1]) and not np.signbit(p['escape_xyz'][3,1])
    np.testing.assert_array_equal(p['cell'],a.npz_arrays()['cell'])
    np.testing.assert_array_equal(p['offset'],a.npz_arrays()['offset'])
    assert p['cell'][0,0]==31 and p['cell'][4,1]==63 and p['offset'][4,1]==2**bits-1
    decoded=decode_occurrence_coordinates(p['cell'],p['offset'],bits,p['escape_row'],p['escape_xyz'],material=True)
    np.testing.assert_array_equal(decoded,x.astype(float))
    assert len(np.unique(decoded,axis=0))==len(np.unique(x,axis=0))
    assert e.diagnostics.initial_new_collision_classes==a.diagnostics.initial_new_collision_classes==2
    assert e.diagnostics.initial_bad_faces==a.diagnostics.initial_bad_faces
    assert e.diagnostics.escape_classes==len(np.unique(x,axis=0))


@pytest.mark.parametrize("bits,x0",[
    (8,[[.0024171036202460527,.0048342072404921055,0],
        [2.1685136744054034e-05,-1.803143459255807e-05,0],
        [.01564803533256054,.03126106038689613,0]]),
    (10,[[.0032581640407443047,.006516328081488609,0],
         [6.083868811401771e-06,-2.783480795187643e-06,0],
         [.01562962681055069,.031248819082975388,0]])])
def test_requested_exact_corner_can_collapse_valid_default_face_reclosure(bits,x0):
    # All default coordinates pass. Restoring only row0 makes it lie exactly
    # on the line through the two other quantized vertices: degeneracy.
    # The second full closure must restore the other corners and their
    # exact position classes as well, including the extra occurrence row.
    x=array(x0+[x0[1]])
    f=face([[0,1,2],[0,3,2]])
    a=encode_material_occurrences_v1(x,f,bits=bits)
    assert a.diagnostics.escape_rows==0 and a.diagnostics.initial_bad_faces==0
    q=a.material.coordinates.decode().copy();q[0]=x[0]
    assert np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))==0.
    e=encode_material_occurrences_v1(x,f,bits=bits,required_escape_rows=np.array([0]))
    np.testing.assert_array_equal(e.npz_arrays()['escape_row'],[0,1,2,3])
    np.testing.assert_array_equal(e.npz_arrays()['faces'],f)
    assert e.npz_arrays()['cell'].tobytes()==a.npz_arrays()['cell'].tobytes()
    assert e.npz_arrays()['offset'].tobytes()==a.npz_arrays()['offset'].tobytes()
    np.testing.assert_array_equal(e.material.coordinates.decode(),x.astype(float))
    assert e.diagnostics.initial_bad_faces==a.diagnostics.initial_bad_faces
    assert e.diagnostics.source_degenerate==0 and e.diagnostics.new_degenerate==0
    assert e.diagnostics.iterations==3


@pytest.mark.parametrize("bits,x0",[
    (8,[[.03033670037984848,.031014835461974144,.03130071982741356],
        [.029247203841805458,.030979635193943977,.03215160593390465],
        [.03024872951209545,.03110319748520851,.03167570382356644]]),
    (10,[[.030131351202726364,.031028706580400467,.03206241875886917],
         [.02994149550795555,.030873671174049377,.03222992271184921],
         [.030199412256479263,.031062686815857887,.03208468109369278]])])
def test_required_escapes_reapply_existing_face_quality_guards(bits,x0,monkeypatch):
    import models.rss_vnext.mars_source_encoder_v1 as m
    x=array(x0)
    f=face([[0,1,2]])
    a=encode_material_occurrences_v1(x,f,bits=bits)
    assert a.diagnostics.escape_rows==0
    # Restoring only row0 worsens the normal or area guard despite reducing
    # coordinate error; do not skip the existing source face guard.
    q=a.material.coordinates.decode().copy();q[0]=x[0]
    v=np.cross(x.astype(float)[1]-x[0],x.astype(float)[2]-x[0])
    w=np.cross(q[1]-q[0],q[2]-q[0])
    ar,br=np.linalg.norm(v),np.linalg.norm(w)
    angle=np.degrees(np.arccos(np.clip(v@w/(ar*br),-1,1)))
    assert abs(br-ar)>0.1*ar or angle>5
    b=encode_material_occurrences_v1(x,f,bits=bits,required_escape_rows=np.array([0],np.uint16))
    assert b.diagnostics.max_relative_area<=.1 and b.diagnostics.max_normal_angle<=5
    np.testing.assert_array_equal(b.npz_arrays()['escape_row'],[0,1,2])
    monkeypatch.setattr(m,"_MAX_PRECISION_ITERATIONS",1)
    with pytest.raises(ValueError,match="PRECISION_CLOSURE_LIMIT"):
        encode_material_occurrences_v1(x,f,bits=bits,required_escape_rows=np.array([0]))


@pytest.mark.parametrize("bad",[
    1,[1],np.array(1),np.array([1.]),np.array([True]),np.array([1],object),
    np.array([-1]),np.array([3]),np.array([1,1]),np.array([2**64-1],np.uint64),
    np.array([[1]]),np.empty(0,np.float32),np.empty(0,bool),
])
def test_required_escape_rows_malformed_rejected(bad):
    x=array([[0,0,0],[.1,0,0],[0,.1,0]]);f=face([[0,1,2]])
    with pytest.raises(ValueError,match="REQUIRED_ESCAPE_ROWS"):
        encode_material_occurrences_v1(x,f,required_escape_rows=bad)


def test_explicit_escape_request_does_not_bypass_source_gauge():
    with pytest.raises(ValueError,match="VERTEX_RANGE"):
        encode_material_occurrences_v1(array([[np.nextafter(np.float32(.5),np.float32(1)),0,0]]),
                                       face([]),required_escape_rows=np.array([0]))

