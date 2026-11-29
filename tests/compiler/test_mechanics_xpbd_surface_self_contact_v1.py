from __future__ import annotations

"""Discrete point/triangle and edge/edge XPBD self-contact behavioral courts."""

from dataclasses import replace

import numpy as np
import pytest

from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import (
    prepare_surface_self_contact_topology_v1,
    evaluate_surface_self_contacts_v1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_surface_v1 import (
    XPBDSurfacePolicyV1, step_declared_xpbd_surface_v1,
    xpbd_surface_state_from_dict_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_mechanics_xpbd_surface_v1 import _setup, _simulate
import json


def _v(x,y,z):
    return np.asarray((x,y,z),dtype=np.float64)


def test_point_triangle_contact_moves_the_point_not_the_pinned_surface():
    positions={
        "a":_v(-1.,-1.,0.),
        "b":_v(1.,-1.,0.),
        "c":_v(0.,1.,0.),
        "p":_v(0.,0.,.01),
    }
    before={k:v.copy() for k,v in positions.items()}
    mass={"a":0.,"b":0.,"c":0.,"p":1.}
    topo=prepare_surface_self_contact_topology_v1(
        (("a","b","c"),),
        (("a","b",2.),("b","c",2.),("c","a",2.)),
    )
    result=evaluate_surface_self_contacts_v1(
        positions,mass,topo,thickness=.05,cell_size=1.,
        project=True,
    )
    assert result.projections==1
    assert result.maximum_penetration==pytest.approx(.04)
    assert positions["p"][2]==pytest.approx(.05)
    assert all(np.array_equal(positions[k],before[k]) for k in ("a","b","c"))
    final=evaluate_surface_self_contacts_v1(
        positions,mass,topo,thickness=.05,cell_size=1.,
        project=False,
    )
    assert final.maximum_penetration<1e-9


def test_coincident_vertex_triangle_uses_defined_deterministic_normal():
    positions={
        "a":_v(-1.,-1.,0.),
        "b":_v(1.,-1.,0.),
        "c":_v(0.,1.,0.),
        "p":_v(0.,0.,0.),
    }
    topo=prepare_surface_self_contact_topology_v1(
        (("a","b","c"),),
        (("a","b",2.),("b","c",2.),("c","a",2.)),
    )
    mass={v:(1. if v=="p" else 0.) for v in positions}
    result=evaluate_surface_self_contacts_v1(
        positions,mass,topo,thickness=.03,cell_size=1.,
        project=True,
    )
    assert result.projections==1
    assert positions["p"][2]==pytest.approx(.03)


def test_crossed_non_adjacent_edges_resolve_by_two_sided_xpbd():
    positions={
        "a":_v(-1.,0.,0.),"b":_v(1.,0.,0.),
        "c":_v(0.,-1.,0.),"d":_v(0.,1.,0.),
    }
    topo=prepare_surface_self_contact_topology_v1(
        (), (("a","b",2.),("c","d",2.)),
    )
    mass={v:1. for v in positions}
    result=evaluate_surface_self_contacts_v1(
        positions,mass,topo,thickness=.08,cell_size=1.,
        project=True,
    )
    assert result.projections>=1
    assert result.candidate_pairs>=1
    final=evaluate_surface_self_contacts_v1(
        positions,mass,topo,thickness=.08,cell_size=1.,
        project=False,
    )
    assert final.maximum_penetration<1e-6


def test_canonical_one_ring_neighbors_never_self_collide():
    # The diagonal and four boundary edges belong to a single surface patch,
    # not two independent colliding objects.
    positions={
        "a":_v(0.,0.,0.),"b":_v(1.,0.,0.),
        "c":_v(0.,1.,0.),"d":_v(1.,1.,0.),
    }
    topo=prepare_surface_self_contact_topology_v1(
        (("a","b","c"),("b","d","c")),
        (("a","b",1.),("a","c",1.),("b","c",1.41),
         ("b","d",1.),("c","d",1.)),
    )
    mass={v:1. for v in positions}
    result=evaluate_surface_self_contacts_v1(
        positions,mass,topo,thickness=.1,cell_size=1.,project=True,
    )
    assert result.projections==0
    assert result.maximum_penetration==0.


def test_self_contact_resource_and_degenerate_surface_fail_closed():
    positions={
        "a":_v(-1.,-1.,0.),"b":_v(1.,-1.,0.),
        "c":_v(0.,1.,0.),
        "p":_v(0.,0.,.01),"q":_v(.1,0.,.01),
    }
    topo=prepare_surface_self_contact_topology_v1(
        (("a","b","c"),),
        (("a","b",2.),("b","c",2.),("c","a",2.)),
    )
    mass={v:1. for v in positions}
    with pytest.raises(QualificationError,match="CANDIDATE_RESOURCE_BOUND"):
        evaluate_surface_self_contacts_v1(
            positions,mass,topo,thickness=.05,cell_size=1.,
            max_pairs=1,project=True,
        )
    with pytest.raises(QualificationError,match="SPATIAL_RESOURCE_BOUND"):
        evaluate_surface_self_contacts_v1(
            positions,mass,topo,thickness=.05,cell_size=.0001,
            max_cells=10,project=True,
        )
    positions["c"]=_v(0.,-1.,0.)
    with pytest.raises(QualificationError,match="DEGENERATE_MOVING_FACE"):
        evaluate_surface_self_contacts_v1(
            positions,mass,topo,thickness=.05,cell_size=1.,
            project=True,
        )


def test_opt_in_surface_self_contact_state_replay_and_fail_closed_policy():
    parents,domain,policy,primary=_setup(
        self_collision_thickness=.01,gravity_xyz=(0.,0.,0.),
    )
    start=_simulate(parents,domain,policy,primary)
    out=_simulate(parents,domain,policy,primary,
                  previous_state=start.state,dt_seconds=1./60.)
    assert out.status=="PASS_XPBD_SURFACE_RUNTIME"
    assert out.metadata["surface_self_triangle_collision_qualified"] is False
    assert out.metadata["discrete_vertex_triangle_edge_edge_contact_residual_qualified"] is True
    assert out.metadata["self_contact_vertex_triangle_and_edge_edge_enabled"] is True
    assert out.metadata["self_contact_max_penetration"]==0.
    assert out.deformation.canonical_mesh_vertex_ids==primary.canonical_mesh_vertex_ids
    saved=json.loads(json.dumps(out.state.to_dict()))
    reopened=xpbd_surface_state_from_dict_v1(saved)
    next1=_simulate(parents,domain,policy,primary,
                    previous_state=out.state,dt_seconds=1./60.)
    next2=_simulate(parents,domain,policy,primary,
                    previous_state=reopened,dt_seconds=1./60.)
    assert next1.state==next2.state
    assert next1.deformation==next2.deformation
    with pytest.raises(QualificationError,match="THICKNESS_INVALID"):
        _simulate(parents,domain,replace(policy,self_collision_thickness=-.1),primary)
    with pytest.raises(QualificationError,match="RESOURCE_POLICY_INVALID"):
        _simulate(parents,domain,replace(policy,max_self_collision_pairs=0),primary)
    with pytest.raises(QualificationError,match="INACTIVE_COMPLIANCE"):
        _simulate(parents,domain,replace(policy,
            self_collision_thickness=0.,self_collision_compliance=.1),primary)


def test_parallel_overlapping_edges_do_not_miss_contact_and_spatial_overflow_rejects():
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import _closest_edges,_cells
    p,q,s,t=_closest_edges(_v(0,0,0),_v(2,0,0),_v(1,.01,0),_v(3,.01,0))
    assert np.linalg.norm(p-q)==pytest.approx(.01)
    positions={"a":_v(0,0,0),"b":_v(2,0,0),"c":_v(1,.01,0),"d":_v(3,.01,0)}
    topo=prepare_surface_self_contact_topology_v1((),(("a","b",2.),("c","d",2.)))
    mass={j:1. for j in positions}
    result=evaluate_surface_self_contacts_v1(positions,mass,topo,thickness=.05,cell_size=1.,project=False)
    assert result.maximum_penetration==pytest.approx(.04)
    projected=evaluate_surface_self_contacts_v1(positions,mass,topo,thickness=.05,cell_size=1.,project=True)
    assert projected.projections==1
    with pytest.raises(QualificationError,match="SPATIAL_RESOURCE_BOUND"):
        list(_cells(_v(1e30,0,0),_v(1e30,1,1),1.,1024))


def test_native_closest_edge_query_in_ordered_contact_projection(tmp_path):
    import subprocess
    from pathlib import Path
    from hashlib import sha256
    from compiler.realsas_compiler_core.mechanics_native_distance_kernel_v1 import NativeDistanceKernelV1
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import _closest_edges
    source=Path(__file__).resolve().parents[2]/"runtime/realsas_cpp/src/rss_vnext_xpbd_distance_kernel_v1.cpp"
    library=tmp_path/"xpbd.so"
    subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC","-ffp-contract=off",
        str(source),"-o",str(library)],check=True,capture_output=True)
    kernel=NativeDistanceKernelV1(library,expected_sha256=sha256(library.read_bytes()).hexdigest(),enable_edge_contact=True)
    rng=np.random.default_rng(28)
    for i in range(128):
        a,b,c,d=rng.normal(size=(4,3))
        if i%2==0:d=c+(b-a)*.7
        p,q,s,t=_closest_edges(a,b,c,d)
        x,y,u,v=kernel.closest_edges(a,b,c,d)
        # Parallel ties may choose different parameter pairs; only distance
        # and segment membership are invariant in that case.
        assert np.linalg.norm(x-y)==pytest.approx(np.linalg.norm(p-q),abs=1e-12)
        np.testing.assert_allclose(x,a+u*(b-a),rtol=0.,atol=1e-12)
        np.testing.assert_allclose(y,c+v*(d-c),rtol=0.,atol=1e-12)
    initial={"a":_v(-1,0,0),"b":_v(1,0,0),"c":_v(0,-1,.01),"d":_v(0,1,.01)}
    topo=prepare_surface_self_contact_topology_v1((),(("a","b",2.),("c","d",2.)))
    mass={j:1. for j in initial}
    a={j:p.copy() for j,p in initial.items()};b={j:p.copy() for j,p in initial.items()}
    la={};lb={};calls=[]
    def query(*args):
        calls.append(1)
        return kernel.closest_edges(*args)
    for _ in range(3):
        x=evaluate_surface_self_contacts_v1(a,mass,topo,thickness=.05,cell_size=1.,lambdas=la,project=True)
        y=evaluate_surface_self_contacts_v1(b,mass,topo,thickness=.05,cell_size=1.,lambdas=lb,project=True,edge_query=query)
        assert x.projections==y.projections and x.candidate_pairs==y.candidate_pairs
        assert x.maximum_penetration==pytest.approx(y.maximum_penetration,abs=1e-12)
        np.testing.assert_allclose(list(a.values()),list(b.values()),rtol=0.,atol=1e-12)
    assert calls and la.keys()==lb.keys()
    np.testing.assert_allclose(list(la.values()),list(lb.values()),rtol=0.,atol=1e-12)


def test_native_triangle_contact_query_regions_and_ordered_projection(tmp_path):
    import subprocess
    from pathlib import Path
    from hashlib import sha256
    from compiler.realsas_compiler_core.mechanics_native_distance_kernel_v1 import NativeDistanceKernelV1
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import _closest_triangle
    source=Path(__file__).resolve().parents[2]/"runtime/realsas_cpp/src/rss_vnext_xpbd_distance_kernel_v1.cpp"
    library=tmp_path/"triangle.so"
    subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC","-ffp-contract=off",
        str(source),"-o",str(library)],check=True,capture_output=True)
    kernel=NativeDistanceKernelV1(library,expected_sha256=sha256(library.read_bytes()).hexdigest(),
        enable_triangle_contact=True)
    a,b,c=_v(0,0,0),_v(1,0,0),_v(0,1,0)
    for p in (_v(-.1,-.2,.1),_v(1.2,-.1,.1),_v(-.1,1.2,.1),
              _v(.5,-.2,.1),_v(-.2,.5,.1),_v(.8,.8,.1),_v(.2,.3,.1)):
        x,w=_closest_triangle(p,a,b,c);y,z=kernel.closest_triangle(p,a,b,c)
        np.testing.assert_allclose(y,x,atol=1e-12,rtol=0.)
        np.testing.assert_allclose(z,w,atol=1e-12,rtol=0.)
    with pytest.raises(QualificationError,match="DEGENERATE_MOVING_FACE"):
        kernel.closest_triangle(a,a,a,c)
    initial={"a":_v(-1,-1,0),"b":_v(1,-1,0),"c":_v(0,1,0),"p":_v(.1,0,.01)}
    topology=prepare_surface_self_contact_topology_v1(
        (("a","b","c"),),(("a","b",2.),("b","c",2.),("c","a",2.)))
    mass={"a":0.,"b":.5,"c":.5,"p":1.}
    ref={j:p.copy() for j,p in initial.items()};got={j:p.copy() for j,p in initial.items()}
    lr={};lg={};calls=[]
    def traced(*args):
        calls.append(1)
        return kernel.closest_triangle(*args)
    for _ in range(3):
        x=evaluate_surface_self_contacts_v1(ref,mass,topology,thickness=.05,
            cell_size=1.,lambdas=lr,project=True)
        y=evaluate_surface_self_contacts_v1(got,mass,topology,thickness=.05,
            cell_size=1.,lambdas=lg,project=True,triangle_query=traced)
        assert x.projections==y.projections and x.candidate_pairs==y.candidate_pairs
        assert x.maximum_penetration==pytest.approx(y.maximum_penetration,abs=1e-12)
        np.testing.assert_allclose(list(ref.values()),list(got.values()),atol=1e-12,rtol=0.)
    assert calls and lr.keys()==lg.keys()
    np.testing.assert_allclose(list(lr.values()),list(lg.values()),atol=1e-12,rtol=0.)
    np.testing.assert_array_equal(got["a"],initial["a"])


def test_self_contact_grid_pair_set_matches_independent_cell_overlap_reference():
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import _pairs
    rng=np.random.default_rng(164)
    positions={f"v{i:02d}":p for i,p in enumerate(rng.uniform(-1.,1.,(18,3)))}
    ids=sorted(positions)
    faces=tuple(tuple(ids[i:i+3]) for i in range(0,18,3))
    edges=tuple((a,b,1.) for a,b in sorted({tuple(sorted((f[i],f[(i+1)%3])))
        for f in faces for i in range(3)}))
    topo=prepare_surface_self_contact_topology_v1(faces,edges)
    thickness=.05;cell_size=.4
    def cells(vertices):
        p=np.stack([positions[j] for j in vertices])
        lo=np.floor((p.min(0)-thickness)/cell_size).astype(int)
        hi=np.floor((p.max(0)+thickness)/cell_size).astype(int)
        return set((i,j,k) for i in range(lo[0],hi[0]+1)
            for j in range(lo[1],hi[1]+1) for k in range(lo[2],hi[2]+1))
    excluded=lambda a,b:a==b or b in topo.one_ring.get(a,())
    f_cells=[cells(f) for f in topo.faces];e_cells=[cells(e) for e in topo.edges]
    vt=[(j,i) for j in ids for i,f in enumerate(topo.faces)
        if tuple(np.floor(positions[j]/cell_size).astype(int)) in f_cells[i]
        and not any(excluded(j,k) for k in f)]
    ee=[(i,j) for i,e in enumerate(topo.edges) for j in range(i+1,len(topo.edges))
        if e_cells[i]&e_cells[j] and not any(excluded(a,b) for a in e for b in topo.edges[j])]
    assert _pairs(positions,topo,thickness,cell_size,16384,200000)==(vt,ee)


def test_self_contact_grid_bounds_raw_excluded_pair_work():
    # All edges share a hub, so topology excludes every edge pair.
    # Nonetheless the dense cell lists would cause millions of visits.
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_self_contact_v1 import _pairs
    positions={"hub":_v(.01,.01,.01)}
    edges=[]
    for i in range(1500):
        j=f"leaf{i:04d}"
        positions[j]=_v(.02+i*1e-6,.01,.01)
        edges.append(("hub",j,1.))
    topo=prepare_surface_self_contact_topology_v1((),tuple(edges))
    with pytest.raises(QualificationError,match="GRID_WORK_RESOURCE_BOUND"):
        _pairs(positions,topo,.001,1.,1,200000)


def test_native_snapshot_bvh_exact_aabb_candidates_and_final_contact(tmp_path):
    import subprocess
    from pathlib import Path
    from hashlib import sha256
    from compiler.realsas_compiler_core.mechanics_native_distance_kernel_v1 import NativeDistanceKernelV1
    source=Path(__file__).resolve().parents[2]/"runtime/realsas_cpp/src/rss_vnext_xpbd_distance_kernel_v1.cpp"
    library=tmp_path/"bvh.so"
    subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC","-ffp-contract=off",
        str(source),"-o",str(library)],check=True,capture_output=True)
    kernel=NativeDistanceKernelV1(library,expected_sha256=sha256(library.read_bytes()).hexdigest(),
        enable_snapshot_bvh=True)
    rng=np.random.default_rng(914)
    ids=tuple(f"v{i:02d}" for i in range(18))
    faces=tuple(tuple(ids[i:i+3]) for i in range(0,18,3))
    edges=tuple((a,b,1.) for a,b in sorted({tuple(sorted((f[i],f[(i+1)%3])))
        for f in faces for i in range(3)}))
    topology=prepare_surface_self_contact_topology_v1(faces,edges)
    rows=kernel.prepare_snapshot_topology(ids,topology)
    excluded=lambda a,b:a==b or b in topology.one_ring.get(a,())
    for trial in range(12):
        pos=dict(zip(ids,rng.normal(size=(18,3))))
        th=.03+.002*trial
        m=th+16*np.finfo(float).eps*max(th,max(np.max(np.abs(v)) for v in pos.values()))
        def near(a,b):
            a=np.stack([pos[j] for j in a]);b=np.stack([pos[j] for j in b])
            return np.all(a.min(0)-b.max(0)<=m) and np.all(b.min(0)-a.max(0)<=m)
        vt=[(j,i) for j in ids for i,f in enumerate(faces) if near((j,),f)
            and not any(excluded(j,k) for k in f)]
        ee=[(i,j) for i,e in enumerate(topology.edges) for j in range(i+1,len(topology.edges))
            if near(e,topology.edges[j]) and not any(excluded(a,b) for a in e for b in topology.edges[j])]
        x,y,visits=kernel.snapshot_pairs(pos,rows,thickness=th,max_pairs=16384)
        assert (x,y)==(vt,ee)
        assert 0<visits<=8000000
    positions={"a":_v(-1,-1,0),"b":_v(1,-1,0),"c":_v(0,1,0),"p":_v(0,0,.01)}
    topo=prepare_surface_self_contact_topology_v1(
        (("a","b","c"),),(("a","b",2.),("b","c",2.),("c","a",2.)))
    prepared=kernel.prepare_snapshot_topology(tuple(positions),topo)
    calls=[]
    def query(p,t,cap):
        x,y,w=kernel.snapshot_pairs(p,prepared,thickness=t,max_pairs=cap)
        calls.append(w)
        return x,y
    mass={j:float(j=="p") for j in positions}
    result=evaluate_surface_self_contacts_v1(positions,mass,topo,thickness=.05,
        cell_size=1.,project=True,candidate_query=query)
    assert result.projections==1 and positions["p"][2]==pytest.approx(.05)
    final=evaluate_surface_self_contacts_v1(positions,mass,topo,thickness=.05,
        cell_size=1.,project=False,candidate_query=query)
    assert final.maximum_penetration<1e-9 and len(calls)==2
    with pytest.raises(QualificationError,match="VERTEX_DOMAIN"):
        kernel.prepare_snapshot_topology(("a","a"),topo)
