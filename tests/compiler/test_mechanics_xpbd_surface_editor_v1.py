from __future__ import annotations

"""TESSA surface XPBD in the actual editor/Graphics projection consumer."""

from dataclasses import replace
import json

import pytest

from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import (
    ControllablePuppetSessionV1,
)
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.mechanics_xpbd_domain_v1 import (
    DeclaredXPBDSecondaryRequestV1,
    prepare_declared_xpbd_secondary_domain_v1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_secondary_v1 import (
    XPBDSecondaryPolicyV1, XPBDSecondaryChainPolicyV1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_surface_v1 import (
    DeclaredXPBDSurfaceRequestV1, XPBDSurfacePolicyV1,
    XPBDSurfaceJointSphereColliderV1,
    prepare_declared_xpbd_surface_domain_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_mechanics_xpbd_product_bridge_v1 import _editor_bundle


def _editor():
    bundle,_,_=_editor_bundle()
    domain=prepare_declared_xpbd_surface_domain_v1(
        bundle.mesh,bundle.rig,bundle.skin,bundle.mechanics,
        DeclaredXPBDSurfaceRequestV1(
            selected_faces=bundle.mesh.faces,
            pinned_vertex_ids=("MV:0",),
        ),
    )
    policy=XPBDSurfacePolicyV1(domain_hash=domain.domain_hash)
    return bundle,domain,policy


def test_editor_surface_simulation_updates_same_canonical_graphics_vertices():
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    session.enable_declared_xpbd_surface(domain,policy)
    base=session.frame()
    assert base.xpbd_surface_state.ticks==0
    assert base.xpbd_surface_state.frames==0
    session.set_view_index(2)
    snapshot=session.frame()
    assert snapshot.xpbd_surface_state==base.xpbd_surface_state
    session.set_view_index(0)
    again=session.frame()
    assert again.xpbd_surface_state==base.xpbd_surface_state
    advanced=session.frame(dt_seconds=1./60.)
    assert advanced.xpbd_surface_state.ticks==2
    assert advanced.product_revision_id==base.product_revision_id
    assert advanced.deformed.mesh_lineage_hash==base.deformed.mesh_lineage_hash
    assert advanced.deformed.canonical_mesh_vertex_ids==base.deformed.canonical_mesh_vertex_ids
    assert advanced.pose==base.pose
    assert advanced.deformed.positions!=base.deformed.positions
    assert advanced.meshes!=base.meshes
    assert session.frame().xpbd_surface_state==advanced.xpbd_surface_state
    session.disable_declared_xpbd_surface()
    assert session.frame().xpbd_surface_state is None


def test_editor_surface_state_can_be_exported_reopened_and_replayed_without_drift():
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    session.enable_declared_xpbd_surface(domain,policy)
    session.frame()
    checkpoint=session.frame(dt_seconds=1./60.)
    wire=json.loads(json.dumps(session.export_xpbd_surface_runtime_state()))
    assert wire["state_hash"]==checkpoint.xpbd_surface_state.state_hash
    reopened=ControllablePuppetSessionV1(bundle)
    reopened.enable_declared_xpbd_surface(domain,policy)
    reopened.restore_xpbd_surface_runtime_state(wire)
    assert reopened.frame().xpbd_surface_state==checkpoint.xpbd_surface_state
    next_original=session.frame(dt_seconds=1./60.)
    next_reopened=reopened.frame(dt_seconds=1./60.)
    assert next_original.deformed==next_reopened.deformed
    assert next_original.xpbd_surface_state==next_reopened.xpbd_surface_state
    assert next_original.meshes==next_reopened.meshes
    tampered=json.loads(json.dumps(wire))
    tampered["particles"][0]["world_P"][0]+=0.3
    with pytest.raises(QualificationError,match="STATE_HASH_DRIFT"):
        reopened.restore_xpbd_surface_runtime_state(tampered)
    assert reopened.frame().xpbd_surface_state==next_reopened.xpbd_surface_state


def test_editor_refuses_rehashed_surface_or_double_owned_joint_particles():
    bundle,domain,policy=_editor()
    # A one-triangle editor fixture has no bend pairs; forge a real
    # accepted stretch constraint to test content-addressed requalification.
    assert domain.stretch_edges
    forged=replace(domain,stretch_edges=())
    forged=replace(forged,domain_hash=content_sha256({
        k:v for k,v in forged.to_dict().items() if k!="domain_hash"
    }))
    session=ControllablePuppetSessionV1(bundle)
    with pytest.raises(QualificationError,match="DOMAIN_REQUALIFICATION_DRIFT"):
        session.enable_declared_xpbd_surface(
            forged,replace(policy,domain_hash=forged.domain_hash),
        )
    session.enable_declared_xpbd_surface(domain,policy)
    joint_domain=prepare_declared_xpbd_secondary_domain_v1(
        bundle.mesh,bundle.rig,bundle.skin,bundle.mechanics,
        DeclaredXPBDSecondaryRequestV1(("K0",)),
    )
    joint_policy=XPBDSecondaryPolicyV1(
        domain_hash=joint_domain.domain_hash,
        chains=(XPBDSecondaryChainPolicyV1("K0"),),
    )
    with pytest.raises(QualificationError,match="SURFACE_DOUBLE_OWNERSHIP"):
        session.enable_declared_xpbd_secondary(joint_domain,joint_policy)
    assert session.frame().xpbd_surface_state.ticks==0


def test_editor_does_not_advance_physics_or_grant_label_authority_implicitly():
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    with pytest.raises(QualificationError,match="DT_WITHOUT_POLICY"):
        session.frame(dt_seconds=1./60.)
    session.enable_declared_xpbd_surface(domain,policy)
    session.frame()
    with pytest.raises(QualificationError,match="STATE_WIRE"):
        session.restore_xpbd_surface_runtime_state({"random":"payload"})


def test_editor_joint_attached_collider_pose_snapshot_and_reopen():
    bundle,domain,base_policy=_editor()
    jid=bundle.rig.joints[0].canonical_joint_id
    proxy=XPBDSurfaceJointSphereColliderV1(
        "explicit_body_proxy",jid,radius=1.e-5,
    )
    policy=replace(base_policy,joint_spheres=(proxy,))
    editor=ControllablePuppetSessionV1(bundle)
    editor.enable_declared_xpbd_surface(domain,policy)
    first=editor.frame()
    expected_joint=next(row.solved_P for row in first.pose.joints
                        if row.canonical_joint_id==jid)
    expected_centers=[["explicit_body_proxy",list(expected_joint)]]
    assert first.xpbd_surface_state.metadata[
        "kinematic_joint_sphere_centers"
    ]==expected_centers
    editor.set_view_index(2)
    assert editor.frame().xpbd_surface_state==first.xpbd_surface_state
    editor.set_view_index(0)
    advanced=editor.frame(dt_seconds=1./60.)
    assert advanced.xpbd_surface_state.ticks==2
    checkpoint=json.loads(json.dumps(editor.export_xpbd_surface_runtime_state()))
    reopened=ControllablePuppetSessionV1(bundle)
    reopened.enable_declared_xpbd_surface(domain,policy)
    reopened.restore_xpbd_surface_runtime_state(checkpoint)
    assert reopened.frame().xpbd_surface_state==advanced.xpbd_surface_state
    original_next=editor.frame(dt_seconds=1./60.)
    reopened_next=reopened.frame(dt_seconds=1./60.)
    assert original_next.deformed==reopened_next.deformed
    assert original_next.xpbd_surface_state==reopened_next.xpbd_surface_state


def test_attachment_protected_vertices_block_surface_domain_before_mutation():
    from types import SimpleNamespace
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    # Test the ownership guard with a previously admitted rigid footprint;
    # not a substitute for a full rigid source-contact admission test.
    prepared=SimpleNamespace(mode="RIGID_SOCKET",
        checked_vertex_ids=(domain.dynamic_vertex_ids[0],))
    session._rigid_socket_activations["fixture"]=prepared
    with pytest.raises(QualificationError,match="ATTACHMENT_SURFACE_DOUBLE_OWNERSHIP"):
        session.enable_declared_xpbd_surface(domain,policy)
    assert session._xpbd_surface_domain is None
    session._rigid_socket_activations.clear()
    session.enable_declared_xpbd_surface(domain,policy)
    with pytest.raises(QualificationError,match="ATTACHMENT_SURFACE_DOUBLE_OWNERSHIP"):
        session._check_attachment_physics_overlap(prepared=prepared,
            surface=session._xpbd_surface_domain)
    assert session._xpbd_surface_domain==domain


def test_rss_overlay_rejects_unrepresented_unsimulated_surface_policy():
    from compiler.rss_vnext.core.puppet_editor_rss_reopen_v1 import _edit_state
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    session.enable_declared_xpbd_surface(domain,policy)
    assert session._xpbd_surface_state is None
    with pytest.raises(QualificationError,match="UNREPRESENTED_PHYSICS_POLICY"):
        _edit_state(session,"a"*64)
    assert session._xpbd_surface_state is None


def test_surface_activation_and_restore_use_same_primary_solver_as_frame(monkeypatch):
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    original=session._solve_primary_v1
    calls=[]
    def traced():
        calls.append("primary")
        return original()
    monkeypatch.setattr(session,"_solve_primary_v1",traced)
    session.enable_declared_xpbd_surface(domain,policy)
    assert calls==["primary"]
    frame=session.frame()
    assert calls==["primary","primary"]
    session.restore_xpbd_surface_runtime_state(frame.xpbd_surface_state.to_dict())
    # Restore independently validates the snapshot, then stages a complete frame.
    assert calls==["primary","primary","primary","primary"]
    assert session.frame().xpbd_surface_state==frame.xpbd_surface_state


def test_physics_admission_respects_selected_primary_failure(monkeypatch):
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    def rejected():
        raise QualificationError("SELECTED_PRIMARY_REJECTED")
    monkeypatch.setattr(session,"_solve_primary_v1",rejected)
    with pytest.raises(QualificationError,match="SELECTED_PRIMARY_REJECTED"):
        session.enable_declared_xpbd_surface(domain,policy)
    assert session._xpbd_surface_domain is None
    assert session._xpbd_surface_policy is None
    assert session._xpbd_surface_state is None


def test_surface_restore_rejects_rehashed_wrong_kinematic_pin_atomically():
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    session.enable_declared_xpbd_surface(domain,policy)
    initial=session.frame().xpbd_surface_state
    wire=json.loads(json.dumps(initial.to_dict()))
    wire["pinned_positions"][0][1][0]+=0.2
    wire["state_hash"]=content_sha256({k:v for k,v in wire.items() if k!="state_hash"})
    with pytest.raises(QualificationError,match="RESTORE_REPLAY_DRIFT"):
        session.restore_xpbd_surface_runtime_state(wire)
    assert session.frame().xpbd_surface_state==initial


def test_editor_native_surface_backend_runs_actual_frames_and_preserves_checkpoint(tmp_path,monkeypatch):
    import subprocess
    from pathlib import Path
    from hashlib import sha256
    import numpy as np
    from compiler.realsas_compiler_core.mechanics_native_distance_kernel_v1 import NativeDistanceKernelV1
    source=Path(__file__).resolve().parents[2]/"runtime/realsas_cpp/src/rss_vnext_xpbd_distance_kernel_v1.cpp"
    library=tmp_path/"xpbd.so"
    subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC","-ffp-contract=off",
        str(source),"-o",str(library)],check=True,capture_output=True)
    kernel=NativeDistanceKernelV1(library,expected_sha256=sha256(library.read_bytes()).hexdigest(),
        enable_area=True,enable_particles=True)
    bundle,domain,policy=_editor()
    with pytest.raises(QualificationError,match="PUPPET_NATIVE_SURFACE_KERNEL_DOMAIN"):
        ControllablePuppetSessionV1(bundle,native_distance_kernel=str(library))
    py=ControllablePuppetSessionV1(bundle)
    native=ControllablePuppetSessionV1(bundle,native_distance_kernel=kernel)
    calls=[]
    original=kernel.sweep
    def spy(*args):
        calls.append("distance")
        return original(*args)
    monkeypatch.setattr(kernel,"sweep",spy)
    for editor in (py,native):
        editor.enable_declared_xpbd_surface(domain,policy)
        editor.frame()
    assert not calls
    for dt in (1./60.,1./60.):
        a=py.frame(dt_seconds=dt);b=native.frame(dt_seconds=dt)
        assert a.pose==b.pose and a.product_revision_id==b.product_revision_id
        assert a.deformed.canonical_mesh_vertex_ids==b.deformed.canonical_mesh_vertex_ids
        np.testing.assert_allclose(a.deformed.positions,b.deformed.positions,rtol=0.,atol=1e-10)
        assert a.xpbd_surface_state.ticks==b.xpbd_surface_state.ticks
    assert len(calls)==2*4*policy.iterations
    checkpoint=native.export_xpbd_surface_runtime_state()
    reopened=ControllablePuppetSessionV1(bundle,native_distance_kernel=kernel)
    reopened.enable_declared_xpbd_surface(domain,policy)
    reopened.restore_xpbd_surface_runtime_state(checkpoint)
    assert reopened.frame().xpbd_surface_state==b.xpbd_surface_state
    a=native.frame(dt_seconds=1./60.);b=reopened.frame(dt_seconds=1./60.)
    assert a.xpbd_surface_state==b.xpbd_surface_state and a.deformed==b.deformed
    saved=native.export_xpbd_surface_runtime_state()
    def fail_after_write(*args):
        original(*args)
        raise QualificationError("TEST_NATIVE_KERNEL_FAILURE")
    monkeypatch.setattr(kernel,"sweep",fail_after_write)
    with pytest.raises(QualificationError,match="TEST_NATIVE_KERNEL_FAILURE"):
        native.frame(dt_seconds=1./60.)
    assert native.export_xpbd_surface_runtime_state()==saved
