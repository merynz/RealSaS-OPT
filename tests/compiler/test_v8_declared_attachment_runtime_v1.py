"""V8 bridge contract: explicit inputs, existing solver, no implicit promotion."""
from types import SimpleNamespace
import pytest
from compiler.rss_vnext.workers import rss_vnext_v8_declared_runtime_v1 as runtime
from compiler.realsas_compiler_core.types import QualificationError


def test_v8_runtime_dispatches_explicit_attachment_solver(monkeypatch):
    calls={}
    monkeypatch.setattr(runtime,"prepare_v8_declared_runtime_domains_v1",
        lambda *a,**k:dict(mechanics="m",secondary_domain=None,surface_domain=None))
    def solve(*a,**k):
        calls.update(k)
        return SimpleNamespace(frames=())
    monkeypatch.setattr(runtime,"evaluate_mechanics_intervention_sequence_v1",solve)
    target={"a":(1.,2.,3.)}
    result=runtime.evaluate_v8_declared_runtime_sequence_v1(None,None,None,None,(),
        selection=None,max_canonical_weight_error=0.,
        solve_attachment_targets=True,required_attachment_world_positions=target,
        relative_attachment_bridges=("declared-link",))
    assert calls["solver_mode"]=="DECLARED_MULTI_GOAL_V1"
    assert calls["multi_goal_jacobian_mode"]=="ANALYTIC_RESEARCH_V1"
    assert calls["required_attachment_world_positions"] is target
    assert calls["relative_attachment_bridges"]==("declared-link",)
    assert calls["attachment_orientation_mode"]=="SOLVE_DECLARED_RESEARCH_V1"
    assert result["independent_rigid_socket_selection_count"]==0
    runtime.evaluate_v8_declared_runtime_sequence_v1(None,None,None,None,(),
        selection=None,max_canonical_weight_error=0.)
    assert calls["solver_mode"]=="FABRIK_V1"
    assert calls["attachment_orientation_mode"]=="EVALUATE_ONLY"
    with pytest.raises(QualificationError,match="EVIDENCE_CONTEXT"):
        runtime.evaluate_v8_declared_runtime_sequence_v1(None,None,None,None,(),
            selection=None,max_canonical_weight_error=0.,selected_sockets=((1,None),))


def test_v8_socket_replay_requires_exact_directed_addresses(monkeypatch):
    from tests.compiler.test_mechanics_rigid_socket_authority_v1 import _contact_case,_registry
    from dataclasses import replace
    mesh,rig,skin,mechanics,d=_contact_case()
    # Isolate V8-to-existing-authority address wiring; the authority itself
    # executes the actual canonical contact and common-joint LBS court.
    row=dict(anchor_event_index=7,status="UNQUALIFIED_BARYCENTRIC_SOCKET_HYPOTHESIS",
        held=dict(component_id=d.held_component_id,face_index=d.held_face_index,barycentric=d.held_barycentric),
        holder=dict(component_id=d.holder_component_id,face_index=d.holder_face_index,barycentric=d.holder_barycentric))
    monkeypatch.setattr(runtime,"measure_v8_socket_surface_candidates_v1",
        lambda *a,**k:dict(rows=[row],measurement_sha256="a"*64,
            anchor_frame_replay=dict(rows=[dict(anchor_event_index=7,anchor_ordinal=0)])))
    # Canonical fixtures predate V8 proposal IDs. Use a V8-shaped anchor only
    # for this address-boundary test; the exact original rig is passed to
    # the existing independent preparation court.
    original=runtime.prepare_rigid_socket_v1
    monkeypatch.setattr(runtime,"prepare_rigid_socket_v1",
        lambda m,r,s,me,**k:original(m,rig,s,me,**k))
    v8=SimpleNamespace(attachment_anchors=(SimpleNamespace(
        source_proposal_anchor_id="P:A:0000",canonical_anchor_id=d.anchor_id),))
    def prepare(decl=d,registry=None):
        return runtime.prepare_v8_declared_rigid_sockets_v1(None,mesh,v8,skin,mechanics,
            config=None,selected_sockets=((7,decl),),trusted_contact_registry=registry,max_pairs=8)
    p,digest=prepare(registry=_registry(d))
    assert p[0].declaration==d and digest=="a"*64
    with pytest.raises(QualificationError,match="CONTACT_RECEIPT"):
        prepare(registry={})
    with pytest.raises(QualificationError,match="DECLARED_ADDRESS_DRIFT"):
        prepare(replace(d,held_barycentric=(0.,1.,0.)),_registry(d))
    with pytest.raises(QualificationError,match="CANONICAL_ANCHOR_DRIFT"):
        prepare(replace(d,anchor_id="wrong"),_registry(d))
