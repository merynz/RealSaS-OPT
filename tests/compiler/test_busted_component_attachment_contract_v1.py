from __future__ import annotations

from dataclasses import replace
import pytest

from compiler.realsas_compiler_core.component_attachment_contract_v1 import (
    SCHEMA, PRESENTATION_ROLES,
    AttachmentV1, ComponentAttachmentGraphV1,
    ComponentGraphError, ComponentV1, RigBindingV1,
    SocketV1, SurfaceRegionV1,
)

SHA = "a" * 64
RIG = "b" * 64
QUAT = (0., 0., 0., 1.)


def graph():
    return ComponentAttachmentGraphV1(
        character_id="Pieta",
        components=(
            ComponentV1("pieta:body", "BODY_CORE", "humanoid",
                        source_part_ids=()),
            ComponentV1("pieta:wing", "ANATOMICAL_APPENDAGE", "wing",
                        source_part_ids=("n00013_p000", "n00015_p000",
                                         "n00019_p000", "n00021_p000")),
            ComponentV1("pieta:cloth", "GARMENT", "cape",
                        source_part_ids=("n00011_p000",)),
            ComponentV1("pieta:sword", "EQUIPMENT", "sword",
                        source_part_ids=("n00025_p000",)),
        ),
        surfaces=(
            SurfaceRegionV1("body_surface", "pieta:body",
                            "primary_form", layer_rank=0,
                            authority="HYPOTHESIS"),
            SurfaceRegionV1("wing_front", "pieta:wing",
                            "secondary_form", layer_rank=None,
                            authority="UNKNOWN"),
            SurfaceRegionV1("cloth_overlay", "pieta:cloth",
                            "outer_covering", layer_rank=1,
                            authority="HYPOTHESIS"),
        ),
        rig_bindings=(
            RigBindingV1("pieta:body", "SKINNED",
                         ("J:body",), ("K:core",), RIG),
            RigBindingV1("pieta:wing", "SKINNED",
                         ("J:wing_root",), ("K:wing",), RIG),
            RigBindingV1("pieta:cloth", "HYBRID"),
            RigBindingV1("pieta:sword", "UNKNOWN"),
        ),
        sockets=(
            SocketV1("hand_grip", "pieta:body", "JOINT", "J:right_hand",
                     (0., 0., 0.), QUAT, "MODEL_HYPOTHESIS",
                     canonical_rig_lineage_hash=RIG),
            SocketV1("wing_root", "pieta:body", "JOINT", "J:chest",
                     (0., 0., 0.), QUAT, "MODEL_HYPOTHESIS",
                     canonical_rig_lineage_hash=RIG),
        ),
        attachments=(
            AttachmentV1("wing_to_body", "pieta:wing", "pieta:body",
                         "wing_root", "ARTICULATED_ROOT"),
            AttachmentV1("sword_grip", "pieta:sword", "pieta:body",
                         "hand_grip", "RIGID_SOCKET",
                         active_interval_seconds=(0., 2.5),
                         held_local_position=(0., 0., 0.),
                         held_local_rotation_xyzw=QUAT),
        ),
    )


def test_pieta_contract_keeps_wing_cloth_and_sword_independent():
    value = graph()
    value.validate()
    assert value.schema_version == SCHEMA
    assert len(PRESENTATION_ROLES) == 4
    assert value.structural_sha256 == graph().structural_sha256
    assert value.components[3].kind == "EQUIPMENT"
    assert value.attachments[-1].held_component_id == "pieta:sword"
    assert value.attachments[-1].holder_component_id == "pieta:body"


def test_source_part_identity_does_not_force_semantic_identity():
    value = graph()
    assert len(value.components[1].source_part_ids) == 4
    assert len([s for s in value.surfaces if s.component_id == "pieta:wing"]) == 1
    assert all(s.authority != "SOURCE_QUALIFIED" for s in value.surfaces)


@pytest.mark.parametrize("mutate,error", [
    (lambda g: replace(g, attachments=(replace(g.attachments[-1],
        held_component_id="pieta:body"),)), "ATTACHMENT_SELF_PARENT"),
    (lambda g: replace(g, attachments=(replace(g.attachments[-1],
        holder_socket_id="wing_root", holder_component_id="pieta:cloth"),)),
     "COMPONENT_GRAPH_SOCKET_HOST_MISMATCH"),
    (lambda g: replace(g, sockets=(replace(g.sockets[0],
        local_rotation_xyzw=(0., 0., 0., 0.)),g.sockets[1])),
     "SOCKET_FRAME_INVALID"),
    (lambda g: replace(g, attachments=(replace(g.attachments[-1],
        held_local_rotation_xyzw=None),)), "ATTACHMENT_HELD_FRAME_PARTIAL"),
    (lambda g: replace(g, attachments=(replace(g.attachments[-1],
        active_interval_seconds=(3., 1.)),)), "ATTACHMENT_ACTIVE_INTERVAL"),
    (lambda g: replace(g, components=(g.components[0], g.components[1],
        g.components[2], replace(g.components[3],
        canonical_mesh_component_ids=("partA",))),
        rig_bindings=g.rig_bindings), None),
])
def test_contract_malformed_cases(mutate,error):
    obj = mutate(graph())
    if error is None:
        obj.validate()
    else:
        with pytest.raises(ComponentGraphError, match=error):
            obj.validate()


def test_wrong_owner_and_cycles_rejected():
    g = graph()
    with pytest.raises(ComponentGraphError, match="COMPONENT_GRAPH_ATTACHMENT_CYCLE"):
        replace(g, attachments=(
            g.attachments[0], g.attachments[1],
            AttachmentV1("back", "pieta:body", "pieta:wing",
                         "wing_socket", "UNKNOWN"),
        ), sockets=g.sockets + (
            SocketV1("wing_socket", "pieta:wing", "WORLD", "world",
                     (0., 0., 0.), QUAT),)).validate()


def test_nearness_skin_and_name_do_not_qualify_socket_or_surface():
    g = graph()
    invalid_surface = replace(g.surfaces[0], authority="SOURCE_QUALIFIED")
    with pytest.raises(ComponentGraphError, match="SURFACE_REGION_QUALIFIED_PROOF_MISSING"):
        replace(g, surfaces=(invalid_surface,) + g.surfaces[1:]).validate()
    fake_socket = replace(g.sockets[0], authority="SOURCE_OBSERVED")
    with pytest.raises(ComponentGraphError, match="SOCKET_EVIDENCE_NOT_BOUND"):
        replace(g, sockets=(fake_socket,g.sockets[1])).validate()
    fake_link = replace(g.attachments[1], state="SOURCE_OBSERVED")
    with pytest.raises(ComponentGraphError, match="ATTACHMENT_SOURCE_PROOF_MISSING"):
        replace(g, attachments=(g.attachments[0],fake_link)).validate()


def test_runtime_admission_cannot_be_self_asserted():
    g = graph()
    with pytest.raises(ComponentGraphError, match="SELF_ATTESTED_ADMISSION_FORBIDDEN"):
        replace(g, compiler_product_admission=True).validate()
    with pytest.raises(ComponentGraphError, match="SELF_ATTESTED_ADMISSION_FORBIDDEN"):
        replace(g, source_training_admission=True).validate()


def test_multiple_socket_holders_not_equivalent_to_two_attachments():
    g = graph()
    link = AttachmentV1("other", "pieta:sword", "pieta:body",
                        "wing_root", "RIGID_SOCKET")
    with pytest.raises(ComponentGraphError, match="COMPONENT_GRAPH_MULTIPLE_HOLDERS_UNSUPPORTED"):
        replace(g, attachments=g.attachments+(link,)).validate()


def test_cross_component_mesh_id_double_assignment_rejected():
    g = graph()
    components = (replace(g.components[0],
                    canonical_mesh_component_ids=("M:0",)),g.components[1],
                  g.components[2],replace(g.components[3],
                    canonical_mesh_component_ids=("M:0",)))
    with pytest.raises(ComponentGraphError, match="COMPONENT_GRAPH_MESH_OWNER_DUPLICATE"):
        replace(g, components=components).validate()


def test_compiler_qualified_socket_necessary_but_not_sufficient():
    g = graph()
    link = replace(g.attachments[1], state="COMPILER_QUALIFIED",
                   evidence_sha256=SHA)
    with pytest.raises(ComponentGraphError, match="COMPONENT_GRAPH_UNQUALIFIED_SOCKET"):
        replace(g, attachments=(g.attachments[0],link)).validate()


def test_sword_can_move_between_sockets_over_non_overlapping_time():
    g = graph()
    # The sword can be re-equipped without creating a second component ID.
    new_socket = SocketV1("back_mount", "pieta:body", "JOINT",
                          "J:spine", (0., 0., 0.), QUAT,
                          canonical_rig_lineage_hash=RIG)
    new_link = AttachmentV1("sword_back", "pieta:sword",
                            "pieta:body", "back_mount", "RIGID_SOCKET",
                            active_interval_seconds=(2.5, 5.))
    replace(g, sockets=g.sockets + (new_socket,),
            attachments=g.attachments + (new_link,)).validate()
    with pytest.raises(ComponentGraphError,
                       match="COMPONENT_GRAPH_MULTIPLE_HOLDERS_UNSUPPORTED"):
        replace(g, sockets=g.sockets + (new_socket,),
                attachments=g.attachments + (
                    replace(new_link,active_interval_seconds=(2.,5.)),)
                ).validate()
