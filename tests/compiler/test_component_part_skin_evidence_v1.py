from __future__ import annotations

from dataclasses import replace
import pytest

from compiler.realsas_compiler_core.component_part_skin_evidence_v1 import (
    canonical_component_part_skin_evidence_v1 as evidence,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_controllable_puppet_runtime_v1 import qualified_synthetic_bundle


def test_canonical_component_part_mass_is_replayed_not_a_semantic_label():
    bundle=qualified_synthetic_bundle()
    # Joint 0 belongs to both parts, joint 1 belongs to part 0, joint 2
    # belongs to part 1. Use separate paths sharing only the body root.
    rig=replace(bundle.rig,joints=(
        bundle.rig.joints[0],bundle.rig.joints[1],
        replace(bundle.rig.joints[2],parent_canonical_joint_id="J0"),
    ))
    events=[
        {"kind":2,"pointer_a":-1},{"kind":2,"pointer_a":0},{"kind":2,"pointer_a":0},
        {"kind":9,"pointer_a":0,"pointer_b":1,"pointer_c":0},
        {"kind":9,"pointer_a":0,"pointer_b":2,"pointer_c":1},
    ]
    out=evidence(mesh=bundle.mesh,rig=rig,skin=bundle.skin,control_events=events)
    row=out["components"][0]
    assert row["canonical_component_id"]=="body"
    assert row["residual_mass"]==pytest.approx(1./3.)
    assert [r["part_id"] for r in row["part_mass"]]==[0,1]
    assert [r["mass"] for r in row["part_mass"]]==pytest.approx([1./3.,1./3.])
    assert not out["component_ownership_qualified"]
    assert not out["attachment_qualified"]
    assert not out["physics_qualified"]
    events[2]["pointer_a"]=1
    with pytest.raises(QualificationError,match="CAUSAL_JOINT_REPLAY_DRIFT"):
        evidence(mesh=bundle.mesh,rig=rig,skin=bundle.skin,control_events=events)


def test_no_declared_parts_is_measured_as_residual_not_an_invented_binding():
    bundle=qualified_synthetic_bundle()
    events=[{"kind":2,"pointer_a":p} for p in (-1,0,1)]
    out=evidence(mesh=bundle.mesh,rig=bundle.rig,skin=bundle.skin,control_events=events)
    assert out["declared_part_count"]==0
    assert out["components"][0]["part_mass"]==[]
    assert out["components"][0]["residual_mass"]==pytest.approx(1.)


def _material_seam_bundle():
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from compiler.realsas_compiler_core.canonical_material_incidence_v1 import REPRESENTATIVE_KEY as K
    bundle=qualified_synthetic_bundle()
    a,b,c=bundle.mesh.vertices
    v=(replace(a,metadata={K:"CV:0"}),replace(b,metadata={K:"CV:1"}),
       replace(c,metadata={K:"CV:2"}),
       replace(b,canonical_mesh_vertex_id="MV:3",source_candidate_vertex_id="CV:3",
           metadata={K:"CV:1"},component_id="second"),
       replace(c,canonical_mesh_vertex_id="MV:4",source_candidate_vertex_id="CV:4",
           metadata={K:"CV:2"},component_id="second"),
       replace(a,canonical_mesh_vertex_id="MV:5",source_candidate_vertex_id="CV:5",
           P=(1.,1.,0.),metadata={K:"CV:5"},component_id="second"))
    mesh=replace(bundle.mesh,vertices=v,
        faces=(("MV:0","MV:1","MV:2"),("MV:3","MV:5","MV:4")),
        edges=bundle.mesh.edges+(("MV:3","MV:5"),("MV:5","MV:4"),("MV:3","MV:4")))
    mesh=replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    rig=replace(bundle.rig,mesh_lineage_hash=mesh.mesh_lineage_hash)
    a,b,c=bundle.skin.rows
    rows=(a,b,c,replace(b,canonical_mesh_vertex_id="MV:3",source_carrier_vertex_id="CV:3"),
        replace(c,canonical_mesh_vertex_id="MV:4",source_carrier_vertex_id="CV:4"),
        replace(a,canonical_mesh_vertex_id="MV:5",source_carrier_vertex_id="CV:5"))
    skin=replace(bundle.skin,mesh_lineage_hash=mesh.mesh_lineage_hash,rows=rows)
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    return mesh,rig,skin


def test_canonical_seam_sparse_rows_and_pose_gap_do_not_weld():
    from compiler.realsas_compiler_core.canonical_material_incidence_v1 import (
        canonical_material_seam_skin_evidence_v1,canonical_material_pose_gap_v1,
        canonical_material_representatives_v1)
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import DeformedMeshIRV1
    mesh,rig,skin=_material_seam_bundle()
    relation=canonical_material_representatives_v1(mesh)
    assert relation["MV:3"]=="MV:1" and relation["MV:4"]=="MV:2"
    assert mesh.vertices[3].component_id!=mesh.vertices[1].component_id
    a=canonical_material_seam_skin_evidence_v1(mesh=mesh,rig=rig,skin=skin)
    assert a["shared_class_count"]==2 and a["quotient_vertex_count"]==4
    assert a["algebraic_lbs_identity_sufficient"] and not a["physics_qualified"]
    rows=list(skin.rows);rows[3]=replace(rows[3],influences=(("J0",1.),))
    changed=replace(skin,rows=tuple(rows))
    changed=replace(changed,skin_lineage_hash=canonical_skin_lineage_hash_v2(changed))
    b=canonical_material_seam_skin_evidence_v1(mesh=mesh,rig=rig,skin=changed)
    assert b["unequal_skin_class_count"]==1 and b["max_representative_skin_l1"]==2.
    assert not b["algebraic_lbs_identity_sufficient"]
    deform=DeformedMeshIRV1(canonical_mesh_vertex_ids=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices),
        positions=tuple(v.P for v in mesh.vertices),mesh_lineage_hash=mesh.mesh_lineage_hash,
        skin_lineage_hash=skin.skin_lineage_hash,rig_lineage_hash=rig.rig_lineage_hash,metadata={})
    gap=canonical_material_pose_gap_v1(mesh,deform)
    assert gap["exact_pose_agreement"] and gap["max_representative_pose_gap"]==0.
    pos=list(deform.positions);pos[3]=(.5,1.25,0.)
    moved=replace(deform,positions=tuple(pos))
    gap=canonical_material_pose_gap_v1(mesh,moved)
    assert gap["separated_class_count"]==1 and gap["max_representative_pose_gap"]==.25
    assert not gap["repair_performed"] and moved.positions[3]==pos[3]


def test_canonical_incidence_rejects_partial_and_wrong_rest_relation():
    from compiler.realsas_compiler_core.canonical_material_incidence_v1 import (
        canonical_material_representatives_v1,REPRESENTATIVE_KEY)
    mesh,_,_=_material_seam_bundle()
    rows=list(mesh.vertices);rows[3]=replace(rows[3],metadata={})
    with pytest.raises(QualificationError,match="PARTIAL_DOMAIN"):
        canonical_material_representatives_v1(replace(mesh,vertices=tuple(rows)))
    rows=list(mesh.vertices);rows[3]=replace(rows[3],metadata={REPRESENTATIVE_KEY:"CV:0"})
    with pytest.raises(QualificationError,match="COMMON_REST_DRIFT"):
        canonical_material_representatives_v1(replace(mesh,vertices=tuple(rows)))
    assert canonical_material_representatives_v1(qualified_synthetic_bundle().mesh) is None


def test_runtime_frame_consumes_canonical_material_relation():
    import numpy as np
    from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import ControllablePuppetSessionV1
    from compiler.realsas_compiler_core.playback_full_surface_v3 import build_full_surface_runtime_meshes_v3
    mesh,rig,skin=_material_seam_bundle()
    bundle=qualified_synthetic_bundle()
    xyz=np.asarray([v.P for v in mesh.vertices])
    faces=np.array([[0,1,2],[3,5,4]],dtype=np.int64)
    uv=np.array([[0.,1.],[.5,.5],[0.,0.],[.5,.5],[0.,0.],[1.,.5]])
    surface=build_full_surface_runtime_meshes_v3(xyz,faces,
        cameras=bundle.cameras_by_view,uv_by_view={view:uv for view in bundle.cameras_by_view},
        slot_id="S_BODY",attachment_id="A_BODY")
    playback=replace(bundle.playback,meshes=surface.meshes,appearance_patches=tuple(
        replace(p,face_indices=(0,1)) for p in bundle.playback.appearance_patches))
    session=ControllablePuppetSessionV1(replace(bundle,mesh=mesh,rig=rig,skin=skin,
        playback=playback,vertex_ids_by_attachment={"A_BODY":tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)}))
    frame=session.frame()
    audit=frame.deformed.metadata["material_incidence_pose_gap"]
    assert audit["shared_class_count"]==2 and audit["max_representative_pose_gap"]==0.
    assert audit["exact_pose_agreement"] and not audit["physics_qualified"]
    assert len(frame.deformed.positions)==6
