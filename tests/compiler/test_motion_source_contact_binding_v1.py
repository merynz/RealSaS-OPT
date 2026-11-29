import numpy as np
import pytest

from compiler.realsas_compiler_core.motion_source_contact_binding_v1 import POLICY
from compiler.realsas_compiler_core.motion_contact_root_correction_v1 import POLICY as ROOT_POLICY
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import retarget_source_motion_to_canonical_controls_v1
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_motion_chain_twist_distribution_v1 import _parents
from tests.compiler.test_motion_contact_root_correction_v1 import _pose
from tests.compiler.test_motion_source_contact_evidence_v1 import _args,_request,_source


def _fixture():
    rig,mechanics=_parents(2)
    source=_source()
    for track in source["tracks"]:
        for k in track["keyframes"]:
            k["local_rotation_quat_xyzw"]=[0.,0.,0.,1.]
            k["local_translation_xyz"]=[0.,0.,0.]
    args={**_args(rig,mechanics),"source_contact_request":_request()}
    candidate=retarget_source_motion_to_canonical_controls_v1(source,**args)
    evidence=candidate.metadata["source_contact_evidence_report"]
    binding=dict(policy=POLICY,source_contact_report_sha256=evidence["report_sha256"],
        selected_interval_indices=[0],correction=dict(policy=ROOT_POLICY,
            root_control_id="C:J0",position_tolerance=1e-7,maximum_root_correction=1.))
    return rig,mechanics,source,args,candidate,binding


def test_approved_source_contact_binds_actual_target_entry_not_source_coordinates():
    rig,mechanics,source,args,candidate,binding=_fixture()
    result=retarget_source_motion_to_canonical_controls_v1(source,**args,source_contact_binding=binding)
    report=result.metadata["source_contact_binding_report"]
    row,=report["bindings"]
    assert row["target_joint_id"]=="E" and row["source_joint_id"]=="end"
    np.testing.assert_allclose(row["target_world_position"],[3.,0.,0.],atol=1e-9)
    assert report["source_absolute_anchor_transferred"] is False
    assert report["source_contact_truth_qualified"] is False
    assert report["target_plane_qualified"] is False
    assert report["source_contact_report_sha256"]==binding["source_contact_report_sha256"]
    assert result.metadata["source_contact_evidence_report"]==candidate.metadata["source_contact_evidence_report"]
    assert result.metadata["contact_root_correction_report"]["maximum_sampled_contact_error_after"]<1e-8
    for t in (0.,.5,1.):
        np.testing.assert_allclose(_pose(result,rig,mechanics,t)["E"].solved_P,[3.,0.,0.],atol=1e-8)


def test_source_contact_binding_rejects_stale_hash_unknown_interval_and_conflicting_authority():
    _,_,source,args,_,binding=_fixture()
    for patch,reason in [
        ({"source_contact_report_sha256":"0"*64},"EVIDENCE_HASH_OR_LINEAGE_DRIFT"),
        ({"selected_interval_indices":[1]},"INTERVAL_SELECTION_DOMAIN"),
        ({"selected_interval_indices":[0,0]},"INTERVAL_SELECTION_DOMAIN"),
        ({"correction":{**binding["correction"],"contacts":[]}},"CORRECTION_POLICY_DOMAIN"),
    ]:
        with pytest.raises(QualificationError,match=reason):
            retarget_source_motion_to_canonical_controls_v1(source,**args,
                source_contact_binding={**binding,**patch})
    with pytest.raises(QualificationError,match="REQUIRES_EXCLUSIVE_FRAME_ADAPTED_EVIDENCE"):
        retarget_source_motion_to_canonical_controls_v1(source,**args,
            source_contact_binding=binding,contact_root_correction={})
