from __future__ import annotations

from dataclasses import replace
import pytest

from models.rss_vnext.humanoid_production_calibration_v1 import (
    humanoid_calibration_profiles_v1,
)


def test_four_humanoid_profiles_bind_every_required_loss_and_rights():
    stages=humanoid_calibration_profiles_v1()
    assert tuple(p.stage_name for p in stages)==(
        "BODY_AND_SEMANTICS_WARMUP",
        "AUXILIARY_CHAIN_SKIN",
        "POSED_HUMANOID_GARMENT",
        "JOINT_STDGEN_TAILORRIG_FINETUNE",
    )
    assert all(len(p.policy_sha256)==64 for p in stages)
    assert len(set(p.policy_sha256 for p in stages))==4
    assert all(not p.training_admission and not p.checkpoint_release_admission
               for p in stages)
    assert stages[0].axis_mira.posed_surface==0
    assert stages[1].axis_mira.humanoid_aux_joint_owner>0
    assert stages[2].axis_mira.posed_surface>0
    assert stages[3].axis_mira.dynamic_surface>0
    for p in stages:
        src=p.source_contract()
        assert "native_humanoid_body_template_alignment" in src
        assert "native_humanoid_vertex_semantics" in src
        assert "native_mstar_skin_transport" in src
        assert "source_identity_and_rights" in src


def test_profile_has_no_auto_admission_or_relabelled_loss_optimum():
    a,b,c,d=humanoid_calibration_profiles_v1()
    for profile in (a,b,c,d):
        with pytest.raises(ValueError,match="ADMISSION_INVALID"):
            replace(profile,training_admission=True).validate()
        with pytest.raises(ValueError,match="CORE_LOSS_FAMILY_MISSING"):
            replace(profile,axis_mira=replace(
                profile.axis_mira,source_skin_kl=0.
            )).validate()
    with pytest.raises(ValueError,match="BODY_WARMUP_STAGE_DRIFT"):
        replace(a,axis_mira=replace(a.axis_mira,chain_skin=1.)).validate()
    with pytest.raises(ValueError,match="AUX_STAGE_DRIFT"):
        replace(b,axis_mira=replace(b.axis_mira,
                                   humanoid_aux_joint_owner=0.)).validate()
