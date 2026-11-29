from dataclasses import replace

import pytest

from compiler.realsas_compiler_core.motion_sampled_deformation_gate_v1 import (
    POLICY,evaluate_motion_deformation_v1,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,ControlMotionTrackProposalIRV1,ControlMotionKeyProposalIRV1,
    qualify_control_motion_v1,seal_control_motion_proposal_v1,
)
from compiler.realsas_compiler_core.canonical_motion_ir_v2 import mint_canonical_motion_v2
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_mechanics_xpbd_product_bridge_v1 import _editor_bundle


def test_sampled_deformation_gate_accepts_rigid_translation_and_rejects_stretch():
    bundle,_,_=_editor_bundle()
    rig=bundle.rig;mech=bundle.mechanics
    def clip(scale):
        proposal=seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
            proposal_clip_id="deformation-test",display_name="Deformation test",intent="RUN",
            duration_seconds=1.,loop=False,
            tracks=(ControlMotionTrackProposalIRV1("root","C_ROOT",(
                ControlMotionKeyProposalIRV1(0.),
                ControlMotionKeyProposalIRV1(1.,translation=(1.,2.,3.),scale=scale))),),
            rig_lineage_hash=rig.rig_lineage_hash,control_program_hash=rig.control_program_hash,
            mechanics_lineage_hash=mech.mechanics_lineage_hash))
        return mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mech))
    request=dict(policy=POLICY,maximum_edge_relative_change=.01,maximum_frame_edge_p95=.01,
        minimum_area_ratio=.99,maximum_area_ratio=1.01)
    def evaluate(motion,**kw):
        return evaluate_motion_deformation_v1(motion,mesh=bundle.mesh,rig=rig,
            skin=kw.get("skin",bundle.skin),mechanics=mech,request=request)
    result=evaluate(clip((1.,1.,1.)))
    assert result["status"]=="PASS_EXPLICIT_SAMPLED_DEFORMATION_LIMITS"
    assert result["sample_times_seconds"]==[0.,.5,1.]
    assert result["maximum_edge_relative_change"]<1e-10
    assert result["minimum_area_ratio"]==pytest.approx(1.)
    assert result["source_motion_or_visual_quality_proven"] is False
    with pytest.raises(QualificationError,match="SAMPLED_LIMIT"):
        evaluate(clip((2.,2.,2.)))
    with pytest.raises(QualificationError,match="PARENT_DRIFT"):
        evaluate(clip((1.,1.,1.)),skin=replace(bundle.skin,skin_lineage_hash="0"*64))
