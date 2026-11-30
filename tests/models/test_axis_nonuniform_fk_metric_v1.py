import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISSequenceV6,RigProgramEventV6 as Event,RigTokenKindV6 as K
from models.rss_vnext.axis_rollout_pose_fk_v1 import source_fk_quantization_tolerance_v1,qualified_rotation_pose_mask_v1

def test_core_and_wide_cells_have_distinct_metric_authority():
    cfg=AXISRigProgramConfigV6(scene_dim=8,coordinate_policy="CORE_TAIL_V1",coord_min=-256.,coord_max=256.,coord_bins=1024)
    xyz=torch.tensor([[0.,0.,0.],[.2,.3,.4],[127.,0.,0.]])
    tokens=cfg.quantize_coordinates(xyz)
    seq=AXISSequenceV6.from_events([Event(K.BOS),*[Event(K.JOINT,pointer_a=p,coord_indices=tuple(map(int,row))) for p,row in zip([-1,0,1],tokens)]],device=torch.device("cpu"))
    tolerance,eligible=source_fk_quantization_tolerance_v1(seq,cfg)
    assert eligible.tolist()==[True,True,False]
    assert tolerance.shape==(3,)
    assert float(tolerance.max())<=2.*3.**.5/255.+1.e-5+1.e-10
    m=torch.eye(4).repeat(2,3,1,1)
    m[1,1,0,3]=.1
    assert qualified_rotation_pose_mask_v1(m,xyz,(-1,0,1),tolerance=tolerance).tolist()==[True,False]
