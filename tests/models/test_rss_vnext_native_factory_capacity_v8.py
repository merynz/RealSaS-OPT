from types import SimpleNamespace as NS
import pytest
import torch
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from tools.truth_foundry.native_factory_capacity_v8 import measure_native_actor_capacity_v8

def test_capacity_reports_source_topk_irreducible_error_and_owner_budget():
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces=torch.tensor([[0,1,2],[0,2,3]])
    skin=torch.full((4,10),.1)
    domain=NS(vertex_cap=20,joint_cap=20,flow=NS(record_cap=20),
              record_codec=NS(policy=MaterialRecordPolicyV1((0.,0.,0.),2.,4)))
    cfg=NS(skin_max_influences=8,control_max_seq=64,control_max_pointer_entities=20)
    args=dict(vertices=xyz,faces=faces,skin=skin,sequence_events=62,domain=domain,cfg=cfg,
              max_replay_faces=2,max_steps_per_owner=1)
    r=measure_native_actor_capacity_v8(**args)
    assert r["minimum_topk_surface_tv"]==pytest.approx(.2)
    assert not r["exact_native_skin_support_representable"]
    assert r["budgets"]["owner_faces"]["actual"]==2
    assert not r["all_listed_bounds_satisfied"]
    r=measure_native_actor_capacity_v8(**{**args,"max_steps_per_owner":2})
    assert r["all_listed_bounds_satisfied"] and not r["gpu_throughput_qualified"]
    assert r["one_dense_skin_fp32_bytes"]==160
    cfg.skin_max_influences=12
    r=measure_native_actor_capacity_v8(**{**args,"max_steps_per_owner":2})
    assert r["minimum_topk_surface_tv"]==0 and r["exact_native_skin_support_representable"]
