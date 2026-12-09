import torch
import numpy as np
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1,SCALE_EDGES
from tools.truth_foundry.native_reference_role_audit_v8 import audit_reference_role_addresses_v8

def test_detached_anatomical_landmark_does_not_become_fk_edge():
    p=CanonicalProfileV1.provisional_a();world=np.tile(np.eye(4),(19,1,1));world[:,:3,3]=p.xyz.numpy()
    parents=list(p.parents);parents[8]=-1
    scene=dict(node_ids=list(range(19)),parent_ids=parents,palette_node_ids=list(range(19)),
        independent_default_world=world)
    r=audit_reference_role_addresses_v8(scene,list(range(19)),scale_edge_candidates=[True]*len(SCALE_EDGES))
    assert r["position_candidates"]==[True]*19
    assert sum(r["direct_fk_edge_candidates"])==17
    assert not r["strict_reference_role_compiler_eligible"]
    assert r["frame_candidate"] is not None and r["frame_candidate"]["scale"]==1.
    assert not r["teacher_admission"]
