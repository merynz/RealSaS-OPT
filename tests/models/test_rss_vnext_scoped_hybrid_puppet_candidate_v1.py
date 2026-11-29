"""Indexed field lineage regression (not neural extraction quality evidence)."""
import pytest
import torch
from models.rss_vnext.scoped_hybrid_puppet_candidate_v1 import assemble_scoped_seeds_v1
from models.rss_vnext.component_sequence_candidate_v2 import OPEN,CLOSED


def test_multiple_connected_shells_per_field_are_not_neural_slots_or_welded():
    scene=torch.zeros(1,3,2,2,2)
    tet=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[0.,0.,.2]])
    faces=torch.tensor([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    # Two disconnected closed tetrahedra inside ONE field; a coincident open
    # face in ANOTHER field remains separately indexed.
    x=torch.cat((tet,tet+.4),0)[None]
    f=torch.cat((faces,faces+4),0)
    c=torch.tensor([3]*4+[8]*4)
    open_x=tet[:3][None]
    open_f=torch.tensor([[0,1,2]])
    open_c=torch.zeros(3,dtype=torch.long)
    kwargs=dict(scene=scene,parts=[(x,f,c),(open_x,open_f,open_c)],
        field_kinds=(CLOSED,OPEN),field_hashes=("a"*64,"b"*64),
        max_total_vertices=11,max_total_faces=9)
    out=assemble_scoped_seeds_v1(**kwargs)
    out.seed.validate()
    assert out.component_to_field==(0,0,1)
    assert out.seed.original_vertex_count==11
    assert out.seed.original_face_count==9
    assert out.seed.vertex_component_ids.tolist()==[0]*4+[1]*4+[2]*3
    assert torch.equal(out.seed.xyz[0,:3],out.seed.xyz[0,-3:])
    assert not out.production_admitted
    with pytest.raises(ValueError,match="RESOURCE_HOLD"):
        assemble_scoped_seeds_v1(**{**kwargs,"max_total_vertices":10})
    with pytest.raises(ValueError,match="DOMAIN_HOLD"):
        assemble_scoped_seeds_v1(**{**kwargs,"field_kinds":(CLOSED,CLOSED)})
    with pytest.raises(ValueError,match="ASSEMBLY_POLICY"):
        assemble_scoped_seeds_v1(**{**kwargs,"field_kinds":(CLOSED,-1)})
