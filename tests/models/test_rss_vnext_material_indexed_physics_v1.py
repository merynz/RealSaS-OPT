import pytest
import torch
from types import SimpleNamespace
from dataclasses import replace
from models.axis.rig_program_model_v6 import AXISSequenceV6
from models.rss_vnext.material_indexed_physics_v1 import (
    IndexedPhysicsSelectionV1,indexed_physics_parent_fields_v1,audit_indexed_physics_selection_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def test_small_skin_influence_is_dynamic_writer_and_pin_is_not(monkeypatch):
    # Test only the preflight; exact sequence hash integration is a separate court.
    import models.rss_vnext.material_indexed_physics_v1 as module
    monkeypatch.setattr(module,"axis_sequence_digest_v1",lambda seq:"a"*64)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    w=torch.tensor([[1.,0.],[.999999,.000001],[1.,0.]])
    o=dict(authority="UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION",
        faces=torch.tensor([[0,1,2]]),bind_view=SimpleNamespace(xyz=x[None]),
        mechanics=dict(hard=w[None],seq=None))
    s=IndexedPhysicsSelectionV1("DECLARED_XPBD_JOINT",(1,),(0,),(1,),indexed_physics_parent_fields_v1(o))
    assert audit_indexed_physics_selection_v1(o,s)["secondary_owned_vertices"]==(1,)
    with pytest.raises(QualificationError,match="WRITER_OVERLAP"):
        audit_indexed_physics_selection_v1(o,replace(s,dynamic_surface_vertices=(1,),pinned_surface_vertices=()))
    o2=dict(o,bind_view=SimpleNamespace(xyz=(x+1)[None]))
    with pytest.raises(ValueError,match="PARENT_DRIFT"):
        audit_indexed_physics_selection_v1(o2,s)
