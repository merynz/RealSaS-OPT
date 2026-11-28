import torch
from types import SimpleNamespace
from models.rss_vnext.global_udf_support_court_v2 import audit_same_h_mesh_support_v2

class AnalyticIRIS:
    def query(self,scene,xyz):return {"H":xyz}
class AnalyticHead:
    def __call__(self,h):
        distance=torch.minimum((h[...,2]-.30).abs(),(h[...,2]+.30).abs())
        return torch.log(torch.expm1(distance.clamp_min(1e-7)))[...,None]

def test_actual_support_court_detects_deleted_sheet_and_reports_sample_scope():
    state=SimpleNamespace(scene_triplanes=torch.ones(1,3,4,4,4))
    model=SimpleNamespace(iris=AnalyticIRIS(),udf=AnalyticHead())
    xy=torch.tensor([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    a=torch.cat((xy,torch.full((4,1),-.30)),1)
    b=torch.cat((xy,torch.full((4,1),.30)),1)
    f=torch.tensor([[0,1,2],[0,2,3]])
    good=audit_same_h_mesh_support_v2(model=model,state=state,xyz=torch.cat((a,b))[None],
        faces=torch.cat((f,f+4)),depth=4,probe_axis=5,band_probe_budget=64)
    bad=audit_same_h_mesh_support_v2(model=model,state=state,xyz=a[None],faces=f,
        depth=4,probe_axis=5,band_probe_budget=64)
    assert good["status"]=="SAMPLED_AGREEMENT_ONLY"
    assert bad["status"]=="SAMPLED_DISAGREEMENT_HOLD" and bad["missing_support_probes"]>0
    assert good["band_seed_probes"]==64 and good["band_cells"]>=64
    assert not good["inventory_complete"] and not good["signed_field_admission"]
