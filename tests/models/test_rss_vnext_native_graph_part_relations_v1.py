import torch
from models.rss_vnext.experts.axis.native_graph_part_relations_v1 import NativeGraphPartRelationsV1,propose_graph_parts_v1

def test_relation_unknown_gradient_and_part_id_permutation():
    a=torch.zeros(5,requires_grad=True); b=torch.zeros(5,5,requires_grad=True)
    ids=torch.tensor([7,7,2,-1,-1]);body=torch.tensor([False,False,False,True,False])
    out=dict(membership=a,relation=b)
    loss=NativeGraphPartRelationsV1.qualified_loss(out,ids,body)
    assert torch.equal(loss,NativeGraphPartRelationsV1.qualified_loss(out,torch.tensor([3,3,9,-1,-1]),body))
    loss.backward()
    assert a.grad[4]==0 and a.grad[3]>0 and a.grad[0]<0
    assert b.grad[0,1]<0 and b.grad[0,2]>0 and not b.grad[3:].any() and not b.grad[:,3:].any()

def test_connected_complete_link_blocks_incompatible_bridge():
    paths=((0,1),(1,2),(2,3),(8,9),(9,10))
    z=torch.full((5,5),-1.);z[0,1]=z[1,0]=3.;z[1,2]=z[2,1]=2.;z[0,3]=z[3,0]=9.
    out=dict(membership=torch.tensor([1.,1.,1.,1.,-1.]),relation=z)
    order,part=propose_graph_parts_v1(paths,out)
    bypath=dict(zip((paths[i] for i in order),part))
    assert bypath[paths[0]]==bypath[paths[1]]!=bypath[paths[2]]
    assert bypath[paths[3]]!=bypath[paths[0]] and bypath[paths[4]]==-1
    p=[4,2,0,3,1];q=tuple(paths[i] for i in p)
    ix=torch.tensor(p)
    order2,part2=propose_graph_parts_v1(q,dict(membership=out["membership"][ix],relation=z[ix][:,ix]))
    assert dict(zip((q[i] for i in order2),part2))==bypath

def test_relation_feature_path_order():
    torch.manual_seed(4)
    m=NativeGraphPartRelationsV1(16,4).eval()
    h=torch.randn(7,16);c=torch.randn(7,4)
    p=((0,1,2),(2,3),(2,4,5),(5,6));q=[2,0,3,1]
    a=m(h,c,p);b=m(h,c,tuple(p[i] for i in q))
    torch.testing.assert_close(a["membership"][q],b["membership"],atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(a["relation"][q][:,q],b["relation"],atol=1e-6,rtol=1e-6)
