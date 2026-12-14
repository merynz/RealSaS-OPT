"""V125 scoped warm residual capacity/conditioning court; not active dispatch."""
import torch
from torch import nn
from .native_joint_field_v123 import NativeJointFieldV123


class NativeJointExtensionV125(nn.Module):
    """Add a second width-256 factorized field without changing initial logits.

    B and C share exactly the same architecture; C substitutes intrinsic distance
    and structural chain context for B's Euclidean distance and local joint state.
    Neither consumes source skin, source PART labels, or an ordinal lookup.
    """
    def __init__(self, vertex_dim, joint_dim, width=256):
        super().__init__()
        self.field = NativeJointFieldV123(vertex_dim, 2*joint_dim, 16, width)
        self.distance = nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,2))
        for layer in (self.field.vout,self.field.jbias,self.field.local[-1],self.distance[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h,x,j,piv,par,c,context,distance):
        s,w=self.field(h,x,torch.cat((j,context),-1),piv,par,c)
        d=torch.stack((torch.log1p(distance/.005),torch.log1p(distance/.05)),-1)
        delta=self.distance(d)
        return s+delta[...,0],w+delta[...,1]


@torch.no_grad()
def reference_conditions_v125(xyz,piv,par,jh,faces,parents):
    """Exact selected owner distance and graph paths on immutable reference chart.

    Causal CHAIN/PART event IDs are unavailable in these factors. The chain mean
    below is graph incidence only, NOT the full AXIS CHAIN/PART context encoder.
    """
    from models.rss_vnext.humanoid_reciprocal_skin_v1 import surface_bone_geodesic_for_policy_v1
    from models.rss_vnext.skeleton_topological_chains_v1 import skeleton_topological_chains_v1
    geo,components=surface_bone_geodesic_for_policy_v1(policy='VERTEX_EDGE_V1',vertex_xyz=xyz,faces=faces,joint_xyz=piv,joint_parents=parents,return_component_ids=True,allow_forest=True)
    segment=piv-par
    start=xyz[:,None]-par[None]
    t=((start*segment).sum(-1)/segment.square().sum(-1).clamp_min(1e-10)).clamp(0,1)
    euclidean=(start-t[...,None]*segment).norm(dim=-1)
    graph=skeleton_topological_chains_v1(parents,allow_forest=True)
    path_means=torch.stack([jh[list(path)].mean(0) for path in graph.paths])
    ctx=torch.stack([path_means[list(membership)].mean(0) for membership in graph.joint_memberships])
    assert geo.shape==euclidean.shape and torch.isfinite(geo).all() and torch.isfinite(ctx).all()
    return euclidean,geo,ctx,dict(policy='VERTEX_EDGE_V1',components=int(components.unique().numel()),paths=len(graph.paths),parent_edges=sum(len(path)-1 for path in graph.paths),joints=len(jh),part_event_context='UNAVAILABLE_NOT_IN_FACTORS',geometry_conditioning='FIXED_NATIVE_REFERENCE_CHART',geo_min=float(geo.min()),geo_max=float(geo.max()))
