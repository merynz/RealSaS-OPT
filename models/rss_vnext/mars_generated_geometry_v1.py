"""Generated-chart geometry, distinct from qualified native source evidence."""
from dataclasses import dataclass
from hashlib import sha256
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1

@dataclass(frozen=True)
class GeneratedMaterialGeometryV1:
    """Exact row incidence of a decoded chart mesh in its computed bind frame.

    No source hash, author identity, material label, seam quotient or training
    authority is implied. Equal coordinates in different charts stay separate.
    """
    vertices: Tensor
    faces: Tensor
    vertex_component_ids: Tensor

    @property
    def incidence_vertex_representatives(self):
        return None

    def validate(self):
        v,f,c=self.vertices,self.faces,self.vertex_component_ids
        if (v.ndim!=2 or v.shape[1:]!=(3,) or len(v)<3 or not v.is_floating_point()
            or not bool(torch.isfinite(v).all()) or f.ndim!=2 or f.shape[1:]!=(3,)
            or not len(f) or f.dtype!=torch.long or c.shape!=(len(v),)
            or c.dtype!=torch.long or f.device!=v.device or c.device!=v.device
            or bool((f<0).any()) or int(f.max())>=len(v) or bool((c<0).any())):
            raise ValueError("MARS_GENERATED_GEOMETRY_DOMAIN")
        if bool(((f[:,0]==f[:,1])|(f[:,0]==f[:,2])|(f[:,1]==f[:,2])).any()):
            raise ValueError("MARS_GENERATED_GEOMETRY_INDEX")
        if not bool((c[f]==c[f[:,0],None]).all()):
            raise ValueError("MARS_GENERATED_GEOMETRY_CROSS_CHART")
        if len(torch.unique(f))!=len(v):
            raise ValueError("MARS_GENERATED_GEOMETRY_UNUSED_ROW")
        p=v.double()[f]
        area2=torch.linalg.cross(p[:,1]-p[:,0],p[:,2]-p[:,0],dim=-1).norm(dim=-1)
        if not bool((area2>2e-12).all()):
            raise ValueError("MARS_GENERATED_GEOMETRY_DEGENERATE")
        return self

    def explicit_topology_targets_v1(self):
        self.validate()
        f=self.faces
        e=torch.unique(torch.cat((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])).sort(-1).values,dim=0,sorted=True)
        pin=sha256(("MARS_GENERATED_GEOMETRY_V1:"+":".join(
            tensor_sha256_v1(x) for x in (self.vertices,f,self.vertex_component_ids))).encode()).hexdigest()
        return dict(vertex_count=len(self.vertices),oriented_faces=f,raw_edges=e,
                    incidence_edges=e,incidence_faces=f,generated_geometry_sha256=pin)
