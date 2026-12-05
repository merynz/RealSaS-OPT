from __future__ import annotations

"""Bounded, canonical face-interior sampling of the existing shared H field.

No new expert, no geometry subdivision, no second model, no source authority.
A triangular lattice stores RGB logits and uncertainty from actual H queries.
Runtime receives only baked UV pixels; no neural inference per animation frame.
"""
import torch
from torch import Tensor

POLICY = "SHARED_H_TRIANGULAR_SURFACE_LATTICE_V1"
MATERIAL_POLICY = "MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1"
MATERIAL_OPACITY_POLICY = "MATERIAL_ADDRESSED_SURFACE_OPACITY_V1"
MAX_QUERIES = 1_048_576
CHUNK = 8192
LEVELS = (16, 8, 4, 2)
# Derived from the smallest supported per-face lattice, not a mesh cap.
MAX_LATTICE_FACES = MAX_QUERIES // ((min(LEVELS)+1)*(min(LEVELS)+2)//2)


def lattice_subdivision_v1(face_count: int) -> int:
    if type(face_count) is not int or not 1 <= face_count <= MAX_LATTICE_FACES:
        raise ValueError("RSS_APPEARANCE_FACE_BUDGET")
    for n in LEVELS:
        if face_count * ((n+1)*(n+2)//2) <= MAX_QUERIES:
            return n
    raise ValueError("RSS_APPEARANCE_QUERY_BUDGET")


def lattice_barycentric_v1(n: int, *, device, dtype) -> Tensor:
    if n not in LEVELS:
        raise ValueError("RSS_APPEARANCE_LATTICE_LEVEL")
    return torch.tensor(
        [(1-(i+j)/n,i/n,j/n) for j in range(n+1) for i in range(n+1-j)],
        device=device,dtype=dtype,
    )


def query_surface_appearance_lattice_v1(
    *, rest_xyz: Tensor, faces: Tensor, scene_triplanes: Tensor, iris, graphics_head,
    material_opacity_head=None,material_query=None,material_opacity:bool=False,
    iris_query_points=None,
) -> tuple[int, Tensor] | tuple[int, Tensor, Tensor]:
    if (rest_xyz.ndim!=3 or rest_xyz.shape[0]!=1 or rest_xyz.shape[-1]!=3
        or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
        or faces.device!=rest_xyz.device or scene_triplanes.device!=rest_xyz.device
        or not torch.isfinite(rest_xyz).all()):
        raise ValueError("RSS_APPEARANCE_SURFACE_DOMAIN")
    if (type(material_opacity) is not bool or
        (material_query is not None and (not callable(material_query) or material_opacity_head is not None))
        or (material_opacity and material_query is None)):
        raise ValueError("RSS_MATERIAL_APPEARANCE_POLICY_DOMAIN")
    n=lattice_subdivision_v1(int(faces.shape[0]))
    if int(faces.min())<0 or int(faces.max())>=rest_xyz.shape[1]:
        raise ValueError("RSS_APPEARANCE_FACE_ADDRESS")
    bary=lattice_barycentric_v1(n,device=rest_xyz.device,dtype=torch.float32)
    per_face=len(bary)
    face_chunk=max(1,CHUNK//per_face)
    result=[]
    material=[]
    for start in range(0,len(faces),face_chunk):
        tri=rest_xyz[0,faces[start:start+face_chunk]].float()
        points=torch.einsum("sk,fkc->fsc",bary,tri)
        query=points.reshape(1,-1,3)
        # Material queries retain their own face addresses and geometry.
        # A caller with a non-IRIS surface frame must map only the H read.
        query=(query.to(scene_triplanes.dtype) if iris_query_points is None
               else iris_query_points(query))
        h=iris.query(scene_triplanes,query)["H"]
        logits=graphics_head(h)
        if logits.shape!=(1,points.shape[0]*per_face,5) or not torch.isfinite(logits).all():
            raise RuntimeError("RSS_APPEARANCE_HEAD_ABI")
        if material_query is not None:
            ids=faces[start:start+face_chunk,None,:].expand(-1,per_face,-1).reshape(-1,3)
            weights=bary[None].expand(len(tri),-1,-1).reshape(-1,3)
            m=material_query(ids,weights).float()
            if m.shape!=(len(ids),5) or not bool(torch.isfinite(m).all()):
                raise RuntimeError("RSS_MATERIAL_APPEARANCE_QUERY_ABI")
            # Material RGB and residual scale; existing shared-H density
            # stays in channel 3. No invented density target.
            logits=torch.cat((m[None,:,:3],logits.float()[...,3:4],m[None,:,4:5]),-1)
            if material_opacity:
                material.append(m[:,3].reshape(-1,per_face))
        result.append(logits.float().reshape(-1,per_face,5))
        if material_opacity_head is not None:
            opacity=material_opacity_head(h)
            if opacity.shape!=(1,points.shape[0]*per_face,1) or not torch.isfinite(opacity).all():
                raise RuntimeError("RSS_APPEARANCE_MATERIAL_HEAD_ABI")
            material.append(opacity.float().reshape(-1,per_face))
    appearance=torch.cat(result,dim=0)
    if material_opacity_head is not None or material_opacity:
        return n,appearance,torch.cat(material,dim=0)
    return n,appearance


def interpolate_surface_appearance_lattice_v1(
    lattice: Tensor, n: int, face_ids: Tensor, bary: Tensor,
) -> Tensor:
    """Same piecewise-linear barycentric logit policy as compiler bake.

    Face/cell addressing is discrete. Interpolation weights, canonical sample
    logits, and H retain gradients. No full pixel-by-face tensor allocation.
    """
    if (n not in LEVELS or lattice.ndim!=3
        or lattice.shape[1]!=(n+1)*(n+2)//2 or lattice.shape[2] not in (1,5)
        or bary.shape!=(*face_ids.shape,3)):
        raise ValueError("RSS_APPEARANCE_INTERPOLATION_DOMAIN")
    u=(bary[...,1]*n).clamp(0.,float(n))
    v=torch.minimum((bary[...,2]*n).clamp_min(0.),n-u)
    i=u.floor().long().clamp(max=n-1)
    j=torch.minimum(v.floor().long().clamp(max=n-1),n-1-i)
    x,y=u-i,v-j
    upper=(x+y>1.+1.e-10)&(i+j<n-1)
    def index(a,b):
        return b*(n+1)-b*(b-1)//2+a
    a=index(i,j)
    b=index(i+1,j)
    c=index(i,j+1)
    d=index(i+1,torch.minimum(j+1,n-i-1))
    indices=torch.stack((torch.where(upper,d,a),b,c),dim=-1)
    weights=torch.stack((torch.where(upper,x+y-1.,1.-x-y),
                         torch.where(upper,1.-y,x),
                         torch.where(upper,1.-x,y)),dim=-1)
    vals=lattice[face_ids.clamp_min(0).unsqueeze(-1),indices]
    return (vals*weights.unsqueeze(-1)).sum(dim=-2)
