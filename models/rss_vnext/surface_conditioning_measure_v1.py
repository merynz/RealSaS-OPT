from __future__ import annotations

"""Detached physical surface quadrature for AXIS conditioning, not truth.

Vertex and face token families retain separate total attention budgets.
The log-mass correction changes sampling measure, not geometry authority.
"""
import torch
from torch import Tensor
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1

LEGACY = "TOKEN_COUNT_V1"
MEASURE = "SURFACE_MEASURE_V1"


def surface_conditioning_masses_v1(xyz: Tensor, faces: Tensor) -> tuple[Tensor, Tensor]:
    vertex = tessa_vertex_surface_mass_v1(xyz, faces)
    with torch.no_grad():
        tri = xyz.detach().float()[0, faces]
        area = .5 * torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
        if not bool(torch.isfinite(area).all()) or not bool(area.sum() > 0):
            raise ValueError("RSS_VNEXT_CONDITIONING_FACE_MEASURE")
        face = (area / area.sum())[None]
    return vertex, face


def normalized_measure_v1(mass: Tensor, *, batch: int, keys: int, device) -> Tensor:
    if (mass.shape != (batch, keys) or mass.device != device
            or not mass.is_floating_point() or not bool(torch.isfinite(mass).all())
            or bool((mass < 0).any()) or not bool((mass.sum(-1) > 0).all())):
        raise ValueError("RSS_VNEXT_CONDITIONING_MEASURE_DOMAIN")
    m = mass.detach().float()
    return m / m.sum(-1, keepdim=True)


def measure_attention_bias_v1(mass: Tensor | None, query: Tensor, key: Tensor, heads: int) -> Tensor | None:
    """Add log quadrature mass to attention scores; zero mass is masked.

    Do not normalize mixed-family mass here: their relative budgets matter.
    Batch-one uses a broadcastable 2D mask instead of duplicating heads.
    """
    if mass is None:
        return None
    b, q, _ = query.shape
    k = key.shape[1]
    normalized_measure_v1(mass, batch=b, keys=k, device=query.device)
    with torch.no_grad():
        logm = mass.detach().float().log().to(query.dtype)
        if b == 1:
            return logm[0].expand(q, k)
        return logm[:, None, None, :].expand(b, heads, q, k).reshape(b * heads, q, k)



def native_bone_surface_pool_v1(*, witness, vertex_features:Tensor,
                                vertex_weights:Tensor, face_chunk:int=2048,
                                centroid_xyz:Tensor|None=None,geometry_candidate:bool=False,diagnostic_face_ids:Tensor|None=None,generated_candidate:bool=False):
    """Rig-aware source evidence using exact P1 x P1 surface quadrature.

    Source vertex features and normalized skin weights must have the same
    raw native corner address. Do not use this as image-only inference
    memory: native weights are privileged AE/teacher evidence.

    For a source triangle of area A, integral(lambda_i lambda_j)
    is A/6 on the diagonal and A/12 off-diagonal. Integrate the
    piecewise linear feature times the piecewise linear skin weight,
    not a vertex-count average or mass-lumped product approximation.
    No predicted mesh or source/student correspondence is involved.
    Returns per-bone surface mass, pooled feature and centroid;
    zero-influence columns are preserved as unsupported, never erased.
    Does not infer bone endpoints, role, or attachment from the pool.
    """
    from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1,NativeFaceGeometryCandidateV1
    from .mars_generated_geometry_v1 import GeneratedMaterialGeometryV1
    if generated_candidate is True:
        if geometry_candidate is not False or type(witness) is not GeneratedMaterialGeometryV1 or diagnostic_face_ids is not None:
            raise ValueError("NATIVE_BONE_POOL_GENERATED_DOMAIN")
        witness.validate()
    elif generated_candidate is not False:
        raise ValueError("NATIVE_BONE_POOL_GENERATED_DOMAIN")
    elif geometry_candidate is True and type(witness) is NativeFaceGeometryCandidateV1:
        witness.replay_geometry_v1()
    elif geometry_candidate is False and isinstance(witness,NativeFaceLayerSamplesV1):
        witness.replay()
    else:
        raise ValueError("NATIVE_BONE_POOL_SOURCE_REQUIRED")
    v,f=witness.vertices,witness.faces
    if diagnostic_face_ids is not None:
        ids=diagnostic_face_ids
        if (geometry_candidate is not True or type(witness) is not NativeFaceGeometryCandidateV1
                or not isinstance(ids,Tensor) or ids.dtype!=torch.long or ids.ndim!=1 or not len(ids)
                or ids.device!=f.device or int(ids[0])<0 or int(ids[-1])>=len(f)
                or not bool((ids[1:]>ids[:-1]).all())):
            raise ValueError("NATIVE_BONE_POOL_DIAGNOSTIC_FACE_DOMAIN")
        # Keep vertex and joint address spaces intact. Candidate only.
        f=f[ids]
    n=len(v)
    if centroid_xyz is not None and (centroid_xyz.shape!=v.shape
            or centroid_xyz.device!=v.device or not centroid_xyz.is_floating_point()
            or not bool(torch.isfinite(centroid_xyz).all())):
        raise ValueError("NATIVE_BONE_POOL_CENTROID_DOMAIN")
    if (vertex_features.ndim!=2 or vertex_weights.ndim!=2
        or len(vertex_features)!=n or len(vertex_weights)!=n
        or min(vertex_features.shape[1],vertex_weights.shape[1])<1
        or vertex_features.device!=v.device or vertex_weights.device!=v.device
        or not all(x.is_floating_point() and bool(torch.isfinite(x).all())
                   for x in (vertex_features,vertex_weights))
        or bool((vertex_weights<0).any())
        or not torch.allclose(vertex_weights.sum(-1),torch.ones_like(vertex_weights[:,0]),atol=1.e-6,rtol=0.)
        or type(face_chunk) is not int or face_chunk<1):
        raise ValueError("NATIVE_BONE_POOL_DOMAIN")
    # Geometry is a fixed physical measure, not a learned area shortcut.
    # Keep gradients into features; native weight rows are teacher truth.
    with torch.autocast(device_type=v.device.type,enabled=False):
        x=v.detach().double()
        centroid=x if centroid_xyz is None else centroid_xyz.detach().double()
        w=vertex_weights.detach().double()
        h=vertex_features.double()
        j,d=w.shape[1],h.shape[1]
        mass=x.new_zeros(j)
        moment=x.new_zeros((j,d+3))
        total=x.new_zeros(())
        for faces in f.split(face_chunk):
            p=x[faces]
            area=.5*torch.linalg.cross(p[:,1]-p[:,0],p[:,2]-p[:,0],dim=-1).norm(dim=-1)
            if not bool((area>1.e-12).all()):
                raise ValueError("NATIVE_BONE_POOL_DEGENERATE_FACE")
            a=w[faces]
            # Integral(lambda_i * w(x)) = A/12*(sum_k w_k + w_i).
            # One [F,3,J] tensor; never materialize [F,J,D].
            q=(a+a.sum(1,keepdim=True))*(area[:,None,None]/12)
            z=torch.cat((h[faces],centroid[faces]),dim=-1)
            moment=moment+q.reshape(-1,j).T@z.reshape(-1,d+3)
            mass=mass+(area[:,None]*a.mean(1)).sum(0)
            total=total+area.sum()
        supported=mass>0
        denom=torch.where(supported,mass,torch.ones_like(mass))
        mean=moment/denom[:,None]
    return dict(mass=mass,feature=mean[:,:d],centroid=mean[:,d:],
                supported=supported,total_area=total)
