from __future__ import annotations

"""Regional SLR/mechanical support, independent of actor-local ordinals."""
from dataclasses import dataclass
import torch
from torch import Tensor


@dataclass(frozen=True)
class LocalGammaV1:
    numerator: Tensor
    layer_mass: Tensor
    unknown_layer_mass: Tensor
    unknown_joint_mass: Tensor


def part_category_matrix_v1(part_ids: Tensor, logits: Tensor, part_count: int) -> Tensor:
    """One category posterior per declared part, lifted to its owned joints.

    Last channel is residual (including unclaimed/shared joints), not truth.
    No correspondence between part ordinals on different actors.
    """
    if (part_ids.ndim != 1 or part_ids.dtype != torch.long or logits.ndim != 2
            or len(part_ids) != len(logits) or logits.shape[1] < 2
            or part_ids.device != logits.device or type(part_count) is not int or part_count < 0
            or bool(((part_ids < -1) | (part_ids >= part_count)).any())
            or not bool(torch.isfinite(logits).all())):
        raise ValueError('MATERIAL_GAMMA_PART_DOMAIN')
    out = torch.zeros_like(logits)
    out[:, -1] = 1
    keep = part_ids >= 0
    if bool(keep.any()):
        ids = part_ids[keep]
        sums = logits.new_zeros(part_count, logits.shape[1]).index_add(0, ids, logits[keep])
        counts = torch.bincount(ids, minlength=part_count).clamp_min(1)
        out = out.index_copy(0, torch.where(keep)[0], (sums / counts[:, None]).softmax(-1)[ids])
    return out


def local_gamma_v1(xyz: Tensor, faces: Tensor, layer_corners: Tensor, skin: Tensor,
        joint_categories: Tensor, boxes: Tensor, *, face_chunk: int = 512,
        measure_xyz: Tensor | None = None) -> LocalGammaV1:
    """Integrate S_l Q_k on own triangles, using three symmetric samples.

    layer_corners [F,3,L] and joint_categories [J,K] are subprobabilities:
    missing mass is UNKNOWN, not a negative label. Boxes [R,2,3] are common
    half-open spatial regions in an independently qualified shared frame.
    measure_xyz optionally supplies same-index bind area independently of
    reference-position addressing. Exact P1 product on complete triangles;
    box boundaries are
    quadrature approximations. Geometry/mass gradients retained except mask.
    """
    if (xyz.ndim != 2 or xyz.shape[-1] != 3 or faces.ndim != 2 or faces.shape[-1] != 3
            or not len(faces) or faces.dtype != torch.long or bool(((faces < 0) | (faces >= len(xyz))).any())
            or layer_corners.ndim != 3 or layer_corners.shape[:2] != faces.shape or not layer_corners.shape[-1]
            or skin.ndim != 2 or len(skin) != len(xyz) or not skin.shape[1]
            or joint_categories.ndim != 2 or joint_categories.shape[0] != skin.shape[1] or not joint_categories.shape[1]
            or boxes.ndim != 3 or boxes.shape[1:] != (2,3) or not len(boxes)
            or not bool((boxes[:,1] > boxes[:,0]).all()) or type(face_chunk) is not int or face_chunk < 1
            or any(t.device != xyz.device for t in (faces,layer_corners,skin,joint_categories,boxes))
            or any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (xyz,layer_corners,skin,joint_categories,boxes))):
        raise ValueError('MATERIAL_GAMMA_DOMAIN')
    if (any(bool((t < 0).any()) for t in (layer_corners,skin,joint_categories))
            or bool(((skin.sum(-1)-1).abs() > 1e-4).any())
            or any(bool((t.sum(-1) > 1.00001).any()) for t in (layer_corners,joint_categories))):
        raise ValueError('MATERIAL_GAMMA_PROBABILITY_DOMAIN')
    if measure_xyz is None:
        measure_xyz=xyz
    if (measure_xyz.shape!=xyz.shape or measure_xyz.device!=xyz.device
            or not measure_xyz.is_floating_point() or not bool(torch.isfinite(measure_xyz).all())):
        raise ValueError("MATERIAL_GAMMA_MEASURE_DOMAIN")
    x = xyz.double(); measure=measure_xyz.double()
    q = skin.double() @ joint_categories.double()
    bary = x.new_tensor([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    nr,l,k = len(boxes),layer_corners.shape[-1],q.shape[-1]
    num=x.new_zeros(nr,l,k); den=x.new_zeros(nr,l)
    ul=x.new_zeros(nr); uj=x.new_zeros(nr,l)
    for start in range(0,len(faces),face_chunk):
        f=faces[start:start+face_chunk]; tri=x[f]
        mt=measure[f]
        area=.5*torch.cross(mt[:,1]-mt[:,0],mt[:,2]-mt[:,0],dim=-1).norm(dim=-1)
        if not bool((area > 1e-12).all()): raise ValueError('MATERIAL_GAMMA_DEGENERATE_HOLD')
        p=torch.einsum('qc,fcd->fqd',bary,tri)
        s=torch.einsum('qc,fcl->fql',bary,layer_corners[start:start+len(f)].double())
        g=torch.einsum('qc,fck->fqk',bary,q[f])
        with torch.no_grad():
            mask=((p[None]>=boxes[:,None,None,0]) & (p[None]<boxes[:,None,None,1])).all(-1)
        w=mask*area[None,:,None]/3
        num=num+torch.einsum('rfq,fql,fqk->rlk',w,s,g)
        den=den+torch.einsum('rfq,fql->rl',w,s)
        ul=ul+torch.einsum('rfq,fq->r',w,(1-s.sum(-1)).clamp_min(0))
        uj=uj+torch.einsum('rfq,fql,fq->rl',w,s,(1-g.sum(-1)).clamp_min(0))
    return LocalGammaV1(num,den,ul,uj)


def compare_local_gamma_v1(pred: LocalGammaV1, native: LocalGammaV1, *, min_area: float,
        unknown_tolerance: float = 1e-7):
    """Equal weight for each independently observed region/layer condition."""
    if (pred.numerator.shape != native.numerator.shape or pred.layer_mass.shape != native.layer_mass.shape
            or not 0 < min_area or not 0 <= unknown_tolerance < 1):
        raise ValueError('MATERIAL_GAMMA_COMPARE_DOMAIN')
    region_mass=native.layer_mass.sum(-1)+native.unknown_layer_mass
    known=(native.layer_mass>=min_area) & (native.unknown_layer_mass[:,None]<=unknown_tolerance*region_mass[:,None])
    known=known & (native.unknown_joint_mass<=unknown_tolerance*native.layer_mass)
    if not bool(known.any()): raise ValueError('MATERIAL_GAMMA_NO_QUALIFIED_SUPPORT_HOLD')
    if bool((pred.layer_mass[known]<min_area).any()): raise ValueError('MATERIAL_GAMMA_PREDICTED_LAYER_SUPPORT_HOLD')
    a=pred.numerator[known]/pred.layer_mass[known][:,None]
    b=native.numerator[known].detach()/native.layer_mass[known].detach()[:,None]
    return (a-b).square().sum(-1).mean(), known
