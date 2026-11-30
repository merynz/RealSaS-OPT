"""FP64 winding and paired SAT candidates; no embedding or teacher authority."""
import numpy as np


def _device(device):
    import torch
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda'):
        raise ValueError('SCOPE_TENSOR_DEVICE')
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('SCOPE_CUDA_REQUIRED')
    return torch, dev


def winding_tensor_v1(points, triangles, *, pair_budget=32768, device='cuda'):
    q, t = np.asarray(points, np.float64), np.asarray(triangles, np.float64)
    if (q.ndim != 2 or q.shape[1:] != (3,) or t.ndim != 3 or t.shape[1:] != (3,3)
            or not len(t) or not np.isfinite(q).all() or not np.isfinite(t).all()
            or type(pair_budget) is not int or pair_budget < 1):
        raise ValueError('WINDING_INPUT_DOMAIN')
    torch, dev = _device(device)
    out = np.zeros(len(q), np.float64)
    ts = min(len(t), max(1, int(pair_budget**.5)))
    qs = max(1, pair_budget // ts)
    with torch.inference_mode():
        for i in range(0, len(q), qs):
            p = torch.as_tensor(q[i:i+qs], dtype=torch.float64, device=dev)
            acc = torch.zeros(len(p), dtype=torch.float64, device=dev)
            for j in range(0, len(t), ts):
                tri = torch.as_tensor(t[j:j+ts], dtype=torch.float64, device=dev)
                a,b,c = (tri[None]-p[:,None,None,:]).unbind(2)
                na,nb,nc = (torch.linalg.vector_norm(x,dim=-1) for x in (a,b,c))
                num = (a*torch.linalg.cross(b,c,dim=-1)).sum(-1)
                den = na*nb*nc+(a*b).sum(-1)*nc+(b*c).sum(-1)*na+(c*a).sum(-1)*nb
                acc += (2*torch.atan2(num,den)).sum(1)
            out[i:i+len(p)] = (acc/(4*np.pi)).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError('WINDING_NONFINITE')
    return out


def paired_sat_tensor_v1(triangles_a, triangles_b, *, tolerance=1e-9,
                         batch_size=8192, device='cuda'):
    """17 compiler SAT axes for already-enumerated pairs. No broad phase."""
    a,b = np.asarray(triangles_a,np.float64),np.asarray(triangles_b,np.float64)
    if (a.ndim != 3 or a.shape[1:] != (3,3) or b.shape != a.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.isfinite(tolerance) or tolerance < 0
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError('SAT_INPUT_DOMAIN')
    torch,dev = _device(device)
    # Zero tolerance is a compiler-reference decision, not a floating point
    # equivalence claim across architectures. Use the exact same scalar
    # predicate for this explicit policy; positive tolerance stays on tensor.
    if tolerance == 0.0:
        from compiler.realsas_compiler_core.dynamic_geometry_integrity_v2 import triangles_intersect_sat
        return np.asarray([triangles_intersect_sat(x,y,tolerance=0.0)
                           for x,y in zip(a,b)],dtype=bool)
    result = np.empty(len(a), bool)
    cross = lambda x,y: torch.linalg.cross(x,y,dim=-1)
    with torch.inference_mode():
        for i in range(0,len(a),batch_size):
            x,y = (torch.as_tensor(z[i:i+batch_size],dtype=torch.float64,device=dev) for z in (a,b))
            ea,eb = x.roll(-1,1)-x,y.roll(-1,1)-y
            na,nb = cross(ea[:,0],ea[:,1]),cross(eb[:,0],eb[:,1])
            if any(bool((torch.linalg.vector_norm(n,dim=-1)<=1e-14).any()) for n in (na,nb)):
                raise ValueError('DYNAMIC_GEOMETRY_DEGENERATE_TRIANGLE')
            axes = [na,nb]+[cross(ea[:,j],eb[:,k]) for j in range(3) for k in range(3)]
            axes += [cross(na,ea[:,j]) for j in range(3)]+[cross(nb,eb[:,j]) for j in range(3)]
            axis = torch.stack(axes,dim=1)
            norm = torch.linalg.vector_norm(axis,dim=-1)
            valid = norm>1e-14
            unit = axis/torch.where(valid,norm,1.)[...,None]
            pa,pb = ((z[:,None]*unit[:,:,None]).sum(-1) for z in (x,y))
            separated = valid & ((pa.amax(-1)<pb.amin(-1)-tolerance)|(pb.amax(-1)<pa.amin(-1)-tolerance))
            result[i:i+len(x)] = (~separated.any(1)).cpu().numpy()
    return result
