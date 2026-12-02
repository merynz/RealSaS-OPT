"""Explicit clean-room geometry/pose policies for the reference skin objective.
Graph shortest paths are NOT claimed to be the unpublished TailorRig geodesic.
No coordinate welding, GT-student correspondence, or authored DOF inference.
"""
import math
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def _parents(parents):
    p = tuple(parents)
    if not p or p[0] != -1 or any(type(x) is not int or not 0 <= x < i for i, x in enumerate(p[1:], 1)):
        raise ValueError('REFERENCE_PARENT_ORDER')
    return p


def indexed_bone_distances(vertices, faces, joints, parents):
    """CPU graph metric: one nearest seed per bone per indexed component.
    Seed cost is distance to the parent-to-joint segment (root: point).
    Return [V,J], with disconnected components solved independently.
    """
    p = _parents(parents)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    j = np.asarray(joints, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or j.shape != (len(p), 3) or not np.isfinite(v).all() or not np.isfinite(j).all():
        raise ValueError('REFERENCE_DISTANCE_COORDINATES')
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in 'iu' or np.any(f < 0) or np.any(f >= len(v)) or np.any(f[:,0] == f[:,1]) or np.any(f[:,1] == f[:,2]) or np.any(f[:,2] == f[:,0]):
        raise ValueError('REFERENCE_DISTANCE_INDEX_DOMAIN')
    e = np.unique(np.sort(np.concatenate((f[:, [0,1]], f[:, [1,2]], f[:, [2,0]])), axis=1), axis=0)
    w = np.linalg.norm(v[e[:,0]] - v[e[:,1]], axis=1)
    graph = coo_matrix((np.tile(w,2), (np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])), shape=(len(v),len(v))).tocsr()
    count, membership = connected_components(graph, directed=False)
    out = np.empty((len(v),len(p)), dtype=np.float64)
    for c in range(count):
        ids = np.flatnonzero(membership == c)
        sub = graph[ids][:,ids]
        for b, parent in enumerate(p):
            a = j[b if parent == -1 else parent]
            delta = j[b] - a
            denom = delta @ delta
            t = np.clip((v[ids]-a) @ delta / denom, 0, 1) if denom > 0 else np.zeros(len(ids))
            direct = np.linalg.norm(v[ids] - a - t[:,None]*delta, axis=1)
            seed = int(np.argmin(direct))
            out[ids,b] = direct[seed] + dijkstra(sub, directed=False, indices=seed)
    if not np.isfinite(out).all():
        raise RuntimeError('REFERENCE_DISTANCE_UNREACHABLE')
    return out


def skin_pose_transforms(rest, parents, local_rotation):
    """FK about rest joints, canonical-axis local rotation, no rebind.
    rest [B,J,3], rotations [B,P,J,3,3], output [B,P,J,4,4].
    """
    p = _parents(parents)
    if rest.ndim != 3 or rest.shape[1:] != (len(p),3) or local_rotation.ndim != 5 or local_rotation.shape[0] != len(rest) or local_rotation.shape[2:] != (len(p),3,3):
        raise ValueError('REFERENCE_POSE_DOMAIN')
    r, q = [], []
    for i, parent in enumerate(p):
        if parent == -1:
            r.append(local_rotation[:,:,i]); q.append(rest[:,None,i].expand(-1,local_rotation.shape[1],-1))
        else:
            r.append(r[parent] @ local_rotation[:,:,i])
            q.append(q[parent] + (r[parent] @ (rest[:,None,i]-rest[:,None,parent])[...,None]).squeeze(-1))
    r = torch.stack(r,2); q = torch.stack(q,2)
    offset = q - (r @ rest[:,None,:,:,None]).squeeze(-1)
    top = torch.cat((r,offset[...,None]),-1)
    bottom = torch.zeros_like(top[...,:1,:]); bottom[...,0,3] = 1
    return torch.cat((top,bottom),-2)


def random_skin_poses(rest, parents, *, max_angle_degrees, generator):
    """Three probes, isotropic random axis and uniform signed angle.
    Fixed root; generator and angle explicit. This is NOT authored motion.
    """
    if not math.isfinite(max_angle_degrees) or not 0 < max_angle_degrees <= 180:
        raise ValueError('REFERENCE_POSE_ANGLE_POLICY')
    shape = (len(rest),3,len(parents))
    axis = torch.randn((*shape,3), dtype=rest.dtype, device=rest.device, generator=generator)
    axis = torch.nn.functional.normalize(axis,dim=-1)
    angle = (2*torch.rand(shape,dtype=rest.dtype,device=rest.device,generator=generator)-1)*math.radians(max_angle_degrees)
    angle[:,:,0] = 0
    x,y,z = axis.unbind(-1); zero = torch.zeros_like(x)
    k = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(*shape,3,3)
    r = torch.eye(3,dtype=rest.dtype,device=rest.device) + angle.sin()[...,None,None]*k + (1-angle.cos())[...,None,None]*(k@k)
    return skin_pose_transforms(rest,parents,r)
