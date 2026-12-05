from __future__ import annotations

"""Material instance support measured on the actual emitted hard skin."""
from dataclasses import dataclass
import torch
from torch import Tensor
from .material_slr_v1 import MaterialSLRPartitionV1,slr_readout_sha256_v1
from .native_face_layer_truth_v1 import tensor_sha256_v1


@dataclass(frozen=True)
class InstanceMechanicalSupportV1:
    bind_area: Tensor             # [I]
    joint_mass: Tensor            # [I,J], integral of P1 skin
    rigid_joint_candidate: Tensor # [I], -1 unless every incident vertex is exactly one-hot to one joint
    face_instance_ids: Tensor
    shared_raw_vertex_mask: Tensor
    face_sha256: str
    bind_sha256: str
    skin_sha256: str
    instance_sha256: str
    authority: str="MEASURED_PREDICTED_SKIN_SUPPORT_NOT_ATTACHMENT_AUTHORITY"


def measure_instance_mechanics_v1(outcome,*,max_instance_joint_entries:int,face_chunk:int=512):
    faces=outcome.get("faces",outcome.get("bind_faces"))
    partition=outcome.get("slr_partition")
    pred=outcome.get("slr_prediction")
    x=outcome["bind_view"].xyz[0]
    w=outcome["mechanics"]["hard"][0]
    if (type(partition) is not MaterialSLRPartitionV1 or pred is None
            or partition.face_sha256!=tensor_sha256_v1(faces)
            or partition.readout_sha256!=slr_readout_sha256_v1(pred)):
        raise ValueError("MATERIAL_INSTANCE_SUPPORT_BINDING_HOLD")
    ids=partition.face_instance_ids
    k,j=partition.instance_count,w.shape[-1]
    if (faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
            or not len(faces) or x.ndim!=2 or x.shape[-1]!=3
            or w.ndim!=2 or w.shape[0]!=len(x) or not j
            or ids.shape!=(len(faces),) or ids.dtype!=torch.long or not k
            or any(t.device!=x.device for t in (faces,ids,w))
            or bool(((faces<0)|(faces>=len(x))).any())
            or not torch.equal(torch.unique(ids),torch.arange(k,device=ids.device))
            or not bool(torch.isfinite(x).all() and torch.isfinite(w).all())
            or bool((w<0).any()) or bool(((w.sum(-1)-1).abs()>1e-5).any())
            or type(max_instance_joint_entries) is not int or max_instance_joint_entries<1
            or k*j>max_instance_joint_entries or type(face_chunk) is not int or face_chunk<1):
        raise ValueError("MATERIAL_INSTANCE_SUPPORT_DOMAIN_OR_BUDGET")
    area=x.new_zeros(k,dtype=torch.double)
    mass=x.new_zeros((k,j),dtype=torch.double)
    for f,g in zip(faces.split(face_chunk),ids.split(face_chunk)):
        t=x.double()[f]
        a=.5*torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1).norm(dim=-1)
        if not bool((a>1e-12).all()):
            raise ValueError("MATERIAL_INSTANCE_BIND_AREA_HOLD")
        area=area.index_add(0,g,a)
        mass=mass.index_add(0,g,w[f].double().mean(1)*a[:,None])
    # Check every incident vertex, not just a dominant integrated joint.
    # Shared material vertex is a separate topological fact, not attachment.
    with torch.no_grad():
        mx,joint=w.max(-1)
        onehot=(mx==1)&((w>0).sum(-1)==1)
        own=torch.where(onehot,joint,-1)
        rows=ids.repeat_interleave(3); flat=faces.flatten()
        lo=torch.full((k,),j,device=x.device,dtype=torch.long)
        hi=torch.full((k,),-2,device=x.device,dtype=torch.long)
        lo.scatter_reduce_(0,rows,own[flat],reduce="amin",include_self=True)
        hi.scatter_reduce_(0,rows,own[flat],reduce="amax",include_self=True)
        rigid=torch.where((lo==hi)&(lo>=0),lo,-1)
        vmin=torch.full((len(x),),k,device=x.device,dtype=torch.long)
        vmax=torch.full((len(x),),-1,device=x.device,dtype=torch.long)
        vmin.scatter_reduce_(0,flat,rows,reduce="amin",include_self=True)
        vmax.scatter_reduce_(0,flat,rows,reduce="amax",include_self=True)
        shared=(vmax>=0)&(vmin!=vmax)
    return InstanceMechanicalSupportV1(area,mass,rigid,ids,shared,
        tensor_sha256_v1(faces),tensor_sha256_v1(x),tensor_sha256_v1(w),tensor_sha256_v1(ids))
