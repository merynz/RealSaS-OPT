from __future__ import annotations

"""Small-width real-actor codec optimization probe, NOT AXIS/MIRA fit.

Existing record/coupling/pointer modules. Support-centroid proxy and
fixed dot-product skin readout are diagnostic only. No checkpoint,
rig/SLR/pose qualification or training admission is emitted.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1, native_material_record_targets_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1, MaterialOrientedPointerV1
from models.rss_vnext.material_record_exchange_v1 import MaterialRecordArticulationCouplerV1


def probe(path, pin, steps, chunk, seed):
    if steps < 1 or chunk < 1:
        raise ValueError('PROBE_BUDGET')
    payload=Path(path).read_bytes()
    if sha256(payload).hexdigest()!=pin:
        raise ValueError('PROBE_SOURCE_DIGEST_DRIFT')
    with np.load(BytesIO(payload),allow_pickle=False) as a:
        x=torch.from_numpy(a['source_rest_xyz_f32'])
        faces=torch.from_numpy(a['source_faces_i32']).long()
        uv=torch.from_numpy(a['source_uv_f32'])
        ids=torch.from_numpy(a['source_joint_indices_4_i32']).long()
        weights=torch.from_numpy(a['source_skin_weights_4_f32'])
        pose=torch.from_numpy(a['source_7_poses_xyz_f32'])
        ibm=torch.from_numpy(a['source_inverse_bind_matrices_f64']).float()
    n,j=len(x),len(ibm)
    center=(x.amin(0)+x.amax(0))/2
    scale=2/(x.amax(0)-x.amin(0)).max()
    x=(x-center)*scale
    mass=x.new_zeros(j).index_add(0,ids.flatten(),weights.flatten())
    weighted=x.new_zeros(j,3).index_add(0,ids.flatten(),(weights[:,:,None]*x[:,None]).reshape(-1,3))
    # Support centroids are not anatomical pivots. Zero-mass rows retain
    # their numeric inverse-bind descriptors, not invented role labels.
    proxy=weighted/mass[:,None].clamp_min(1e-8)
    mat=ibm[:,:3,:].reshape(j,12)
    mat=mat/mat.abs().amax(0).clamp_min(1e-6)
    joint_h=torch.cat((proxy,mat,mass.log1p()[:,None]/mass.log1p().max().clamp_min(1.)),1)
    displacement=((pose[1:5]-pose[:1])*scale).norm(dim=-1).T
    vertex_h=torch.cat((x,uv,(proxy[ids]*weights[:,:,None]).sum(1),weights,displacement),1)
    if vertex_h.shape!=(n,16) or joint_h.shape!=(j,16) or not torch.isfinite(vertex_h).all() or not torch.isfinite(joint_h).all():
        raise ValueError('PROBE_NATIVE_DOMAIN')
    policy=MaterialRecordPolicyV1((-1.,-1.,-1.),.25,32)
    t=native_material_record_targets_v1(x,faces,policy=policy)
    raw=t.raw_vertex_ids
    assert torch.equal(t.restore_faces(),faces)
    torch.manual_seed(seed)
    codec=MaterialRecordCodecV1(width=16,code_width=24,heads=4,policy=policy)
    ptr=MaterialOrientedPointerV1(16)
    exchange=MaterialRecordArticulationCouplerV1(16,24,4,1)
    # Diagnostic articulation projections, not real AXIS weights.
    code,decode=nn.Linear(16,24),nn.Linear(27,16)
    params=[p for m in (codec,ptr,exchange,code,decode) for p in m.parameters()]
    opt=torch.optim.AdamW(params,lr=.003)
    history=[]
    def encode():
        z=exchange.encode(codec,codec.encode(x,vertex_h,t),proxy,joint_h,code,chunk=chunk)
        return exchange.decode(codec,z,decode,chunk=chunk)
    def skin_block(h,a,i,w):
        logp=(h@a.T/4).log_softmax(-1)
        return -(logp.gather(1,i)*w).sum()
    def evaluate(update):
        begin=perf_counter()
        opened,ah=encode()
        realized=opened.realize(t.counts)
        terms=codec.native_loss(opened,x,t)
        terms.update(ptr.native_loss(realized,t,chunk=chunk))
        terms['skin_probe_nll']=sum(checkpoint(skin_block,h,ah[0],i,w,use_reentrant=False)
            for h,i,w in zip(realized.features.split(chunk),ids[raw].split(chunk),weights[raw].split(chunk)))/n
        loss=terms['count']+100*terms['position']+terms['stop']+terms['within']+terms['cross']+terms['skin_probe_nll']
        row={k:float(v.detach()) for k,v in terms.items()}
        row.update(loss=float(loss.detach()),exact_counts=int((opened.count_logits.argmax(-1)+1==t.counts).sum()),
            xyz_rmse=float((realized.xyz.detach()-x[raw]).square().sum(-1).mean().sqrt()))
        if update:
            opt.zero_grad();loss.backward()
            row['all_gradients_finite']=all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params)
            if not row['all_gradients_finite']: raise RuntimeError('PROBE_GRADIENT_HOLD')
            row['grad_surface_from_coupled_loss']=float(exchange.decoder[0].s_read.in_proj_weight.grad.norm())
            row['grad_joint_from_coupled_loss']=float(exchange.decoder[0].a_read.in_proj_weight.grad.norm())
            opt.step()
        row['seconds']=perf_counter()-begin
        return row
    for k in range(steps):
        row=evaluate(True); row['optimizer_steps_before_measurement']=k
        history.append(row);print(json.dumps(row),flush=True)
    with torch.no_grad():
        row=evaluate(False);row['optimizer_steps_before_measurement']=steps
        history.append(row); print(json.dumps(row),flush=True)
        opened,ah=encode()
        free=opened.realize()
        try:
            fs=ptr.emit(free,max_faces=2*len(faces),max_steps_per_owner=32,chunk=chunk)
            free_status=dict(status='UNQUALIFIED_FREE_EMISSION',faces=len(fs))
        except ValueError as exc:
            free_status=dict(status='HOLD',reason=str(exc))
    return dict(schema='RSSvNext.NativeRecordFitProbe.v1',source_sha256=pin,seed=seed,steps=steps,chunk=chunk,
        vertices=n,faces=len(faces),joints=j,records=len(t.counts),zero_support_joints=int((mass==0).sum()),
        width=16,code_width=24,spacing=.25,capacity=32,history=history,free_vertices=len(free.xyz),free_emission=free_status,
        authority='DIAGNOSTIC_ONLY_NOT_AXISMIRA_FIT',training_admission=False,product_qualification=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('--expected-sha256',required=True)
    p.add_argument('--steps',type=int,required=True);p.add_argument('--chunk',type=int,default=1024)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(probe(a.source,a.expected_sha256,a.steps,a.chunk,a.seed),indent=2,allow_nan=False)+'\n')
