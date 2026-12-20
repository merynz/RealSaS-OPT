"""Read-only V182 native packet geometry/identity audit. NumPy only.
Use a PRIVATE V181 parity report and adjacent packet files.
No training, checkpoint promotion or source admission. Each actor stays visible.
"""
import argparse, csv, hashlib, io, json, struct
from pathlib import Path
from collections import Counter
import numpy as np

def need(x, message):
    if not bool(x):
        raise ValueError(message)

def digest(x): return hashlib.sha256(x).hexdigest()

def json_digest(x):
    return digest(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())

def packet(path, expected):
    b=path.read_bytes()
    need(digest(b)==expected, 'packet SHA mismatch')
    hlen=struct.unpack('<Q',b[:8])[0]
    need(0<hlen<=1024*1024 and hlen+8<=len(b), 'header')
    h=json.loads(b[8:8+hlen])
    meta=json.loads(h.pop('__metadata__')['packet'])
    t={}
    for k,v in h.items():
        st,en=v['data_offsets']
        dt=np.dtype({'I64':'<i8','F32':'<f4','U8':'u1'}[v['dtype']])
        need(0<=st<=en<=len(b)-8-hlen and en-st==int(np.prod(v['shape']))*dt.itemsize,'offsets')
        t[k]=np.frombuffer(b,dt,offset=8+hlen+st,count=int(np.prod(v['shape']))).reshape(v['shape'])
        need(np.isfinite(t[k]).all(),'nonfinite')
    need(meta['schema']=='BUSTED.NativeAddressedCodecCandidate.v1','schema')
    for k,v in meta['structure'].items():need(digest(t['structure_'+k].tobytes())==v['sha256'],'structure lane')
    return t,meta

def bits(x,n,w):
    b=np.unpackbits(x,bitorder='little')
    need(len(x)==(n*w+7)//8 and not b[n*w:].any(),'bit lane')
    return b[:n*w].reshape(n,w).astype(np.int64)@(2**np.arange(w,dtype=np.int64))

def spectrum(x):
    x=x.astype(np.float64)
    eig=np.linalg.eigvalsh(np.cov(x,rowvar=False)).clip(0)
    if eig.sum() == 0: return dict(effective_rank=0,rank95=0,std_min=0,std_max=0,mean_abs=0,rms=0)
    p=eig/eig.sum()
    nz=p[p>0]
    std=x.std(0)
    return dict(effective_rank=float(np.exp(-(nz*np.log(nz)).sum())),
        rank95=int(np.searchsorted(np.cumsum(p[::-1]),.95)+1),
        std_min=float(std.min()),std_max=float(std.max()),mean_abs=float(np.abs(x.mean(0)).mean()),
        rms=float(np.sqrt(np.mean(x*x))))

def role_retrieval(pivot, articulation, joint, labels, actors):
    """Known-anchor retrieval only, no unknown negatives. Encoder saw A19.
    Folds separate retrieval gallery actors, NOT native model training actors.
    """
    labels=np.asarray(labels);actors=np.asarray(actors)
    result={}
    for name,x in [('pivot',pivot),('articulation64',articulation),('joint16',joint),
                   ('pivot_articulation',np.c_[pivot,articulation]),('pivot_joint16',np.c_[pivot,joint])]:
        x=np.asarray(x,dtype=np.float64)
        result[name]={}
        for norm in ('raw','standardized','whitened'):
            hits=0;ranks=[]
            for actor in np.unique(actors):
                tr=actors!=actor;te=~tr
                a=x[tr];b=x[te]
                if norm=='standardized':
                    scale=a.std(0).clip(1e-6);a=a/scale;b=b/scale
                elif norm=='whitened':
                    eig,u=np.linalg.eigh(np.cov(a,rowvar=False))
                    W=(u/np.sqrt(np.maximum(eig,max(float(eig.max())*1e-3,1e-12))))@u.T
                    a=a@W;b=b@W
                distance=np.linalg.norm(b[:,None,:]-a[None,:,:],axis=-1)
                order=np.argsort(distance,axis=1,kind='stable')
                correct=labels[tr][order]==labels[te,None]
                need(correct.any(1).all(),'role absent in gallery')
                # Strictly closer than other labels; ties are not awarded.
                closest=np.min(distance,axis=1)
                tied=np.isclose(distance,closest[:,None],rtol=0,atol=1e-12)
                hits+=int(np.sum(np.all(~tied|(labels[tr]==labels[te,None]),axis=1)))
                ranks.extend((np.argmax(correct,axis=1)+1).tolist())
            result[name][norm]=dict(top1=hits,count=len(labels),mean_first_correct_rank=float(np.mean(ranks)))
    return result

def audit(report, packet_dir, ledger=None, ledger_sha256=None):
    receipt=json.loads(report.read_text())
    need(receipt['receipt_sha256']==json_digest({k:v for k,v in receipt.items() if k!='receipt_sha256'}),'receipt digest')
    rows=receipt['rows']
    ledger_rows=None
    if ledger is not None:
        b=ledger.read_bytes()
        need(ledger_sha256 is not None and digest(b)==ledger_sha256,'ledger pin')
        ledger_rows=list(csv.DictReader(io.StringIO(b.decode('utf-8'))))
        need(set(x['actor'] for x in ledger_rows)==set(rows),'ledger actors')
    role_pivot=[];role_art=[];role_joint=[];role_labels=[];role_actor=[];morphology=Counter()

    banks={k:[] for k in ['surface','articulation_code','joint_code','vertex_code','axis_code','geometry_code','origin_code','pivot']}
    results={}; pins=[]
    for n,(actor,r) in enumerate(rows.items()):
        need(r['status']=='MATCH_PROPOSED_ENVELOPE',f'{actor}: receipt hold')
        m=r['metrics']; inv=m['inventory']; t,meta=packet(packet_dir/f'actor_{n:02}.safetensors',m['packet_sha256'])
        need(json.loads((packet_dir/f'actor_{n:02}.json').read_text())==r,'row receipt mismatch')
        pins.append(meta['pins'])
        p,j,v=meta['records'],meta['joints'],meta['vertices']
        need((p,j,v)==(inv['records'],inv['joints'],inv['vertices']),'inventory')
        cell=t['cells']; surf=t['surface']; a=t['articulation'][0]; xyz=a[:,:3]; z=a[:,3:]
        need(cell.shape==(p,3) and surf.shape==(p,256) and a.shape==(j,67),'shape')
        rc=bits(t['structure_record_count'],p,6)
        need(rc.sum()==v and rc.min()>0,'record cardinality')
        cnt=bits(t['mira_count'],v,2)+1
        raw=bits(t['mira_raw_joint'],int(cnt.sum()),meta['rankbits'])
        ranks=bits(t['mira_rank'],int(cnt.sum()),meta['rankbits'])
        need(raw.max()<j and ranks.max()<j and np.array_equal(np.sort(t['axis_order']),np.arange(j)),'address range')
        vid=np.repeat(np.arange(v),cnt); rec=np.repeat(np.arange(p),rc)
        # Count active support occurrences, deliberately not weight mass.
        support=np.zeros((p,j),dtype=np.int64)
        np.add.at(support,(rec[vid],raw),1)
        dominant=support.argmax(1)
        unique,ix,num=np.unique(cell,axis=0,return_inverse=True,return_counts=True)
        samecell=num[ix]>1
        # For groups with multiple records: can the same coordinate identify
        # all records' native slot cardinality and raw joint support?
        different_counts=different_support=different_dominant=0; sdist=[]
        for g in np.flatnonzero(num>1):
            ids=np.flatnonzero(ix==g)
            different_counts+=len(np.unique(rc[ids]))>1
            different_support+=len(np.unique(support[ids]>0,axis=0))>1
            different_dominant+=len(np.unique(dominant[ids]))>1
            d=np.linalg.norm(surf[ids].astype('float64')[:,None]-surf[ids].astype('float64')[None,:],axis=-1)/np.sqrt(surf.shape[1])
            sdist.extend(d[np.triu_indices(len(ids),1)].tolist())
        # No nearest-pivot assignment -- count actual distinct raw rows close in xyz.
        dist=np.linalg.norm(xyz.astype('float64')[:,None]-xyz.astype('float64')[None,:],axis=-1)
        tri=np.triu(np.ones((j,j),bool),1); near=tri&(dist<=1e-5); near001=tri&(dist<=1e-3); near01=tri&(dist<=1e-2)
        zi,zj=np.where(near)
        jdist=np.linalg.norm(z[zi].astype('float64')-z[zj].astype('float64'),axis=1)/np.sqrt(z.shape[1])
        active_per_joint=np.bincount(raw,minlength=j)
        # Among spatially coincident rows, distinguish whether both receive skin support.
        both_active=((active_per_joint[zi]>0)&(active_per_joint[zj]>0)).sum()
        _,fnum=np.unique(t['fsq'],axis=0,return_counts=True)
        # Raw address lane is redundant with old rank only after frozen decoder
        # and chart evaluation. No such equivalence claimed here.
        results[actor]=dict(records=p,vertices=v,joints=j,unique_cells=len(unique),
            multi_record_cells=int((num>1).sum()),records_in_multi_record_cells=int(samecell.sum()),
            multi_cells_with_different_cardinality=int(different_counts),
            multi_cells_with_different_raw_support=int(different_support),
            multi_cells_with_different_dominant_support_joint=int(different_dominant),
            same_cell_pair_code_rms_median=float(np.median(sdist)) if sdist else None,
            coincident_pivot_pairs_1e5=int(near.sum()),coincident_pivot_pairs_1e3=int(near001.sum()),
            coincident_pivot_pairs_1e2=int(near01.sum()),coincident_pivot_pairs_both_active=int(both_active),
            coincident_pivot_pair_code_rms_median=float(np.median(jdist)) if jdist.size else None,
            fsq_rows_in_duplicate_codes=int(fnum[fnum>1].sum()),active_skin_joints=int((active_per_joint>0).sum()),
            body_role_known=inv['channels']['body_role_known'],
            record_cardinality_min=int(rc.min()),record_cardinality_max=int(rc.max()),
            support_counts={str(k):int((cnt==k).sum()) for k in range(1,5)},
            exact_duplicate_surface_rows=p-len(np.unique(surf,axis=0)),exact_duplicate_joint_full_rows=j-len(np.unique(a,axis=0)))
        if ledger_rows is not None:
            l=sorted((x for x in ledger_rows if x['actor']==actor),key=lambda q:int(q['projected_joint']))
            need(len(l)==j and [int(q['projected_joint']) for q in l]==list(range(j)),'ledger joint rows')
            pa=[int(q['parent']) for q in l];order=t['axis_order'].tolist()
            inv_order={q:i for i,q in enumerate(order)}
            local=[-1 if pa[q]<0 else inv_order[pa[q]] for q in order]
            need(meta['graph_sha256']==json_digest(dict(order=order,parents=local,raw_parents=pa)),'ledger graph digest')
            labs=np.array([q['a19'] for q in l]);known=labs!=''
            morph=np.array([q['morphology_candidate'] for q in l]);mk=morph!=''
            aux=np.array([int(q['declared_part_candidate'])>=0 for q in l])
            need(int(known.sum())==inv['channels']['body_role_known'] and len(set(labs[known]))==int(known.sum()),'ledger A19 count')
            need(not np.any(aux&~mk) and np.all(mk[known]),'ledger morphology')
            morphology.update(dict(body=int((mk&~aux).sum()),auxiliary=int(aux.sum()),unknown=int((~mk).sum()),
                unknown_active_skin_joints=int(((~mk)&(active_per_joint>0)).sum()),
                unknown_support_occurrences=int(active_per_joint[~mk].sum()),all_support_occurrences=int(active_per_joint.sum()),
                function_known=sum(q['function_labels_known'].lower()=='true' for q in l)))
            role_pivot.extend(xyz[known]);role_art.extend(z[known]);role_joint.extend(t['joint_code'][known])
            role_labels.extend(labs[known]);role_actor.extend([actor]*int(known.sum()))
            results[actor]['morphology_known']=int(mk.sum())
            results[actor]['morphology_auxiliary']=int(aux.sum())
            results[actor]['morphology_unknown_active_skin_joints']=int(((~mk)&(active_per_joint>0)).sum())
        for k,x in [('surface',surf),('articulation_code',z),('joint_code',t['joint_code']),
                    ('vertex_code',t['vertex_code']),('axis_code',t['axis_code']),
                    ('geometry_code',t['geometry_code']),('origin_code',t['origin_code']),('pivot',xyz)]:
            banks[k].append(x)
    need(all(p==pins[0] for p in pins),'decoder pins differ')
    out={'schema':'BUSTED.V182.NativePacketIdentityAudit.v1','actor_count':len(results),
         'all_packet_hashes_and_row_receipts_verified':True,'shared_decoder_pins':True,
         'rows':results,'pooled_channel_covariance':{k:spectrum(np.concatenate(a)) for k,a in banks.items()},
         'training_admission':False,'decoder_perturbation_tested':False,'flow_trained':False}
    if ledger_rows is not None:
        out.update(ledger_graph_digests_verified=True, morphology_support=dict(morphology),
                   known_anchor_retrieval=role_retrieval(np.array(role_pivot),np.array(role_art),np.array(role_joint),role_labels,role_actor),
                   anchor_embedding_present_in_native_encoder=True,
                   independently_unseen_actors=False)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--report',type=Path,required=True);p.add_argument('--packets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ledger',type=Path);p.add_argument('--ledger-sha256')
    a=p.parse_args();o=audit(a.report,a.packets,a.ledger,a.ledger_sha256);a.out.write_text(json.dumps(o,indent=2,allow_nan=False))
