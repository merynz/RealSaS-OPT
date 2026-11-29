"""Lossless native geometric scope candidates; no weld or teacher promotion."""
from collections import defaultdict, Counter
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SCHEMA = 'BUSTED.NativeSurfaceScope.v4'
INPUTS = ('NATIVE_GEOMETRY.npz','NATIVE_SKIN.npz','ADDRESS_TABLE.json')

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def need(ok, reason):
    if not ok: raise ValueError(reason)

def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def build(root):
    root=Path(root).resolve()
    r=json.loads((root/'RECEIPT.json').read_text())
    need(r['schema'] in ('BUSTED.First97NativeFoundryReceipt.v1','BUSTED.First97NativeFoundryReceipt.v2') and r['teacher_admission'] is False,'SCOPE_RECEIPT')
    hashes={}
    for name in INPUTS:
        p=root/name
        need(p.resolve().is_relative_to(root) and p.is_file(),'SCOPE_PARENT')
        hashes[name]=sha(p)
        need(hashes[name]==r['files'].get(name),'SCOPE_HASH')
    g,s=load(root/INPUTS[0]),load(root/INPUTS[1])
    v,f,ids,sel=(g[k] for k in ('vertices_reference_yup','triangles','native_face_ids','selected_face_ids'))
    need(v.shape==(r['vertices'],3) and np.isfinite(v).all() and f.shape==(r['faces'],3) and f.dtype.kind in 'iu' and f.min()>=0 and f.max()<len(v) and ids.shape==(len(f),) and ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids) and sel.ndim==1 and len(np.unique(sel))==len(sel)==r['selected_faces']>0 and np.isin(sel,ids).all(),'SCOPE_GEOMETRY')
    prim=np.full(len(f),-1,np.int64); seen=np.zeros(len(v),bool); weights=[None]*len(v)
    valid_nodes=set(g['native_node_ids'].tolist())
    rigid_nodes=r.get('rigid_nodes',[])
    need(isinstance(rigid_nodes,list) and all(type(n) is int and n in valid_nodes for n in rigid_nodes)
         and len(set(rigid_nodes))==len(rigid_nodes),'SCOPE_RIGID_NODE_DOMAIN')
    rigid_nodes=set(rigid_nodes)
    # Rigid ownership is a distinct static seam witness, never a skin label.
    rigid_owner=np.full(len(v),-1,np.int64)
    for i,a in enumerate(json.loads((root/INPUTS[2]).read_text())):
        fs,fc,vs,vc=(a[k] for k in ('face_start','face_count','vertex_start','vertex_count'))
        fl=slice(fs,fs+fc);vl=slice(vs,vs+vc)
        need(min(fs,fc,vs,vc)>=0 and fs+fc<=len(f) and vs+vc<=len(v) and (prim[fl]<0).all() and not seen[vl].any() and (f[fl]>=vs).all() and (f[fl]<vs+vc).all(),'SCOPE_PRIMITIVE')
        prim[fl]=i;seen[vl]=True
        if a.get('skin') in (None,-1):
            node=a.get('node')
            if type(node) is int and node in rigid_nodes:
                rigid_owner[vl]=node
            continue
        need(a.get('node') not in rigid_nodes,'SCOPE_RIGID_SKIN_CONFLICT')
        j,w,l,palette=(s[a['prefix']+k] for k in ('_joint_native_nodes','_weight_normalized','_joint_skin_local','_palette_native_nodes'))
        need(j.shape==w.shape==l.shape and j.ndim==2 and len(j)==vc and j.dtype.kind in 'iu' and l.dtype.kind in 'iu' and palette.ndim==1 and palette.dtype.kind in 'iu' and np.isfinite(w).all() and (w>=0).all(),'SCOPE_SKIN')
        pos=w>0
        need(set(j[pos].tolist())<=valid_nodes and (l[pos]>=0).all() and (l[pos]<len(palette)).all() and np.array_equal(palette[l[pos]],j[pos]),'SCOPE_PALETTE')
        for k,(jj,ww) in enumerate(zip(j,w)):
            if ww.sum()==0:continue
            need(abs(float(ww.sum())-1)<=1e-6,'SCOPE_SKIN_SIMPLEX')
            d=defaultdict(float)
            for node,weight in zip(jj,ww):
                if weight>0:d[int(node)]+=float(weight)
            weights[vs+k]=dict(d)
    need((prim>=0).all() and seen.all(),'SCOPE_PRIMITIVE_COVERAGE')
    mask=np.isin(ids,sel); f=f[mask];ids=ids[mask];prim=prim[mask]
    shell=g['indexed_component'][mask];slr=g['slr_candidate'][mask]
    need(shell.shape==(len(f),) and shell.dtype.kind in 'iu' and (shell>=0).all() and slr.shape==(len(f),) and slr.dtype.kind in 'iu' and (slr>=-1).all(),'SCOPE_NATIVE_LABEL_ADDRESS')
    _,vid=np.unique(v,axis=0,return_inverse=True);vid=vid.reshape(-1);vf=vid[f]
    raw=defaultdict(list);geo=defaultdict(list)
    for i,(a,b,c) in enumerate(f):
        for u,w in ((a,b),(b,c),(c,a)):
            raw[tuple(sorted((u,w)))].append((i,u,w))
            geo[tuple(sorted((vid[u],vid[w])))].append((i,u,w))
    def graph(edges):
        if not edges:return len(f),np.arange(len(f),dtype=np.int64)
        x,y=np.array(edges,dtype=np.int64).T
        return connected_components(coo_matrix((np.ones(len(x),bool),(x,y)),shape=(len(f),len(f))).tocsr(),directed=False)
    def links(groups):return [(rows[0][0],r[0]) for rows in groups.values() for r in rows[1:]]
    def diff(u,w):
        a,b=weights[u],weights[w]
        return None if a is None or b is None else sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys())
    raw_edges=links(raw);raw_count,raw_chart=graph(raw_edges);geo_count,_=graph(links(geo))
    names=('compatible','compatible_unknown_slr','orientation_conflict','different_primitive','slr_conflict','skin_unknown','skin_conflict','duplicate_face','compatible_rigid','compatible_rigid_unknown_slr')
    seam=[];codes=[];accepted=[];counts=Counter()
    for rows in geo.values():
        if len(rows)!=2:continue
        i,u,w=rows[0];j,x,y=rows[1]
        if i==j or tuple(sorted((u,w)))==tuple(sorted((x,y))):continue
        if len(raw[tuple(sorted((u,w)))])!=1 or len(raw[tuple(sorted((x,y)))])!=1:continue
        if vid[u]!=vid[y] or vid[w]!=vid[x] or vid[u]==vid[w]:reason='orientation_conflict'
        elif prim[i]!=prim[j]:reason='different_primitive'
        elif slr[i]>=0 and slr[j]>=0 and slr[i]!=slr[j]:reason='slr_conflict'
        elif set(vf[i])==set(vf[j]):reason='duplicate_face'
        elif rigid_owner[u]>=0 and rigid_owner[u]==rigid_owner[w]==rigid_owner[x]==rigid_owner[y]:
            reason='compatible_rigid_unknown_slr' if min(slr[i],slr[j])<0 else 'compatible_rigid'
            accepted.append((i,j))
        else:
            d1,d2=diff(u,y),diff(w,x)
            if d1 is None or d2 is None:reason='skin_unknown'
            elif max(d1,d2)>1e-6:reason='skin_conflict'
            else:
                reason='compatible_unknown_slr' if min(slr[i],slr[j])<0 else 'compatible'
                accepted.append((i,j))
        seam.append((int(ids[i]),int(ids[j]),int(u),int(w),int(x),int(y)));codes.append(names.index(reason));counts[reason]+=1
    count,chart=graph(raw_edges+accepted)
    order=np.argsort(chart,kind='stable');ptr=np.r_[0,np.cumsum(np.bincount(chart,minlength=count))]
    tri=v[f];lo=np.empty((count,3));hi=np.empty_like(lo)
    for k in range(count):
        t=tri[order[ptr[k]:ptr[k+1]]];lo[k]=t.min((0,1));hi[k]=t.max((0,1))
    out=dict(native_face_ids=ids.copy(),triangles=f.copy(),native_shell=shell.copy(),slr_candidate=slr.copy(),raw_edge_chart=raw_chart,scope_candidate=chart,scope_indptr=ptr,scope_face_rows=order,scope_aabb_min=lo,scope_aabb_max=hi,seam_candidate=np.array(seam,np.int64).reshape(-1,6),seam_reason=np.array(codes,np.int64),trainer_mask=np.zeros(len(f),bool))
    report=dict(schema=SCHEMA,native_receipt_sha256=sha(root/'RECEIPT.json'),input_sha256=hashes,selected_faces=len(f),native_shells=int(len(np.unique(shell))),raw_edge_charts=int(raw_count),exact_position_edge_charts=int(geo_count),scope_candidates=int(count),seam_counts=dict(counts),seam_reason_names=names,ambiguous_geometric_edges=sum(len(x)>2 for x in geo.values()),rigid_witness_vertices=int((rigid_owner>=0).sum()),rigid_witness_is_skin_teacher=False,rigid_witness_is_dynamic_continuity_proof=False,scope_join_authority=False,signed_field_admission=False,teacher_admission=False,model_batch_bound=False)
    return out,report
