"""Typed directed-incidence transport selected by V170/V172.
CPU binary chart. No source topology or source permutation at decode.
"""
import math
import hashlib
import numpy as np
import torch
from .material_record_replay_v1 import canonical_oriented_record_faces_v1

ADDRESS_BITS170=(6,6,6,12,6)
COUNT_BITS170=6
OWNER_BITS170=12
REPEAT_BITS170=8
MAX_VERTICES170=100000
MAX_EVENTS170=250000
MAX_FACES170=500000
FIELDS172=('record_count','owner_count','v','w','multiplicity')
WIDTH172={'record_count':COUNT_BITS170,'owner_count':OWNER_BITS170,'v':sum(ADDRESS_BITS170),'w':sum(ADDRESS_BITS170),'multiplicity':REPEAT_BITS170}
MAXROWS172={'record_count':MAX_VERTICES170,'owner_count':MAX_VERTICES170,'v':MAX_EVENTS170,'w':MAX_EVENTS170,'multiplicity':MAX_EVENTS170}

def _finite(x):return bool(torch.isfinite(x).all())

def digit_count170(bits,base):
    return math.ceil(bits/int(math.log2(base)))

def encode_field170(x,bits,base):
    x=x.long();d=digit_count170(bits,base)
    if not (bool(((x>=0)&(x<2**bits)).all())):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    powers=torch.tensor([base**i for i in range(d)],dtype=torch.long,device=x.device)
    digits=(x[...,None]//powers)%base
    return (2*digits.float()/(base-1)-1).contiguous()

def decode_field170(code,bits,base):
    d=digit_count170(bits,base)
    if not (code.shape[-1]==d and _finite(code)):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    digits=((code.clamp(-1,1)+1)*(base-1)/2).round().long()
    powers=torch.tensor([base**i for i in range(d)],dtype=torch.long,device=code.device)
    value=(digits*powers).sum(-1)
    return value, value<2**bits

def encode_address170(delta,base):
    return torch.cat([encode_field170(delta[...,i],bits,base) for i,bits in enumerate(ADDRESS_BITS170)],-1)

def decode_address170(code,base):
    widths=[digit_count170(b,base) for b in ADDRESS_BITS170]
    decoded=[decode_field170(x,b,base) for x,b in zip(code.split(widths,dim=-1),ADDRESS_BITS170)]
    return torch.stack([x[0] for x in decoded],-1),torch.stack([x[1] for x in decoded],-1).all(-1)

def quant8_170(x):
    return (2*((x.clamp(-1,1)+1)*255/2).round()/255-1).contiguous()

def chart170(cells,counts):
    # Only native latent cells and counts recovered from the typed packet.
    if not (cells.ndim==2 and cells.shape==(len(counts),3) and counts.ndim==1 and bool((counts>0).all())):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    n=int(counts.sum())
    if not (0<n<=MAX_VERTICES170):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    offsets=torch.cat((torch.zeros(1,dtype=torch.long),counts.long().cumsum(0)))
    rec=torch.repeat_interleave(torch.arange(len(cells)),counts.long())
    slot=torch.arange(n)-offsets[rec]
    occurrences={};ords=[]
    for row in cells.long().tolist():
        key=tuple(row);value=occurrences.get(key,0);ords.append(value);occurrences[key]=value+1
    ordinal=torch.tensor(ords,dtype=torch.long)[rec]
    addr=torch.cat((cells.long()[rec],ordinal[:,None],slot[:,None]),-1)
    lo=addr.amin(0);delta=addr-lo;span=delta.amax(0)
    if not (all(int(span[i])<2**bits for i,bits in enumerate(ADDRESS_BITS170))):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    radix=(span+1).tolist()
    if not (math.prod(radix)<2**62):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    strides=torch.tensor([math.prod(radix[i+1:]) for i in range(len(radix))],dtype=torch.long)
    keys,order=(delta*strides).sum(-1).sort()
    if not (len(torch.unique(keys))==n):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    return dict(addr=addr,delta=delta,span=span,strides=strides,keys=keys,order=order,offsets=offsets,n=n)

def lookup170(delta,field_ok,chart):
    valid=field_ok&((delta>=0)&(delta<=chart['span'])).all(-1)
    keys=(delta*chart['strides']).sum(-1)
    pos=torch.searchsorted(chart['keys'],keys.contiguous())
    safe=pos.clamp_max(len(chart['keys'])-1)
    valid&=(pos<len(chart['keys']))&(chart['keys'][safe]==keys)
    return torch.where(valid,chart['order'][safe],torch.full_like(safe,-1))

def encode_packet170(cells,counts,canonical_faces,base):
    # Native encoder consumes source connectivity. Canonical face rows retain
    # winding and duplicate multiplicity. No raw indices pass to decoder.
    chart=chart170(cells,counts)
    events,repeat=torch.unique_consecutive(canonical_faces,dim=0,return_counts=True)
    owner=torch.bincount(events[:,0],minlength=chart['n'])
    packet=dict(record_count=encode_field170(counts,COUNT_BITS170,base),
        owner_count=encode_field170(owner,OWNER_BITS170,base),
        v=encode_address170(chart['delta'][events[:,1]],base),
        w=encode_address170(chart['delta'][events[:,2]],base),
        multiplicity=encode_field170(repeat,REPEAT_BITS170,base))
    return {k:quant8_170(v) for k,v in packet.items()},chart,events,repeat

def decode_packet170(packet,cells,slot_cap,base):
    # No source target, source geometry, teacher offsets, owner or face inputs.
    def hold(reason,**kw):return dict(status='HOLD_'+reason,**kw)
    rc,valid=decode_field170(packet['record_count'],COUNT_BITS170,base)
    if rc.shape!=(len(cells),) or not bool((valid&(rc>0)&(rc<=slot_cap)).all()):return hold('RECORD_COUNT_RANGE',record_count=rc)
    n=int(rc.sum())
    if not 0<n<=MAX_VERTICES170:return hold('VERTEX_BUDGET',record_count=rc)
    if len(packet['owner_count'])!=n:return hold('OWNER_LAYOUT_LENGTH',record_count=rc)
    oc,valid=decode_field170(packet['owner_count'],OWNER_BITS170,base)
    if not bool(valid.all()):return hold('OWNER_COUNT_RANGE',record_count=rc,owner_count=oc)
    ne=int(oc.sum())
    if ne<1 or ne>MAX_EVENTS170 or any(len(packet[k])!=ne for k in ('v','w','multiplicity')):
        return hold('EVENT_LAYOUT_LENGTH',record_count=rc,owner_count=oc)
    try:chart=chart170(cells,rc)
    except ValueError:return hold('CHART_BUDGET',record_count=rc,owner_count=oc)
    u=torch.repeat_interleave(torch.arange(n),oc)
    v,vok=decode_address170(packet['v'],base);w,wok=decode_address170(packet['w'],base)
    vi=lookup170(v,vok,chart);wi=lookup170(w,wok,chart)
    mult,mok=decode_field170(packet['multiplicity'],REPEAT_BITS170,base)
    events=torch.stack((u,vi,wi),-1)
    grammar=(vi>u)&(wi>u)&(vi!=wi)&mok&(mult>0)
    state=dict(record_count=rc,owner_count=oc,events=events,multiplicity=mult,
        valid_event_rows=grammar,invalid_address_rows=int(((vi<0)|(wi<0)).sum()))
    if not bool(grammar.all()):return hold('EVENT_GRAMMAR',**state)
    if int(mult.sum())>MAX_FACES170:return hold('FACE_BUDGET',**state)
    # Strict ordered unique events (not silently sorted or repaired).
    key=(u*n+vi)*n+wi
    if len(key)>1 and not bool((key[1:]>key[:-1]).all()):return hold('EVENT_ORDER_OR_DUPLICATE',**state)
    faces=torch.repeat_interleave(events,mult,dim=0)
    return dict(status='DECODED_STRUCTURAL_PACKET',faces=faces,**state)

def pack172(p):
    """Lossless actual binary storage. Digest is integrity, not learned correction."""
    if not (set(p)==set(FIELDS172)):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
    result={}
    for k in FIELDS172:
        x=p[k].cpu();n,d=x.shape
        if not (0<n<=MAXROWS172[k] and d==WIDTH172[k] and bool(((x==1)|(x==-1)).all())):raise ValueError("NATIVE_STRUCTURE_PACKET_DOMAIN")
        raw=np.packbits((x>0).numpy().reshape(-1),bitorder='little').tobytes()
        result[k]=dict(rows=n,width=d,raw=raw,sha256=hashlib.sha256(raw).hexdigest())
    return result

def unpack172(wire):
    if type(wire) is not dict or set(wire)!=set(FIELDS172):raise ValueError('V172_WIRE_FIELDS')
    p={}
    for k in FIELDS172:
        r=wire[k]
        if type(r) is not dict or set(r)!={'rows','width','raw','sha256'}:
            raise ValueError('V172_WIRE_LANE_FIELDS')
        n,d,raw=r['rows'],r['width'],r['raw']
        if type(n) is not int or not 0<n<=MAXROWS172[k] or d!=WIDTH172[k]:raise ValueError('V172_WIRE_SHAPE')
        if type(raw) is not bytes or len(raw)!=(n*d+7)//8 or hashlib.sha256(raw).hexdigest()!=r['sha256']:
            raise ValueError('V172_WIRE_INTEGRITY')
        all_bits=np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder='little')
        if bool(all_bits[n*d:].any()):raise ValueError('V172_WIRE_NONZERO_PADDING')
        bits=all_bits[:n*d].reshape(n,d)
        p[k]=torch.from_numpy(bits.copy()).float()*2-1
    return p


def encode_native_structure_v181(cells,counts,faces):
    """Encoder-only exact source-derived addresses; no raw source IDs on wire."""
    cells,counts,faces=(t.detach().cpu() for t in (cells,counts,faces))
    if (any(t.dtype!=torch.long for t in (cells,counts,faces)) or
            counts.ndim!=1 or not len(counts) or not bool((counts>0).all()) or
            int(counts.sum())>MAX_VERTICES170 or not 0<len(faces)<=MAX_FACES170):
        raise ValueError("NATIVE_STRUCTURE_SOURCE_DOMAIN")
    faces=canonical_oriented_record_faces_v1(faces,int(counts.sum()))
    packet,*_=encode_packet170(cells,counts,faces,2)
    wire=pack172(packet)
    decoded=decode_native_structure_v181(wire,cells,slot_cap=63)
    if not (torch.equal(decoded["faces"],faces) and torch.equal(decoded["record_count"],counts)):
        raise ValueError("NATIVE_STRUCTURE_ENCODER_ROUNDTRIP")
    return wire

def decode_native_structure_v181(wire,cells,*,slot_cap):
    """Fail closed, never repair count/face/owner predictions."""
    cells=cells.detach().cpu()
    if (cells.dtype!=torch.long or cells.ndim!=2 or cells.shape[-1]!=3
            or not 0<len(cells)<=MAX_VERTICES170 or
            type(slot_cap) is not int or not 1<=slot_cap<=63
            or bool((cells.abs()>=2**53).any())):
        raise ValueError("NATIVE_STRUCTURE_CELL_DOMAIN")
    d=decode_packet170(unpack172(wire),cells,slot_cap,2)
    if d["status"]!="DECODED_STRUCTURAL_PACKET":
        raise ValueError("NATIVE_STRUCTURE_"+d["status"])
    return d
