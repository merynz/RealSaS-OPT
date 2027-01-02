"""Source-free sparse local-chart shape packet for MARS research.

Every (64^3 cell, local slot) is an occurrence, not a global voxel.
Links define sheet connectivity; no source chart identities or welding.
Packet validity is not a claim about learned chart correctness.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

FIELDS=("node_cell","local_slot","features","links26","dtype")
DTYPES={"torch.float16","torch.bfloat16","torch.float32"}

def _require(ok,reason):
    if not ok:raise ValueError("MARS_CHART_Z_"+reason)

def _freeze(a):
    return np.frombuffer(a.tobytes(order="C"),dtype=a.dtype).reshape(a.shape)

@dataclass(frozen=True)
class MarsChartComponentV1:
    rows:np.ndarray
    coords:np.ndarray
    features:np.ndarray

@dataclass(frozen=True)
class MarsChartPacketV1:
    cell:np.ndarray
    slot:np.ndarray
    features:np.ndarray
    links:np.ndarray
    dtype:str
    labels:np.ndarray

    def components(self):
        """Canonical order insensitive to serialized row permutation."""
        key=self.cell.astype(np.int64)*32768+self.slot.astype(np.int64)
        for k in range(int(self.labels.max())+1):
            rows=np.flatnonzero(self.labels==k)
            rows=rows[np.argsort(key[rows],kind="stable")]
            c=self.cell[rows]
            coords=np.stack((np.zeros_like(c),c//4096,c//64%64,c%64),axis=1)
            yield MarsChartComponentV1(_freeze(rows),_freeze(coords),_freeze(self.features[rows]))

def validate_mars_chart_packet_v1(packet,*,max_rows,max_links,max_components):
    _require(all(type(v)is int and v>0 for v in (max_rows,max_links,max_components)),"LIMITS")
    _require(type(packet)is dict and set(packet)==set(FIELDS),"FIELDS")
    c,s,z,e,dt=(packet[k]for k in FIELDS)
    _require(all(isinstance(x,np.ndarray)for x in (c,s,z,e,dt)),"ARRAYS")
    _require(c.dtype==np.int32 and c.ndim==1 and 0<len(c)<=max_rows and
             np.all((c>=0)&(c<64**3)),"CELL")
    n=len(c)
    _require(s.dtype==np.int16 and s.shape==(n,) and np.all(s>=0),"SLOT")
    key=c.astype(np.int64)*32768+s.astype(np.int64)
    _require(len(np.unique(key))==n,"DUPLICATE_OCCURRENCE")
    _require(z.dtype==np.float32 and z.shape==(n,32) and np.isfinite(z).all(),"FEATURES")
    _require(dt.ndim==0 and dt.dtype.kind=="U" and str(dt) in DTYPES,"DTYPE")
    _require(e.dtype==np.int32 and e.ndim==2 and e.shape[1]==2 and len(e)<=max_links and
             np.all((e>=0)&(e<n)),"LINK_RANGE")
    # Local links only; every undirected edge occurs once. Disallow same-cell links.
    xyz=np.stack((c//4096,c//64%64,c%64),axis=1)
    if len(e):
        _require(np.all(np.abs(xyz[e[:,0]]-xyz[e[:,1]]).max(1)==1),"LINK_LOCALITY")
        ab=np.sort(e.astype(np.int64),axis=1)
        _require(len(np.unique(ab,axis=0))==len(e),"DUPLICATE_LINK")
    mat=coo_matrix((np.ones(len(e),np.uint8),(e[:,0],e[:,1])),shape=(n,n)).tocsr()
    k,labels=connected_components(mat,directed=False)
    _require(k<=max_components,"COMPONENT_LIMIT")
    # One chart cannot represent two different occurrences in the same cell.
    lc=np.stack((labels,c),axis=1)
    _require(len(np.unique(lc,axis=0))==n,"COMPONENT_CELL_COLLISION")
    # Stable chart order from smallest occurrence key, not source chart ID.
    first=np.full(k,np.iinfo(np.int64).max,np.int64)
    np.minimum.at(first,labels,key)
    rank=np.empty(k,np.int32);rank[np.argsort(first)]=np.arange(k,dtype=np.int32)
    labels=rank[labels]
    return MarsChartPacketV1(*map(_freeze,(c,s,z,e)),str(dt),_freeze(labels))

def read_mars_chart_packet_v1(data,*,expected_sha256,max_rows,max_links,max_components):
    from .mars_source_core_v1 import _npz,MAX_PACKET_BYTES
    _require(type(data)is bytes and 0<len(data)<=MAX_PACKET_BYTES and
             isinstance(expected_sha256,str) and sha256(data).hexdigest()==expected_sha256,"PIN")
    return validate_mars_chart_packet_v1(_npz(data,FIELDS),max_rows=max_rows,
            max_links=max_links,max_components=max_components)

def decode_mars_chart_components_v1(packet, decode_component,*,max_vertices,max_faces):
    """Call a separately pinned/configured shape decoder for each component.

    Callback accepts (coords,features,dtype) and returns numpy vertices/faces.
    Coordinates are common frame; no global weld or cross-chart face creation.
    Resource caps are checked on accumulated realized output.
    """
    _require(type(packet)is MarsChartPacketV1 and callable(decode_component),"DECODE_POLICY")
    _require(type(max_vertices)is int and max_vertices>0 and type(max_faces)is int and max_faces>0,"DECODE_LIMIT")
    vv=[];ff=[];cc=[];nv=nf=0
    for i,component in enumerate(packet.components()):
        v,f=decode_component(component.coords,component.features,packet.dtype)
        _require(isinstance(v,np.ndarray) and v.dtype==np.float32 and v.ndim==2 and
                 v.shape[1]==3 and len(v)>0 and np.isfinite(v).all(),"VERTICES")
        _require(isinstance(f,np.ndarray) and f.dtype.kind in "iu" and f.ndim==2 and
                 f.shape[1]==3 and len(f)>0 and np.all((f>=0)&(f<len(v))),"FACES")
        _require(nv+len(v)<=max_vertices and nf+len(f)<=max_faces,"REALIZATION_LIMIT")
        vv.append(v);ff.append(f.astype(np.int64)+nv);cc.append(np.full(len(v),i,np.int32))
        nv+=len(v);nf+=len(f)
    return dict(vertices=np.concatenate(vv),faces=np.concatenate(ff),vertex_component=np.concatenate(cc))
