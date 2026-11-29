from __future__ import annotations

"""Explicitly loaded internal CPU kernel; caller must trust the shared library.

No implicit discovery, compilation or dynamic loading from product data.
Numerical parity is tolerance-based, not a bitwise portability promise.
"""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from .types import QualificationError

_D=ct.POINTER(ct.c_double)
_I=ct.POINTER(ct.c_int64)


@dataclass(frozen=True,eq=False)
class NativeDistanceRowsV1:
    addresses: np.ndarray
    coefficients: np.ndarray


@dataclass(frozen=True,eq=False)
class NativeSnapshotTopologyV1:
    vertex_ids: tuple[str,...]
    faces: np.ndarray
    edges: np.ndarray
    offsets: np.ndarray
    neighbors: np.ndarray


class NativeDistanceKernelV1:
    def __init__(self,library_path,*,expected_sha256,enable_area=False,enable_particles=False,enable_edge_contact=False,enable_triangle_contact=False,enable_snapshot_bvh=False):
        if type(enable_snapshot_bvh) is not bool:
            raise QualificationError("XPBD_NATIVE_BVH_POLICY_DOMAIN")
        if type(enable_triangle_contact) is not bool:
            raise QualificationError("XPBD_NATIVE_TRIANGLE_CONTACT_POLICY_DOMAIN")
        if type(enable_edge_contact) is not bool:
            raise QualificationError("XPBD_NATIVE_EDGE_CONTACT_POLICY_DOMAIN")
        if type(enable_particles) is not bool:
            raise QualificationError("XPBD_NATIVE_PARTICLE_POLICY_DOMAIN")
        if type(enable_area) is not bool:
            raise QualificationError("XPBD_NATIVE_AREA_POLICY_DOMAIN")
        path=Path(library_path).resolve(strict=True)
        if (not path.is_file() or not 1<=path.stat().st_size<=32*1024*1024
            or type(expected_sha256) is not str or sha256(path.read_bytes()).hexdigest()!=expected_sha256):
            raise QualificationError("XPBD_NATIVE_DISTANCE_LIBRARY_HASH_DRIFT")
        self.library_sha256=expected_sha256
        self._lib=ct.CDLL(str(path))
        self._lib.rss_xpbd_distance_abi_v1.argtypes=[]
        self._lib.rss_xpbd_distance_abi_v1.restype=ct.c_uint32
        if self._lib.rss_xpbd_distance_abi_v1()!=1:
            raise QualificationError("XPBD_NATIVE_DISTANCE_ABI_DRIFT")
        self._sweep=self._lib.rss_xpbd_distance_sweep_v1
        self._sweep.argtypes=[_D,ct.c_size_t,_I,_D,_D,ct.c_size_t]
        self._sweep.restype=ct.c_int
        self._area=None
        if enable_area:
            try:self._area=self._lib.rss_xpbd_area_sweep_v1
            except AttributeError as exc:
                raise QualificationError("XPBD_NATIVE_AREA_ABI_DRIFT") from exc
            self._area.argtypes=self._sweep.argtypes
            self._area.restype=ct.c_int

        self._particles=None
        if enable_particles:
            try:self._particles=self._lib.rss_xpbd_particle_phase_v1
            except AttributeError as exc:
                raise QualificationError("XPBD_NATIVE_PARTICLE_ABI_DRIFT") from exc
            self._particles.argtypes=[ct.c_int,_D,ct.c_size_t,_I,ct.c_size_t,
                _D,_D,_D,_D,_D,_D,_D,ct.c_double,ct.c_double,ct.c_double]
            self._particles.restype=ct.c_int

        self._closest_edges=None
        if enable_edge_contact:
            try:self._closest_edges=self._lib.rss_xpbd_closest_edges_v1
            except AttributeError as exc:
                raise QualificationError("XPBD_NATIVE_EDGE_CONTACT_ABI_DRIFT") from exc
            self._closest_edges.argtypes=[_D,_D]
            self._closest_edges.restype=ct.c_int

        self._closest_triangle=None
        if enable_triangle_contact:
            try:self._closest_triangle=self._lib.rss_xpbd_closest_triangle_v1
            except AttributeError as exc:
                raise QualificationError("XPBD_NATIVE_TRIANGLE_CONTACT_ABI_DRIFT") from exc
            self._closest_triangle.argtypes=[_D,_D]
            self._closest_triangle.restype=ct.c_int

        self._snapshot_bvh=None
        if enable_snapshot_bvh:
            try:self._snapshot_bvh=self._lib.rss_xpbd_snapshot_bvh_v1
            except AttributeError as exc:
                raise QualificationError("XPBD_NATIVE_BVH_ABI_DRIFT") from exc
            size=ct.c_size_t
            self._snapshot_bvh.argtypes=[_D,size,_I,size,_I,size,_I,_I,size,ct.c_double,
                _I,size,ct.POINTER(size),ct.POINTER(size)]
            self._snapshot_bvh.restype=ct.c_int

    @property
    def snapshot_bvh_enabled(self):
        return self._snapshot_bvh is not None

    @staticmethod
    def prepare_snapshot_topology(vertex_ids,topology):
        ids=tuple(sorted(vertex_ids))
        if not 1<=len(ids)<=65536 or len(set(ids))!=len(ids):
            raise QualificationError("XPBD_NATIVE_BVH_VERTEX_DOMAIN")
        address={j:i for i,j in enumerate(ids)}
        if len(topology.faces)>262144 or len(topology.edges)>262144:
            raise QualificationError("XPBD_NATIVE_BVH_TOPOLOGY_RESOURCE_BOUND")
        def immutable(v,shape):
            a=np.asarray(v,dtype=np.int64).reshape(shape)
            return np.frombuffer(a.tobytes(),dtype=np.int64).reshape(shape)
        try:
            faces=immutable([[address[j] for j in f] for f in topology.faces],(-1,3))
            edges=immutable([[address[j] for j in e] for e in topology.edges],(-1,2))
            neighbors=[];offsets=[0]
            for j in ids:
                neighbors.extend(sorted(address[k] for k in topology.one_ring.get(j,())))
                if len(neighbors)>2000000:
                    raise QualificationError("XPBD_NATIVE_BVH_TOPOLOGY_RESOURCE_BOUND")
                offsets.append(len(neighbors))
        except KeyError as exc:
            raise QualificationError("XPBD_NATIVE_BVH_TOPOLOGY_DOMAIN") from exc
        return NativeSnapshotTopologyV1(ids,faces,edges,immutable(offsets,(-1,)),immutable(neighbors,(-1,)))

    def snapshot_pairs(self,positions,rows,*,thickness,max_pairs):
        if self._snapshot_bvh is None:
            raise QualificationError("XPBD_NATIVE_BVH_NOT_ENABLED")
        if (type(rows) is not NativeSnapshotTopologyV1 or set(positions)!=set(rows.vertex_ids)
            or type(max_pairs) is not int or not 1<=max_pairs<=32768
            or type(thickness) not in (float,int) or not np.isfinite(thickness) or thickness<=0.):
            raise QualificationError("XPBD_NATIVE_BVH_BUFFER_DOMAIN")
        xyz=np.asarray([positions[j] for j in rows.vertex_ids],dtype=np.float64,order="C")
        n=len(rows.vertex_ids)
        def valid(a,shape):
            return type(a) is np.ndarray and a.dtype==np.int64 and a.shape==shape and a.flags.c_contiguous and a.flags.aligned
        if (xyz.shape!=(n,3) or not valid(rows.faces,(len(rows.faces),3))
            or not valid(rows.edges,(len(rows.edges),2)) or not valid(rows.offsets,(n+1,))
            or not valid(rows.neighbors,(len(rows.neighbors),))):
            raise QualificationError("XPBD_NATIVE_BVH_BUFFER_DOMAIN")
        output=np.empty((max_pairs,3),dtype=np.int64);count=ct.c_size_t();visits=ct.c_size_t()
        ptr=lambda a:a.ctypes.data_as(_I)
        status=self._snapshot_bvh(xyz.ctypes.data_as(_D),n,ptr(rows.faces),len(rows.faces),
            ptr(rows.edges),len(rows.edges),ptr(rows.offsets),ptr(rows.neighbors),len(rows.neighbors),
            thickness,ptr(output),max_pairs,ct.byref(count),ct.byref(visits))
        if status:
            raise QualificationError({1:"XPBD_NATIVE_BVH_BUFFER_DOMAIN",
                2:"XPBD_SELF_CONTACT_CANDIDATE_RESOURCE_BOUND",
                3:"XPBD_NATIVE_BVH_WORK_RESOURCE_BOUND",4:"XPBD_NATIVE_BVH_INTERNAL_FAILURE",
                5:"XPBD_SELF_CONTACT_DEGENERATE_MOVING_FACE"}.get(status,"XPBD_NATIVE_BVH_UNKNOWN_STATUS"))
        if count.value>max_pairs or visits.value>8000000:
            raise QualificationError("XPBD_NATIVE_BVH_OUTPUT_DOMAIN")
        vt=[];ee=[]
        for kind,a,b in output[:count.value]:
            if kind==0 and 0<=a<n and 0<=b<len(rows.faces):vt.append((rows.vertex_ids[a],int(b)))
            elif kind==1 and 0<=a<b<len(rows.edges):ee.append((int(a),int(b)))
            else:raise QualificationError("XPBD_NATIVE_BVH_OUTPUT_DOMAIN")
        if len(set(vt))!=len(vt) or len(set(ee))!=len(ee):
            raise QualificationError("XPBD_NATIVE_BVH_DUPLICATE_PAIR")
        return sorted(vt),sorted(ee),visits.value

    @property
    def triangle_contact_enabled(self):
        return self._closest_triangle is not None

    def closest_triangle(self,p,a,b,c):
        if self._closest_triangle is None:
            raise QualificationError("XPBD_NATIVE_TRIANGLE_CONTACT_NOT_ENABLED")
        points=np.asarray((p,a,b,c),dtype=np.float64,order="C")
        if points.shape!=(4,3):
            raise QualificationError("XPBD_NATIVE_TRIANGLE_CONTACT_BUFFER_DOMAIN")
        result=np.empty(6,dtype=np.float64)
        status=self._closest_triangle(points.ctypes.data_as(_D),result.ctypes.data_as(_D))
        if status:
            raise QualificationError({1:"XPBD_NATIVE_TRIANGLE_CONTACT_BUFFER_DOMAIN",
                2:"XPBD_SELF_CONTACT_DEGENERATE_MOVING_FACE",
                3:"XPBD_SELF_CONTACT_BARYCENTRIC_DEGENERATE",
                4:"XPBD_SELF_CONTACT_NONFINITE"}.get(status,"XPBD_NATIVE_TRIANGLE_CONTACT_UNKNOWN_STATUS"))
        if (not np.isfinite(result).all() or np.min(result[3:])< -1e-12
            or abs(float(result[3:].sum())-1.)>1e-12):
            raise QualificationError("XPBD_NATIVE_TRIANGLE_CONTACT_OUTPUT_DOMAIN")
        return result[:3].copy(),tuple(map(float,result[3:]))

    @property
    def edge_contact_enabled(self):
        return self._closest_edges is not None

    def closest_edges(self,a,b,c,d):
        if self._closest_edges is None:
            raise QualificationError("XPBD_NATIVE_EDGE_CONTACT_NOT_ENABLED")
        points=np.asarray((a,b,c,d),dtype=np.float64,order="C")
        if points.shape!=(4,3):
            raise QualificationError("XPBD_NATIVE_EDGE_CONTACT_BUFFER_DOMAIN")
        result=np.empty(8,dtype=np.float64)
        status=self._closest_edges(points.ctypes.data_as(_D),result.ctypes.data_as(_D))
        if status:
            raise QualificationError({1:"XPBD_NATIVE_EDGE_CONTACT_BUFFER_DOMAIN",
                2:"XPBD_SELF_CONTACT_COLLAPSED_EDGE",4:"XPBD_SELF_CONTACT_NONFINITE"}.get(status,
                "XPBD_NATIVE_EDGE_CONTACT_UNKNOWN_STATUS"))
        return result[:3].copy(),result[3:6].copy(),float(result[6]),float(result[7])

    @property
    def particles_enabled(self):
        return self._particles is not None

    def particle_phase(self,phase,positions,indices,before,velocity,primary,lambdas,mass,denominator,gravity,*,h,damping,alpha):
        if self._particles is None:
            raise QualificationError("XPBD_NATIVE_PARTICLE_NOT_ENABLED")
        def compatible(v,dtype,shape,write=False):
            return (type(v) is np.ndarray and v.dtype==dtype and v.shape==shape
                    and v.flags.c_contiguous and v.flags.aligned and (not write or v.flags.writeable))
        if (type(phase) is not int or phase not in (0,1,2)
            or type(positions) is not np.ndarray or positions.ndim!=2
            or type(indices) is not np.ndarray or indices.ndim!=1):
            raise QualificationError("XPBD_NATIVE_PARTICLE_BUFFER_DOMAIN")
        n=len(positions);m=len(indices)
        arrays=(positions,indices,before,velocity,primary,lambdas,mass,denominator,gravity)
        if (not compatible(positions,np.float64,(n,3),True)
            or not compatible(indices,np.int64,(m,))
            or not all(compatible(v,np.float64,(m,3),write) for v,write in
                ((before,True),(velocity,True),(primary,False),(lambdas,True)))
            or not compatible(mass,np.float64,(m,1))
            or not compatible(denominator,np.float64,(m,1))
            or not compatible(gravity,np.float64,(3,))
            or any(np.shares_memory(x,y) for i,x in enumerate(arrays) for y in arrays[i+1:])):
            raise QualificationError("XPBD_NATIVE_PARTICLE_BUFFER_DOMAIN")
        ptr=lambda v:v.ctypes.data_as(_D)
        result=self._particles(phase,ptr(positions),n,indices.ctypes.data_as(_I),m,
            ptr(before),ptr(velocity),ptr(primary),ptr(lambdas),ptr(mass),ptr(denominator),
            ptr(gravity),h,damping,alpha)
        if result:
            raise QualificationError("XPBD_NATIVE_PARTICLE_"+("BUFFER_DOMAIN" if result==1 else "NONFINITE_STEP"))

    @property
    def area_enabled(self):
        return self._area is not None

    @staticmethod
    def prepare_rows(edges,coefficients):
        if len(edges)!=len(coefficients):
            raise QualificationError("XPBD_NATIVE_DISTANCE_ROW_DRIFT")
        a=np.asarray([(a,b) for a,b,_ in edges],dtype=np.int64).reshape(-1,2)
        c=np.asarray([(rest,*row) for (_,_,rest),row in zip(edges,coefficients)],
                     dtype=np.float64).reshape(-1,5)
        return NativeDistanceRowsV1(
            np.frombuffer(a.tobytes(),dtype=np.int64).reshape(-1,2),
            np.frombuffer(c.tobytes(),dtype=np.float64).reshape(-1,5))

    @staticmethod
    def prepare_area_rows(faces,rest_areas,mass,alpha):
        if len(faces)!=len(rest_areas):
            raise QualificationError("XPBD_NATIVE_AREA_ROW_DRIFT")
        a=np.asarray(faces,dtype=np.int64).reshape(-1,3)
        c=np.asarray([(rest,*(mass[j] for j in f),alpha)
            for f,rest in zip(faces,rest_areas)],dtype=np.float64).reshape(-1,5)
        return NativeDistanceRowsV1(
            np.frombuffer(a.tobytes(),dtype=np.int64).reshape(-1,3),
            np.frombuffer(c.tobytes(),dtype=np.float64).reshape(-1,5))

    def sweep(self,positions,lambdas,rows):
        self._run(positions,lambdas,rows,self._sweep,2,"DISTANCE")

    def area_sweep(self,positions,lambdas,rows):
        if self._area is None:
            raise QualificationError("XPBD_NATIVE_AREA_NOT_ENABLED")
        self._run(positions,lambdas,rows,self._area,3,"AREA")

    def _run(self,positions,lambdas,rows,operator,width,kind):
        def compatible(v,dtype,shape,write=False):
            return (type(v) is np.ndarray and v.dtype==dtype and v.shape==shape
                    and v.flags.c_contiguous and v.flags.aligned and (not write or v.flags.writeable))
        if type(rows) is not NativeDistanceRowsV1 or type(positions) is not np.ndarray or positions.ndim!=2:
            raise QualificationError("XPBD_NATIVE_"+kind+"_BUFFER_DOMAIN")
        n=len(positions);m=len(rows.addresses)
        if (not compatible(positions,np.float64,(n,3),True)
            or not compatible(lambdas,np.float64,(m,),True)
            or not compatible(rows.addresses,np.int64,(m,width))
            or not compatible(rows.coefficients,np.float64,(m,5))
            or np.shares_memory(positions,lambdas)
            or any(np.shares_memory(x,y) for x in (positions,lambdas)
                   for y in (rows.addresses,rows.coefficients))):
            raise QualificationError("XPBD_NATIVE_"+kind+"_BUFFER_DOMAIN")
        result=operator(positions.ctypes.data_as(_D),n,rows.addresses.ctypes.data_as(_I),
            rows.coefficients.ctypes.data_as(_D),lambdas.ctypes.data_as(_D),m)
        if result:
            code={1:"BUFFER_DOMAIN",2:kind+"_COLLAPSED",3:"FIXED_CONSTRAINT_CONFLICT",
                  4:"NONFINITE_STEP"}.get(result,"UNKNOWN_STATUS")
            raise QualificationError("XPBD_NATIVE_"+kind+"_"+code)
