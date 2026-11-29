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


class NativeDistanceKernelV1:
    def __init__(self,library_path,*,expected_sha256,enable_area=False):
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
            raise QualificationError("XPBD_NATIVE_"+kind+"_"+code if result!=2 else "XPBD_NATIVE_"+code)
