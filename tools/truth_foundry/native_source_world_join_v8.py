"""Join independent scene-graph and actual importer evidence, without admission."""
from __future__ import annotations
import numpy as np
from .native_source_world_probe_v8 import need, compare_worlds, transport_world
from .native_source_address_v8 import audit_rows


def _lbs(a, world):
    m=world[a['palette_node_ids']]@a['inverse_bind']; x=a['bind_vertices']
    rows=np.repeat(np.arange(len(x)),np.diff(a['indptr'])); y=np.zeros_like(x,dtype=np.float64)
    for lo in range(0,len(rows),16384):
        r=rows[lo:lo+16384]; j=a['columns'][lo:lo+16384]; w=a['weights'][lo:lo+16384,None]
        np.add.at(y,r,(np.einsum('nij,nj->ni',m[j,:3,:3],x[r])+m[j,:3,3])*w)
    return y


def audit_default_world_surface_v8(a, measured, blender, address_report, address):
    """Default state only. FP64 raw forest, separate FP32 Blender forest and mesh.

    Byte/worker/snapshot pin checks belong to the existing source owner wrapper.
    This calculation is not an external review or importer bone-frame join.
    """
    n=len(a['default_world_raw']); p=a['parent_ids']
    d=a.get('gauge_node_unit_scales',np.ones(n))
    raw_local=a.get('original_source_local',a['source_local'])
    raw_world=a.get('original_default_world_raw',a['default_world_raw'])
    f64,raw=compare_worlds(measured_ids=measured['node_ids'],measured_parents=measured['parent_ids'],
        measured_world=measured['world'],expected_parents=p,expected_world=raw_world,tolerance=1e-8)
    order=np.argsort(measured['node_ids']); loc=np.asarray(measured['local'])[order]
    need(loc.shape==raw_local.shape and np.isfinite(loc).all() and np.max(abs(loc-raw_local))<=1e-8,'DEFAULT_LOCAL_HOLD')
    w=transport_world(raw,d)
    need(f64['within_tolerance'] and np.max(abs(w-a['default_world_raw']))<=1e-8,'FP64_DEFAULT_HOLD')
    b,br=compare_worlds(measured_ids=blender['node_ids'],measured_parents=blender['parent_ids'],
        measured_world=blender['world'],expected_parents=p,expected_world=raw,tolerance=2e-5)
    bw=transport_world(br,d); be=float(np.max(abs(bw-w)))
    bl=np.asarray(blender['local'])[np.argsort(blender['node_ids'])]
    need(bl.shape==loc.shape and np.isfinite(bl).all() and np.max(abs(bl-loc))<=2e-5,'BLENDER_LOCAL_HOLD')
    need(b['within_tolerance'] and be<=2e-5,'BLENDER_WORLD_HOLD')
    need(address_report.get('tagged') is True and address_report.get('teacher_admission') is False,'ADDRESS_REPORT_DOMAIN')
    objects=address_report['objects']; keys=[o['key'] for o in objects]
    need(bool(keys) and len(set(keys))==len(keys),'ADDRESS_OBJECT_DOMAIN')
    rows,faces,xyz=[],[],[]; off=0
    for o in objects:
        k=o['key']; x=np.asarray(address[k+'_xyz']); f=np.asarray(address[k+'_faces']); r=np.asarray(address[k+'_rows'])
        need(x.shape==(o['vertices'],3) and f.shape==(o['faces'],3) and r.shape==(len(x),)
            and f.dtype.kind in 'iu' and np.all((f>=0)&(f<len(x))),'ADDRESS_OBJECT_ARRAY_DOMAIN')
        rows.append(r); faces.append(f.astype(np.int64)+off); xyz.append(x); off+=len(x)
    # Blender (x,-z,y) -> raw glTF (x,y,z), explicit fixed adapter basis.
    y=np.concatenate(xyz)[:,[0,2,1]]*[1,1,-1]
    r,f=np.concatenate(rows),np.concatenate(faces)
    surface,ordered=audit_rows(r,f,y,a['faces'],_lbs(a,w))
    blender_lbs=float(np.max(np.linalg.norm(_lbs(a,bw)-ordered,axis=1)))
    need(surface['evaluated_xyz_within_tolerance'] and blender_lbs<=2e-5,'SURFACE_REPLAY_HOLD')
    return dict(fp64=f64,blender=b,blender_gauge_world_max_abs=be,blender_lbs_max_l2=blender_lbs,
        surface=surface,importer_bone_frame_join_qualified=False,teacher_admission=False),w,ordered
