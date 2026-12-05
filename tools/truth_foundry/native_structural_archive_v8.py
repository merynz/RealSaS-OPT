"""Read-only migration of the historical structural packet, never admission.

Historical vertices are bbox/display-normalized reference candidates. They
are NOT source bind vertices or the V8 anatomical reference. CSR columns are
native palette indices, while AXIS events are in a distinct node order.
Native face IDs are not local triangle row indices.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import io
import numpy as np

SCHEMA="BUSTED.NativeStructuralArchiveReplay.v8"
GEOMETRY=frozenset(("vertices","faces","native_vertex_rows","native_face_ids",
    "face_layer_ids","face_component_ids","sample_face_ids","sample_barycentric",
    "sample_xyz","slr_numeric_known","sample_local_face_rows"))
MECHANICS=frozenset(("axis_native_nodes","parent_joint_index","joint_xyz",
    "joint_rotation_candidate","joint_rotation_numeric_valid","indptr","columns",
    "weights","support","native_palette_nodes","native_sample_skin_numeric_known",
    "sample_full_corner_support"))


def _sha(s):
    return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def _need(ok,reason):
    if not ok: raise ValueError("FACTORY_STRUCTURAL_ARCHIVE_"+reason)


def _int(x,shape):
    return x.shape==shape and x.dtype.kind in "iu"


def _float(x,shape):
    return x.shape==shape and x.dtype.kind=="f" and np.isfinite(x).all()


def _mask(x,shape):
    return x.shape==shape and x.dtype==np.bool_


def replay_structural_packet_v8(a):
    """Pure array court, no dense V*J allocation, no writer authority."""
    keys=set(a)
    _need(keys in (GEOMETRY,GEOMETRY|MECHANICS),"FIELDS")
    v,f=a["vertices"],a["faces"];n,m=len(v),len(f)
    _need(n>=3 and m>=1 and _float(v,(n,3)) and _int(f,(m,3))
        and np.all((f>=0)&(f<n)) and np.all(f[:,0]!=f[:,1])
        and np.all(f[:,1]!=f[:,2]) and np.all(f[:,0]!=f[:,2]),"GEOMETRY")
    vr,fi=a["native_vertex_rows"],a["native_face_ids"]
    _need(_int(vr,(n,)) and _int(fi,(m,)) and np.all(vr>=0) and np.all(fi>=0)
        and len(np.unique(vr))==n and len(np.unique(fi))==m,"NATIVE_ADDRESS")
    layers,components=a["face_layer_ids"],a["face_component_ids"]
    _need(_int(layers,(m,)) and np.all(layers>=-1) and _int(components,(m,))
        and np.all(components>=0),"FACE_LABEL_DOMAIN")
    sf,b,x,lr=(a[k] for k in ("sample_face_ids","sample_barycentric","sample_xyz","sample_local_face_rows"))
    k=len(sf)
    _need(k>0 and _int(sf,(k,)) and _int(lr,(k,)) and np.all((lr>=0)&(lr<m))
        and np.array_equal(fi[lr],sf) and _float(b,(k,3)) and _float(x,(k,3))
        and np.all(b>=0) and np.allclose(b.astype(np.float64).sum(1),1,atol=1e-6,rtol=0)
        and _mask(a["slr_numeric_known"],(k,)),"SAMPLE_ADDRESS")
    tri=f[lr]
    error=float(np.max(np.abs(np.einsum("na,nad->nd",b.astype(np.float64),v[tri].astype(np.float64))-x)))
    _need(error<=1e-6,"SAMPLE_XYZ_DRIFT")
    report=dict(schema=SCHEMA,vertex_count=n,face_count=m,sample_count=k,
        sample_xyz_max_abs=error,legacy_unknown_layer_faces=int((layers<0).sum()),
        historical_coordinate_space="LEGACY_BBOX_DISPLAY_REFERENCE_NOT_V8_BIND",
        raw_source_bytes_reverified=False,source_semantics_qualified=False,
        native_bind_qualified=False,reference_pose_qualified=False,teacher_admission=False)
    if keys==GEOMETRY:
        return report,None
    pal,axis=a["native_palette_nodes"],a["axis_native_nodes"];j=len(pal)
    _need(j>0 and _int(pal,(j,)) and _int(axis,(j,)) and np.all(pal>=0)
        and len(np.unique(pal))==j and np.array_equal(np.sort(pal),np.sort(axis)),"PALETTE")
    parents=a["parent_joint_index"]
    _need(_int(parents,(j,)) and np.all((parents>=-1)&(parents<np.arange(j)))
        and _float(a["joint_xyz"],(j,3)) and _float(a["joint_rotation_candidate"],(j,6))
        and _mask(a["joint_rotation_numeric_valid"],(j,)),"RIG_DOMAIN")
    ip,c,w,sup=(a[k] for k in ("indptr","columns","weights","support"))
    _need(_int(ip,(n+1,)) and ip[0]==0 and ip[-1]==len(c)==len(w)
        and np.all(ip[1:]>=ip[:-1]) and _int(c,(len(c),))
        and np.all((c>=0)&(c<j)) and _float(w,(len(c),)) and np.all(w>0)
        and _mask(sup,(n,)) and np.array_equal(sup,ip[1:]>ip[:-1]),"CSR_DOMAIN")
    rows=np.repeat(np.arange(n,dtype=np.int64),np.diff(ip))
    _need(not np.any((rows[1:]==rows[:-1])&(c[1:]<=c[:-1])),"CSR_COLUMN_ORDER")
    mass=np.bincount(rows,weights=w.astype(np.float64),minlength=n)
    _need(np.allclose(mass[sup],1,atol=1e-5,rtol=0),"CSR_SIMPLEX")
    full=sup[tri].all(1);numeric=(sup[tri]|(b==0)).all(1)
    _need(_mask(a["sample_full_corner_support"],(k,)) and np.array_equal(a["sample_full_corner_support"],full)
        and _mask(a["native_sample_skin_numeric_known"],(k,))
        and np.array_equal(a["native_sample_skin_numeric_known"],numeric),"SAMPLE_SUPPORT_DRIFT")
    lut={int(node):i for i,node in enumerate(axis)}
    mapping=np.asarray([lut[int(node)] for node in pal],dtype=np.int64)
    report.update(joint_count=j,skin_nnz=len(w),unsupported_vertices=int((~sup).sum()),
        full_corner_support_samples=int(full.sum()),palette_axis_different_positions=int((pal!=axis).sum()),
        max_row_influences=int(np.diff(ip).max()),simplex_max_abs=float(np.max(np.abs(mass[sup]-1),initial=0)),
        dense_student_pairs=n*j)
    return report,mapping


def read_structural_packet_v8(path,*,expected_sha256,max_bytes=256*1024*1024):
    """Pin historical bytes from a trusted caller; no automatic trust in filename."""
    _need(_sha(expected_sha256) and type(max_bytes) is int and 1<=max_bytes<=512*1024*1024,"BYTE_POLICY")
    with Path(path).open("rb") as stream: raw=stream.read(max_bytes+1)
    _need(len(raw)<=max_bytes and sha256(raw).hexdigest()==expected_sha256,"BYTES_DRIFT")
    with ZipFile(io.BytesIO(raw)) as archive:
        names=[x.filename for x in archive.infolist()]
        _need(len(names)==len(set(names)) and all(x.endswith(".npy") for x in names)
            and {x[:-4] for x in names} in (GEOMETRY,GEOMETRY|MECHANICS)
            and sum(x.file_size for x in archive.infolist())<=max_bytes,"ZIP_BUDGET_OR_KEYS")
    with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
        arrays={k:archive[k] for k in archive.files}
    report,mapping=replay_structural_packet_v8(arrays)
    report["structural_packet_sha256"]=expected_sha256
    return arrays,report,mapping


def bind_source_native_teacher_candidate_v8(*,arrays,source_asset_sha256,source_key,
        bind_vertices,bind_native_vertex_rows,raw_oriented_faces,raw_native_face_ids,
        carrier_layer_ids,carrier_layer_namespace_sha256,carrier_component_ids,
        sample_mask,sequence_sha256,axis_nodes,source_review_sha256):
    """Construct existing native teacher type using independently supplied RAW bind.

    The review hash is a candidate parent, not an admission receipt. Caller
    must separately qualify raw geometry, native palette, layer namespace,
    source rights, AXIS sequence and canonical pose with the existing courts.
    Historical physical SLR labels are deliberately NOT used as witness
    carrier layers; unknown and mixed-role faces must not be relabelled.
    Raw vertex/face arrays must refer to the entire packet in the same order.
    No dtype rounding, skin fill, truncation or nearest-coordinate transfer.
    """
    import torch
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1,tensor_sha256_v1
    from models.rss_vnext.native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
    from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_mechanical_teacher_binding_v1 import verify_native_skin_palette_v1
    report,mapping=replay_structural_packet_v8(arrays)
    _need(mapping is not None and report["unsupported_vertices"]==0,"NATIVE_FULL_SKIN_HOLD")
    _need(all(_sha(x) for x in (source_asset_sha256,carrier_layer_namespace_sha256,sequence_sha256,source_review_sha256))
        and isinstance(source_key,str) and source_key,"SOURCE_REVIEW_IDENTITY")
    n,m,j=(report[k] for k in ("vertex_count","face_count","joint_count"))
    _need(_float(bind_vertices,(n,3)) and bind_vertices.dtype==arrays["weights"].dtype
        and np.array_equal(bind_native_vertex_rows,arrays["native_vertex_rows"])
        and np.array_equal(raw_native_face_ids,arrays["native_face_ids"])
        and np.array_equal(raw_oriented_faces,arrays["native_vertex_rows"][arrays["faces"]])
        and np.array_equal(axis_nodes,arrays["axis_native_nodes"]),"SOURCE_RAW_ADDRESS_DRIFT")
    _need(_int(carrier_layer_ids,(m,)) and np.all(carrier_layer_ids>=0)
        and _int(carrier_component_ids,(m,)) and np.all(carrier_component_ids>=0)
        and _mask(sample_mask,(report["sample_count"],)) and sample_mask.any()
        and np.all(~sample_mask|arrays["sample_full_corner_support"]),"SOURCE_MASK_OR_CARRIER_LAYER_HOLD")
    qualify_humanoid_skin_capacity_v1(vertex_count=n,joint_count=j)
    f=torch.from_numpy(arrays["faces"].astype(np.int64,copy=True))
    x=torch.from_numpy(bind_vertices.copy())
    witness=NativeFaceLayerSamplesV1(x,f,torch.from_numpy(carrier_layer_ids.astype(np.int64,copy=True)),
        torch.from_numpy(carrier_component_ids.astype(np.int64,copy=True)),
        torch.from_numpy(arrays["sample_local_face_rows"].astype(np.int64,copy=True)),
        torch.from_numpy(arrays["sample_barycentric"].astype(bind_vertices.dtype,copy=True)),
        source_asset_sha256,carrier_layer_namespace_sha256)
    witness.replay()
    ip=torch.from_numpy(arrays["indptr"].astype(np.int64,copy=True))
    c=torch.from_numpy(arrays["columns"].astype(np.int64,copy=True))
    w=torch.from_numpy(arrays["weights"].copy())
    rows=torch.repeat_interleave(torch.arange(n),ip[1:]-ip[:-1],output_size=len(w))
    dense=w.new_zeros(n,j)
    dense[rows,torch.from_numpy(mapping)[c]]=w
    verify_native_skin_palette_v1(source_palette=arrays["native_palette_nodes"].tolist(),
        axis_nodes=arrays["axis_native_nodes"].tolist(),indptr=ip,columns=c,weights=w,native_skin=dense)
    order_sha=digest_json(arrays["axis_native_nodes"].tolist())
    teacher=SourceNativeR3SkinFieldTeacherV1(witness,dense,source_key,sequence_sha256,order_sha,
        torch.from_numpy(sample_mask.copy()))
    identity=dict(schema="BUSTED.NativeStructuralTeacherCandidate.v8",source_asset_sha256=source_asset_sha256,
        source_key=source_key,source_review_sha256=source_review_sha256,teacher_candidate_sha256=teacher.receipt_sha256(),
        structural_arrays={k:tensor_sha256_v1(torch.from_numpy(np.ascontiguousarray(v))) for k,v in sorted(arrays.items())},
        raw_native_vertex_rows_sha256=tensor_sha256_v1(torch.from_numpy(np.ascontiguousarray(bind_native_vertex_rows))),
        raw_native_face_ids_sha256=tensor_sha256_v1(torch.from_numpy(np.ascontiguousarray(raw_native_face_ids))),
        native_joint_order_sha256=order_sha)
    return dict(teacher=teacher,identity=identity,candidate_sha256=digest_json(identity),source_review_sha256=source_review_sha256,
        native_joint_order_sha256=order_sha,teacher_candidate_sha256=teacher.receipt_sha256(),
        raw_native_vertex_rows=bind_native_vertex_rows.copy(),raw_native_face_ids=raw_native_face_ids.copy(),
        teacher_admission=False,physical_slr_admission=False)
