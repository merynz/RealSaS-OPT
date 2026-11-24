from __future__ import annotations

"""F02/F03 source measurement -> actual E component teacher.

No model, generated pixels, semantic name heuristic, geometry repair or
source-to-Mstar transport is used to measure distance. Requires an already
independently admitted complete native face inventory in canonical frame.
The new field receipt is derived from that authority, not an intake/rights
decision. Run offline on CPU, not inside an optimizer step.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
import json
import numpy as np
import torch
from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1,tensor_sha256_v1
from .native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
from .component_conditioned_udf_v1 import (
    SourceNativeComponentUDFFitV1,TRAIN_SCHEMA,KIND_CLOSED,KIND_OPEN,
)
from .native_component_source_court_v1 import qualify_native_component_source_v1

INVENTORY_SCHEMA="RealSaS.RSSvNext.FoundryCompleteIndexedComponentInventory.v1"
MEASUREMENT_SCHEMA="RealSaS.RSSvNext.FoundryCommonComponentField.v1"

def _digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class FoundryComponentFieldV1:
    teacher:SourceNativeComponentUDFFitV1
    measurement_receipt:dict

def measure_foundry_component_field_v1(witness,*,trusted_complete_inventory_receipt,
                                     source_qualification_key,seed=0):
    """Measure every component at the SAME canonical query positions.

    Complete authority includes all original source components and verified
    normalized geometry, not just the subset with currently available fields.
    Nonmanifold, multi-shell slot, invalid solid or missing sign coverage
    abstains. No inferred inside label for open sheets.
    """
    import trimesh
    if (not isinstance(witness,NativeFaceLayerSamplesV1)
        or witness.vertices.device.type!="cpu" or witness.vertices.dtype!=torch.float32
        or type(seed) is not int or not 0<=seed<2**63
        or type(source_qualification_key) is not str or not source_qualification_key):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_INPUT_DOMAIN")
    witness.replay()
    ids=witness.face_component_ids.unique(sorted=True)
    r=trusted_complete_inventory_receipt
    expected=dict(schema=INVENTORY_SCHEMA,
        admission_status="QUALIFIED_COMPLETE_NATIVE_INDEXED_COMPONENT_INVENTORY",
        source_asset_sha256=witness.source_asset_sha256,
        native_face_witness_sha256=witness.receipt_sha256(),
        native_component_ids_sha256=tensor_sha256_v1(ids),
        independently_complete_inventory=True,
        source_rights_independently_verified=True,
        canonical_frame="RSS_CANONICAL_NORMALIZED_MINUS_ONE_TO_ONE",
        source_geometry_independently_verified=True)
    if not isinstance(r,dict) or any(r.get(k)!=v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_INDEPENDENT_INVENTORY_REQUIRED")
    if (not 1<=len(ids)<=32 or bool((witness.vertices.abs()>1.+1.e-6).any())):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_CAPACITY_OR_FRAME")
    rng=np.random.default_rng(seed)
    v=witness.vertices.numpy()
    meshes=[];kinds=[]
    query_parts=[rng.uniform(-1,1,size=(512,3))]
    for cid in ids.tolist():
        f=witness.faces[witness.face_component_ids==cid]
        border=exact_open_boundary_edges_v1(f)
        used,inverse=torch.unique(f.flatten(),sorted=True,return_inverse=True)
        mesh=trimesh.Trimesh(vertices=v[used.numpy()].astype(np.float64),
                             faces=inverse.reshape(-1,3).numpy(),process=False)
        if (not mesh.is_winding_consistent or not np.isfinite(mesh.area_faces).all()
            or (mesh.area_faces<=1.e-11).any()
            or len(mesh.split(only_watertight=False))!=1):
            raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_INVALID_INDEXED_SHELL")
        if len(border):
            degree=torch.bincount(border.flatten())
            if len(border)<3 or not bool((degree[degree>0]==2).all()):
                raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_OPEN_HEM_INVALID")
            kind=KIND_OPEN
        else:
            if not mesh.is_volume:
                raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_INVALID_SIGNED_SOLID")
            kind=KIND_CLOSED
        meshes.append(mesh);kinds.append(kind)
        # 64 triangle probes per component, equal component allocation.
        # Area measure selects triangles; paired offsets support both signs
        # even on small shells. No vertex or component is silently dropped.
        n=64
        fi=rng.choice(len(mesh.faces),size=n,p=mesh.area_faces/mesh.area)
        bary=rng.dirichlet(np.ones(3),size=n)
        points=np.einsum("ni,nij->nj",bary,mesh.triangles[fi])
        normal=mesh.face_normals[fi]
        scale=max(float(np.linalg.norm(mesh.extents)),1.e-6)
        offset=np.maximum(2.e-6,scale*rng.uniform(.0005,.003,size=(n,1)))
        query_parts.extend([points+normal*offset,points-normal*offset])
    # Evaluate every field at identical FP32 coordinates, not double probes
    # rounded only after the teacher has been measured.
    q=np.clip(np.concatenate(query_parts),-1,1).astype(np.float32)
    query=torch.from_numpy(q.copy())
    if len(query)>8192:
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_QUERY_CAPACITY")
    unsigned=[];signed=[];masks=[]
    for mesh,kind in zip(meshes,kinds):
        ds=[];ss=[];ms=[]
        for start in range(0,len(q),128):
            x=q[start:start+128].astype(np.float64)
            _,d,_=trimesh.proximity.closest_point(mesh,x)
            if not np.isfinite(d).all() or (d<0).any():
                raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_DISTANCE_NONFINITE")
            d=d.astype(np.float32)
            if kind==KIND_CLOSED:
                # contains supplies sign; avoid asserting sign on near-zero
                # boundary samples where ray parity is ambiguous.
                valid=d>1.e-6
                inside=np.zeros(len(x),dtype=bool)
                if valid.any():
                    inside[valid]=mesh.contains(x[valid])
                value=np.where(inside,-d,d)
            else:
                valid=np.zeros(len(x),dtype=bool)
                value=np.zeros_like(d)
            ds.append(d);ss.append(value);ms.append(valid)
        unsigned.append(np.concatenate(ds));signed.append(np.concatenate(ss))
        masks.append(np.concatenate(ms))
    udf=torch.from_numpy(np.stack(unsigned))
    sm=torch.from_numpy(np.stack(masks))
    sdf=torch.from_numpy(np.stack(signed)) if bool(sm.any()) else None
    sm=sm if sdf is not None else None
    teacher=SourceNativeComponentUDFFitV1(
        source_asset_sha256=witness.source_asset_sha256,
        source_qualification_key=source_qualification_key,
        original_query_xyz=query,source_component_udf=udf,
        source_component_mask=torch.ones_like(udf,dtype=torch.bool),
        source_component_open_kind=torch.tensor(kinds,dtype=torch.long),
        native_component_inventory_sha256=_digest(r),
        independently_complete_inventory=True,source_component_native_ids=ids,
        source_component_sdf=sdf,source_component_sdf_mask=sm,
    )
    teacher.validate()
    if any(kind==KIND_CLOSED for kind in kinds) and (
        sm is None or not bool(sm[teacher.source_component_open_kind==KIND_CLOSED].any(-1).all())):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_SIGN_COVERAGE")
    row=dict(schema=TRAIN_SCHEMA,admission_status="QUALIFIED_NATIVE_COMPONENT_UDF_AND_OPENNESS",
        source_asset_sha256=teacher.source_asset_sha256,
        native_component_inventory_sha256=teacher.native_component_inventory_sha256,
        independently_complete_inventory=True,source_rights_independently_verified=True,
        generated_views_as_geometry_teacher=False,student_slot_ids_as_source_truth=False,
        measurement_schema=MEASUREMENT_SCHEMA,measurement_seed=seed,
        native_face_witness_sha256=witness.receipt_sha256(),
        distance_backend="TRIMESH_CLOSEST_TRIANGLE_AND_CLOSED_CONTAINS",
        trimesh_version=trimesh.__version__)
    for name,value in vars(teacher).items():
        if isinstance(value,torch.Tensor):
            row[name+"_sha256"]=tensor_sha256_v1(value)
    if sdf is not None:
        row["component_signed_distance_scope"]="INDEPENDENT_CLOSED_COMPONENT_NEGATIVE_INSIDE"
    return FoundryComponentFieldV1(teacher,row)

def bind_foundry_component_e_batch_v1(*,batch,measurement,trusted_measurement_registry,
        trusted_seeded_source_registry,trusted_generated_conditioning_registry,
        dataset_manifest_sha256):
    """Join independently admitted source measurement and pinned E conditioning.

    This is a typed partial batch adapter, not a complete E batch producer.
    Existing signed/hem/pose and generation admission gates remain active.
    """
    from .training_engine import RSSvNextStructuralTrainingBatch,source_surface_tensor_sha256
    if (type(batch) is not RSSvNextStructuralTrainingBatch
        or type(measurement) is not FoundryComponentFieldV1
        or batch.component_udf_source_teacher is not None):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_BATCH_DOMAIN")
    teacher=measurement.teacher
    teacher.validate()
    row=trusted_measurement_registry.get(teacher.source_qualification_key)
    if not isinstance(row,dict) or row!=measurement.measurement_receipt:
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_MEASUREMENT_NOT_ADMITTED")
    for name,value in vars(teacher).items():
        if isinstance(value,torch.Tensor) and row.get(name+"_sha256")!=tensor_sha256_v1(value):
            raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_MEASURED_BYTES_DRIFT")
    t=batch.seeded_tessa_source_teacher
    if t is None or t.source_asset_sha256!=teacher.source_asset_sha256:
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_SOURCE_BINDING")
    source=trusted_seeded_source_registry.get(t.source_qualification_key)
    if (not isinstance(source,dict)
        or source.get("source_native_face_witness_sha256")!=row.get("native_face_witness_sha256")
        or source.get("source_asset_sha256")!=teacher.source_asset_sha256
        or source.get("admission_status")!="QUALIFIED_INDEPENDENT_SOURCE_NATIVE_3D"
        or source.get("source_rights_independently_verified") is not True):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_SEEDED_SOURCE_REQUIRED")
    source=dict(source,source_native_component_inventory_sha256=teacher.native_component_inventory_sha256,
        source_geometry_contract="INDEPENDENT_INDEXED_COMPONENT_FIELDS_V1")
    gen=trusted_generated_conditioning_registry.get(batch.product_conditioning_admission_key)
    expected=dict(admission_status="PINNED_GENERATOR_OUTPUT_NOT_SOURCE_TEACHER",
        dataset_manifest_sha256=dataset_manifest_sha256,
        source_qualification_key=batch.source_qualification_key,
        source_observed_rgba_sha256=source_surface_tensor_sha256(batch.rgba),
        original_camera_is_model_input=False,
        generated_rgba_sha256=source_surface_tensor_sha256(batch.product_generated_rgba),
        generated_normals_sha256=source_surface_tensor_sha256(batch.product_generated_normals),
        generated_cameras_sha256=source_surface_tensor_sha256(batch.product_generated_cameras),
        source_binding_sha256=batch.product_source_binding_sha256,
        canonical_stage_checkpoint_sha256=batch.product_canonical_checkpoint_sha256,
        multiview_stage_checkpoint_sha256=batch.product_multiview_checkpoint_sha256,
        combined_generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        generated_views_are_observed_source=False)
    if not isinstance(gen,dict) or any(gen.get(k)!=v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_FOUNDRY_COMPONENT_GENERATION_RECEIPT_DRIFT")
    device=batch.rgba.device
    teacher=replace(teacher,**{k:v.to(device) for k,v in vars(teacher).items()
                              if isinstance(v,torch.Tensor)})
    qualify_native_component_source_v1(teacher=t,inventory=teacher,receipt=source)
    bound=dict(row,dataset_manifest_sha256=dataset_manifest_sha256,
        source_qualification_key=batch.source_qualification_key,
        observed_rgba_sha256=source_surface_tensor_sha256(batch.rgba),
        observed_camera_sha256=source_surface_tensor_sha256(batch.camera_features),
        source_binding_sha256=batch.product_source_binding_sha256,
        combined_generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        source_model_observation_count=2,source_native_component_asset_sha256=teacher.source_asset_sha256)
    # The new component contract has no global-solid or source layer
    # extraction override. Preserve actual native semantic witness/losses.
    return replace(batch,component_udf_source_teacher=teacher,
        flexicubes_layer=None,flexicubes_layers=None,
        flexicubes_signed_source_admission_key="",flexicubes_signed_layer_admission_keys=(),
        product_hybrid_open_source_admission_key="",product_hybrid_open_source_admission_keys=()),{
        "trusted_component_udf_registry":{teacher.source_qualification_key:bound},
        "trusted_seeded_tessa_registry":{t.source_qualification_key:source},
    }
