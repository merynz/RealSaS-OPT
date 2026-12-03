from __future__ import annotations

"""Factory native material payload, independent of latent/learned weights.

No receipt issuing authority. The caller supplies independently reviewed
native-source qualification; we derive exact byte-bound payload only.
The native material AE/flow trainer separately verifies the derived FSQ
sequence and the frozen material/IRIS checkpoint. Neither one may invent
appearance, skin, seam equivalence, joint role, or authored pose evidence.
"""
from collections.abc import Mapping
import torch
from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1,tensor_sha256_v1,
)

SCHEMA="RSSvNext.FactoryNativeMaterialSource.v2"


def native_material_source_fields_v1(witness,*,manifest,source_key):
    if not isinstance(witness,NativeFaceLayerSamplesV1):
        raise ValueError("FACTORY_MATERIAL_NATIVE_WITNESS_REQUIRED")
    if (type(manifest) is not str or len(manifest)!=64
        or any(c not in "0123456789abcdef" for c in manifest)
        or not isinstance(source_key,str) or not source_key):
        raise ValueError("FACTORY_MATERIAL_SOURCE_ADDRESS")
    witness.replay(material_geometry=True)
    return dict(schema=SCHEMA,admission_status="QUALIFIED_NATIVE_MATERIAL_SOURCE",
        dataset_manifest_sha256=manifest,source_qualification_key=source_key,
        source_asset_sha256=witness.source_asset_sha256,
        native_face_witness_sha256=witness.receipt_sha256(),
        layer_namespace_sha256=witness.layer_namespace_sha256,
        native_oriented_faces_verified=True,
        layer_annotation_policy="INDEPENDENT_MASKED_FACE_ROLE_V1",
        native_material_component_partition_independently_verified=True,
        rights_source_qualified=True)


def prepare_native_material_payload_v1(witness,*,manifest,source_key,registry):
    expected=native_material_source_fields_v1(witness,manifest=manifest,source_key=source_key)
    row=registry.get(source_key+":native_material_source")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("FACTORY_MATERIAL_NATIVE_SOURCE_NOT_ADMITTED")
    t=witness.explicit_topology_targets_v1()
    f=witness.faces
    # Raw face/corner addresses and geometric incidence are distinct. UV
    # seam data is not synthesized from the representative map or geometry.
    corner_ids=torch.arange(f.numel(),device=f.device,dtype=torch.long).reshape_as(f)
    payload=dict(vertices=witness.vertices,oriented_faces=f,corner_ids=corner_ids,
                 raw_edges=t["raw_edges"],face_layer_ids=witness.face_layer_ids,
                 face_component_ids=witness.face_component_ids,
                 sample_face_ids=witness.sample_face_ids,sample_barycentric=witness.sample_barycentric,
                 face_layer_known_mask=witness.face_layer_ids>=0)
    if witness.incidence_vertex_representatives is not None:
        if any(row.get(k)!=v for k,v in witness.incidence_receipt_fields().items()):
            raise ValueError("FACTORY_MATERIAL_INCIDENCE_RECEIPT_DRIFT")
        payload.update(incidence_faces=t["incidence_faces"],
            incidence_edges=t["incidence_edges"],
            incidence_vertex_representatives=witness.incidence_vertex_representatives)
    def record_edge_incidence(faces,prefix):
        # Record exact nonmanifold and orientation conflicts. Do not delete
        # an actor's source triangles to make its boundary manifold.
        e=torch.cat((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        canon=e.sort(-1).values
        unique,inverse,counts=torch.unique(canon,dim=0,sorted=True,
                                         return_inverse=True,return_counts=True)
        sign=torch.where(e[:,0]<e[:,1],1,-1)
        winding=torch.zeros(len(unique),device=e.device,dtype=torch.long).index_add(0,inverse,sign)
        payload[prefix+"_edge_incidence_count"]=counts
        payload[prefix+"_indexed_edges"]=unique
        payload[prefix+"_open_boundary_edges"]=unique[counts==1]
        payload[prefix+"_nonmanifold_edges"]=unique[counts>2]
        payload[prefix+"_orientation_conflict_edges"]=unique[(counts==2)&(winding!=0)]
    record_edge_incidence(f,"raw")
    from models.rss_vnext.surface_topology_context_v1 import partition_material_surface_fans_v1
    fan_status="DERIVED_EXACT_CORNER_PROJECTION"
    try:
        fans=partition_material_surface_fans_v1(f,len(witness.vertices))
    except ValueError as exc:
        fan_status=str(exc)  # retain raw source; no invented repaired geometry
    else:
        payload.update(fan_faces=fans["fan_faces"],fan_to_raw_vertex=fans["fan_to_raw_vertex"])
    if "incidence_faces" in payload:
        record_edge_incidence(payload["incidence_faces"],"qualified_incidence")
    return dict(schema=SCHEMA,source_witness_sha256=witness.receipt_sha256(),
        tensors=payload,tensor_sha256={k:tensor_sha256_v1(v) for k,v in payload.items()},
        qualified_incidence_present="incidence_faces" in payload,
        fan_projection_status=fan_status,
        # This geometry payload is not a claim of texture, authored motion,
        # full skin, role, or material coefficient truth.
        appearance_status="REQUIRES_INDEPENDENT_CORNER_APPEARANCE",
        mechanics_status="REQUIRES_INDEPENDENT_NATIVE_RIG_SKIN_POSE",
        latent_status="NOT_FACTORY_AUTHORITY")
