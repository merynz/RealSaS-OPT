"""Optional F03 measurement on the existing admitted V8 actor.

No mandatory component field or invented geometry training route.
The caller chooses the explicit query bank and coordinate space. The
existing legacy IRIS normalized-grid objectives are NOT anatomical-space
consumers. They require their own frame-specific receipt and conversion.
"""
import numpy as np
import torch
from .native_geometry_queries_v8 import measure_native_geometry_queries_v8
from .native_reference_render_plan_v1 import array_digest_v1
from .native_factory_conditional_v8 import _match
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def measure_factory_geometry_v8(*,candidate,manifest,registry,query_xyz,space,
        request_signed=False,max_box_tests=96_000_000,max_triangle_tests=8_000_000,
        chunk=8192,tie_tolerance=1e-8):
    ident=candidate["identity"]
    if (candidate["candidate_sha256"]!=digest_json(ident)
            or ident["dataset_manifest_sha256"]!=manifest
            or candidate.get("teacher_admission") is not False
            or type(request_signed) is not bool
            or space not in ("ANATOMICAL_REFERENCE_V1","ANATOMICAL_BIND_V1")
            or not isinstance(query_xyz,torch.Tensor) or query_xyz.requires_grad
            or not query_xyz.is_floating_point()):
        raise ValueError("FACTORY_F03_ACTOR_DOMAIN")
    teacher=candidate["teacher"];w=teacher.source_face_witness;c=candidate["canonical"]
    key=teacher.source_qualification_key
    auth=dict(manifest=manifest,source_key=key,registry=registry)
    fields=c.receipt_fields(w,teacher.native_skin,manifest=manifest,source_key=key)
    _match(ident,dict(canonical_geometry_fields=fields,source_witness_sha256=w.receipt_sha256(),
        source_asset_sha256=w.source_asset_sha256,source_qualification_key=key),"FACTORY_F03_ACTOR_DRIFT")
    _match(registry.get(key+":material_codec"),dict(factory_actor_candidate_sha256=candidate["candidate_sha256"]),
        "FACTORY_F03_ACTOR_JOIN_HOLD")
    xyz,_,_=c.admit(w,teacher.native_skin,**auth) if space=="ANATOMICAL_REFERENCE_V1" else c.bind_evaluation(w,teacher.native_skin,**auth)
    v=xyz.detach().cpu().double().numpy();f=w.faces.detach().cpu().numpy()
    q=query_xyz.detach().cpu().double().numpy()
    binding=dict(schema="BUSTED.NativeGeometryQuerySource.v8",dataset_manifest_sha256=manifest,
        source_qualification_key=key,factory_actor_candidate_sha256=candidate["candidate_sha256"],
        source_witness_sha256=w.receipt_sha256(),coordinate_space=space,
        vertices_sha256=array_digest_v1(v),faces_sha256=array_digest_v1(f),
        query_xyz_sha256=array_digest_v1(q))
    if request_signed:
        # The reviewed shell must be the entire exact raw oriented surface.
        # A watertight numeric predicate cannot establish nonintersection
        # or solid semantics. No automatic welding, hole filling or union.
        _match(registry.get(key+":native_geometry_signed:"+space),dict(
            schema="BUSTED.NativeSignedShellReview.v8",
            dataset_manifest_sha256=manifest,source_qualification_key=key,
            source_witness_sha256=w.receipt_sha256(),coordinate_space=space,
            vertices_sha256=binding["vertices_sha256"],faces_sha256=binding["faces_sha256"],
            independent_closed_nonselfintersecting_solid_review=True,
            negative_inside_convention=True,rights_source_qualified=True),
            "FACTORY_F03_SIGN_EXTERNAL_REVIEW_REQUIRED")
    result=measure_native_geometry_queries_v8(v,f,q,sign=request_signed,
        max_box_tests=max_box_tests,max_triangle_tests=max_triangle_tests,chunk=chunk,tie_tolerance=tie_tolerance)
    arrays={k:x for k,x in result.items() if isinstance(x,np.ndarray)}
    identity=dict(**binding,sign_requested=request_signed,policy=dict(
        tie_tolerance=tie_tolerance,max_box_tests=max_box_tests,max_triangle_tests=max_triangle_tests,
        chunk=chunk),arrays={k:array_digest_v1(x) for k,x in arrays.items()},
        box_tests=result["box_tests"],triangle_tests=result["triangle_tests"],
        distance_scope="COMPLETE_RAW_NATIVE_TRIANGLE_SURFACE",
        normal_scope="UNIQUE_INTERIOR_FLAT_FACE_ONLY",
        signed_scope="EXTERNALLY_REVIEWED_SINGLE_RAW_CLOSED_SHELL" if request_signed else "WITHHELD")
    return dict(arrays=arrays,identity=identity,candidate_sha256=digest_json(identity),
        geometry_teacher_admission=False,training_admission=False,component_fields_generated=False)
