"""Opt-in generated-chart → existing V181 decoder input.

No native source object, original mesh, external role truth, source latent,
or historical residual enters this path. The supplied physical fields must
be predicted/decoded for these exact chart rows. This is not a Flow trainer.
"""
from __future__ import annotations
import torch
from .mars_generated_physical_v1 import realize_generated_physical_v1
from .material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
from .material_record_structure_packet_v181 import encode_native_structure_v181,MAX_VERTICES170,MAX_FACES170
from .material_canonical_frame_v1 import CanonicalGridAdapterV1
from .native_addressed_codec_v181 import decode_native_addressed_base_v181, native_addressed_codec_pins_v181
from .mars_physical_target_lane_v1 import physical_lane_from_targets_v1,decode_physical_lane_v1
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1

@torch.no_grad()
def build_generated_v181_base_v1(model, *, physical, limits):
    """Use the same material/AXIS/MIRA owners, with explicit generated authority.

    All generated vertex/joint occurrence IDs remain distinct. Return the
    flat-row map for the caller's edit metadata, not as hidden decoder input.
    """
    from . import native_material_training_v1 as mt
    def req(ok,reason):
        if not ok: raise ValueError("MARS_GENERATED_BASE_"+reason)
    d=model.tessa.material_domain
    req(d.record_codec.revision==ADDRESS_ANCHORED_REVISION and
        not any(m.training for m in model.modules()),"OWNER")
    req(type(physical) is dict and physical["allow_forest"]==model.axis.config.allow_deform_forest,"POLICY")
    req(type(limits) is dict and set(limits)=={"max_candidate_slots","max_weights","max_faces"} and
        all(type(x) is int and x>0 for x in limits.values()),"LIMITS")
    x=physical["reference_xyz"];f=physical["faces"];parents=physical["parents"]
    n,j=len(x),len(parents)
    req(n<=min(d.vertex_cap,MAX_VERTICES170) and j<=min(d.joint_cap,512) and n*j<=limits["max_weights"] and
        len(f)<=min(limits["max_faces"],MAX_FACES170),"RESOURCE_HOLD")
    p=realize_generated_physical_v1(**physical)
    # Exact owner boundary is FP32, no oracle source features or appearance.
    x=x.float();b=p["bind_xyz"];W=p["skin"];refs=p["reference_joints"]
    bp=physical["bind_parameters"].float()
    pose={k:physical[k].float() for k in ("translation","rotation6d","logscale","output_origin_offset")}
    ctx=d.record_bind_relation.encode_native_context(x,refs,b,bp,reference_pose={**pose,"reference_xyz":x})
    # Semantics are UNKNOWN here: zero neutral feature fields, never known labels.
    lat,t=d._encode_record_payload_v1(witness=p["witness"],xyz=x,bind_context=ctx,skin=W,
        joint_xyz=refs,parents=torch.tensor(parents,dtype=torch.long,device=x.device),
        role_ids=torch.full((j,),-1,dtype=torch.long,device=x.device),
        frames=x.new_zeros((j,6)),dof=x.new_zeros((j,9)),appearance=None,generated_candidate=True)
    req(len(lat.surface.cells)*d.record_codec.policy.max_vertices<=limits["max_candidate_slots"],"SLOTS")
    flat=t.raw_vertex_ids.long()
    req(torch.equal(flat.sort().values,torch.arange(n,device=x.device)) and
        torch.equal(t.raw_to_flat[flat],torch.arange(n,device=x.device)) and
        torch.equal(lat.surface.cells,t.record_cells),"ROW_JOIN")
    opened,ah=d.decode_native_records_v1(lat)
    real=opened.realize(t.counts.to(opened.xyz.device))
    packet=encode_native_structure_v181(t.record_cells,t.counts,t.face_addresses)
    # The packet—not source face ordering—determines decoded record ordering.
    from .material_record_structure_packet_v181 import decode_native_structure_v181
    rec=decode_native_structure_v181(packet,lat.surface.cells,slot_cap=d.record_codec.policy.max_vertices)
    ff=rec["faces"].to(x.device)
    req(torch.equal(ff,t.face_addresses) and torch.equal(t.restore_faces(),f),"INCIDENCE_JOIN")
    out=d.record_mechanics_view_v1(real.xyz[None],real.features[None],ah)
    support=torch.cat((out.xyz[0].double(),lat.articulation[0,:,:3].double()),0)
    adapter=CanonicalGridAdapterV1.from_extent(support.amin(0),support.amax(0),fill=1.)
    sem=mt._material_semantic_context(model,out,ff)
    memory=mt._memory(model,out,ff,semantic_context=sem)
    core=mt.read_native_factorized_core_v1(model,out,memory,adapter,latent=lat,explicit_parents=parents)
    order=torch.tensor(core["material_order"],dtype=torch.long,device=x.device)
    req(torch.equal(order.sort().values,torch.arange(j,device=x.device)) and
        tuple(core["graph_identity"]["native_parents"])==parents,"GRAPH_JOIN")
    inv=torch.empty_like(order);inv[order]=torch.arange(j,device=x.device)
    w=W[flat][:,order]
    values,indices=w.topk(4,dim=-1)
    context,_,_=mt._surface_context(model,out,ff,native_incidence_only=True)
    fit=model.mira.native_dual_fit_v1(context,out.xyz,core["joint_hidden"][None],
        core["joint_xyz"],core["parents"],w,indices,values,tessa_vertex_surface_mass_v1(b[flat][None],ff))
    ids=fit["token_ids"]
    if ids.ndim==3 and ids.shape[0]==1: ids=ids[0]
    payload=dict(latent=lat,structure=packet,token_ids=ids[inv].long().clone(),
        vertex_latent=fit["vertex_latent"].float().clone(),joint_latent=fit["joint_latent"][inv].float().clone())
    base=decode_native_addressed_base_v181(model,payload,explicit_parents=parents,**limits)
    req(tuple(base["core"]["material_order"])==tuple(order.tolist()) and
        torch.equal(base["faces"],ff),"READBACK_JOIN")
    targets=dict(bind_xyz=b[flat],bind_parameters=bp[order],skin=w,
        pose={k:(v if k=="output_origin_offset" else v[order]) for k,v in pose.items()})
    lane=physical_lane_from_targets_v1(base,targets)
    return dict(payload=payload,physical_lane=lane,explicit_parents=parents,
        decoded_to_generated_vertex=flat,decoded_row_kind=p["row_kind"][flat],
        decoded_skin_supervision_mask=p["supervision_skin_mask"][flat],
        decoded_rigid_carrier_mask=p["rigid_carrier_mask"][flat],
        max_reference_replay=p["max_reference_replay"],max_condition=p["max_condition"],
        training_admission=False,compiler_admission=False)

@torch.no_grad()
def replay_generated_v181_v1(model,codec,encoded,*,expected_pins,limits):
    """Actual source-free expert replay. No generated-row fit inputs passed here."""
    if native_addressed_codec_pins_v181(model,codec)!=expected_pins:
        raise ValueError("MARS_GENERATED_BASE_PIN")
    return decode_physical_lane_v1(model,codec,encoded["payload"],encoded["physical_lane"],
        explicit_parents=encoded["explicit_parents"],expected_pins=expected_pins,limits=limits)
