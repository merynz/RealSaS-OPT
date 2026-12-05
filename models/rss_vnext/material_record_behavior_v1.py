from __future__ import annotations

"""Independent indexed-surface trace distributions under common role actions.

First global trial: fully observed source surface, qualified common bind frame,
single role-addressed local rotation per intervention. Unknown/partial support
HOLDs rather than treating absent measurements as negative evidence.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import math
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from .material_record_aux_probe_v1 import AuxiliaryRotationProbeV1,select_auxiliary_root_v1,rotate_joint_probe_v1


@dataclass(frozen=True)
class RoleRotationProbeV1:
    role: int
    axis: int
    radians: float


@dataclass(frozen=True)
class SurfaceTraceV1:
    values: Tensor  # [sample, 3*(1+K)] = x0, displacement at each action
    mass: Tensor
    area: Tensor


def surface_trace_v1(bind: Tensor, faces: Tensor, posed: Tensor, *, max_samples: int) -> SurfaceTraceV1:
    if (bind.ndim!=2 or bind.shape[-1]!=3 or not len(bind)
            or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long or not len(faces)
            or posed.ndim!=3 or posed.shape[1:]!=bind.shape or not len(posed)
            or type(max_samples) is not int or max_samples<3
            or any(t.device!=bind.device for t in (faces,posed))
            or any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (bind,posed))
            or bool(((faces<0)|(faces>=len(bind))).any())):
        raise ValueError('MATERIAL_TRACE_SURFACE_DOMAIN')
    x=bind.double()
    t=x[faces]
    area=.5*torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1).norm(dim=-1)
    total=area.sum()
    if not bool(torch.isfinite(total)) or not bool((area>1e-12).all()):
        raise ValueError('MATERIAL_TRACE_DEGENERATE_SURFACE_HOLD')
    # Symmetric three-point quadrature; for large meshes use deterministic
    # equal-area strata in the actor's own face serialization. No cross-map.
    if 3*len(faces)<=max_samples:
        ids=torch.arange(len(faces),device=x.device)
        weights=area.detach()/total.detach()
    else:
        n=max_samples//3
        with torch.no_grad():
            cdf=area.detach().cumsum(0)
            q=(torch.arange(n,device=x.device,dtype=torch.double)+.5)/n*cdf[-1]
            ids=torch.searchsorted(cdf,q).clamp_max(len(faces)-1)
            weights=x.new_full((n,),1/n)
    tri=faces[ids]
    bary=x.new_tensor([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    # Interpolate actual posed vertices, not interpolated skin and rest XYZ.
    start=torch.einsum('qc,fcd->fqd',bary,x[tri])
    end=torch.einsum('qc,kfcd->kfqd',bary,posed.double()[:,tri])
    values=torch.cat((start[...,None,:],(end-start[None]).permute(1,2,0,3)),dim=-2)
    return SurfaceTraceV1(values.reshape(len(ids)*3,-1),weights.repeat_interleave(3)/3,total)


def trace_mmd_v1(a: SurfaceTraceV1,b: SurfaceTraceV1,*,bandwidths:tuple[float,...],chunk:int=256,geometry_only=False):
    """Weighted biased multiscale Gaussian MMD squared, nonnegative in exact arithmetic."""
    if (type(chunk) is not int or chunk<1 or type(bandwidths) is not tuple or not bandwidths
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in bandwidths)
            or type(geometry_only) is not bool or a.values.shape[1]!=b.values.shape[1]
            or a.values.device!=b.values.device):
        raise ValueError('MATERIAL_TRACE_KERNEL_DOMAIN')
    for s in (a,b):
        if (s.values.ndim!=2 or not len(s.values) or s.mass.shape!=(len(s.values),)
                or s.mass.device!=s.values.device or not bool(torch.isfinite(s.values).all() and torch.isfinite(s.mass).all())
                or bool((s.mass<0).any()) or not bool(s.mass.sum()>0)):
            raise ValueError('MATERIAL_TRACE_MEASURE_DOMAIN')
    x=a.values[:,:3] if geometry_only else a.values
    y=b.values[:,:3] if geometry_only else b.values
    wa=a.mass.detach().double()/a.mass.detach().double().sum()
    wb=b.mass.detach().double()/b.mass.detach().double().sum()
    def integral(u,v,wu,wv):
        def block(q,k,wq,wk):
            d=torch.cdist(q.double(),k.double()).square()
            ksum=sum(torch.exp(-d/(2*s*s)) for s in bandwidths)/len(bandwidths)
            return (ksum*wq[:,None]*wk[None]).sum()
        result=u.new_zeros((),dtype=torch.double)
        for q,wq in zip(u.split(chunk),wu.split(chunk)):
            for k,wk in zip(v.split(chunk),wv.split(chunk)):
                result=result+(checkpoint(block,q,k,wq,wk,use_reentrant=False)
                    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)
                    else block(q,k,wq,wk))
        return result
    return (integral(x,x,wa,wa)+integral(y,y,wb,wb)-2*integral(x,y,wa,wb)).clamp_min(0)


def _probes(probes,role_count,category_count=0):
    if type(probes) is not tuple or not 1<=len(probes)<=32:
        raise ValueError('MATERIAL_TRACE_ACTION_DOMAIN')
    for p in probes:
        if type(p) is AuxiliaryRotationProbeV1:
            p.validate(category_count)
        elif (type(p) is not RoleRotationProbeV1 or type(p.role) is not int or not 0<=p.role<role_count
                or type(p.axis) is not int or not 0<=p.axis<3 or type(p.radians) not in (float,int)
                or not math.isfinite(p.radians) or not 0<abs(p.radians)<=math.pi):
            raise ValueError('MATERIAL_TRACE_ACTION_DOMAIN')
    if len(set(probes))!=len(probes): raise ValueError('MATERIAL_TRACE_ACTION_DOMAIN')


def generated_role_probe_poses_v1(outcome,probes,role_count,*,model=None,aux_min_probability=None):
    """Replay BODY or uniquely region-addressed AUX FK probes on fresh rig.

    FRAME/DOF and declared part are prediction evidence, not independent
    qualification. No source joints, matrices or weights enter this forward.
    """
    from models.axis.rig_program_model_v6 import RigTokenKindV6,rotation_6d_to_basis_v6
    has_aux=any(type(p) is AuxiliaryRotationProbeV1 for p in probes)
    owner=None if model is None else model.humanoid_auxiliary_joint_owner
    _probes(probes,role_count,0 if owner is None else owner.category_count)
    m=outcome['mechanics']; seq=m['seq']; pivots=m['joint_xyz']; j=len(pivots)
    roles=seq.pointer_b[0,seq.kind_ids[0]==int(RigTokenKindV6.JOINT)]
    positions=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
    if len(roles)!=j or len(positions)!=j:
        raise ValueError('MATERIAL_TRACE_EMITTED_FRAME_HOLD')
    frame_ids=seq.pointer_a[0,positions]
    if sorted(frame_ids.tolist())!=list(range(j)):
        raise ValueError('MATERIAL_TRACE_EMITTED_FRAME_HOLD')
    if has_aux:
        from .axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1,declared_joint_part_ids_v1
        from .material_record_gamma_v1 import part_category_matrix_v1
        from .native_material_training_v1 import _material_auxiliary_ownership
        if (owner is None or model.cfg.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                or type(aux_min_probability) not in (int,float) or not .5<aux_min_probability<=1):
            raise ValueError('MATERIAL_AUX_PROBE_OWNER_HOLD')
        graph=decode_axis_mechanical_part_graph_v1(seq)
        parts=declared_joint_part_ids_v1(graph)
        prediction=_material_auxiliary_ownership(model,m['control'],seq,m['semantic_context'])
        probabilities=part_category_matrix_v1(parts,prediction.category_logits[0].float(),graph.declared_part_count)
    x=outcome['bind_view'].xyz[0]
    canonical=outcome.get('authority') in (
        'UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION',
        'UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP')
    reference_matrices=outcome['canonical_skin_matrices'] if canonical else None
    posed=[]
    for p in probes:
        if type(p) is AuxiliaryRotationProbeV1:
            if not bool(owner.auxiliary_category_mask[p.category]):
                raise ValueError('MATERIAL_AUX_PROBE_CATEGORY_HOLD')
            row=select_auxiliary_root_v1(p,pivots=pivots,parents=m['parents'],part_ids=parts,
                body_roles=roles,category_probabilities=probabilities,min_probability=aux_min_probability)
        else:
            found=torch.where(roles==p.role)[0]
            if len(found)!=1: raise ValueError('MATERIAL_TRACE_ROLE_UNKNOWN_HOLD')
            row=int(found[0])
        frame=positions[frame_ids==row][0]
        if float(seq.dof_masks[0,frame,3+p.axis])!=1.:
            raise ValueError('MATERIAL_TRACE_DOF_UNKNOWN_HOLD')
        basis=rotation_6d_to_basis_v6(seq.frame_6d[0,frame].tolist())
        axis=pivots.new_tensor(basis[p.axis])
        posed.append(rotate_joint_probe_v1(x,m['hard'][0],pivots,m['parents'],
            joint=row,axis=axis,radians=p.radians,reference_matrices=reference_matrices))
    return torch.stack(posed)


def qualified_record_trace_source_v1(model,teacher,*,source_poses,source_mask,probes,
        manifest,registry,max_samples,aux_min_probability=None,canonical=None):
    """Build loss-only reference. Registry must independently establish
    common frame, same actor, action semantics, and measured pose support.

    This trial intentionally rejects partial observations; region/part
    conditioned comparisons require independent comparable region evidence.
    """
    from .native_face_layer_truth_v1 import tensor_sha256_v1
    from .training_engine import content_fields_sha256
    roles=tuple(model.cfg.humanoid_body_template_joint_names)
    owner=model.humanoid_auxiliary_joint_owner
    _probes(probes,len(roles),0 if owner is None else owner.category_count)
    has_aux=any(type(p) is AuxiliaryRotationProbeV1 for p in probes)
    if has_aux:
        if (owner is None or type(aux_min_probability) not in (int,float) or not .5<aux_min_probability<=1
                or any(type(p) is AuxiliaryRotationProbeV1 and not bool(owner.auxiliary_category_mask[p.category]) for p in probes)):
            raise ValueError('MATERIAL_AUX_PROBE_SOURCE_DOMAIN')
    elif aux_min_probability is not None:
        raise ValueError('MATERIAL_AUX_PROBE_UNUSED_POLICY')
    w=teacher.source_face_witness
    if (source_poses.shape!=(len(probes),len(w.vertices),3)
            or source_mask.shape!=source_poses.shape[:2] or source_mask.dtype!=torch.bool
            or source_mask.device!=source_poses.device or not bool(source_mask.all())):
        raise ValueError('MATERIAL_TRACE_PARTIAL_SOURCE_SUPPORT_HOLD')
    fields=dict(schema='RSSvNext.QualifiedGlobalRoleTrace.v1',
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=w.source_asset_sha256,native_face_witness_sha256=w.receipt_sha256(),
        source_poses_sha256=tensor_sha256_v1(source_poses),source_mask_sha256=tensor_sha256_v1(source_mask),
        role_names=list(roles),action_sha256=content_fields_sha256({'actions':[
            dict(role=p.role,axis=p.axis,radians=p.radians) for p in probes if type(p) is RoleRotationProbeV1]}),
        independently_observed_native_poses=True,common_bind_frame_qualified=True,
        role_frame_axis_semantics_qualified=True,full_surface_motion_support_qualified=True,
        same_actor_observation_qualified=True,rights_source_qualified=True)
    key=teacher.source_qualification_key+':record_global_role_trace'
    if has_aux:
        # Separate receipt ABI: a region identifies an action, never a
        # native joint or part row. Bind measured semantics independently.
        from dataclasses import asdict
        fields.update(schema='RSSvNext.QualifiedGlobalRoleAuxTrace.v1',
            action_sha256=content_fields_sha256({'actions':[
                dict(kind='AUX_INSTANCE' if type(p) is AuxiliaryRotationProbeV1 else 'BODY_ROLE',
                     **asdict(p)) for p in probes]}),
            auxiliary_taxonomy_sha256=model.cfg.humanoid_auxiliary_taxonomy_sha256,
            auxiliary_category_names=list(model.cfg.humanoid_auxiliary_class_labels),
            aux_min_probability=aux_min_probability,
            common_instance_region_and_root_action_qualified=True,
            independent_instance_interventions_qualified=True)
        key=teacher.source_qualification_key+':record_global_role_aux_trace'
    native_start=w.vertices.detach()
    native_poses=source_poses.detach()
    if canonical is not None:
        from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
        if (not isinstance(canonical,NativeCanonicalRecordGeometryV1)
                or canonical.native_joint_order_sha256!=teacher.native_skin_joint_order_sha256):
            raise ValueError("MATERIAL_TRACE_CANONICAL_AUTHORITY")
        authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
        native_start,_,_=canonical.admit(w,teacher.native_skin,**authority)
        native_poses=canonical.frame.to_anatomical(source_poses.detach())
        fields.pop("common_bind_frame_qualified")
        fields.update(schema=("RSSvNext.QualifiedAnatomicalReferenceRoleAuxTrace.v1" if has_aux
                              else "RSSvNext.QualifiedAnatomicalReferenceRoleTrace.v1"),
            canonical_geometry_sha256=content_fields_sha256(canonical.receipt_fields(w,teacher.native_skin,
                manifest=manifest,source_key=teacher.source_qualification_key)),
            reference_action_baseline_qualified=True,
            source_pose_coordinates_are_original_source_units=True,
            common_anatomical_reference_frame_qualified=True)
        key=key+":anatomical_reference"
    row=registry.get(key)
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
        raise ValueError('MATERIAL_TRACE_SOURCE_RECEIPT_HOLD')
    with torch.no_grad():
        native=surface_trace_v1(native_start,w.faces,native_poses,max_samples=max_samples)
    return native,fields


def qualified_record_trace_cost_v1(model,teacher,*,source_poses,source_mask,probes,
        manifest,registry,max_samples,bandwidths,chunk=256,aux_min_probability=None,canonical=None):
    from .material_record_edit_policy_v1 import MaterialEditOutcomeV1
    native,_=qualified_record_trace_source_v1(model,teacher,source_poses=source_poses,
        source_mask=source_mask,probes=probes,manifest=manifest,registry=registry,
        max_samples=max_samples,aux_min_probability=aux_min_probability,canonical=canonical)
    roles=tuple(model.cfg.humanoid_body_template_joint_names)
    has_aux=any(type(p) is AuxiliaryRotationProbeV1 for p in probes)
    def cost(outcome):
        expected=("UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION" if canonical is not None
                  else "UNQUALIFIED_RECORD_EDIT_MECHANICAL_REEVALUATION")
        if outcome.get('authority')!=expected:
            raise ValueError('MATERIAL_TRACE_OUTCOME_DOMAIN')
        # Actual replay at reference, not raw decoded target: the cycle term
        # separately measures any discrepancy with intended reference geometry.
        start=outcome["canonical_xyz"] if canonical is not None else outcome['bind_view'].xyz[0]
        predicted=surface_trace_v1(start,outcome['faces'],
            generated_role_probe_poses_v1(outcome,probes,len(roles),model=model if has_aux else None,
                aux_min_probability=aux_min_probability),max_samples=max_samples)
        return MaterialEditOutcomeV1(dict(
            geometry=trace_mmd_v1(predicted,native,bandwidths=bandwidths,chunk=chunk,geometry_only=True),
            behavior=trace_mmd_v1(predicted,native,bandwidths=bandwidths,chunk=chunk),
            area=((predicted.area-native.area)/native.area).square(),
            cycle=outcome['canonical_cycle_loss']))
    return cost
