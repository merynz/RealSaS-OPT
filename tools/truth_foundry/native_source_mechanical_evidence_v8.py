"""F13-F15 measured source mechanical evidence, on existing native addresses.

Numeric replay is not a source review or a physics parameter estimator.
No parent-edge, SLR role, proximity or geometry-only pin inference.
"""
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.material_control_relation_v1 import NativeControlRelationTargetsV1
from models.rss_vnext.material_indexed_socket_v1 import (
    NativeIndexedSocketTargetsV1, NativeIndexedOpenPinTargetsV1,
)
from models.rss_vnext.attachment_face_correspondence_v1 import (
    RSSvNextSocketFaceCorrespondenceHeadV1, axis_sequence_digest_v1,
)
from models.rss_vnext.native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
from models.axis.rig_program_model_v6 import RigTokenKindV6
from .native_factory_conditional_v8 import _sha


def _require(ok, reason):
    if not ok:
        raise ValueError("FACTORY_SOURCE_MECHANICS_"+reason)


def _tensor(t, shape, device, dtype=None):
    return (isinstance(t,torch.Tensor) and tuple(t.shape)==tuple(shape)
            and t.device==device and not t.requires_grad
            and (t.dtype==dtype if dtype is not None else t.is_floating_point())
            and bool(torch.isfinite(t).all()))


def _rigid(t):
    r=t[..., :3,:3].double()
    return (bool(torch.isfinite(t).all())
            and torch.equal(t[...,3,:],t.new_tensor([0,0,0,1]).expand_as(t[...,3,:]))
            and torch.allclose(r.transpose(-1,-2)@r,torch.eye(3,device=t.device,dtype=r.dtype).expand_as(r),
                               atol=1e-6,rtol=0)
            and bool((torch.linalg.det(r)>0).all()))


def _apply(m,x):
    return (m[..., :3,:3]@x[...,None]).squeeze(-1)+m[..., :3,3]


def _candidate(target,identity):
    return dict(target=target,identity=identity,candidate_sha256=digest_json(identity),
                teacher_admission=False)


@torch.no_grad()
def prepare_reviewed_control_candidate_v8(*,witness,sequence,canonical,canonical_axis,
        bind_world,reference_world,known,source_control_review_sha256,tolerance=2e-5):
    """Convert source rigid world frames into the Compiler identity-rest convention."""
    dev=witness.vertices.device
    events=torch.where(sequence.attention_mask[0].bool()&
                        (sequence.kind_ids[0]==int(RigTokenKindV6.CONTROL)))[0]
    n=len(events)
    _require(n>0 and _sha(source_control_review_sha256)
        and _tensor(bind_world,(n,4,4),dev) and _tensor(reference_world,(n,4,4),dev)
        and _tensor(known,(n,),dev,torch.bool) and bool(known.any())
        and type(tolerance) in (float,int) and 0<tolerance<=2e-5,"CONTROL_DOMAIN")
    b=bind_world[known].double();r=reference_world[known].double()
    _require(_rigid(b) and _rigid(r),"CONTROL_RIGID_HOLD")
    frame=canonical.frame
    bind=frame.to_anatomical(b[:,:3,3])
    ref=frame.to_anatomical(r[:,:3,3])
    _require(canonical_axis.control_xyz.shape==(n,3) and
        bool(torch.isfinite(canonical_axis.control_xyz[known]).all())
        and float(torch.linalg.vector_norm(ref-canonical_axis.control_xyz[known].double(),dim=-1).max())<=tolerance,
        "CONTROL_REFERENCE_DRIFT")
    rot=frame.rotation.T@r[:,:3,:3]@b[:,:3,:3].transpose(-1,-2)@frame.rotation
    xyz=bind.new_zeros(n,3);rr=torch.eye(3,device=dev,dtype=bind.dtype).expand(n,3,3).clone()
    xyz[known]=bind;rr[known]=rot
    target=NativeControlRelationTargetsV1(xyz,rr,known.clone())
    return _candidate(target,dict(schema="BUSTED.NativeControlEvidenceCandidate.v8",
        witness_sha256=witness.receipt_sha256(),axis_sha256=axis_sequence_digest_v1(sequence),
        frame_sha256=frame.sha256(),source_control_review_sha256=source_control_review_sha256,
        source_bind_world_sha256=tensor_sha256_v1(bind_world),
        source_reference_world_sha256=tensor_sha256_v1(reference_world),tolerance=tolerance,
        bind_xyz_sha256=tensor_sha256_v1(xyz),rotation_sha256=tensor_sha256_v1(rr),
        known_sha256=tensor_sha256_v1(known)))


@torch.no_grad()
def prepare_reviewed_socket_candidate_v8(*,witness,sequence,face_targets,known,
        held_world,host_world,host_local_offset,review_sha256,intervention_sha256,
        tolerance=2e-5):
    """Positive rigid socket pairs replay host-local offset in >=2 measured poses.

    Partial real-face rows and explicit NO_FACE use source review, not this
    numeric proof. Nothing about lack of motion is interpreted as absence.
    All matrices are source world frames; offset is source host-local.
    """
    events,_,_=RSSvNextSocketFaceCorrespondenceHeadV1._socket_anchor_positions(sequence)
    a=len(events);f=len(witness.faces);dev=witness.vertices.device
    p=held_world.shape[0] if isinstance(held_world,torch.Tensor) and held_world.ndim==4 else 0
    _require(a>0 and 2<=p<=4096 and _sha(review_sha256) and _sha(intervention_sha256)
        and _tensor(face_targets,(a,2),dev,torch.long) and _tensor(known,(a,2),dev,torch.bool)
        and bool(known.any()) and bool(((face_targets[known]>=0)&(face_targets[known]<=f)).all())
        and _tensor(held_world,(p,a,4,4),dev) and _tensor(host_world,(p,a,4,4),dev)
        and _tensor(host_local_offset,(a,4,4),dev)
        and type(tolerance) in (int,float) and 0<tolerance<=2e-5,"SOCKET_DOMAIN")
    both=known.all(-1)&(face_targets<f).all(-1)
    if bool(both.any()):
        h=host_world[:,both].double();v=held_world[:,both].double();o=host_local_offset[both].double()
        _require(_rigid(h) and _rigid(v) and _rigid(o),"SOCKET_RIGID_HOLD")
        _require(not bool((witness.face_component_ids[face_targets[both,0]]==
                          witness.face_component_ids[face_targets[both,1]]).any()),"SOCKET_SAME_COMPONENT")
        _require(bool(((h-h[:1]).abs().amax(dim=(0,2,3))>10*tolerance).all()),
                 "SOCKET_UNINFORMATIVE_HOST_MOTION")
        _require(float((h@o-v).abs().max())<=tolerance,"SOCKET_HOST_LOCAL_DRIFT")
    target=NativeIndexedSocketTargetsV1(face_targets.clone(),known.clone())
    return _candidate(target,dict(schema="BUSTED.NativeSocketEvidenceCandidate.v8",
        witness_sha256=witness.receipt_sha256(),axis_sha256=axis_sequence_digest_v1(sequence),
        source_review_sha256=review_sha256,intervention_sha256=intervention_sha256,
        face_targets_sha256=tensor_sha256_v1(face_targets),known_sha256=tensor_sha256_v1(known),
        held_world_sha256=tensor_sha256_v1(held_world),host_world_sha256=tensor_sha256_v1(host_world),
        host_local_offset_sha256=tensor_sha256_v1(host_local_offset),
        numerically_replayed_rigid_pairs=int(both.sum()),tolerance=tolerance))


@torch.no_grad()
def prepare_reviewed_pin_candidate_v8(*,witness,sequence,socket,pin_targets,known,
        baseline_xyz,intervened_xyz,host_baseline,host_intervened,
        physical_hem_review_sha256,host_only_intervention_sha256,tolerance=2e-5):
    """Compare reviewed positive pins to measured host-only transport.

    Explicit negative labels remain review-dependent; no coincident or
    stationary vertex is promoted into a pin. No XPBD material parameter
    or solver ownership is issued.
    """
    dev=witness.vertices.device;n=len(witness.vertices);f=len(witness.faces)
    events,_,_=RSSvNextSocketFaceCorrespondenceHeadV1._socket_anchor_positions(sequence);a=len(events)
    _require(a>0 and a*n<=8_000_000 and _sha(physical_hem_review_sha256) and _sha(host_only_intervention_sha256)
        and type(socket) is NativeIndexedSocketTargetsV1
        and _tensor(socket.face_targets,(a,2),dev,torch.long) and _tensor(socket.known,(a,2),dev,torch.bool)
        and _tensor(pin_targets,(a,n),dev,torch.bool) and _tensor(known,(a,n),dev,torch.bool)
        and bool(known.any()) and not bool((pin_targets&~known).any())
        and _tensor(baseline_xyz,(a,n,3),dev) and _tensor(intervened_xyz,(a,n,3),dev)
        and _tensor(host_baseline,(a,4,4),dev) and _tensor(host_intervened,(a,4,4),dev)
        and type(tolerance) in (int,float) and 0<tolerance<=2e-5,"PIN_DOMAIN")
    active=known.any(-1)
    _require(bool(pin_targets[active].any(-1).all()) and bool(socket.known[active].all())
        and bool(((socket.face_targets[active]>=0)&(socket.face_targets[active]<f)).all()),
        "PIN_SOCKET_OR_POSITIVE_SUPPORT")
    for faces in (witness.faces,witness.incidence_faces()):
        boundary=torch.zeros(n,dtype=torch.bool,device=dev)
        boundary[exact_open_boundary_edges_v1(faces).flatten()]=True
        _require(not bool((known&~boundary[None]).any()),"PIN_PHYSICAL_HEM_HOLD")
    vc=torch.full((n,),-1,dtype=torch.long,device=dev)
    vc.scatter_(0,witness.faces.flatten(),witness.face_component_ids.repeat_interleave(3))
    held=witness.face_component_ids[socket.face_targets[active,0]]
    holder=witness.face_component_ids[socket.face_targets[active,1]]
    _require(not bool((held==holder).any()) and not bool((known[active]&(vc[None]!=held[:,None])).any()),
        "PIN_HELD_COMPONENT_DRIFT")
    b=host_baseline[active].double();h=host_intervened[active].double()
    _require(_rigid(b) and _rigid(h),"PIN_HOST_RIGID_HOLD")
    m=h@torch.linalg.inv(b)
    for i,row in enumerate(torch.where(active)[0].tolist()):
        x=baseline_xyz[row,pin_targets[row]].double()
        y=intervened_xyz[row,pin_targets[row]].double()
        expected=_apply(m[i],x)
        _require(float(torch.linalg.vector_norm(expected-x,dim=-1).max())>10*tolerance,
                 "PIN_UNINFORMATIVE_HOST_MOTION")
        _require(float(torch.linalg.vector_norm(expected-y,dim=-1).max())<=tolerance,
                 "PIN_HOST_TRANSPORT_DRIFT")
    evidence=dict(schema="BUSTED.NativePinEvidenceCandidate.v8",
        witness_sha256=witness.receipt_sha256(),axis_sha256=axis_sequence_digest_v1(sequence),
        physical_hem_review_sha256=physical_hem_review_sha256,
        source_host_only_intervention_sha256=host_only_intervention_sha256,
        socket_faces_sha256=tensor_sha256_v1(socket.face_targets),socket_known_sha256=tensor_sha256_v1(socket.known),
        pin_targets_sha256=tensor_sha256_v1(pin_targets),known_sha256=tensor_sha256_v1(known),
        baseline_xyz_sha256=tensor_sha256_v1(baseline_xyz),intervened_xyz_sha256=tensor_sha256_v1(intervened_xyz),
        host_baseline_sha256=tensor_sha256_v1(host_baseline),host_intervened_sha256=tensor_sha256_v1(host_intervened),
        tolerance=tolerance)
    pin_hash=digest_json(evidence)
    target=NativeIndexedOpenPinTargetsV1(pin_hash,host_only_intervention_sha256,pin_targets.clone(),known.clone())
    return _candidate(target,evidence)


@torch.no_grad()
def measure_declared_part_surface_v8(*,witness,sequence,native_skin,max_entries=8_000_000):
    """F14 exact triangle-area integral of declared joint-PART skin mass.

    Not a semantic instance or Gamma probe. Unknown/ambiguous joints
    retain their own mass column, so the table conserves total area.
    """
    from models.rss_vnext.axis_mechanical_part_graph_v1 import (
        decode_axis_mechanical_part_graph_v1,declared_joint_part_ids_v1,
    )
    graph=decode_axis_mechanical_part_graph_v1(sequence)
    part=declared_joint_part_ids_v1(graph);p=graph.declared_part_count
    n=len(witness.vertices);dev=witness.vertices.device;j=len(part)
    components,inv=torch.unique(witness.face_component_ids,sorted=True,return_inverse=True)
    _require(_tensor(native_skin,(n,j),dev) and bool((native_skin>=0).all())
        and bool(((native_skin.double().sum(-1)-1).abs()<=1e-5).all())
        and type(max_entries) is int and 1<=max_entries<=8_000_000
        and len(components)*(p+1)<=max_entries,"PART_SURFACE_DOMAIN")
    area_table=torch.zeros((len(components),p+1),dtype=torch.float64,device=dev)
    part=torch.where(part>=0,part,p)
    for lo in range(0,len(witness.faces),1024):
        faces=witness.faces[lo:lo+1024];x=witness.vertices[faces].double()
        area=.5*torch.linalg.vector_norm(torch.cross(x[:,1]-x[:,0],x[:,2]-x[:,0],dim=-1),dim=-1)
        _require(bool(torch.isfinite(area).all()) and bool((area>0).all()),"PART_SURFACE_DEGENERATE")
        weights=native_skin[faces].double().mean(1)*area[:,None]
        grouped=weights.new_zeros((len(faces),p+1))
        grouped.scatter_add_(1,part[None].expand(len(faces),j),weights)
        area_table.index_add_(0,inv[lo:lo+len(faces)],grouped)
    return dict(component_ids=components,part_mass=area_table[:,:p],unknown_mass=area_table[:,p],
        identity=dict(schema="BUSTED.NativeDeclaredPartSurfaceMeasure.v8",
            witness_sha256=witness.receipt_sha256(),axis_sha256=axis_sequence_digest_v1(sequence),
            native_skin_sha256=tensor_sha256_v1(native_skin),component_ids_sha256=tensor_sha256_v1(components),
            area_table_sha256=tensor_sha256_v1(area_table)),teacher_admission=False)
