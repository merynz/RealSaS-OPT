from __future__ import annotations

"""One content-addressed activation plan over existing canonical Mechanics.

The wire carries exact directed edges and input addresses, NOT trusted
registry rows or executable authority. Reopening reruns all individual courts
against externally resolved typed inputs. The current runtime supports at
most one surface domain; this program never silently drops another patch.
"""
from dataclasses import dataclass,asdict
from typing import Mapping
from .hashing import content_sha256
from .types import QualificationError
from .mechanics_rigid_socket_authority_v1 import RigidSocketDeclarationV1,CandidateRigidSocketDeclarationV1
from .mechanics_articulated_root_authority_v1 import ArticulatedRootDeclarationV1,CandidateArticulatedRootDeclarationV1
from .mechanics_source_qualified_surface_pin_v1 import SourceQualifiedOpenSurfacePinProgramV1
from .mechanics_candidate_open_pin_v1 import CandidateOpenPinDeclarationV1,AUTHORITY as PIN_AUTHORITY
from .mechanics_xpbd_surface_v1 import XPBDSurfacePolicyV1
from .mechanics_control_solver_v1 import ControlTransformIRV1

SCHEMA="RealSaS.Mechanics.AttachmentProgram.v1"
MAX_ATTACHMENTS=128


@dataclass(frozen=True)
class AttachmentProgramInputV1:
    attachment_id:str
    held_component_id:str
    holder_component_id:str
    mode:str
    declaration:RigidSocketDeclarationV1 | CandidateRigidSocketDeclarationV1 | ArticulatedRootDeclarationV1 | CandidateArticulatedRootDeclarationV1 | SourceQualifiedOpenSurfacePinProgramV1 | CandidateOpenPinDeclarationV1
    host_probe:tuple[ControlTransformIRV1,...]=()
    auxiliary_probe:tuple[ControlTransformIRV1,...]=()
    surface_policy:XPBDSurfacePolicyV1 | None=None

    def input_hash(self):
        return content_sha256(asdict(self))


@dataclass(frozen=True)
class AttachmentProgramContextV1:
    # This context is supplied by the trusted caller, never read from .rss.
    inputs:Mapping[str,AttachmentProgramInputV1]
    contact_registry:Mapping
    native_pin_registry:Mapping
    compiler_transport_registry:Mapping
    neural_rig_receipt:Mapping | None=None
    neural_skin_receipt:Mapping | None=None


def _parents(bundle):
    if bundle.mechanics is None:
        raise QualificationError("ATTACHMENT_PROGRAM_MECHANICS_REQUIRED")
    return {"mesh":bundle.mesh.mesh_lineage_hash,"rig":bundle.rig.rig_lineage_hash,
            "skin":bundle.skin.skin_lineage_hash,"mechanics":bundle.mechanics.mechanics_lineage_hash,
            "control":bundle.rig.control_program_hash}


def _resolve(bundle,addresses,context):
    if not isinstance(context,AttachmentProgramContextV1):
        raise QualificationError("ATTACHMENT_PROGRAM_TRUST_CONTEXT_REQUIRED")
    if (not isinstance(addresses,(list,tuple)) or not 1<=len(addresses)<=MAX_ATTACHMENTS
        or any(type(k) is not str or len(k)!=64 or any(c not in "0123456789abcdef" for c in k)
               for k in addresses) or len(set(addresses))!=len(addresses)):
        raise QualificationError("ATTACHMENT_PROGRAM_ADDRESS_DOMAIN")
    comps={v.component_id for v in bundle.mesh.vertices}
    rows=[]; graph={}; ids=set(); pin_count=0
    for address in addresses:
        x=context.inputs.get(address)
        if not isinstance(x,AttachmentProgramInputV1) or x.input_hash()!=address:
            raise QualificationError("ATTACHMENT_PROGRAM_INPUT_MISSING_OR_DRIFT")
        if (type(x.attachment_id) is not str or not x.attachment_id
            or x.attachment_id in ids or x.held_component_id in graph
            or x.held_component_id==x.holder_component_id
            or not {x.held_component_id,x.holder_component_id}.issubset(comps)):
            raise QualificationError("ATTACHMENT_PROGRAM_DIRECTED_GRAPH")
        ids.add(x.attachment_id);graph[x.held_component_id]=x.holder_component_id
        d=x.declaration
        if x.mode in ("RIGID_SOCKET","ARTICULATED_ROOT"):
            cls=(RigidSocketDeclarationV1,CandidateRigidSocketDeclarationV1) if x.mode=="RIGID_SOCKET" else (ArticulatedRootDeclarationV1,CandidateArticulatedRootDeclarationV1)
            if (not isinstance(d,cls) or
                (d.attachment_id,d.held_component_id,d.holder_component_id)!=
                (x.attachment_id,x.held_component_id,x.holder_component_id)
                or x.surface_policy is not None
                or (x.mode=="RIGID_SOCKET" and (x.host_probe or x.auxiliary_probe))):
                raise QualificationError("ATTACHMENT_PROGRAM_DECLARATION_DOMAIN")
        elif x.mode=="DEFORMABLE_PIN":
            pin_count+=1
            if isinstance(d,CandidateOpenPinDeclarationV1):
                if ((d.attachment_id,d.held_component_id,d.holder_component_id)!=
                    (x.attachment_id,x.held_component_id,x.holder_component_id)
                    or not isinstance(x.surface_policy,XPBDSurfacePolicyV1)
                    or not x.host_probe or x.auxiliary_probe):
                    raise QualificationError("ATTACHMENT_PROGRAM_CANDIDATE_PIN_DOMAIN")
                rows.append((address,x))
                continue
            if (not isinstance(d,SourceQualifiedOpenSurfacePinProgramV1)
                or d.canonical_component_id!=x.held_component_id
                or not isinstance(x.surface_policy,XPBDSurfacePolicyV1)
                or x.host_probe or x.auxiliary_probe):
                raise QualificationError("ATTACHMENT_PROGRAM_PIN_DOMAIN")
            # Old pin receipts bind a host chain, not a directed holder
            # component. Require independent explicit graph evidence here.
            receipt=context.native_pin_registry.get(d.source_qualification_key)
            if (not isinstance(receipt,Mapping)
                or receipt.get("attachment_id")!=x.attachment_id
                or receipt.get("holder_canonical_component_id")!=x.holder_component_id
                or receipt.get("directed_holder_independently_verified") is not True):
                raise QualificationError("ATTACHMENT_PROGRAM_PIN_HOLDER_EVIDENCE")
        else:
            raise QualificationError("ATTACHMENT_PROGRAM_MODE_UNKNOWN_ABSTAIN")
        rows.append((address,x))
    if pin_count>1:
        raise QualificationError("ATTACHMENT_PROGRAM_SINGLE_SURFACE_DOMAIN_BOUND")
    for start in graph:
        seen=set()
        while start in graph:
            if start in seen:
                raise QualificationError("ATTACHMENT_PROGRAM_GRAPH_CYCLE")
            seen.add(start);start=graph[start]
    return sorted(rows,key=lambda row:row[1].attachment_id)


def _stage(bundle,addresses,context,session=None):
    from .controllable_puppet_runtime_v1 import ControllablePuppetSessionV1
    rows=_resolve(bundle,addresses,context)
    stage=ControllablePuppetSessionV1(bundle)
    if session is not None:
        stage.control_states=dict(session.control_states)
        stage.view_index=session.view_index
        stage.active_attachments=dict(session.active_attachments)
        stage._mechanics_solver_mode=session._mechanics_solver_mode
        stage._pinned_contact_control_ids=session._pinned_contact_control_ids
        stage._pinned_world_targets=session._pinned_world_targets
    for _,x in rows:
        if x.mode=="RIGID_SOCKET":
            if isinstance(x.declaration,CandidateRigidSocketDeclarationV1):
                stage.enable_candidate_rigid_socket(declaration=x.declaration,
                    rig_receipt=context.neural_rig_receipt,skin_receipt=context.neural_skin_receipt)
            else:
                stage.enable_source_qualified_rigid_socket(declaration=x.declaration,
                    trusted_contact_registry=context.contact_registry)
        elif x.mode=="ARTICULATED_ROOT":
            if isinstance(x.declaration,CandidateArticulatedRootDeclarationV1):
                stage.enable_candidate_articulated_root(declaration=x.declaration,
                    rig_receipt=context.neural_rig_receipt,skin_receipt=context.neural_skin_receipt,
                    host_probe=x.host_probe,auxiliary_probe=x.auxiliary_probe)
            else:
                stage.enable_source_qualified_articulated_root(declaration=x.declaration,
                    trusted_contact_registry=context.contact_registry,host_probe=x.host_probe,
                    auxiliary_probe=x.auxiliary_probe)
        elif isinstance(x.declaration,CandidateOpenPinDeclarationV1):
            stage.enable_candidate_open_surface(declaration=x.declaration,
                rig_receipt=context.neural_rig_receipt,skin_receipt=context.neural_skin_receipt,
                host_probe=x.host_probe,policy=x.surface_policy)
        else:
            stage.enable_source_qualified_open_surface(program=x.declaration,
                trusted_native_pin_registry=context.native_pin_registry,
                trusted_compiler_transport_registry=context.compiler_transport_registry,
                policy=x.surface_policy)
    # Runtime consequence is checked before the staged program is exposed.
    stage.frame()
    payload={"schema":SCHEMA,"parents":_parents(bundle),
        "edges":[{"attachment_id":x.attachment_id,"held_component_id":x.held_component_id,
            "holder_component_id":x.holder_component_id,"mode":x.mode,"input_sha256":key,
            **({"authority":"COMPILER_RUNTIME_HYPOTHESIS_NOT_SOURCE_CONTACT"}
               if isinstance(x.declaration,(CandidateRigidSocketDeclarationV1,CandidateArticulatedRootDeclarationV1)) else
               {"authority":PIN_AUTHORITY} if isinstance(x.declaration,CandidateOpenPinDeclarationV1) else {})}
            for key,x in rows],
        "product_release_admission":False,"source_material_truth_claimed":False}
    payload["program_sha256"]=content_sha256(payload)
    return stage,payload


def compile_attachment_program_v1(bundle,*,input_addresses,context):
    """Compile explicitly supplied evidence, never infer modes from category."""
    _,program=_stage(bundle,input_addresses,context)
    return program


def activate_attachment_program_v1(session,program,*,context):
    if (type(program) is not dict or program.get("schema")!=SCHEMA
        or program.get("parents")!=_parents(session.bundle)
        or program.get("program_sha256")!=content_sha256(
            {k:v for k,v in program.items() if k!="program_sha256"})
        or type(program.get("edges")) is not list
        or any(type(e) is not dict or "input_sha256" not in e for e in program["edges"])):
        raise QualificationError("ATTACHMENT_PROGRAM_WIRE_DRIFT")
    # No partial graph mutation or implicit replacement of dynamic state.
    if (session._rigid_socket_activations or session._articulated_root_activations
        or session._xpbd_surface_domain is not None or session._xpbd_domain is not None):
        raise QualificationError("ATTACHMENT_PROGRAM_CLEAN_ACTIVATION_REQUIRED")
    stage,replayed=_stage(session.bundle,[e["input_sha256"] for e in program["edges"]],context,session)
    if replayed!=program:
        raise QualificationError("ATTACHMENT_PROGRAM_REPLAY_DRIFT")
    session._rigid_socket_activations=stage._rigid_socket_activations
    session._articulated_root_activations=stage._articulated_root_activations
    session._source_pin_activation=stage._source_pin_activation
    session._candidate_pin_activation=stage._candidate_pin_activation
    session._xpbd_surface_domain=stage._xpbd_surface_domain
    session._xpbd_surface_policy=stage._xpbd_surface_policy
    session._xpbd_surface_state=stage._xpbd_surface_state
    from copy import deepcopy
    # Do not expose the mutable stored wire by reference to the caller.
    session._attachment_program=deepcopy(replayed)
    return deepcopy(replayed)
