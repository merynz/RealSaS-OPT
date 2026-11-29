from __future__ import annotations

"""Loss-only native component correspondence for automatic same-H M0/M*.

The live Hungarian UDF/SDF/kind assignment identifies source rows. The
candidate's slots and indices remain untouched. Never match by nearest XYZ
across components or claim a student slot is an independent source label.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .component_conditioned_udf_v1 import KIND_CLOSED,KIND_OPEN,SourceNativeComponentUDFFitV1
from .native_face_layer_truth_v1 import validate_native_face_samples_v1,tensor_sha256_v1
from .sparse_scope_field_training_v1 import SparseScopeFieldTeacherV1
from .native_layer_open_boundary_v1 import exact_open_boundary_edges_v1,validate_native_open_boundary_v1
from .automatic_component_seed_v1 import CLOSED,OPEN

@dataclass(frozen=True)
class NativeComponentSourceCourtV1:
    student_layer_ids:Tensor # compatibility name for loss grouping ONLY
    source_component_ids:Tensor
    student_to_native:tuple[int,...]
    native_boundary_by_student:tuple[Tensor,...]
    kinds:tuple[str,...]

    @property
    def layer_count(self):
        return len(self.student_to_native)

    def grouped(self,student_indices,source_indices):
        groups=[]
        for i,native in enumerate(self.student_to_native):
            si=student_indices[self.student_layer_ids[student_indices]==i]
            ti=source_indices[self.source_component_ids[source_indices]==native]
            if not len(si) or not len(ti):
                raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_SAMPLE_COVERAGE_ABSTAIN")
            groups.append((si,ti))
        return tuple(groups)

def _inventory_addresses_v1(inventory):
    if isinstance(inventory,SparseScopeFieldTeacherV1):
        return inventory.scope_ids,inventory.scope_kind
    return inventory.source_component_native_ids,inventory.source_component_open_kind


def qualify_native_component_source_v1(*,teacher,inventory,receipt):
    if not isinstance(inventory,(SourceNativeComponentUDFFitV1,SparseScopeFieldTeacherV1)):
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_INVENTORY_REQUIRED")
    inventory.validate()
    w=teacher.native_face_layer_samples
    ids,kinds=_inventory_addresses_v1(inventory)
    if isinstance(inventory,SparseScopeFieldTeacherV1):
        signed_rows=inventory.scope_rows[inventory.sdf_mask].unique()
        closed_rows=torch.where(kinds==KIND_CLOSED)[0]
        qualified=(inventory.inventory_complete
            and bool(((kinds==KIND_OPEN)|(kinds==KIND_CLOSED)).all())
            and inventory.scope_rows.unique().numel()==len(ids)
            and bool(torch.isin(closed_rows,signed_rows).all())
            and receipt.get("source_native_scope_ids_sha256")==tensor_sha256_v1(ids))
    else:
        qualified=(inventory.independently_complete_inventory
            and inventory.source_asset_sha256==teacher.source_asset_sha256
            and (not bool((kinds==KIND_CLOSED).any()) or (
                inventory.source_component_sdf_mask is not None
                and bool(inventory.source_component_sdf_mask[kinds==KIND_CLOSED].any(-1).all())))
            and receipt.get("source_native_component_inventory_sha256")==inventory.native_component_inventory_sha256)
    if not qualified or ids is None or w is None or teacher.source_component_ids is None:
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_INVENTORY_REQUIRED")
    _,layers,components=w.replay()
    validate_native_face_samples_v1(
        w,source_xyz=teacher.source_xyz,
        source_layer_ids=layers if teacher.source_layer_ids is None else teacher.source_layer_ids,
        source_component_ids=teacher.source_component_ids,
        source_asset_sha256=teacher.source_asset_sha256,
        layer_namespace_sha256=w.layer_namespace_sha256,receipt=receipt,
    )
    if (set(ids.tolist())!=set(w.face_component_ids.unique().tolist())
        or set(ids.tolist())!=set(components[teacher.source_point_mask].unique().tolist())):
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_INVENTORY_COVERAGE")
    if bool((kinds==KIND_OPEN).any()):
        validate_native_open_boundary_v1(
            teacher.native_open_boundary,w,
            source_boundary_xyz=teacher.source_boundary_xyz,
            source_boundary_mask=teacher.source_boundary_mask,
            source_asset_sha256=teacher.source_asset_sha256,
            layer_namespace_sha256=w.layer_namespace_sha256,receipt=receipt,
        )
    elif (teacher.native_open_boundary is not None or teacher.source_boundary_xyz is not None
          or teacher.source_boundary_mask is not None):
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_CLOSED_HEM_CONTRADICTION")
    hems={}
    for row,native in enumerate(ids.tolist()):
        f=w.faces[w.face_component_ids==native]
        border=exact_open_boundary_edges_v1(f)
        opened=int(kinds[row])==KIND_OPEN
        if opened:
            degree=torch.bincount(border.flatten(),minlength=len(w.vertices))
            if len(border)<3 or not bool((degree[degree>0]==2).all()):
                raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_OPEN_TOPOLOGY")
        elif len(border):
            raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_CLOSED_TOPOLOGY")
        hems[native]=w.vertices[border.unique(sorted=True)].detach()
    return hems

def bind_native_component_slots_v1(*,mesh,proposal,teacher,inventory,
                                  matched_predicted_slots,receipt):
    hems=qualify_native_component_source_v1(teacher=teacher,inventory=inventory,receipt=receipt)
    ids,kinds=_inventory_addresses_v1(inventory)
    if (type(matched_predicted_slots) is not tuple
        or len(matched_predicted_slots)!=len(ids)
        or len(set(matched_predicted_slots))!=len(matched_predicted_slots)):
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_ASSIGNMENT_DOMAIN")
    slot_to_row={slot:i for i,slot in enumerate(matched_predicted_slots)}
    if set(slot_to_row)!=set(proposal.slots):
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_SOURCE_SLOT_DISAGREEMENT")
    student=mesh.vertex_component_ids
    if (mesh.seeded_surface.vertex_layer_ids is not None
        or not torch.equal(student.unique(sorted=True),torch.arange(len(proposal.slots),device=student.device))
        or not torch.equal(mesh.seeded_surface.vertex_component_ids[:proposal.seed.original_vertex_count],proposal.seed.vertex_component_ids)
        or not torch.equal(mesh.seeded_surface.original_faces,proposal.seed.original_faces)):
        raise ValueError("RSS_VNEXT_NATIVE_COMPONENT_STUDENT_ADDRESS_DRIFT")
    matched=[]
    for slot,kind in zip(proposal.slots,proposal.kinds):
        row=slot_to_row[slot]
        expected=OPEN if int(kinds[row])==KIND_OPEN else CLOSED
        if kind!=expected:
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_SOURCE_KIND_DISAGREEMENT")
        matched.append(int(ids[row]))
    return NativeComponentSourceCourtV1(
        student,teacher.source_component_ids,tuple(matched),
        tuple(hems[i] for i in matched),proposal.kinds,
    )
