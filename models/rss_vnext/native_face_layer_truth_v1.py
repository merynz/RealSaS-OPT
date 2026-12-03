from __future__ import annotations

"""Native-face provenance for qualified layered TESSA source supervision.

This is a teacher-only court.  The source mesh and native face labels are
independent of student H(x), TESSA mesh, render guesses and generated views.
Source samples must replay from original triangle barycentric addresses.
Coincident body/cape positions remain distinct via FACE address, not XYZ.
"""
from dataclasses import dataclass
from hashlib import sha256
import json

import torch
from torch import Tensor

SCHEMA = "RealSaS.RSSvNext.NativeFaceBarycentricLayerTruth.v1"


def tensor_sha256_v1(t: Tensor) -> str:
    c=t.detach().contiguous().cpu()
    header=json.dumps(
        {"shape":list(c.shape),"dtype":str(c.dtype)},
        separators=(",",":"),sort_keys=True,
    ).encode()
    return sha256(header+b"\x00"+c.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def qualified_incidence_faces_v1(vertices:Tensor, faces:Tensor, face_component_ids:Tensor,
                                  representatives:Tensor)->Tensor:
    """Replay explicit source incidence only; never infer equivalence from XYZ."""
    n=len(vertices)
    if (representatives.shape!=(n,) or representatives.dtype!=torch.long
        or representatives.device!=vertices.device or bool((representatives<0).any())
        or int(representatives.max())>=n
        or not torch.equal(representatives[representatives],representatives)
        or not torch.equal(vertices[representatives],vertices)):
        raise ValueError("RSS_VNEXT_NATIVE_INCIDENCE_REPRESENTATIVE_DOMAIN")
    mapped=representatives[faces]
    if bool(((mapped[:,0]==mapped[:,1])|(mapped[:,1]==mapped[:,2])|(mapped[:,2]==mapped[:,0])).any()):
        raise ValueError("RSS_VNEXT_NATIVE_INCIDENCE_DEGENERATE_FACE")
    flat=mapped.reshape(-1)
    values=face_component_ids.repeat_interleave(3)
    lo=torch.full((n,),2**62,device=vertices.device,dtype=torch.long)
    hi=torch.full_like(lo,-1)
    lo.scatter_reduce_(0,flat,values,reduce="amin",include_self=True)
    hi.scatter_reduce_(0,flat,values,reduce="amax",include_self=True)
    if bool((lo[hi>=0]!=hi[hi>=0]).any()):
        raise ValueError("RSS_VNEXT_NATIVE_INCIDENCE_CROSS_COMPONENT")
    return mapped


@dataclass(frozen=True)
class NativeFaceLayerSamplesV1:
    vertices: Tensor                    # [N,3] native source mesh, NOT predictions
    faces: Tensor                       # [F,3] exact source indexed face IDs
    face_layer_ids: Tensor              # [F] material/part audited role mapping
    face_component_ids: Tensor          # [F] independently extracted connectivity
    sample_face_ids: Tensor             # [M] original face indices, never nearest
    sample_barycentric: Tensor          # [M,3] SOURCE triangle barycentric
    source_asset_sha256: str            # independently verified source bytes
    layer_namespace_sha256: str         # canonical semantic role mapping
    # Optional geometric incidence only, expressed in original vertex IDs.
    # Never replace native render indices, corner attributes or skin rows.
    incidence_vertex_representatives: Tensor | None = None
    incidence_evidence_sha256: str = ""

    def incidence_receipt_fields(self) -> dict:
        if self.incidence_vertex_representatives is None:
            if self.incidence_evidence_sha256:
                raise ValueError("RSS_VNEXT_NATIVE_INCIDENCE_EVIDENCE_WITHOUT_MAP")
            return {}
        if (not isinstance(self.incidence_vertex_representatives,Tensor)
            or type(self.incidence_evidence_sha256) is not str
            or len(self.incidence_evidence_sha256)!=64
            or any(c not in "0123456789abcdef" for c in self.incidence_evidence_sha256)):
            raise ValueError("RSS_VNEXT_NATIVE_INCIDENCE_INDEPENDENT_EVIDENCE_REQUIRED")
        return {
            "source_native_incidence_independently_verified":True,
            "source_native_incidence_evidence_sha256":self.incidence_evidence_sha256,
            "source_native_incidence_map_sha256":tensor_sha256_v1(self.incidence_vertex_representatives),
        }

    def incidence_faces(self) -> Tensor:
        # Coordinates and raw source face order remain identical. This
        # method is a replay operator, not independent admission by itself.
        fields=self.incidence_receipt_fields()
        if not fields:
            return self.faces
        return qualified_incidence_faces_v1(self.vertices,self.faces,
            self.face_component_ids,self.incidence_vertex_representatives)

    def tensors(self) -> dict[str,Tensor]:
        return {k:v for k,v in vars(self).items() if isinstance(v,Tensor)}

    def receipt_sha256(self) -> str:
        payload={k:tensor_sha256_v1(v) for k,v in self.tensors().items()}
        payload.update({
            "schema":SCHEMA,
            "source_asset_sha256":self.source_asset_sha256,
            "layer_namespace_sha256":self.layer_namespace_sha256,
            **self.incidence_receipt_fields(),
        })
        return sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    def replay(self) -> tuple[Tensor,Tensor,Tensor]:
        """Exact source XYZ and native layer/component targets by face address.

        Verifies native faces cannot mix layers/components on shared indexed
        vertices; disconnected shells with identical XYZ remain distinct.
        """
        v,f,l,c,ids,b = (
            self.vertices,self.faces,self.face_layer_ids,
            self.face_component_ids,self.sample_face_ids,
            self.sample_barycentric,
        )
        if (v.ndim!=2 or v.shape[-1]!=3 or len(v)<3
            or f.ndim!=2 or f.shape[-1]!=3 or len(f)<1
            or f.dtype!=torch.long or l.shape!=(len(f),)
            or c.shape!=(len(f),) or l.dtype!=torch.long
            or c.dtype!=torch.long or ids.ndim!=1
            or ids.dtype!=torch.long or not len(ids)
            or b.shape!=(len(ids),3) or not torch.is_floating_point(b)
            or any(t.device!=v.device for t in (f,l,c,ids,b))
            or not torch.is_floating_point(v)
            or not bool(torch.isfinite(v).all())
            or not bool(torch.isfinite(b).all())
            or bool((f<0).any()) or int(f.max())>=len(v)
            or bool((l<0).any()) or bool((c<0).any())
            or bool((ids<0).any()) or int(ids.max())>=len(f)
            or bool((b < -1.e-7).any()) or bool((b > 1+1.e-7).any())
            or not bool(torch.allclose(
                b.sum(-1),torch.ones_like(b[:,0]),atol=1e-6,rtol=0,
            ))
            or v.dtype!=b.dtype
            or not all(type(s) is str and len(s)==64 and all(
                ch in "0123456789abcdef" for ch in s
            ) for s in (self.source_asset_sha256,self.layer_namespace_sha256))
        ):
            raise ValueError("RSS_VNEXT_NATIVE_FACE_BARYCENTRIC_DOMAIN")
        if bool((
            (f[:,0]==f[:,1]) | (f[:,1]==f[:,2]) | (f[:,2]==f[:,0])
        ).any()):
            raise ValueError("RSS_VNEXT_NATIVE_FACE_INDEX_DEGENERATE")
        # Indexed face sharing is decisive; matching 3D positions are NOT.
        # A common indexed vertex may not silently become cloth and body.
        min_layer=torch.full((len(v),),2**62,device=v.device,dtype=torch.long)
        max_layer=torch.full((len(v),),-1,device=v.device,dtype=torch.long)
        min_comp=min_layer.clone()
        max_comp=max_layer.clone()
        flat=f.reshape(-1)
        for values,lo,hi in ((l,min_layer,max_layer),(c,min_comp,max_comp)):
            expanded=values.repeat_interleave(3)
            lo.scatter_reduce_(0,flat,expanded,reduce="amin",include_self=True)
            hi.scatter_reduce_(0,flat,expanded,reduce="amax",include_self=True)
        present=max_layer>=0
        if (not bool(present.all())
            or not bool(torch.equal(min_layer,max_layer))
            or not bool(torch.equal(min_comp,max_comp))):
            raise ValueError("RSS_VNEXT_NATIVE_FACE_CROSS_LAYER_OR_COMPONENT")
        self.incidence_faces()
        tri=v[f[ids]]
        areas=torch.linalg.vector_norm(
            torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),
            dim=-1,
        )
        if not bool((areas>1e-11).all()):
            raise ValueError("RSS_VNEXT_NATIVE_FACE_SAMPLE_DEGENERATE")
        xyz=(tri*b.unsqueeze(-1)).sum(dim=1)
        return xyz,l[ids],c[ids]


def validate_native_face_samples_v1(
    witness: NativeFaceLayerSamplesV1 | None,
    *, source_xyz: Tensor, source_layer_ids: Tensor,
    source_component_ids: Tensor,source_asset_sha256: str,
    layer_namespace_sha256: str,receipt: dict,
    tolerance: float = 2.e-5,
) -> None:
    if not isinstance(witness,NativeFaceLayerSamplesV1):
        raise ValueError("RSS_VNEXT_LAYER_NATIVE_FACE_WITNESS_REQUIRED")
    if (
        witness.source_asset_sha256!=source_asset_sha256
        or witness.layer_namespace_sha256!=layer_namespace_sha256
        or receipt.get("source_native_face_witness_schema")!=SCHEMA
        or receipt.get("source_native_face_witness_sha256")
            !=witness.receipt_sha256()
        or receipt.get("source_native_face_witness_derivation")
            !="SOURCE_NATIVE_INDEXED_TRIANGLE_BARYCENTRIC_NOT_STUDENT"
        or any(receipt.get(k)!=v for k,v in witness.incidence_receipt_fields().items())
    ):
        raise ValueError("RSS_VNEXT_LAYER_NATIVE_FACE_RECEIPT_DRIFT")
    reconstructed,layers,components=witness.replay()
    if (
        source_xyz.shape!=reconstructed.shape
        or source_xyz.device!=reconstructed.device
        or source_xyz.dtype!=reconstructed.dtype
        or not bool(torch.allclose(
            reconstructed,source_xyz,atol=tolerance,rtol=0,
        ))
        or not torch.equal(layers,source_layer_ids)
        or not torch.equal(components,source_component_ids)
    ):
        raise ValueError("RSS_VNEXT_LAYER_NATIVE_FACE_REPLAY_MISMATCH")



@dataclass(frozen=True)
class NativeEdgeEventsV1:
    """Bounded source-only intersection oracle, NOT learned or SMT output.

    Row address is (canonical lattice edge, original source face).
    Keep equal-t hits from distinct sheets. A non-ambiguous edge has a
    complete strict-interior hit list *for the supplied qualified faces*.
    Edge completeness does not certify the interior of a tetrahedron.
    """
    edge_ids: Tensor                 # local row in submitted edge chunk
    edge_vertices: Tensor            # global canonical endpoint IDs
    source_witness_sha256: str
    lattice_sha256: str
    edge_table_sha256: str
    face_ids: Tensor
    t: Tensor
    barycentric: Tensor
    xyz: Tensor
    normals: Tensor
    layer_ids: Tensor
    component_ids: Tensor
    ambiguous_edges: Tensor


@torch.no_grad()
def measure_native_edge_events_v1(witness:NativeFaceLayerSamplesV1,*,
                                  lattice_xyz:Tensor,edges:Tensor,
                                  max_pairs:int=262144)->NativeEdgeEventsV1:
    """Exhaustive FP64 segment/triangle oracle for small diagnostic chunks.

    Edge endpoints must be canonical global indices. No XYZ welding,
    t deduplication, SDF sign, or assumed component/attachment identity.
    Coplanar, near-parallel, boundary and endpoint coincidences HOLD;
    do not manufacture a crossing or silently turn uncertainty into zero.
    Source rights/completeness and scalable BVH production are separate.
    """
    if not isinstance(witness,NativeFaceLayerSamplesV1):
        raise ValueError("NATIVE_EDGE_EVENT_SOURCE_REQUIRED")
    witness.replay()
    v,f=witness.vertices,witness.faces
    if (lattice_xyz.ndim!=2 or lattice_xyz.shape[-1]!=3
        or not lattice_xyz.is_floating_point()
        or not bool(torch.isfinite(lattice_xyz).all())
        or edges.ndim!=2 or edges.shape[-1]!=2 or edges.dtype!=torch.long
        or not len(edges) or len(lattice_xyz)<2
        or edges.device!=v.device or lattice_xyz.device!=v.device
        or bool((edges<0).any()) or int(edges.max())>=len(lattice_xyz)
        or bool((edges[:,0]>=edges[:,1]).any())
        or len(torch.unique(edges,dim=0))!=len(edges)
        or type(max_pairs) is not int or max_pairs<1
        or len(edges)*len(f)>max_pairs):
        raise ValueError("NATIVE_EDGE_EVENT_ADDRESS_OR_BUDGET")
    a,b=lattice_xyz.double()[edges].unbind(1)
    d=b-a
    tri=v.double()[f]
    p=tri[:,0]
    u=tri[:,1]-p
    w=tri[:,2]-p
    n=torch.linalg.cross(u,w,dim=-1)
    norm=n.norm(dim=-1)
    if bool((norm<=1.e-12).any()) or bool((d.norm(dim=-1)<=1.e-12).any()):
        raise ValueError("NATIVE_EDGE_EVENT_DEGENERATE_DOMAIN")
    normal=n/norm[:,None]
    eps=1.e-9
    lo,hi=tri.amin(1),tri.amax(1)
    overlap=((torch.maximum(a,b)[:,None]>=lo[None]-eps)
             &(torch.minimum(a,b)[:,None]<=hi[None]+eps)).all(-1)
    da=((a[:,None]-p[None])*normal[None]).sum(-1)
    db=((b[:,None]-p[None])*normal[None]).sum(-1)
    denom=db-da
    near_parallel=denom.abs()<=eps
    near_plane=(torch.minimum(da,db)<=eps)&(torch.maximum(da,db)>=-eps)
    ambiguous=overlap & near_parallel & near_plane
    t=-da/torch.where(near_parallel,torch.ones_like(denom),denom)
    # Stable area-coordinate formulation, evaluated only in the segment's
    # bounding support. Face-boundary hits are conservatively ambiguous.
    hit_xyz=a[:,None]+t[...,None]*d[:,None]
    r=hit_xyz-p[None]
    beta=(torch.linalg.cross(r,w[None],dim=-1)*normal[None]).sum(-1)/norm[None]
    gamma=(torch.linalg.cross(u[None],r,dim=-1)*normal[None]).sum(-1)/norm[None]
    bary=torch.stack((1-beta-gamma,beta,gamma),dim=-1)
    candidate=(overlap & ~near_parallel & (t>=-eps)&(t<=1+eps)
               &(bary>=-eps).all(-1)&(bary<=1+eps).all(-1))
    strict=(t>eps)&(t<1-eps)&(bary>eps).all(-1)
    ambiguous=ambiguous | (candidate & ~strict)
    ei,fi=torch.where(candidate & strict)
    # Stable order: edge ID, t, original face ID. Equal positions never
    # imply equal surface identity. Upstream SMT may not accept tied t.
    order=torch.argsort(t[ei,fi],stable=True)
    order=order[torch.argsort(ei[order],stable=True)]
    ei,fi=ei[order],fi[order]
    return NativeEdgeEventsV1(ei,edges[ei],witness.receipt_sha256(),
        tensor_sha256_v1(lattice_xyz),tensor_sha256_v1(edges),fi,
        t[ei,fi],bary[ei,fi],hit_xyz[ei,fi],
        normal[fi],witness.face_layer_ids[fi],witness.face_component_ids[fi],
        ambiguous.any(-1))


def replay_native_edge_attribute_v1(witness:NativeFaceLayerSamplesV1,
                                    events:NativeEdgeEventsV1,values:Tensor)->Tensor:
    """Replay indexed source attributes, not a student-mesh transfer.

    For skin, values are native vertex weight rows. For a posed surface,
    values MUST be vertex LBS outputs before barycentric interpolation.
    """
    if (values.ndim<2 or len(values)!=len(witness.vertices)
        or not values.is_floating_point() or values.device!=witness.vertices.device
        or not bool(torch.isfinite(values).all())):
        raise ValueError("NATIVE_EDGE_EVENT_ATTRIBUTE_DOMAIN")
    if (not isinstance(events,NativeEdgeEventsV1)
        or events.source_witness_sha256!=witness.receipt_sha256()
        or events.face_ids.ndim!=1 or events.face_ids.dtype!=torch.long
        or events.face_ids.device!=values.device
        or bool(((events.face_ids<0)|(events.face_ids>=len(witness.faces))).any())
        or events.barycentric.shape!=(len(events.face_ids),3)
        or events.barycentric.device!=values.device
        or not bool(torch.isfinite(events.barycentric).all())
        or bool((events.barycentric<0).any())
        or not torch.allclose(events.barycentric.sum(-1),torch.ones_like(events.barycentric[:,0]),atol=1.e-9,rtol=0.)):
        raise ValueError("NATIVE_EDGE_EVENT_SOURCE_ADDRESS_DRIFT")
    native_xyz=(witness.vertices.double()[witness.faces[events.face_ids]]*events.barycentric[...,None]).sum(1)
    if events.xyz.shape!=native_xyz.shape or not torch.allclose(events.xyz,native_xyz,atol=1.e-8,rtol=0.):
        raise ValueError("NATIVE_EDGE_EVENT_SOURCE_ADDRESS_DRIFT")
    corners=values[witness.faces[events.face_ids]]
    weight=events.barycentric.to(values.dtype).reshape(
        len(corners),3,*([1]*(values.ndim-1)))
    return (corners*weight).sum(1)

__all__=[
    "SCHEMA","NativeFaceLayerSamplesV1","tensor_sha256_v1",
    "validate_native_face_samples_v1","qualified_incidence_faces_v1",
    "NativeEdgeEventsV1","measure_native_edge_events_v1","replay_native_edge_attribute_v1",
]
