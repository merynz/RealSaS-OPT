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
    # A zero-element tensor has an empty byte payload regardless of its
    # storage stride. NumPy-backed empty tensors may have stride zero,
    # which PyTorch refuses to reinterpret as uint8 even though no bytes
    # need to be read. Preserve the original dtype/shape hash ABI.
    payload=b"" if c.numel()==0 else c.reshape(-1).view(torch.uint8).numpy().tobytes()
    return sha256(header+b"\x00"+payload).hexdigest()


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

    def explicit_topology_targets_v1(self) -> dict:
        """Native explicit AE target, no student correspondence.

        Raw vertex/corner addresses retain seams, skin and UV identity.
        Independently qualified incidence is a SECOND relation over those
        same raw source IDs, never permission to collapse the vertex bank.
        All face/edge targets derive from source bytes; the returned digest
        binds them to the existing witness, not independent admission.
        """
        self.replay()
        def edges(f):
            return torch.unique(torch.cat((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
                                .sort(dim=-1).values,dim=0,sorted=True)
        incidence=self.incidence_faces()
        return {"vertex_count":len(self.vertices),"oriented_faces":self.faces,
                "raw_edges":edges(self.faces),"incidence_edges":edges(incidence),
                "incidence_faces":incidence,
                "source_witness_sha256":self.receipt_sha256()}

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


@dataclass(frozen=True)
class NativeFaceGeometryCandidateV1:
    """Unqualified source geometry for the native TRS diagnostic route only.

    No layer ID, semantic namespace, physical instance, or admission receipt.
    All source rows survive unless an explicit, separately replayed actor
    domain is provided. Carrier HOLD never deletes geometry.
    """
    vertices: Tensor
    faces: Tensor
    face_component_ids: Tensor
    sample_face_ids: Tensor
    sample_barycentric: Tensor
    source_asset_sha256: str
    source_candidate_sha256: str
    actor_domain_sha256: str | None = None

    @property
    def incidence_vertex_representatives(self):
        # No independently qualified seam quotient is supplied here.
        return None

    def receipt_sha256(self) -> str:
        payload={k:tensor_sha256_v1(v) for k,v in vars(self).items() if isinstance(v,Tensor)}
        payload.update(schema="BUSTED.NativeFaceGeometryCandidate.v1",
                       source_asset_sha256=self.source_asset_sha256,
                       source_candidate_sha256=self.source_candidate_sha256,
                       teacher_admission=False)
        # Legacy full-source candidate identities remain byte-identical.
        if self.actor_domain_sha256 is not None:
            payload["actor_domain_sha256"]=self.actor_domain_sha256
        return sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    def replay_geometry_v1(self) -> tuple[Tensor,Tensor]:
        v,f,c,ids,b=self.vertices,self.faces,self.face_component_ids,self.sample_face_ids,self.sample_barycentric
        if (v.ndim!=2 or v.shape[-1]!=3 or len(v)<3 or not v.is_floating_point()
                or f.ndim!=2 or f.shape[-1]!=3 or not len(f) or f.dtype!=torch.long
                or c.shape!=(len(f),) or c.dtype!=torch.long
                or ids.ndim!=1 or not len(ids) or ids.dtype!=torch.long
                or b.shape!=(len(ids),3) or b.dtype!=v.dtype
                or any(t.device!=v.device for t in (f,c,ids,b))
                or not bool(torch.isfinite(v).all() and torch.isfinite(b).all())
                or bool((f<0).any()) or int(f.max())>=len(v) or bool((c<0).any())
                or bool((ids<0).any()) or int(ids.max())>=len(f)
                or bool(((b< -1.e-7)|(b>1+1.e-7)).any())
                or not torch.allclose(b.sum(-1),torch.ones_like(b[:,0]),atol=1e-6,rtol=0.)
                or not all(type(s) is str and len(s)==64 and all(ch in "0123456789abcdef" for ch in s)
                           for s in (self.source_asset_sha256,self.source_candidate_sha256))
                or (self.actor_domain_sha256 is not None and
                    (type(self.actor_domain_sha256) is not str or len(self.actor_domain_sha256)!=64
                     or any(ch not in "0123456789abcdef" for ch in self.actor_domain_sha256)))):
            raise ValueError("NATIVE_GEOMETRY_CANDIDATE_DOMAIN")
        if bool(((f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0])).any()):
            raise ValueError("NATIVE_GEOMETRY_CANDIDATE_DEGENERATE_INDEX")
        flat=f.reshape(-1); values=c.repeat_interleave(3)
        lo=torch.full((len(v),),2**62,device=v.device,dtype=torch.long)
        hi=torch.full_like(lo,-1)
        lo.scatter_reduce_(0,flat,values,reduce="amin",include_self=True)
        hi.scatter_reduce_(0,flat,values,reduce="amax",include_self=True)
        if not bool((hi>=0).all()) or not torch.equal(lo,hi):
            raise ValueError("NATIVE_GEOMETRY_CANDIDATE_COMPONENT_DRIFT")
        tri=v[f[ids]]
        area=torch.linalg.vector_norm(torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1)
        if not bool((area>1.e-11).all()):
            raise ValueError("NATIVE_GEOMETRY_CANDIDATE_DEGENERATE_SAMPLE")
        return (tri*b.unsqueeze(-1)).sum(1),c[ids]

    def explicit_topology_targets_v1(self) -> dict:
        self.replay_geometry_v1()
        f=self.faces
        edges=torch.unique(torch.cat((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])).sort(dim=-1).values,dim=0,sorted=True)
        return dict(vertex_count=len(self.vertices),oriented_faces=f,raw_edges=edges,
                    incidence_edges=edges,incidence_faces=f,source_witness_sha256=self.receipt_sha256())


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


@dataclass(frozen=True)
class NativeTetPatchesV1:
    """Source-only positive-area clipped fragments, never a student mesh.

    A fragment is an original face intersected with one tetrahedron.
    Do not identify disconnected fragments by coordinates or by layer.
    Polygon vertices retain ORIGINAL triangle barycentric coordinates.
    The count of strict edge vertices is descriptive, not a coverage proof
    for an entire connected sheet or an SMT reconstruction.
    """
    tet_ids: Tensor
    tet_vertices: Tensor
    face_ids: Tensor
    offsets: Tensor
    barycentric: Tensor
    tet_barycentric: Tensor
    xyz: Tensor
    area: Tensor
    strict_edge_vertices: Tensor
    patch_group_ids: Tensor          # cell-local, layer/component-qualified connectivity
    patch_adjacency: Tensor          # [A,2], fragment row pairs, NOT physical attachments
    layer_ids: Tensor
    component_ids: Tensor
    ambiguous_tets: Tensor
    source_witness_sha256: str
    lattice_sha256: str
    tet_table_sha256: str


def _clip_native_triangle_barycentric_v1(corner_tet_bary:Tensor):
    """Sutherland-Hodgman in source barycentric coordinates (CPU FP64)."""
    poly=list(torch.eye(3,dtype=torch.float64))
    for axis in range(4):
        if not poly:
            break
        out=[]
        a=poly[-1]
        da=a@corner_tet_bary[:,axis]
        for b in poly:
            db=b@corner_tet_bary[:,axis]
            ina,inb=bool(da>=0),bool(db>=0)
            if ina!=inb:
                # Strict sign change, with endpoint coincidences retained
                # exactly. No artificially displaced boundary vertices.
                t=da/(da-db)
                out.append(a+t*(b-a))
            if inb:
                out.append(b)
            a,da=b,db
        # Remove consecutive *same source barycentric* vertices only.
        # Never merge different faces or components at identical XYZ.
        poly=[]
        for row in out:
            if not poly or not torch.equal(row,poly[-1]):
                poly.append(row)
        if len(poly)>1 and torch.equal(poly[0],poly[-1]):
            poly.pop()
    return torch.stack(poly) if poly else corner_tet_bary.new_empty((0,3))


def _native_tet_patch_groups_v1(witness:NativeFaceLayerSamplesV1,ci:Tensor,fi:Tensor,
                               offsets:list[int],barys:list[Tensor],ambiguous:Tensor):
    """Connected clipped fragments via proven shared source EDGE intervals.

    Same global component does not imply same connected patch inside a tet.
    A shared source point, identical XYZ, or an edge outside the cell does
    not connect fragments. Preserve layer boundaries. Nonmanifold local
    edge support and inconsistent interval replay are ambiguous, not welds.
    """
    from collections import defaultdict
    incidence=witness.incidence_faces()
    parent=list(range(len(fi)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    groups=defaultdict(list)
    eps=1.e-9
    for row,(cell,face,bary) in enumerate(zip(ci.tolist(),fi.tolist(),barys)):
        ids=incidence[face].tolist()
        layer=int(witness.face_layer_ids[face])
        component=int(witness.face_component_ids[face])
        for opp in range(3):
            a,b=[k for k in range(3) if k!=opp]
            if ids[a]>ids[b]:
                a,b=b,a
            on=bary[:,opp].abs()<=eps
            if int(on.sum())<2:
                continue
            # Parameter on the oriented original source edge; normalized
            # to compensate only floating residual on the third corner.
            ab=bary[on][:,[a,b]]
            t=ab[:,1]/ab.sum(-1)
            lo,hi=float(t.min()),float(t.max())
            if hi-lo<=eps:
                continue
            groups[(cell,layer,component,ids[a],ids[b])].append((row,lo,hi))
    links=[]
    for key,items in groups.items():
        if len(items)==1:
            continue
        if len(items)!=2:
            ambiguous[key[0]]=True
            continue
        (a,lo,hi),(b,l2,h2)=items
        if a==b or abs(lo-l2)>eps or abs(hi-h2)>eps:
            ambiguous[key[0]]=True
            continue
        x,y=root(a),root(b)
        parent[max(x,y)]=min(x,y)
        links.append(tuple(sorted((a,b))))
    # Deterministic group IDs in fragment order. IDs have local diagnostic
    # scope only; never supply these source IDs to the generative model.
    labels={}
    ids=[]
    for row in range(len(fi)):
        r=root(row)
        if r not in labels:
            labels[r]=len(labels)
        ids.append(labels[r])
    return (torch.tensor(ids,dtype=torch.long),
            torch.tensor(sorted(set(links)),dtype=torch.long).reshape(-1,2))


@torch.no_grad()
def measure_native_tet_patches_v1(witness:NativeFaceLayerSamplesV1,*,
                                  lattice_xyz:Tensor,tets:Tensor,
                                  max_pairs:int=16384)->NativeTetPatchesV1:
    """Bounded exhaustive source/tet overlap diagnostic, not production BVH.

    Clips against four tetrahedron barycentric halfspaces. Detects positive
    area fragments with zero lattice-edge crossings, including internal
    open sheets. Coplanar boundary fragments, degenerate contacts and
    ill-conditioned cells are explicitly ambiguous or rejected. Does not
    establish globally complete or conforming lattice topology.
    """
    if not isinstance(witness,NativeFaceLayerSamplesV1):
        raise ValueError("NATIVE_TET_PATCH_SOURCE_REQUIRED")
    witness.replay()
    v,f=witness.vertices,witness.faces
    if (v.device.type!="cpu" or lattice_xyz.device!=v.device
        or tets.device!=v.device or lattice_xyz.ndim!=2
        or lattice_xyz.shape[-1]!=3 or len(lattice_xyz)<4
        or not lattice_xyz.is_floating_point()
        or not bool(torch.isfinite(lattice_xyz).all())
        or tets.ndim!=2 or tets.shape[-1]!=4 or not len(tets)
        or tets.dtype!=torch.long or bool((tets<0).any())
        or int(tets.max())>=len(lattice_xyz)
        or type(max_pairs) is not int or max_pairs<1
        or len(tets)*len(f)>max_pairs):
        raise ValueError("NATIVE_TET_PATCH_ADDRESS_OR_BUDGET")
    canonical=tets.sort(dim=-1).values
    if bool((canonical[:,1:]==canonical[:,:-1]).any()) or len(torch.unique(canonical,dim=0))!=len(tets):
        raise ValueError("NATIVE_TET_PATCH_DUPLICATE_CELL")
    tri=v.double()[f]
    if bool((torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).norm(dim=-1)<=1.e-12).any()):
        raise ValueError("NATIVE_TET_PATCH_DEGENERATE_SOURCE")
    tri_lo,tri_hi=tri.amin(1),tri.amax(1)
    verts=lattice_xyz.double()[tets]
    offsets=[0]
    cells=[];faces=[];barys=[];tbarys=[];points=[];areas=[];edge_counts=[]
    ambiguous=torch.zeros(len(tets),dtype=torch.bool)
    eps=1.e-9
    for cell,tv in enumerate(verts):
        matrix=(tv[1:]-tv[0]).T
        sv=torch.linalg.svdvals(matrix)
        if not bool(torch.isfinite(sv).all()) or float(sv[-1])<=1.e-12 or float(sv[0]/sv[-1])>1.e8:
            raise ValueError("NATIVE_TET_PATCH_ILL_CONDITIONED_CELL")
        lo,hi=tv.amin(0),tv.amax(0)
        candidates=torch.where(((tri_hi>=lo-eps)&(tri_lo<=hi+eps)).all(-1))[0]
        for face in candidates.tolist():
            q=tri[face]
            # The four affine tet barycentrics are evaluated at the three
            # source corners. Any source barycentric row maps linearly.
            b3=torch.linalg.solve(matrix,(q-tv[0]).T).T
            cb=torch.cat((1-b3.sum(-1,keepdim=True),b3),dim=-1)
            bary=_clip_native_triangle_barycentric_v1(cb)
            if not len(bary):
                # Near-plane numerical contact must not become an
                # unqualified empty cell. This conservative flag may HOLD
                # extra cases, but is not an exact robust-predicate court.
                if bool((cb.amax(0)>=-eps).all()) and bool((cb.abs()<=eps).any()):
                    ambiguous[cell]=True
                continue
            if len(bary)<3:
                ambiguous[cell]=True
                continue
            xyz=bary@q
            tbar=bary@cb
            area=.5*torch.linalg.cross(xyz[1:-1]-xyz[0],xyz[2:]-xyz[0]).norm(dim=-1).sum()
            if float(area)<=1.e-14:
                ambiguous[cell]=True
                continue
            on=tbar.abs()<=eps
            if bool(on.all(0).any()) or bool((on.sum(-1)>=3).any()):
                ambiguous[cell]=True
            if bool((tbar < -eps).any()) or bool((bary < -eps).any()):
                raise ValueError("NATIVE_TET_PATCH_CLIP_DRIFT")
            cells.append(cell);faces.append(face);barys.append(bary);tbarys.append(tbar)
            points.append(xyz);areas.append(area)
            edge_counts.append(int(((on.sum(-1)==2)&((tbar>eps).sum(-1)==2)).sum()))
            offsets.append(offsets[-1]+len(bary))
    ci=torch.tensor(cells,dtype=torch.long)
    fi=torch.tensor(faces,dtype=torch.long)
    def cat(rows,width):
        return torch.cat(rows) if rows else torch.empty((0,width),dtype=torch.float64)
    group_ids,adjacency=_native_tet_patch_groups_v1(witness,ci,fi,offsets,barys,ambiguous)
    return NativeTetPatchesV1(ci,tets[ci],fi,torch.tensor(offsets,dtype=torch.long),
        cat(barys,3),cat(tbarys,4),cat(points,3),
        torch.stack(areas) if areas else torch.empty(0,dtype=torch.float64),
        torch.tensor(edge_counts,dtype=torch.long),group_ids,adjacency,witness.face_layer_ids[fi],
        witness.face_component_ids[fi],ambiguous,witness.receipt_sha256(),
        tensor_sha256_v1(lattice_xyz),tensor_sha256_v1(tets))


@dataclass(frozen=True)
class NativeSubdivisionSkinAuditV1:
    """Diagnostic exact source pose vs ordinary single-vertex LBS.

    Bone first moments are evidence, NOT a replacement runtime skin format.
    A derived vertex with a nonzero residual is not automatically
    mechanically invalid: authored pose tolerances still need admission.
    """
    rest_xyz: Tensor
    weights: Tensor
    bone_first_moments: Tensor
    moment_residual: Tensor
    exact_posed_xyz: Tensor
    conventional_posed_xyz: Tensor


def audit_native_subdivision_skin_v1(*,corner_xyz:Tensor,corner_weights:Tensor,
    barycentric:Tensor,transforms:Tensor,max_query_bones:int=262144)->NativeSubdivisionSkinAuditV1:
    """Compare interpolation AFTER indexed LBS with LBS AFTER interpolation.

    All rows refer to one triangle (or three proven same-surface parents).
    Transforms are native rest-to-posed affine matrices in the same frame.
    No closest-point or generated-to-source matching. FP64 audit; preserves
    autograd for mathematical diagnostic, no optimizer integration.
    """
    if (corner_xyz.ndim!=3 or corner_xyz.shape[1:]!=(3,3)
        or corner_weights.ndim!=3 or corner_weights.shape[:2]!=corner_xyz.shape[:2]
        or barycentric.shape!=corner_xyz.shape[:2]
        or transforms.ndim!=4 or transforms.shape[1:]!=(corner_weights.shape[-1],4,4)
        or min(len(corner_xyz),corner_weights.shape[-1],len(transforms))<1
        or type(max_query_bones) is not int or max_query_bones<1
        or len(corner_xyz)*corner_weights.shape[-1]>max_query_bones
        or len(corner_xyz)*len(transforms)>max_query_bones
        or len({x.device for x in (corner_xyz,corner_weights,barycentric,transforms)})!=1
        or not all(x.is_floating_point() and bool(torch.isfinite(x).all())
                   for x in (corner_xyz,corner_weights,barycentric,transforms))
        or bool((corner_weights<0).any()) or bool((barycentric<0).any())
        or not torch.allclose(corner_weights.sum(-1),torch.ones_like(corner_weights[...,0]),atol=1.e-6,rtol=0.)
        or not torch.allclose(barycentric.sum(-1),torch.ones_like(barycentric[:,0]),atol=1.e-6,rtol=0.)):
        raise ValueError("NATIVE_SUBDIVISION_SKIN_DOMAIN")
    x,w,l,t=(x.double() for x in (corner_xyz,corner_weights,barycentric,transforms))
    if not torch.allclose(t[...,3,:],t.new_tensor([0.,0.,0.,1.]).expand_as(t[...,3,:]),atol=1.e-9,rtol=0.):
        raise ValueError("NATIVE_SUBDIVISION_SKIN_AFFINE_REQUIRED")
    h=torch.cat((x,torch.ones_like(x[...,:1])),dim=-1)
    q=torch.einsum("qi,qik->qk",l,h)
    mass=torch.einsum("qi,qij->qj",l,w)
    moment=torch.einsum("qi,qij,qik->qjk",l,w,h)
    factorized=mass[...,None]*q[:,None]
    exact=torch.einsum("pjlk,qjk->pql",t[...,:3,:],moment)
    ordinary=torch.einsum("pjlk,qjk->pql",t[...,:3,:],factorized)
    return NativeSubdivisionSkinAuditV1(q[:,:3],mass,moment,moment-factorized,exact,ordinary)


__all__=[
    "SCHEMA","NativeFaceLayerSamplesV1","tensor_sha256_v1",
    "validate_native_face_samples_v1","qualified_incidence_faces_v1",
    "NativeEdgeEventsV1","measure_native_edge_events_v1","replay_native_edge_attribute_v1",
    "NativeTetPatchesV1","measure_native_tet_patches_v1",
    "NativeSubdivisionSkinAuditV1","audit_native_subdivision_skin_v1",
]
