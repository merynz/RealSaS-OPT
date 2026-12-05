"""F04/F08 joint native face review candidate; independent channels.

Face IDs are exact native ordered rows. A reviewed role, morphology,
instance or render membership may be supplied without the others.
The producer NEVER interprets source component IDs, names, weight or
legacy hair_fur as reviewed semantics. No registry writes.
"""
import torch
from collections.abc import Mapping
from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,SLR_ROLES_V8
from models.rss_vnext.material_slr_v1 import NativeMaterialSLRTargetsV1
from models.rss_vnext.native_semantic_standardization_v8 import reviewed_face_regions_to_vertex_v8
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

SCHEMA="BUSTED.NativeFaceSemanticReviewCandidate.v8.1"
# Only a default intervention recipe; never convert to independently
# reviewed render membership without its own source review.
DEFAULT_DEEPEST={"anatomy":2,"garment":1,"hair":0,"accessory":0}


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def prepare_face_semantic_candidate_v8(*,witness,manifest,source_key,
        role_rows=(),region_rows=(),instance_rows=(),pair_rows=()):
    """Rows (face, value, independent evidence SHA). Pair rows (a,b,SHA).
    Unknown cells are omitted, not negative. Different channels can
    cover different faces. No generated input is used as source truth.
    """
    if not _sha(manifest) or not isinstance(source_key,str) or not source_key:
        raise ValueError("FACTORY_FACE_SEMANTIC_SOURCE")
    f=witness.faces;n=len(f);device=f.device
    def fill(rows,vocab):
        t=torch.full((n,),-1,dtype=torch.long,device=device);seen=set();clean=[]
        for ix,value,evidence in rows:
            if (type(ix) is not int or not 0<=ix<n or ix in seen or not _sha(evidence)
                    or (vocab is not None and value not in vocab)
                    or (vocab is None and (type(value) is not int or value<0))):
                raise ValueError("FACTORY_FACE_SEMANTIC_REVIEW_ROW")
            seen.add(ix);t[ix]=vocab.index(value) if vocab is not None else value
            clean.append((ix,value,evidence))
        return t,sorted(clean)
    r,rr=fill(role_rows,SLR_ROLES_V8);g,gr=fill(region_rows,LABELS_V8);i,ir=fill(instance_rows,None)
    pairs=[];pr=[];seen=set()
    for a,b,evidence in pair_rows:
        if (type(a) is not int or type(b) is not int or not 0<=a<b<n or (a,b) in seen
                or not _sha(evidence) or int(i[a])<0 or int(i[b])<0):
            raise ValueError("FACTORY_FACE_SEMANTIC_PAIR_REVIEW")
        seen.add((a,b));pairs.append((a,b));pr.append((a,b,evidence))
    p=torch.tensor(sorted(pairs),dtype=torch.long,device=device).reshape(-1,2)
    target=NativeMaterialSLRTargetsV1(r,i,p,SLR_ROLES_V8)
    labels,mask,coverage=reviewed_face_regions_to_vertex_v8(witness.vertices,f,g)
    tri=witness.vertices.double()[f]
    area=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    if bool((area[r>=0]<=0).any()):
        raise ValueError("FACTORY_FACE_SEMANTIC_ZERO_AREA_ROLE_HOLD")
    # Area reports separately show classes with no evidence, including
    # small hair/accessory surfaces that a total average could conceal.
    coverage.update(role_area_fraction={c:float(area[r==j].sum()/area.sum())
        for j,c in enumerate(SLR_ROLES_V8)},role_unknown_area_fraction=float(area[r<0].sum()/area.sum()),
        instance_known_area_fraction=float(area[i>=0].sum()/area.sum()))
    ident=dict(schema=SCHEMA,dataset_manifest_sha256=manifest,source_qualification_key=source_key,
        source_asset_sha256=witness.source_asset_sha256,source_witness_sha256=witness.receipt_sha256(),
        evidence_sha256=digest_json(dict(role=rr,region=gr,instance=ir,pairs=sorted(pr))),
        slr_fields=target.receipt_fields(witness,manifest=manifest,source_key=source_key),
        face_region_sha256=tensor_sha256_v1(g),vertex_labels_sha256=tensor_sha256_v1(labels),
        vertex_mask_sha256=tensor_sha256_v1(mask),coverage=coverage)
    return dict(identity=ident,candidate_sha256=digest_json(ident),teacher_admission=False,
        review_rows=dict(role_rows=rr,region_rows=gr,instance_rows=ir,pair_rows=sorted(pr)),
        slr_targets=target,vertex_labels=labels,vertex_mask=mask)


def replay_face_semantic_candidate_v8(candidate,*,witness,manifest,source_key):
    if not isinstance(candidate,Mapping) or candidate.get("teacher_admission") is not False:
        raise ValueError("FACTORY_FACE_SEMANTIC_CANDIDATE_DOMAIN")
    expected=prepare_face_semantic_candidate_v8(witness=witness,manifest=manifest,
        source_key=source_key,**candidate["review_rows"])
    if (candidate["identity"]!=expected["identity"] or candidate["candidate_sha256"]!=expected["candidate_sha256"]
            or not torch.equal(candidate["vertex_labels"],expected["vertex_labels"])
            or not torch.equal(candidate["vertex_mask"],expected["vertex_mask"])
            or candidate["slr_targets"].receipt_fields(witness,manifest=manifest,source_key=source_key)
               !=expected["identity"]["slr_fields"]):
        raise ValueError("FACTORY_FACE_SEMANTIC_CANDIDATE_DRIFT")
    return expected


def admit_face_semantic_candidate_v8(candidate,*,witness,manifest,source_key,registry):
    expected=replay_face_semantic_candidate_v8(candidate,witness=witness,manifest=manifest,source_key=source_key)
    row=dict(schema=SCHEMA,dataset_manifest_sha256=manifest,source_qualification_key=source_key,
        candidate_sha256=expected["candidate_sha256"],
        independent_face_region_role_instance_review=True,unknown_is_not_negative=True,
        source_teacher_is_loss_only=True)
    if registry.get(source_key+":face_semantic_review")!=row:
        raise ValueError("FACTORY_FACE_SEMANTIC_EXTERNAL_REVIEW_HOLD")
    return expected



def prepare_face_semantic_ranges_v8(*,witness,manifest,source_key,
        ordered_faces_sha256,role_ranges=(),region_ranges=(),instance_ranges=(),pair_rows=()):
    """Compact reviewed intervals [start,end), not automatic component labels.

    The reviewer supplies the range only after inspecting the exact native
    face order. Expand into the SAME F04/F08 producer (same candidate SHA
    as explicit rows), so no second annotation authority is introduced.
    The SHA covers the ordered indexed faces, not component names or IDs.
    """
    if ordered_faces_sha256!=tensor_sha256_v1(witness.faces):
        raise ValueError("FACTORY_FACE_SEMANTIC_RANGE_ADDRESS_DRIFT")
    def expand(ranges):
        if type(ranges) not in (tuple,list):
            raise ValueError("FACTORY_FACE_SEMANTIC_RANGE_DOMAIN")
        n=len(witness.faces);clean=[]
        for row in ranges:
            if type(row) not in (tuple,list) or len(row)!=4:
                raise ValueError("FACTORY_FACE_SEMANTIC_RANGE_DOMAIN")
            lo,hi,value,evidence=row
            if type(lo) is not int or type(hi) is not int or not 0<=lo<hi<=n or not _sha(evidence):
                raise ValueError("FACTORY_FACE_SEMANTIC_RANGE_DOMAIN")
            clean.append((lo,hi,value,evidence))
        clean.sort(key=lambda r:r[0])
        if any(a[1]>b[0] for a,b in zip(clean,clean[1:])):
            raise ValueError("FACTORY_FACE_SEMANTIC_RANGE_OVERLAP")
        return [(i,value,evidence) for lo,hi,value,evidence in clean for i in range(lo,hi)]
    return prepare_face_semantic_candidate_v8(witness=witness,manifest=manifest,source_key=source_key,
        role_rows=expand(role_ranges),region_rows=expand(region_ranges),
        instance_rows=expand(instance_ranges),pair_rows=pair_rows)
