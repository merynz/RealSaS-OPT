"""V8 reviewed region standardization: no semantic labels from geometry alone."""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
import torch.nn.functional as F
from .busted_humanoid_taxonomy_v2 import LABELS_V8,BODY_V2,TAXONOMY_V8_SHA256
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .factory_reference_layer_bank_v1 import digest_json
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.axis.rig_program_model_v6 import RigTokenKindV6

SCHEMA="BUSTED.NativeJointMorphology.v8.1"
# A19 role ordinals to region class indices. Does not extend to their
# ancestors or descendants without independent review.
ROLE_REGION=(0,1,1,2,2,3,3,3,5,4,4,4,6,7,7,9,8,8,10)


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


@dataclass(frozen=True)
class NativeJointMorphologyTargetsV8:
    labels: torch.Tensor # [1,J], -1 when unknown
    known: torch.Tensor
    review_sha256: str

    def receipt_fields(self,teacher,sequence,*,manifest):
        jp=sequence.attention_mask[0].bool()&(sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))
        roles=sequence.pointer_b[0,jp]
        j=teacher.native_skin.shape[1];l=self.labels;m=self.known
        if (sequence.kind_ids.shape[0]!=1 or len(roles)!=j
            or l.shape!=(1,j) or m.shape!=l.shape or l.dtype!=torch.long or m.dtype!=torch.bool
            or l.device!=teacher.native_skin.device or m.device!=l.device or roles.device!=l.device
            or not bool(m.any()) or bool((l[~m]!=-1).any())
            or bool(((l[m]<0)|(l[m]>=len(LABELS_V8))).any())
            or not _sha(manifest) or not _sha(self.review_sha256)):
            raise ValueError("NATIVE_JOINT_MORPHOLOGY_DOMAIN")
        anchors=m[0]&(roles>=0)
        if bool(anchors.any()):
            table=l.new_tensor(ROLE_REGION)
            if bool((roles[anchors]>=len(table)).any()) or not torch.equal(l[0,anchors],table[roles[anchors]]):
                raise ValueError("NATIVE_JOINT_MORPHOLOGY_ANCHOR_CONFLICT")
        return dict(schema=SCHEMA,dataset_manifest_sha256=manifest,
            source_qualification_key=teacher.source_qualification_key,
            source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
            source_teacher_sha256=teacher.receipt_sha256(),
            native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
            axis_sequence_sha256=axis_sequence_digest_v1(sequence),taxonomy_sha256=TAXONOMY_V8_SHA256,
            labels_sha256=tensor_sha256_v1(l),known_sha256=tensor_sha256_v1(m),
            review_sha256=self.review_sha256,independent_region_or_native_role_review=True,
            body_path_is_not_morphology=True,unknown_is_not_negative=True,source_teacher_is_loss_only=True)

    def admit(self,teacher,sequence,*,manifest,registry):
        expected=self.receipt_fields(teacher,sequence,manifest=manifest)
        row=registry.get(teacher.source_qualification_key+":native_joint_morphology")
        if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
            raise ValueError("NATIVE_JOINT_MORPHOLOGY_REVIEW_HOLD")
        return self


def build_joint_morphology_targets_v8(teacher,sequence,axis_nodes,*,review_rows):
    # rows: native node ID, category, evidence kind, exact review SHA.
    # Region ownership must be reviewed; skin influence/ancestry/name
    # alone are not enough. No automatic descendant-to-AUX rule.
    if (len(axis_nodes)!=teacher.native_skin.shape[1] or len(set(axis_nodes))!=len(axis_nodes)
        or any(type(i) is not int for i in axis_nodes)
        or digest_json(list(axis_nodes))!=teacher.native_skin_joint_order_sha256):
        raise ValueError("NATIVE_JOINT_MORPHOLOGY_PALETTE_DOMAIN")
    index={n:i for i,n in enumerate(axis_nodes)}
    labels=torch.full((1,len(index)),-1,device=teacher.native_skin.device,dtype=torch.long)
    known=torch.zeros_like(labels,dtype=torch.bool);rows=[]
    for n,c,kind,evidence in review_rows:
        if (type(n) is not int or n not in index or c not in LABELS_V8
                or kind not in ("REVIEWED_ANATOMICAL_REGION","REVIEWED_MECHANICAL_PART_REGION")
                or not _sha(evidence) or bool(known[0,index[n]])):
            raise ValueError("NATIVE_JOINT_MORPHOLOGY_REVIEW_DOMAIN")
        i=index[n];labels[0,i]=LABELS_V8.index(c);known[0,i]=True
        rows.append((n,c,kind,evidence))
    return NativeJointMorphologyTargetsV8(labels,known,digest_json(sorted(rows)))


def masked_joint_morphology_loss_v8(logits,targets):
    l,m=targets.labels,targets.known
    if (not isinstance(logits,torch.Tensor) or logits.shape!=(*l.shape,len(LABELS_V8)+1)
            or m.shape!=l.shape or l.device!=logits.device or m.device!=l.device
            or not bool(m.any()) or not bool(torch.isfinite(logits).all())):
        raise ValueError("NATIVE_JOINT_MORPHOLOGY_LOSS_DOMAIN")
    # Equal observed class means: dense auxiliary chains must not drown
    # small anatomical regions; no absent-class negative target.
    ce=F.cross_entropy(logits[m].float(),l[m],reduction="none")
    return torch.stack([ce[l[m]==c].mean() for c in l[m].unique()]).mean()


@torch.no_grad()
def reviewed_face_regions_to_vertex_v8(vertices,faces,face_labels):
    """Deterministic projection to existing hard native vertex CE domain.

    Only unanimous positive-area incident reviewed faces imply a hard
    vertex label. Mixed/unknown boundary addresses remain masked. Exact
    P1 lumped source-area coverage, not a count or nearest-XYZ heuristic.
    Face class labels are external review inputs, not old SLR IDs.
    """
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
            or not len(faces) or faces.dtype!=torch.long or face_labels.shape!=(len(faces),)
            or face_labels.dtype!=torch.long or faces.device!=vertices.device or face_labels.device!=vertices.device
            or bool(((faces<0)|(faces>=len(vertices))).any())
            or bool(((face_labels<-1)|(face_labels>=len(LABELS_V8))).any())
            or not bool(torch.isfinite(vertices).all())):
        raise ValueError("NATIVE_FACE_REGION_DOMAIN")
    tri=vertices.double()[faces]
    area=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    if not bool(area.sum()>0):raise ValueError("NATIVE_FACE_REGION_AREA_HOLD")
    f=faces[area>0];c=face_labels[area>0];n=len(vertices)
    idx=f.flatten();vals=c.repeat_interleave(3)
    low=torch.full((n,),len(LABELS_V8),dtype=torch.long,device=idx.device)
    high=torch.full_like(low,-2)
    low.scatter_reduce_(0,idx,vals,reduce="amin",include_self=True)
    high.scatter_reduce_(0,idx,vals,reduce="amax",include_self=True)
    mass=area.new_zeros(n).index_add(0,idx,(area[area>0]/3).repeat_interleave(3))
    known=(mass>0)&(low==high)&(low>=0)
    mixed=(mass>0)&(low!=high)
    labels=torch.where(known,low,-1)
    return labels,known,dict(known_area_fraction=float(mass[known].sum()/mass.sum()),
        mixed_area_fraction=float(mass[mixed].sum()/mass.sum()),
        unknown_area_fraction=float(mass[~known&~mixed].sum()/mass.sum()),
        source_labels_inferred=False)
