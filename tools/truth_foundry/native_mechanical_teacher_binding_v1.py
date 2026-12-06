"""F08/F09: bind reviewed source mechanics to existing native material losses.

No inferred semantic labels, source reparenting, weight normalization, FSQ
targets or registry admission. AXIS event addresses are actor-local.
"""
from __future__ import annotations
from dataclasses import replace
import torch
from models.axis.rig_program_model_v6 import RigTokenKindV6
from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
from models.rss_vnext.axis_mechanical_part_graph_v1 import (
    decode_axis_mechanical_part_graph_v1, declared_joint_part_ids_v1,
)
from models.rss_vnext.native_indexed_chain_deformation_v1 import native_chain_groups_v1
from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.busted_humanoid_taxonomy_v2 import (
    BODY_V2, LABELS_V2, LABELS_V8, KINDS_V8, TAXONOMY_V8_SHA256,
    ROLE_PARENTS_V2, validate_broad_humanoid_v2,
)
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_indexed_semantic_part_v1 import SEMANTIC_SCHEMA
from models.rss_vnext.training_engine import (
    axis_teacher_sequence_sha256_v6, source_surface_tensor_sha256,
)


def _ids(values):
    return (isinstance(values,(list,tuple)) and len(values)>0
            and all(type(n) is int and n>=0 for n in values)
            and len(set(values))==len(values))


@torch.no_grad()
def verify_native_skin_palette_v1(*, source_palette, axis_nodes, indptr,
        columns, weights, native_skin, chunk=1024):
    """Compare every CSR row after exact ID permutation. No V*J extra buffer."""
    if (not _ids(source_palette) or not _ids(axis_nodes)
            or set(source_palette)!=set(axis_nodes)
            or type(chunk) is not int or not 1<=chunk<=8192):
        raise ValueError("FACTORY_MECHANICS_PALETTE_ADDRESS")
    j=len(axis_nodes)
    if (not isinstance(native_skin,torch.Tensor) or native_skin.ndim!=2
            or native_skin.shape[1]!=j or not len(native_skin)
            or not native_skin.is_floating_point()):
        raise ValueError("FACTORY_MECHANICS_SKIN_DOMAIN")
    n=len(native_skin)
    if (not all(isinstance(x,torch.Tensor) and x.device==native_skin.device
                for x in (indptr,columns,weights))
            or indptr.shape!=(n+1,) or indptr.dtype!=torch.long
            or columns.ndim!=1 or columns.dtype!=torch.long
            or weights.shape!=columns.shape or not weights.is_floating_point()
            or int(indptr[0])!=0 or int(indptr[-1])!=len(columns)
            or bool((indptr[1:]<=indptr[:-1]).any())
            or bool(((columns<0)|(columns>=j)).any())
            or not bool(torch.isfinite(weights).all()) or bool((weights<=0).any())):
        raise ValueError("FACTORY_MECHANICS_CSR_DOMAIN_OR_UNSUPPORTED_ROW")
    # Source precision may differ from the existing teacher. Never round
    # silently to force agreement: compare in the higher precision domain.
    dtype=torch.promote_types(weights.dtype,native_skin.dtype)
    lut={node:i for i,node in enumerate(axis_nodes)}
    mapping=torch.tensor([lut[n] for n in source_palette],device=columns.device)
    for lo in range(0,n,chunk):
        hi=min(n,lo+chunk)
        a,b=int(indptr[lo]),int(indptr[hi])
        rows=torch.repeat_interleave(torch.arange(hi-lo,device=columns.device),
            indptr[lo+1:hi+1]-indptr[lo:hi],output_size=b-a)
        c=columns[a:b]
        if bool(((rows[1:]==rows[:-1]) & (c[1:]<=c[:-1])).any()):
            raise ValueError("FACTORY_MECHANICS_CSR_COLUMN_ORDER")
        target=native_skin[lo:hi].to(dtype)
        expected=torch.zeros_like(target)
        expected[rows,mapping[c]]=weights[a:b].to(dtype)
        if (not torch.equal(target,expected)
                or not bool(((expected.double().sum(-1)-1).abs()<=1e-5).all())):
            raise ValueError("FACTORY_MECHANICS_SKIN_REPLAY_HOLD")
    return mapping


@torch.no_grad()
def native_mechanical_support_v1(*, vertices,faces,native_skin,parents):
    """Use the exact current MIRA graph partition, not declared PART IDs."""
    groups=native_chain_groups_v1(tuple(parents),vertices.device)
    if native_skin.shape!=(len(vertices),len(groups)):
        raise ValueError("FACTORY_MECHANICS_SUPPORT_ADDRESS")
    mass=tessa_vertex_surface_mass_v1(vertices[None],faces)[0].double()
    j=len(groups); k=int(groups.max())+1
    direct=torch.zeros(j,dtype=torch.double,device=vertices.device)
    hard_loss=mass.new_zeros(())
    for lo in range(0,len(vertices),1024):
        w=native_skin[lo:lo+1024].double(); a=mass[lo:lo+1024]
        if (not bool(torch.isfinite(w).all()) or bool((w<0).any())
                or bool(((w.sum(-1)-1).abs()>1e-5).any())):
            raise ValueError("FACTORY_MECHANICS_SUPPORT_SIMPLEX")
        direct+=(w*a[:,None]).sum(0)
        chain=w.new_zeros(len(w),k).scatter_add_(1,groups[None].expand_as(w),w)
        hard_loss+=(a*(chain.sum(-1)-chain.max(-1).values)).sum()
    subtree=direct.clone()
    for i in range(j-1,-1,-1):
        if parents[i]>=0:subtree[parents[i]]+=subtree[i]
    return dict(graph_chain_ids=groups,direct_skin_mass=direct,
                subtree_skin_mass=subtree,hard_chain_discarded_mass=hard_loss)


@torch.no_grad()
def native_joint_translation_response_v1(*, vertices, faces, native_skin, parents):
    """Exact P1 surface response to hypothetical bind-space joint translation.

    Translate a joint and every descendant by the same world-space vector
    at bind. The derivative of LBS at vertex v is sum of the corresponding
    descendant weights times that vector. Integrate the squared derivative
    of the interpolated posed surface, NOT LBS of interpolated XYZ/weights.
    Zero rows are missing support, not zero deformation labels. Only
    complete-support positive-area triangles contribute. Output is invariant
    under proper global similarity and actor-local joint reindexing (after
    reordering to parent-first). It does not qualify local legal DOF,
    authored constraints, control exposure, or semantic function.
    """
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or not vertices.is_floating_point()
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype!=torch.long
            or not len(faces) or faces.device!=vertices.device
            or int(faces.min())<0 or int(faces.max())>=len(vertices)
            or native_skin.shape!=(len(vertices),len(parents))
            or not native_skin.is_floating_point() or native_skin.device!=vertices.device
            or not bool(torch.isfinite(vertices).all())):
        raise ValueError("FACTORY_RESPONSE_ADDRESS")
    native_chain_groups_v1(tuple(parents),vertices.device)
    j=len(parents)
    valid=torch.zeros(len(vertices),dtype=torch.bool,device=vertices.device)
    for lo in range(0,len(vertices),max(1,262144//j)):
        w=native_skin[lo:lo+max(1,262144//j)].double()
        if not bool(torch.isfinite(w).all()) or bool((w<0).any()):
            raise ValueError("FACTORY_RESPONSE_SKIN_DOMAIN")
        total=w.sum(-1)
        good=(total-1).abs()<=1e-5
        if bool((~good & (total!=0)).any()):
            raise ValueError("FACTORY_RESPONSE_SKIN_SIMPLEX")
        valid[lo:lo+len(w)]=good
    x=vertices.double()
    mean=x.new_zeros(j); second=x.new_zeros(j)
    all_area=x.new_zeros(()); known_area=x.new_zeros(())
    # Bound transient triangle-corner x joint workspace, not actor capacity.
    # Process children at equal depth together instead of one kernel per
    # joint per triangle block. Parent-first identity remains unchanged.
    depth=[0]*j
    for i in range(j):
        if parents[i]>=0:depth[i]=depth[parents[i]]+1
    levels=[]
    for d in range(max(depth),0,-1):
        ids=[i for i,v in enumerate(depth) if v==d]
        levels.append((torch.tensor(ids,device=x.device,dtype=torch.long),
                       torch.tensor([parents[i] for i in ids],device=x.device,dtype=torch.long)))
    chunk=max(1,min(1024,262144//j))
    for f in faces.split(chunk):
        t=x[f]; a=.5*torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1).norm(dim=-1)
        if not bool(torch.isfinite(a).all()):
            raise ValueError("FACTORY_RESPONSE_AREA_DOMAIN")
        all_area+=a.sum()
        keep=valid[f].all(-1)&(a>0)
        if not bool(keep.any()):
            continue
        a=a[keep];q=native_skin[f[keep]].double()
        # Nonnegative sums avoid subtractive cancellation in subtree mass.
        for child,parent in levels:
            q.index_add_(-1,parent,q.index_select(-1,child))
        summed=q.sum(1)
        mean+=(a[:,None]*summed/3).sum(0)
        second+=(a[:,None]*(summed.square()+q.square().sum(1))/12).sum(0)
        known_area+=a.sum()
    if not bool(all_area>0):
        raise ValueError("FACTORY_RESPONSE_NO_AREA")
    if not bool(known_area>0):
        return dict(complete_face_area_fraction=0.,translation_mean=None,
                    translation_rms=None,legal_dof_qualified=False,
                    semantic_function_qualified=False)
    return dict(complete_face_area_fraction=float(known_area/all_area),
                translation_mean=mean/known_area,translation_rms=(second/known_area).sqrt(),
                legal_dof_qualified=False,semantic_function_qualified=False)


def build_reviewed_joint_function_targets_v1(*,teacher,sequence,axis_nodes,review_rows,manifest):
    """Map explicit authored-evidence review to exact native JOINT addresses.

    Input row: (native node id, predicate, bool present, evidence kind,
    SHA256 of independently inspectable authored evidence). Missing rows
    stay unknown. This producer never creates an admitted registry row.
    Caller F08 has already verified native palette/parent replay; external
    receipt separately reviews the actual evidence bytes and this mapping.
    """
    from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import (
        NativeJointFunctionTargetsV1,JOINT_FUNCTIONS_V1,FUNCTION_POSITIVE_EVIDENCE_V1)
    if (not _ids(axis_nodes) or len(axis_nodes)!=teacher.native_skin.shape[1]
        or not isinstance(review_rows,(tuple,list)) or not review_rows):
        raise ValueError("FACTORY_JOINT_FUNCTION_REVIEW_DOMAIN")
    ids={n:i for i,n in enumerate(axis_nodes)}
    present=torch.zeros((1,len(ids),len(JOINT_FUNCTIONS_V1)),dtype=torch.bool,device=teacher.native_skin.device)
    known=torch.zeros_like(present)
    canonical_rows=[]
    for row in review_rows:
        if not isinstance(row,(list,tuple)) or len(row)!=5:
            raise ValueError("FACTORY_JOINT_FUNCTION_REVIEW_ROW")
        node,fn,value,kind,evidence=row
        if (type(node) is not int or node not in ids or fn not in JOINT_FUNCTIONS_V1
            or type(value) is not bool or type(evidence) is not str or len(evidence)!=64
            or any(c not in "0123456789abcdef" for c in evidence)
            or kind!=(FUNCTION_POSITIVE_EVIDENCE_V1[fn] if value else "REVIEWED_COMPLETE_PREDICATE_ABSENCE")):
            raise ValueError("FACTORY_JOINT_FUNCTION_AUTHORED_EVIDENCE_REQUIRED")
        i,k=ids[node],JOINT_FUNCTIONS_V1.index(fn)
        if bool(known[0,i,k]):
            raise ValueError("FACTORY_JOINT_FUNCTION_DUPLICATE_REVIEW")
        known[0,i,k]=True;present[0,i,k]=value
        canonical_rows.append(list(row))
    review=digest_json(dict(schema="BUSTED.NativeJointFunctionReview.v1",
        source_teacher_sha256=teacher.receipt_sha256(),axis_nodes=list(axis_nodes),
        rows=sorted(canonical_rows,key=lambda r:(r[0],r[1]))))
    target=NativeJointFunctionTargetsV1(present,known,review)
    target.receipt_fields(teacher,sequence,manifest=manifest)
    return target


@torch.no_grad()
def bind_reviewed_native_mechanics_v1(*, teacher,sequence,axis_config,manifest,
        source_palette,axis_nodes,source_parent_nodes,indptr,columns,weights,
        role_nodes,reviewed_chains,auxiliary_review,vertex_labels,vertex_mask,
        auxiliary_receipt_key,taxonomy_labels=None,joint_function_review=None,
        joint_morphology_review=None,face_region_candidate=None):
    """Return the existing teacher and loss-side auxiliary tuple, as candidates.

    source_parent_nodes is the independently reviewed nearest native skin
    ancestor in source palette order (-1 root); no graph collapse is inferred.
    reviewed_chains lists (start native node, end native node, PART ordinal)
    in exact AXIS CHAIN order. Auxiliary review records (node, category,
    PART ordinal, evidence). Evidence identifiers are not admission.
    """
    sequence.validate(axis_config)
    vocabulary=LABELS_V2 if taxonomy_labels is None else tuple(taxonomy_labels)
    if vocabulary not in (LABELS_V2,LABELS_V8):
        raise ValueError("FACTORY_MECHANICS_TAXONOMY_POLICY")
    if joint_function_review is not None and vocabulary!=LABELS_V8:
        raise ValueError("FACTORY_JOINT_FUNCTION_V8_TAXONOMY_REQUIRED")
    if (type(manifest) is not str or len(manifest)!=64
            or any(c not in "0123456789abcdef" for c in manifest)):
        raise ValueError("FACTORY_MECHANICS_MANIFEST_IDENTITY")
    if sequence.kind_ids.shape[0]!=1 or not bool(sequence.attention_mask.all()):
        raise ValueError("FACTORY_MECHANICS_SEQUENCE_BATCH")
    jp=sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)
    if bool((sequence.skin_code_ids[sequence.kind_ids==int(RigTokenKindV6.SKIN_CODE)]!=0).any()):
        raise ValueError("FACTORY_MECHANICS_SOURCE_FSQ_NOT_NEUTRAL")
    seqhash=axis_teacher_sequence_sha256_v6(sequence)
    if seqhash!=teacher.axis_teacher_sequence_sha256 or int(jp.sum())!=len(axis_nodes):
        raise ValueError("FACTORY_MECHANICS_SEQUENCE_IDENTITY")
    skin=teacher.native_skin; witness=teacher.source_face_witness
    witness.replay()
    if skin.device!=sequence.kind_ids.device or skin.shape[0]!=len(witness.vertices):
        raise ValueError("FACTORY_MECHANICS_SKIN_ADDRESS")
    mapping=verify_native_skin_palette_v1(source_palette=source_palette,axis_nodes=axis_nodes,
        indptr=indptr,columns=columns,weights=weights,native_skin=skin)
    if (len(source_parent_nodes)!=len(source_palette)
            or any(type(p) is not int or (p!=-1 and p not in source_palette)
                   for p in source_parent_nodes)):
        raise ValueError("FACTORY_MECHANICS_PARENT_ADDRESS")
    lut={n:i for i,n in enumerate(axis_nodes)}
    source_parents=dict(zip(source_palette,source_parent_nodes))
    expected=[-1 if source_parents[n]==-1 else lut[source_parents[n]] for n in axis_nodes]
    parents=sequence.pointer_a[0,jp]
    if parents.tolist()!=expected:
        raise ValueError("FACTORY_MECHANICS_PARENT_REPLAY_HOLD")
    if (len(role_nodes)!=len(ROLE_PARENTS_V2)
            or any(n is not None and (type(n) is not int or n not in lut) for n in role_nodes)
            or len(set(n for n in role_nodes if n is not None))!=sum(n is not None for n in role_nodes)):
        raise ValueError("FACTORY_MECHANICS_ROLE_ADDRESS")
    roles=sequence.pointer_b[0,jp]
    role_by_node={n:i for i,n in enumerate(role_nodes) if n is not None}
    if (roles.tolist()!=[role_by_node.get(n,-1) for n in axis_nodes]
            or (bool((roles>=0).any()) and not bool((roles==0).any()))):
        raise ValueError("FACTORY_MECHANICS_ROLE_REPLAY_HOLD")
    body=source_body_path_mask_v2(joint_parents=parents,joint_roles=roles,role_parents=ROLE_PARENTS_V2,
        allow_forest=getattr(axis_config,"allow_deform_forest",False))
    graph=decode_axis_mechanical_part_graph_v1(sequence)
    expected_chains=[(axis_nodes[p[0]],axis_nodes[p[-1]],part)
                     for p,part in zip(graph.chain_paths,graph.part_by_chain)]
    if list(map(tuple,reviewed_chains))!=expected_chains:
        raise ValueError("FACTORY_MECHANICS_CHAIN_REPLAY_HOLD")
    part_ids=declared_joint_part_ids_v1(graph)
    labels=torch.full((1,len(axis_nodes)),-1,dtype=torch.long,device=skin.device)
    mask=torch.zeros_like(labels,dtype=torch.bool)
    category_by_part={}
    for node,category,part,evidence in auxiliary_review:
        if (type(node) is not int or node not in lut or type(category) is not str
                or category not in vocabulary[len(BODY_V2):] or type(part) is not int or part<0
                or not isinstance(evidence,str) or not evidence.strip()):
            raise ValueError("FACTORY_MECHANICS_AUX_REVIEW")
        i=lut[node]; c=vocabulary.index(category)
        if bool(mask[0,i] or body[i]) or int(part_ids[i])!=part:
            raise ValueError("FACTORY_MECHANICS_AUX_OWNERSHIP_HOLD")
        if part in category_by_part and category_by_part[part]!=c:
            raise ValueError("FACTORY_MECHANICS_PART_CATEGORY_CONFLICT")
        category_by_part[part]=c
        labels[0,i]=c; mask[0,i]=True
    taxonomy=(TAXONOMY_V8_SHA256 if vocabulary==LABELS_V8 else
              validate_broad_humanoid_v2().mechanical_taxonomy_sha256)
    common=dict(dataset_manifest_sha256=manifest,
        source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=witness.source_asset_sha256,
        source_face_witness_sha256=witness.receipt_sha256(),
        taxonomy_sha256=taxonomy,source_teacher_is_loss_only=True)
    semantic_fields=None
    if face_region_candidate is not None:
        if vocabulary!=LABELS_V8 or vertex_labels is not None or vertex_mask is not None:
            raise ValueError("FACTORY_MECHANICS_FACE_REGION_FOREIGN_TARGET")
        from .native_face_semantic_review_v8 import replay_face_semantic_candidate_v8
        checked=replay_face_semantic_candidate_v8(face_region_candidate,witness=witness,manifest=manifest,
            source_key=teacher.source_qualification_key)
        if bool(checked["vertex_mask"].any()):
            vertex_labels,vertex_mask=checked["vertex_labels"],checked["vertex_mask"]
    if (vertex_labels is None)!=(vertex_mask is None):
        raise ValueError("FACTORY_MECHANICS_VERTEX_SEMANTIC_PAIR")
    if vertex_labels is not None:
        if (vertex_labels.shape!=(len(skin),) or vertex_mask.shape!=vertex_labels.shape
                or vertex_labels.dtype!=torch.long or vertex_mask.dtype!=torch.bool
                or vertex_labels.device!=skin.device or vertex_mask.device!=skin.device
                or not bool(vertex_mask.any())
                or bool(((vertex_labels[vertex_mask]<0)|(vertex_labels[vertex_mask]>=len(vocabulary))).any())):
            raise ValueError("FACTORY_MECHANICS_VERTEX_SEMANTIC_DOMAIN")
        semantic_fields=dict(common,schema=SEMANTIC_SCHEMA,
            native_vertex_labels_sha256=tensor_sha256_v1(vertex_labels),
            native_vertex_mask_sha256=tensor_sha256_v1(vertex_mask))
        teacher=replace(teacher,native_humanoid_labels=vertex_labels,native_humanoid_mask=vertex_mask)
    elif teacher.native_humanoid_labels is not None or teacher.native_humanoid_mask is not None:
        raise ValueError("FACTORY_MECHANICS_UNBOUND_EXISTING_SEMANTICS")
    aux_fields=None; aux_receipt_fields=None
    if bool(mask.any()):
        if not bool((roles==0).any()) or not isinstance(auxiliary_receipt_key,str) or not auxiliary_receipt_key:
            raise ValueError("FACTORY_MECHANICS_AUX_SOURCE_DEPENDENCY")
        aux_fields=(labels,mask,auxiliary_receipt_key)
        aux_receipt_fields=dict(common,axis_teacher_sequence_sha256=seqhash,
            native_joint_labels_sha256=source_surface_tensor_sha256(labels),
            native_joint_mask_sha256=source_surface_tensor_sha256(mask),
            semantic_label_authority="REVIEWED_NATIVE_AUXILIARY_JOINT")
    support=native_mechanical_support_v1(vertices=witness.vertices,faces=witness.faces,
                                      native_skin=skin,parents=expected)
    response=native_joint_translation_response_v1(vertices=witness.vertices,faces=witness.faces,
        native_skin=skin,parents=expected)
    # Measured response is a diagnostic candidate, not a semantic label or
    # source registry assertion. Preserve historical review digest semantics.
    support["translation_response"]=response
    review=dict(source_palette=list(source_palette),axis_nodes=list(axis_nodes),
        source_parent_nodes=list(source_parent_nodes),role_nodes=list(role_nodes),
        reviewed_chains=expected_chains,auxiliary_review=list(auxiliary_review),
        dataset_manifest_sha256=manifest,taxonomy_sha256=taxonomy,
        axis_teacher_sequence_sha256=seqhash,source_face_witness_sha256=witness.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(skin),native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        semantic_receipt_candidate_fields=semantic_fields,
        auxiliary_receipt_candidate_fields=aux_receipt_fields,
        source_csr_sha256={k:tensor_sha256_v1(v) for k,v in
                            (("indptr",indptr),("columns",columns),("weights",weights))})
    if face_region_candidate is not None:
        review["face_region_candidate_sha256"]=face_region_candidate["candidate_sha256"]
    function_target=None
    if joint_function_review is not None:
        function_target=build_reviewed_joint_function_targets_v1(teacher=teacher,sequence=sequence,
            axis_nodes=axis_nodes,review_rows=joint_function_review,manifest=manifest)
        review["joint_function_receipt_candidate_fields"]=function_target.receipt_fields(
            teacher,sequence,manifest=manifest)
    morphology_target=None
    if joint_morphology_review is not None:
        if vocabulary!=LABELS_V8:
            raise ValueError("FACTORY_JOINT_MORPHOLOGY_V8_REQUIRED")
        from models.rss_vnext.native_semantic_standardization_v8 import build_joint_morphology_targets_v8
        morphology_target=build_joint_morphology_targets_v8(teacher,sequence,axis_nodes,
            review_rows=joint_morphology_review)
        # Positive auxiliary ownership and all-joint morphology cannot
        # disagree on the same reviewed native address.
        both=mask&morphology_target.known
        if bool((labels[both]!=morphology_target.labels[both]).any()):
            raise ValueError("FACTORY_JOINT_MORPHOLOGY_AUX_CONFLICT")
        review["joint_morphology_receipt_candidate_fields"]=morphology_target.receipt_fields(
            teacher,sequence,manifest=manifest)
    return dict(teacher=teacher,auxiliary_joint_owner_fields=aux_fields,
        joint_function_targets=function_target,joint_morphology_targets=morphology_target,
        semantic_receipt_candidate_fields=semantic_fields,auxiliary_receipt_candidate_fields=aux_receipt_fields,
        review_sha256=digest_json(review),palette_to_axis=mapping,
        body_path_mask=body,declared_part_ids=part_ids,support=support,
        teacher_admission=False,authority="FACTORY_MECHANICAL_BINDING_CANDIDATE_ONLY")
