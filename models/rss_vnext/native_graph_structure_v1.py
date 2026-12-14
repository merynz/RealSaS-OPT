"""V104 graph-first structure objective on the existing AXIS/morphology owners.

Review is loss-only. Fit graph addresses are privileged native AE replay;
free generated structure does not accept them. No legal controls/skin codes
are minted from the diagnostic structural serialization.
"""
import torch
from .busted_humanoid_taxonomy_v2 import BODY_V2,LABELS_V8
from .native_semantic_standardization_v8 import masked_joint_morphology_loss_v8
from .experts.axis.native_graph_chain_boundary_v1 import chain_boundary_sites_v1

def native_graph_morphology_v1(model,graph_output,semantic_context):
    head=model.humanoid_auxiliary_joint_owner
    pred=semantic_context[0]
    if head is None or pred is None:
        raise ValueError("MATERIAL_GRAPH_MORPHOLOGY_OWNER_REQUIRED")
    logits=head(joint_hidden=graph_output["hidden"][None],
        predicted_category_context=pred.category_context).morphology_logits
    if logits is None or logits.shape!=(1,len(graph_output["hidden"]),len(LABELS_V8)+1):
        raise ValueError("MATERIAL_GRAPH_MORPHOLOGY_DOMAIN")
    return logits

def native_graph_structure_objective_v1(model,graph_output,semantic_context,parents,review):
    axis=model.axis
    logits=native_graph_morphology_v1(model,graph_output,semantic_context)
    h=graph_output["hidden"];m=logits[0]
    # The SAME graph-first discrete serializer used by inference. In native
    # fit only, teacher parents define the stable material address domain.
    structure=axis._serialize_graph_first_structure_v1(graph_output,m,
        skin_tokens_per_joint=model.cfg.skin_tokens_per_joint,fit_parents=parents)
    terms={}
    receipt=dict(review_present=review is not None,fit_parent_addresses=True,
        source_part_ids_in_mira=False,source_morphology_in_forward=False,
        known_morphology=0,known_boundary=0,known_part_paths=0,known_body_paths=0,
        training_admission=False)
    if review is None:
        return structure,terms,receipt
    if review.get("candidate_only") is not True or review.get("teacher_admission") is not False:
        raise ValueError("MATERIAL_GRAPH_STRUCTURE_REVIEW_AUTHORITY")
    target=review["morphology_targets"];labels=target.labels[0];known=target.known[0]
    if labels.shape!=(len(h),) or known.shape!=labels.shape or labels.dtype!=torch.long or known.dtype!=torch.bool:
        raise ValueError("MATERIAL_GRAPH_STRUCTURE_REVIEW_DOMAIN")
    if bool(known.any()):
        terms["native_graph_morphology"]=masked_joint_morphology_loss_v8(logits,target)
    reviewed=review["part_graph"]
    paths=reviewed.chain_paths
    by=dict(zip(paths,reviewed.part_by_chain))
    if len(by)!=len(paths):
        raise ValueError("MATERIAL_GRAPH_STRUCTURE_DUPLICATE_PATH")
    # V95: explicit split positive; negative only fully reviewed triple
    # inside an existing reviewed path. Unknown is neither class.
    inside=set(chain_boundary_sites_v1(paths))
    edges={(a,b) for p in paths for a,b in zip(p,p[1:])}
    expected={(p,i) for i,p in enumerate(parents) if p>=0}
    if edges!=expected or sum(len(p)-1 for p in paths)!=len(expected):
        raise ValueError("MATERIAL_GRAPH_STRUCTURE_REVIEW_EDGES")
    sites=structure["boundary_sites"]
    cut=torch.tensor([s not in inside for s in sites],device=h.device,dtype=torch.bool)
    mask=torch.tensor([s not in inside or bool(known[list(s)].all()) for s in sites],device=h.device,dtype=torch.bool)
    if bool(mask.any()):
        z=axis.native_chain_boundary(h,m,sites)
        terms["native_graph_chain_boundary"]=axis.native_chain_boundary.qualified_loss(z,cut,mask)
    # V96: only exact predicted-path matches are supervised. Do not use
    # reviewed cuts to create the neural relation readout's input paths.
    predicted=structure["paths"]
    if predicted:
        part=torch.tensor([by.get(p,-1) for p in predicted],device=h.device,dtype=torch.long)
        body=torch.tensor([p in by and by[p]<0 and bool(known[list(p)].all())
                           and bool((labels[list(p)]<len(BODY_V2)).all()) for p in predicted],
                          device=h.device,dtype=torch.bool)
        if bool((part>=0).any() or body.any()):
            out=axis.native_graph_part_relations(h,m,predicted)
            terms["native_graph_part_relation"]=axis.native_graph_part_relations.qualified_loss(out,part,body)
        receipt.update(known_part_paths=int((part>=0).sum()),known_body_paths=int(body.sum()))
    receipt.update(review_sha256=review["review_sha256"],known_morphology=int(known.sum()),
                   known_boundary=int(mask.sum()),reviewed_positive_boundary=int((cut&mask).sum()))
    return structure,terms,receipt
