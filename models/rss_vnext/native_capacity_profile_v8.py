"""Single selected next-pilot V8 graph; not a training or quality admission.

The historical V5 experiment remains reproducible with its pinned config.
No alternate inference algorithm, no duplicated owner, no checkpoint reuse
across changed widths. Only capacity and unreachable graph allocation change.
"""
from dataclasses import replace
from .contracts import RSSvNextConfig
from .busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2

def make_busted_native_capacity_config_v8(*,native_graph_readout_policy="CAUSAL_JOINT_V1",
        native_dual_skin=False):
    cfg=make_broad_humanoid_config_v2(replace(RSSvNextConfig(),
        tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_native_only_graph=True,
        # The selected native pilot uses actual source-local affine TRS,
        # not the historical rigid bind/reference readout.
        material_native_local_trs_readout=True,
        material_native_graph_readout_policy=native_graph_readout_policy,
        material_record_cell_spacing=.25,material_record_max_vertices=32,
        material_record_code_width=256,material_latent_width=64,
        material_layers=6,material_pool_tokens=128,
        control_hidden_dim=512,control_layers=12,control_max_seq=8192,
        skin_hidden_dim=512,skin_max_influences=12,
        material_flow_hidden_dim=768,material_flow_layers=12,
        material_flow_heads=12,material_cell_mixture_components=32,
        material_pose_context_layers=4,material_edit_context_layers=4,material_structure_modes=8))
    if type(native_dual_skin) is not bool:
        raise ValueError("NATIVE_DUAL_SKIN_POLICY_TYPE")
    if native_dual_skin:
        cfg=replace(cfg,skin_decoder_mode="NATIVE_DUAL_RELATION_V1")
    cfg.validate()
    return cfg
