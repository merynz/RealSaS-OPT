package capability

import "context"

// Each stable role has exactly one provider. Proof owns the permission to
// decide product PASS, not a grant to manufacture PASS from candidate bytes.
const ProductMechanicsContractV1 = "RealSaS.ProductMechanicsCompile.v1"
const ProductGraphicsContractV1 = "RealSaS.ProductGraphicsCompile.v1"
const ProductMotionContractV2 = "RealSaS.ProductMotionCompile.v2"
const ProductProofContractV1 = "RealSaS.ProductProofCompile.v1"

type ProductMechanicsProvider struct{}
type ProductGraphicsProvider struct{}
type ProductMotionProvider struct{}
type ProductProofProvider struct{}

func downstreamDescriptor(role ProductRoleID, dependencies []string, metadata map[string]any) ([]Descriptor, error) {
	ids, err := responsibilityIDsForRole(role)
	if err != nil {
		return nil, err
	}
	metadata["product_role_id"] = string(role)
	metadata["responsibility_ids"] = ids
	row := Descriptor{}
	row.ID = "product." + string(role)
	row.Kind = KindModule
	row.OwnerModuleID = "product." + string(role)
	row.ExecutorActivity = "engine.execute_capability.v1"
	row.Dependencies = dependencies
	row.AllowedModes = []Mode{ModeProduct, ModeDeveloper}
	row.ProductPassAuthority = role == ProductRoleProof
	row.Metadata = metadata
	return []Descriptor{row}, nil
}

func (ProductMechanicsProvider) Capabilities(context.Context) ([]Descriptor, error) {
	metadata := map[string]any{}
	metadata["implementation_class"] = "COMPILER"
	metadata["interface_contract"] = "RealSaS.ProductMechanicsCompile.v1"
	metadata["executor_contract"] = "RealSaS.ProductMechanicsCompile.v1"
	metadata["input_mesh_artifact_type"] = "RealSaS.CanonicalMeshIR"
	metadata["input_mesh_schema_version"] = "v1"
	metadata["input_rig_artifact_type"] = "RealSaS.CanonicalRigIR"
	metadata["input_rig_schema_version"] = "v2"
	metadata["input_skin_artifact_type"] = "RealSaS.CanonicalSkinIR"
	metadata["input_skin_schema_version"] = "v2"
	metadata["output_artifact_type"] = "RealSaS.CanonicalMechanicsIR"
	metadata["output_schema_version"] = "v1"
	metadata["required_models"] = []any{}
	policy := map[string]any{}
	policy["max_position_drift"] = 0.00001
	policy["max_constraint_residual"] = 0.0001
	metadata["rest_qualification"] = policy
	intervention := map[string]any{}
	intervention["enabled"] = true
	intervention["max_probed_controls"] = 128
	intervention["max_full_mesh_deformation_probes"] = 4
	intervention["relative_translation"] = 0.02
	intervention["max_constraint_residual"] = 0.001
	metadata["control_intervention_policy"] = intervention
	metadata["auxiliary_outputs"] = []any{
		map[string]any{"role": "mechanics_intervention_court", "artifact_type": "RealSaS.MechanicsInterventionCourt", "schema_version": "v1"},
		map[string]any{"role": "mechanics_dynamic_integrity_court", "artifact_type": "RealSaS.MechanicsDynamicIntegrityCourt", "schema_version": "v1"},
		map[string]any{"role": "mechanics_neural_attachment_replay", "artifact_type": "RealSaS.MechanicsNeuralAttachmentReplay", "schema_version": "v1"},
	}
	metadata["dynamic_integrity_policy"] = map[string]any{
		"enabled":                 true,
		"max_faces":               1024,
		"max_controls":            128,
		"relative_translation":    0.02,
		"max_constraint_residual": 0.001,
	}
	metadata["dynamic_integrity_not_source_contact_or_secondary_motion"] = true
	metadata["source_contact_qualified_by_intervention"] = false
	metadata["learned_secondary_motion_qualified_by_intervention"] = false
	metadata["can_mint_product_revision"] = false
	return downstreamDescriptor(ProductRoleMechanics, []string{"product.mesh", "product.rig", "product.skin"}, metadata)
}

func (ProductGraphicsProvider) Capabilities(context.Context) ([]Descriptor, error) {
	metadata := map[string]any{}
	metadata["implementation_class"] = "COMPILER"
	metadata["interface_contract"] = "RealSaS.ProductGraphicsCompile.v1"
	metadata["executor_contract"] = "RealSaS.ProductGraphicsCompile.v1"
	metadata["input_mesh_artifact_type"] = "RealSaS.CanonicalMeshIR"
	metadata["input_mesh_schema_version"] = "v1"
	metadata["input_rig_artifact_type"] = "RealSaS.CanonicalRigIR"
	metadata["input_rig_schema_version"] = "v2"
	metadata["input_skin_artifact_type"] = "RealSaS.CanonicalSkinIR"
	metadata["input_skin_schema_version"] = "v2"
	metadata["input_mechanics_artifact_type"] = "RealSaS.CanonicalMechanicsIR"
	metadata["input_mechanics_schema_version"] = "v1"
	metadata["input_mechanics_intervention_artifact_type"] = "RealSaS.MechanicsInterventionCourt"
	metadata["input_mechanics_intervention_schema_version"] = "v1"
	metadata["mechanics_intervention_required"] = true
	metadata["mechanics_intervention_not_source_contact"] = true
	metadata["input_evidence_artifact_type"] = "RealSaS.GraphicsEvidence"
	metadata["input_evidence_schema_version"] = "v1"
	metadata["input_evidence_optional_legacy"] = true
	metadata["manual_graphics_evidence_required"] = false
	metadata["input_source_artifact_type"] = "RealSaS.RSSvNextUncalibratedTwoImageSource"
	metadata["alternate_calibrated_source_artifact_type"] = "RealSaS.RSSvNextTwoViewSource"
	metadata["raw_scene_artifact_type"] = "RealSaS.RSSvNextUncalibratedNeuralSceneCarrier"
	metadata["raw_scene_schema_version"] = "v1"
	metadata["raw_construction_receipt_artifact_type"] = "RealSaS.RSSvNextUncalibratedConstructionReceipt"
	metadata["raw_typed_region_relation_mask_required"] = true
	metadata["raw_source_alpha_static_mesh_replay_required"] = true
	metadata["raw_source_rgb_image_plane_candidate_artifact_type"] = "RealSaS.RSSvNextSourceRGBImagePlaneCandidates"
	metadata["raw_source_rgb_image_plane_candidate_schema_version"] = "v1"
	metadata["raw_source_rgb_source_surface_ownership_qualified"] = false
	metadata["raw_source_rgb_source_camera_observed"] = false
	metadata["raw_mesh_uv_texture_atlas_artifact_type"] = "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
	metadata["raw_mesh_uv_texture_atlas_schema_version"] = "v1"
	metadata["raw_mesh_uv_texture_surface_ownership_qualified"] = false
	metadata["raw_mesh_uv_2d_draw_order_independent"] = true
	metadata["raw_mesh_uv_same_h_graphics_logits_used"] = true
	metadata["raw_mesh_uv_inferred_color_not_source_observed"] = true
	metadata["raw_native_interactive_preview_artifact_type"] = "RealSaS.RSSvNextNativeInteractivePuppetPreview"
	metadata["raw_native_interactive_preview_schema_version"] = "v1"
	metadata["raw_native_interactive_preview_release_authorized"] = false
	metadata["raw_native_interactive_preview_virtual_camera"] = true
	metadata["input_source_schema_version"] = "v1"
	metadata["input_fanout_artifact_type"] = "RealSaS.RSSvNextProductEvidenceFanout"
	metadata["input_fanout_schema_version"] = "v1"
	metadata["same_shape_inference_graphics_consumed"] = true
	metadata["source_visibility_qualified_by_graphics"] = false
	metadata["attachment_socket_qualified_by_graphics"] = false
	metadata["output_artifact_type"] = "RealSaS.CompiledGraphics"
	metadata["output_schema_version"] = "v1"
	metadata["required_models"] = []any{}
	metadata["source_appearance_qualified_by_graphics_evidence"] = false
	metadata["can_mint_product_revision"] = false
	return downstreamDescriptor(ProductRoleGraphics, []string{"product.shape", "product.mesh", "product.rig", "product.skin", "product.mechanics"}, metadata)
}

func (ProductMotionProvider) Capabilities(context.Context) ([]Descriptor, error) {
	metadata := map[string]any{}
	metadata["implementation_class"] = "COMPILER"
	metadata["interface_contract"] = "RealSaS.ProductMotionCompile.v2"
	metadata["executor_contract"] = "RealSaS.ProductMotionCompile.v2"
	metadata["input_rig_artifact_type"] = "RealSaS.CanonicalRigIR"
	metadata["input_rig_schema_version"] = "v2"
	metadata["input_mechanics_artifact_type"] = "RealSaS.CanonicalMechanicsIR"
	metadata["input_mechanics_schema_version"] = "v1"
	metadata["input_proposal_artifact_type"] = "RealSaS.ControlMotionClipProposalIR"
	metadata["input_proposal_schema_version"] = "v1"
	// Optional independently provided source-rig animation and an EXACT
	// source joint -> canonical FK/ROOT control address map. A source clip
	// never authorizes a new neural model, a license claim or ProductPASS.
	metadata["input_source_rig_motion_artifact_type"] = "RealSaS.SourceRigMotion"
	metadata["input_source_rig_motion_schema_version"] = "v1"
	metadata["input_control_retarget_binding_artifact_type"] = "RealSaS.ControlMotionRetargetBinding"
	metadata["input_control_retarget_binding_schema_version"] = "v1"
	metadata["source_motion_mapping_requires_exact_existing_controls"] = true
	metadata["source_motion_retarget_does_not_claim_rights_or_visual_parity"] = true
	// Native extracted clips use the same explicit retarget admission; the
	// schema and optional coverage evidence do not authorize rights or PASS.
	metadata["input_native_motion_source_clip_artifact_type"] = "RealSaS.MotionSourceClip"
	metadata["input_native_motion_source_clip_schema_version"] = "v2"
	metadata["input_native_motion_clip_requires_exact_existing_controls"] = true
	metadata["native_motion_clip_source_rights_not_implied_by_schema"] = true
	metadata["humanoid_auxiliary_motion_coverage_opt_in_contract"] = "BUSTED.HumanoidAuxiliaryRetargetCoverage.v1"
	metadata["output_artifact_type"] = "RealSaS.CanonicalMotionIR"
	metadata["output_schema_version"] = "v2"
	metadata["required_models"] = []any{}
	metadata["animation_source_input_required"] = false
	metadata["default_rest_hold_policy"] = "DETERMINISTIC_ZERO_TRACK_REST_HOLD_V1"
	metadata["can_mint_product_revision"] = false
	return downstreamDescriptor(ProductRoleMotion, []string{"product.rig", "product.mechanics"}, metadata)
}

func (ProductProofProvider) Capabilities(context.Context) ([]Descriptor, error) {
	metadata := map[string]any{}
	metadata["implementation_class"] = "COMPILER"
	metadata["interface_contract"] = "RealSaS.ProductProofCompile.v1"
	metadata["executor_contract"] = "RealSaS.ProductProofCompile.v1"
	metadata["input_mechanics_artifact_type"] = "RealSaS.CanonicalMechanicsIR"
	metadata["input_mechanics_schema_version"] = "v1"
	metadata["input_graphics_artifact_type"] = "RealSaS.CompiledGraphics"
	metadata["input_graphics_schema_version"] = "v1"
	metadata["input_motion_artifact_type"] = "RealSaS.CanonicalMotionIR"
	metadata["input_motion_schema_version"] = "v2"
	metadata["input_runtime_graphics_artifact_type"] = "RealSaS.RuntimeGraphics"
	metadata["input_runtime_graphics_schema_version"] = "v1"
	metadata["runtime_graphics_required"] = true
	metadata["input_raw_source_rgb_image_plane_artifact_type"] = "RealSaS.RSSvNextSourceRGBImagePlaneCandidates"
	metadata["input_raw_source_rgb_image_plane_schema_version"] = "v1"
	metadata["raw_source_rgb_independent_pixel_replay_required"] = true
	metadata["input_raw_mesh_uv_texture_atlas_artifact_type"] = "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
	metadata["input_raw_mesh_uv_texture_atlas_schema_version"] = "v1"
	metadata["raw_mesh_uv_texture_atlas_replay_required"] = true
	metadata["input_raw_native_preview_artifact_type"] = "RealSaS.RSSvNextNativeInteractivePuppetPreview"
	metadata["input_raw_native_preview_schema_version"] = "v1"
	metadata["raw_native_preview_independent_replay_required"] = true
	metadata["input_native_user_edit_revision_artifact_type"] = "RealSaS.RSSvNextCanonicalUserEditRevision"
	metadata["input_native_user_edit_revision_schema_version"] = "v1"
	metadata["input_native_user_edit_preview_artifact_type"] = "RealSaS.RSSvNextEditedGraphicsPreview"
	metadata["input_native_user_edit_preview_schema_version"] = "v1"
	metadata["input_native_user_edit_raster_artifact_type"] = "RealSaS.RSSvNextCanonicalUserEditNativeRasterBundle"
	metadata["input_native_user_edit_raster_schema_version"] = "v1"
	metadata["input_native_user_edit_court_artifact_type"] = "RealSaS.RSSvNextCanonicalUserEditNativeExecutionCourt"
	metadata["input_native_user_edit_court_schema_version"] = "v1"
	metadata["native_user_edit_four_artifact_set_optional_but_atomic"] = true
	metadata["native_user_edit_independent_replay_host_only"] = true
	metadata["native_user_edit_sample_cannot_mint_product_revision"] = true
	metadata["input_mechanics_intervention_artifact_type"] = "RealSaS.MechanicsInterventionCourt"
	metadata["input_mechanics_intervention_schema_version"] = "v1"
	metadata["mechanics_intervention_required"] = true
	metadata["dynamic_integrity_court_required"] = true
	metadata["input_dynamic_integrity_artifact_type"] = "RealSaS.MechanicsDynamicIntegrityCourt"
	metadata["input_dynamic_integrity_schema_version"] = "v1"
	metadata["canonical_cross_expert_parent_reopen_required"] = true
	metadata["output_artifact_type"] = "RealSaS.ProductProofDiagnostic"
	metadata["output_schema_version"] = "v1"
	metadata["required_models"] = []any{}
	metadata["product_revision_requires_independent_admission"] = true
	metadata["can_mint_product_revision"] = false
	return downstreamDescriptor(ProductRoleProof, []string{
		"product.input", "product.shape", "product.mesh", "product.rig",
		"product.skin", "product.mechanics", "product.graphics", "product.motion",
	}, metadata)
}
