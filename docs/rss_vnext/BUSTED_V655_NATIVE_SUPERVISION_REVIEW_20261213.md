# V65.5 — independent 16-actor native supervision review

User-directed order: visual review before mathematics. Actual retained target evidence, not model output. Audit against source code fdaf22c69d0e4338f456903d347682f45954943b.

## Findings
- Reviewed 15 retained six-view observation atlases, Asuka authored/reference atlas, and newly generated bind/reference, sampled appearance, SLR, skin, AXIS/control, attachment and sampled motion views for all 16. Motion visual review is sampled, not all states. Separate visual review of SK332 sword/shield and SK363 pole-weapon instance ranges.
- Independent NumPy local TRS, affine bind, CSR skin, projected placement and directed carrier-gap replay: 1605 checks, zero failures. 920 states, 219103 vertices, 310350 source faces / 310348 scoped, 1202 source actions. Projection: 15 actors, 1095 learned actions, 67 nondeform sidecar rows. Asuka pending.
- Max errors: skin sum 1.38e-7, bind parameters 5.68e-14, source FP64/FP32 replay 2.20e-6 / 1.16e-5, projected placement 3.95e-14, projected matrices 2.84e-14, directed attachment gap 3.64e-14. No zero-area bind/reference triangles.
- 300/304 positive A19 anchors; 717516 base-color and 213528 typed diffuse samples. SLR known 67687/310348 scoped faces (21.81%); 45 parent-control candidates; 27 carrier-addressed attachment pairs across 14 actors. Unknown is not negative; attachment is not physical contact/constraint authority. Base instance receipts empty; later two independent instance candidates separate.
- Epona bind chart unusual but reference replay valid. Hawley U1027 span 13.6285x, placement scale ~1, arrow-like surface travels far. Astronaut min span .183000145 matches root placement scale. SK151 head separates in retained authored geometry; physical intent not inferred. No deletion, normalization, or reweighting on this evidence.
- Limits: no second full raw-source UV sampling, individual RGB/normal/ray byte replay, AXIS grammar/grid receipt replay, full later instance-pair or intervention trial replay. Earlier courts remain separate. Asuka fresh views and SLR/control/attachment evidence incomplete. No training admission, optimizer or model performance claim.

## Next gates
1. Asuka fresh selected-default full actor RGB/normal/native ray render; component review then justified SLR/control/attachment targets or explicit unknown. Do not reuse retained-rebind schema as fresh authority.
2. Projected F16 and compact forward/backward on Asuka with explicit source-purpose-aware verification (historical TRAIN versus old VAL). Do not rerun successful 15 courts.
3. Separate TRAIN_PILOT manifest, keep historical validation receipts immutable. Rotate fit-state and surface sampling in mini-fit: current diagnostic picks <=8 states and <=4096 faces using seed. Do not expose held-out states. Log per-state authored pose and per-owner contributions, especially Hawley; no speculative loss change.
4. Only after admission: optimizer mini-fit, then actual learned reconstruction and replay review.

Audit result source pins (SHA256 bytes): orientation 1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981; projection 5cc761e88ebfc4e22d2f659df53ab20ad8c133ae452c3bdfa1563649b3cbc41d; observations 67c0c7c8c852b1287d5f35c9e4443bbe663dbda1de15ca4fc695d90b1eb1f864; Asuka beec7f68387d2cb3e1a6b089bf9b10941af3e524e05ad998c2644a0d13e5b76b.

Detailed per-actor numerical results, independent scripts and rendered review atlas delivered to owner in BUSTED_V655_16_ACTOR_SUPERVISION_AUDIT.zip. This record is not a new admission receipt.
