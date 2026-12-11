# V65.5 — completed orientation comparison retry, 2026-12-11

Actual retry run 20261211T175115750645Z:
https://drive.google.com/drive/folders/1E9IzF2jGYfx53HshOf3Nn26PUwWQ9Nzt
Commit 85c73487a02f27dd23313c3095f873c691cf2226.
STATUS byte SHA256 b5da7cd1ac6acc0f05809317bff63ce3728704d7f9ab249b31a797a305d56ba5
RESULTS byte SHA256 df8a2232a4373322bd8c1c7586df1f294b44a6c95ad3adf47e3ebdc29122fe93
MANIFEST byte SHA256 53235a118cc0608371f63362f17d8fca1f46aa8e4b048ccbcd56855833423623
PYTEST byte SHA256 58343abfe7f5831f95d7c31b137f90601f1a06a500e6b3c6d456e47202f85c57

15/15 PASS_CANDIDATE_ONLY, 899 states, 306604 scoped native faces.
All 15 nonroot TRS exact. Max FK equivariance abs 7.105427357601002e-15.
13 retained rows independently compared to original RESULTS byte hash
6ff495e9e4e0e10b0ec1fe9b334d887693eaa7a190d0596eebbd9010ed8fab40:
all 13 equal, no result replacement. Six earlier tests pass, log reused.
Two authored actor rows:
- Inosuke 188 states, reference clip:7:t:0.033333335071802139,
  binder 85901f5c0af5aeb49e4ceeea03e669a5102a29127820f0ac79e9f6a47b361730,
  authored frame pin d2620bba1d5a81ba9d38a5597b429d1712ff488197af404cc7d50f25799fcd5d,
  max FK 9.992007221626409e-16. Pelvis/chest source-up 21.33 deg reference,
  .0361–88.0372 deg across samples.
- Hitsugaya 188 states, reference clip:6:t:0.033333335071802139,
  binder ca7184f2c61bdd4a99d0895e0785f729676b4adb4598f12df832230b90c58aaf,
  authored frame pin 6af5f4cfadf5ba9d87f3219d658ea3bbc20f5fd7248317588bef9ddd64617569,
  max FK 1.3322676295501878e-15. Pelvis/chest source-up 1.84 deg reference,
  .0402–83.8554 deg across samples.

Visual audit across previous comparison and this retry: all 15 paired
atlases opened, including new successful Hitsugaya. Same-pose alternatives.
Source-up is a candidate presentation convention, not gravity truth.
Per-actor qualitative preference (not signed up/front review):
- 48bf... Hand Painted Knight: declared-up keeps sole and torso relation.
- SK151 Pumpkin Lantern: nearly identical alternatives, no meaningful tilt.
- SK175 Epona: declared-up reduces spurious whole-actor lean.
- SK186 Ardeth: declared-up improves sole alignment, retains stance.
- SK204 Hatssut: floating; declared-up looks balanced in frontal projection,
  no support-plane evidence; cannot use feet as a gravity estimator.
- SK240 Kettle Samurai: declared-up preserves bent stance and foot orientation;
  ankle semantic conflict remains independent.
- SK274 Lizardman: both close; preserve bent neck and tail, not head straightening.
- SK290 Pumpkin Knight: declared-up improves foot orientation; source scene
  shadow is not certified physical ground.
- SK332 Link: near identical; natural crouch preserved.
- SK363 Baron: declared-up brings feet closer to common display horizon;
  missing head semantic role remains independent.
- SK365 Valkyra: floating; wing symmetry is not gravity; no grounding.
- U1027 Hawley: declared-up improves foot relation, keep archery stance.
- Astronaut: effectively identical; sampled pelvis/chest chord approaches 180
  degrees in authored motion, do not rotate each state separately.
- Inosuke: declared-up reduces tilt, keep deep crouch and authored reference.
- Hitsugaya: small difference, preserve authored state.
These are candidate display preferences based on approximate same-scale
geometric previews and earlier textured atlases, not independent measured
ground plane or a completed orientation receipt. For floating actors,
evaluate front and display convention without pretending feet contact.
Old textured atlas and new geometric atlas angle labels are not a shared
front authority: compare actual camera direction and visible front features,
not numeric azimuth alone. No new front vector signed here.

No new binder, source import, model execution, optimizer, or admission.
Next: explicit per-actor up/front review in source coordinates and
candidate global migration using existing implementation (no automatic
choice based on angle). Rebuild dependent receipts only after that.
No repetition of completed comparison court. Finish SLR and joint FRAME/DOF,
attachment/constraint work before capacity and training.
