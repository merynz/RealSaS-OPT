# First97 — Main-first P0 Closure (2026-11-29)

## Bağlayıcı karar / sonraki sohbet için başlangıç

- Referans main: c0d52dfc4149a3dab97f89c37cd11ba8d805666e.
- Aktif çalışma branch'i: rss-vnext-p0-closure. Yalnızca bu branch üzerinden P0 model/teacher/trainer işine devam et.
- PR #742 (7c9f647e07481e06f38ee2733be575d631444db1) ve dayandığı #696 (b5cb7ef6029706048fb76e5a69369aa8bbe2931f) araştırma/arşiv kaynağıdır; bütün branch'i merge/cherry-pick etme. Gereken operatörü bağımlılıklarıyla inceleyip minimal olarak taşı. Yeni araştırma adayını production default yapma.
- Main'deki Mechanics/Motion geliştirmeleri ve mevcut production architecture, graphics/SLR, curriculum, gradient routing, checkpoint/resume, source authority, compiler sözleşmeleri korunacak. Şimdilik başka Mechanics/Motion geliştirmesi yok.
- 97 kaynak / 98 actor scope sabit corpus. Tek karakter pilotu yok. Ölçüm, hata sınıflandırma ve regresyon bütün corpus üzerinde; karaktere özgü model matematiği yok. Native truth tamamlanmadan 97/97 claim etme. Native completeness teacher admission değildir.
- P0: kanıtlanmış temsil engeli, zorunlu objective bağlantısı veya gerçek execution uyumsuzluğu. Yeni attention, global-UDF-only, deneysel hybrid trainer, generated skeleton feedback, yeni taxonomy ve koordinat vocabulary varsayılan olarak alınmayacak. Modelin mevcut yetenekleri kaybedilmeyecek.
- P0 değişiklikleri doğrulandığında yalnız bu branch main'e merge edilecek; corpus training ve product qualification ayrı kapılardır. CI ve gerçek çalışma kanıtı olmadan PASS verme. Repo public olduğu sürece gerekli Actions regresyonlarını geciktirme; eski private kota kısıtı geçersiz. Her anlamlı değişiklik grubunu test et, CI sonucu olmadan PASS verme.

## İş sırası ve kabul kriteri

| Sıra | Görev | Kabul kriteri | Durum |
|---|---|---|---|
| 01 | Main'i sabitle | Tek referans commit ve production config | Baseline sabit; config runtime doğrulaması bekliyor |
| 02 | Native truth tamamla | 97 kaynak / 98 scope doğrulanmış receipt | Devam ediyor |
| 03 | Corpus field census | 97 kaynağın gerçek field kapasitesi ve domain dağılımı | Bekliyor |
| 04 | Component P0 düzeltmesi | Sessiz kırpma olmadan temsil ve masked supervision | Bekliyor |
| 05 | M* P0 düzeltmesi | Native rig/skin loss'un extraction başarısına mahkûm olmaması | Bekliyor |
| 06 | Teacher qualification | Alan bazlı, hash-bound geçerli hedefler | Bekliyor |
| 07 | Factory ve batch binder | 97 kaynağın tamamında gerçek consumer kontrolü | Bekliyor |
| 08 | A–D runtime denetimi | Uyumlu checkpoint ve generated conditioning | Bekliyor |
| 09 | Production trainer | Mevcut E objective'lerinin ve gradient yönetiminin korunması | Bekliyor |
| 10 | Gerçek eğitim | Forward, backward, optimizer, checkpoint ve inference | Bekliyor |

## Minimal değişiklik sınırı ve teknik kanıt

1. Component: contracts.py region_slots=32, component_conditioned_udf_v1.py teacher C<=64 ve OPEN/CLOSED zorunluluğu, native_component_source_court_v1.py complete bijection. Önce indexed shell != geometric scope != SLR != PART ayrımıyla corpus census. Mevcut bağımsız signed/unsigned decoder korunacak; unknown domain maskele, signed alanı yalnız doğrulanmış kapalı domain'de kullan. Kapasite/work budget HOLD açık raporlanır. AR+STOP sadece gerekliliği kanıtlanırsa. Var olan semantic slot mimarisini sebepsiz değiştirme. Dense C*R*Q matching maliyetini ölç; sparse/chunked çözümü gerekirse aktar.
2. M*: main native_source_skin_field_v1.py ve mira_embedded_codec_source_training_v1.py zaten native indexed loss/codec destekliyor. product_axis_mira_seeded_training_v1.py native R3'ü M* context sonrasında çağırıyor. Mevcut control memory'nin mesh-optional yolunu incele. Native skeleton prefix / stationary FSQ / binder parçalarını seçici aktar; mesh-aware final refinement ve generated behavior objective'leri korunacak. Teacher rig/mesh'i scene input yapma. D/E phase ordering ve upstream stationarity kanıtla. M* başarısızlığında unrelated native objective'ler çalışabilmeli.
3. Qualification: strict layered replay'i gerektiği yerde koru. Native geometry/skin/rig truth için independently qualified relaxed address replay; unknown SLR veya shared layer vertex geometry'yi otomatik reddetmemeli. Invalid skin maskeleri, original affine/pose, palette ve provenance korunur. Complete inventory yoksa absence/STOP teaching yok. No invented weights, labels, rights, sign or pose.
4. Main production config: RSSvNextConfig.for_busted_product_v2() / make_broad_humanoid_config_v2 selects SURFACE_MEASURE_V1, JOINT_CHAIN_PART_V1, HUMANOID_RECIPROCAL_GEODESIC_V1, POINT_QUERY_CROSS_ATTENTION, ROLE_ADDRESSED_DYNAMIC_GRAPH_V2, QMAS_GEOMETRIC_GATE_V1, COMPONENT_SLR_V2 and independent signed component fields. Generic config defaults not production defaults. Pin exact config hash. Preserve humanoid_production_calibration_v1.py current weights; calibrate using measured gradients, not speculation.
5. Teacher/runner: exact native receipts, independent qualification, source/generator binding, A canonical / B multiview / C shared scene / D FSQ / E five-stage curriculum. Existing profiles, checkpoint, optimizer, gradient audit, graphics, semantic, attachment and runtime integration preserved. Objective-family coverage and unknown reasons reported across all 97. No false training admission or claimed unseen generalization. Held-out independent evaluation later.

## Safe research reuse

The #742 source pin is a reference, not a new baseline. The field census/materializer tools import native_surface_scope_v4, native_field_audit_v3, native_teacher_replay_v3, component_distance_measure_v2 from stacked #696; those files are absent on baseline main. Do not copy isolated modules and declare closure. Inspect transitive dependency graph; move only needed offline measurement/qualification functions with regression tests. Keep private data and private paths out of repo. Preserve full historical standardization body in STANDARDIZATION_PROTOCOL_V220_TR.md with this plan taking precedence.

## Next execution

Complete/verify V4 and V4.1 native queue; read actual receipts across the full cohort, measure field inventory and per-objective validity, then implement P0 fixes based on observed failures on this branch. In parallel inspect dependencies and existing main runtime, but no broad model redesign. Progress UI should show source count, active stage, success/HOLD/error and persist detailed logs separately.

## P0 implementation checkpoint — 2026-11-29

- Native replay: strict layer-partition default preserved. Opt-in native indexed R3/D replay accepts UNKNOWN and shared SLR vertices while preserving component/receipt/geometry guards. Regression added; not yet executed.
- Native AXIS prefix: existing causal grammar objective masks FSQ suffix and absence targets; independent receipt and existing mesh-optional control memory, no new model head. Commits ed81a16, f84b0ec, f40cd28.
- Existing E trainer integration: opt-in native_axis_prefix_weight, SOURCE_NATIVE_AXIS_PREFIX teacher family, new explicitly versioned early phase owner variant; legacy owner/schema and objective digest when disabled preserved. Same seeded trainer, checkpoint policy, exact gradient task partition and measured objective evidence. E1 permitted extraction recovery can update field and AXIS together, without asserting indexed M* availability. Missing prefix/invalid receipt fails. E2 extraction failure remains fail closed, not a silent visual-loss skip. Existing full FSQ/mesh-aware E3-E5 unchanged. Regression test covers actual optimizer step and frozen codec, not yet executed. Commits b0a3d23 through c27618e.
- IMPORTANT: E launcher still follows verified D; early E integration alone does NOT prove a pre-D prefix warmup, full native MIRA E objective independent of extraction, partial inventory support, stationary FSQ compatibility, or generated product deformation. These are OPEN. Preserve these distinctions in every handoff.
- Next work: independent native rig prefix materialization/binding and pre-D phase ordering; native R3 objective scheduling with explicit source validity, no fabricated M* transport. Component domain/capacity remains pending corpus scope census. Run grouped CPU/integration regressions before any merge. Do not reopen archived #742. After actual P0 closure, review missing Rigel3D contributions against measured needs; no premature architecture redesign.

### Native rig / D input adapters — next checkpoint

- Added independent offline operators: tools/truth_foundry/native_rig_teacher_materialization_v1.py (native graph, affine, frame candidate, palette order), native_teacher_replay_v3.py (exact barycentric/skin replay), native_surface_teacher_materialization_v1.py (same canonical candidate frame, native face/skin, UNKNOWN masks). No dependency on the #742 hybrid model or #696 scope machinery. Both receipt versions supported; no private assets or admission minted.
- Added native_rig_materialized_binding_v1.py: independent archive/hash review, causal scaffold without any surface/skin prerequisite, explicit coordinate/rotation/grammar capacity HOLD, role CE only with reviewed role AND non-role addresses. Existing E batch adapter binds the prefix only. Added native_codec_materialized_binding_v1.py: exact source identity, shared frame digest, reviewed face/skin archive, native node palette reorder and existing D batch ABI. D retains full weight coverage gate. Partial numeric skin rows are preserved with mask, not filled; invalid D rows are HOLD, not source exclusion.
- Added synthetic regressions for graph/affine/order, archive identity, UNKNOWN SLR and native D input. Runtime/CI execution pending. This is operator and adapter implementation, not First97 teacher materialization or training completion. Existing pre-D C phase needs native prefix integration and frozen-H/AXIS stationarity validation; full native R3 E loss scheduling and independently reviewed registry generation remain OPEN. Coordinate range must be measured across all 97 sources before extending any vocabulary.

### C -> D native prefix integration checkpoint

- Existing C SLRM trainer supports explicit opt-in native_axis_prefix_weight and hash-bound independent prefix registry; disabled legacy objective policy unchanged. On enabled paired source batches use the existing product encode_generated_multiview ONCE, share that H between native JOINT/FRAME prefix and original ray/mesh rendering losses. No source rig injected into H. Native prefix supplied by reviewed materialized rig batch adapter, checked against independent render receipt asset identity. C launcher activates AXIS/control owner prefixes before fresh optimizer; MIRA and vision stay frozen. All TRAIN assets require declared prefix family coverage for opt-in; real coverage is still pending. Keep existing stage3 signed-source and mesh-render guards.
- Added regression for actual C render+AXIS optimizer update, single H encoding, frozen MIRA, missing/forged prefix rejection and resume policy drift. Test added; exact latest CI status must be checked before declaring closure.
- D already freezes upstream parameters/modes and verifies full state at checkpoint/export. Stationary label export now explicitly records frozen upstream state SHA in addition to codec SHA and checks state identity. This proves snapshot lineage only, NOT invariant FSQ labels under later E H/AXIS updates. Measure live E context drift and downstream behavior with actual qualified corpus; do not auto-refresh fixed labels or freeze all E learning silently. Full extraction-independent native MIRA E scheduling and per-objective qualification/masked skin remain open.
- No broad #742 merge; no production defaults/loss coefficients changed. C and E prefix opt-in coefficients need deliberate profile selection when real batch coverage is available.

### Native FSQ drift diagnostic checkpoint

- Added read-only native D -> E audit: compare stationary labels and current frozen-codec re-encoding in identical live base-decoder context, token/joint change counts and area-weighted base replay loss. D source and stationary receipts must bind exact inputs; source mesh never enters AXIS memory. No silent label refresh, no loss or production policy changes. Caller must supply live E checkpoint state from same pinned observations and generated views. Offline operator only; live E runner integration, full model replay regression and real corpus measurement remain open. Token count regression added. No admission issued.

### Extraction-independent native MIRA operator checkpoint

- Extracted the existing native AXIS prefix receipt validator without changing its loss. Added a native MIRA operator that binds the reviewed skeleton prefix, stationary native D FSQ export (same exact source geometry, weights, sequence, frozen codec), and independent R3 receipt; uses existing mesh-optional AXIS memory and existing native indexed MIRA loss including qualified authored poses. No source mesh in AXIS memory, no M* extraction or transport, no new neural heads or loss weights. Added actual tiny shared-model optimizer regression with extraction forbidden, negative receipt tests and frozen codec check. Not executed yet. This operator does NOT schedule E batches; E phase ownership, gradient/task partition, evidence and launcher integration remain open. Full D coverage is still required; partial skin cannot masquerade as a complete D export. No existing mesh-aware loss disabled.

### Early E independent native MIRA scheduling

- Existing E1/E2 trainer now has opt-in native independent MIRA coefficient and distinct source batch fields, checked against pinned native D rows and independent R3/prefix receipts. Successful geometry and explicitly allowed E1 recovery both accumulate native loss; E2 still fails closed on extraction error. New versioned early owner policy activates MIRA hierarchy/context, preserves D codec/base decoder and existing geometric owners; missing unregistered native family is UNKNOWN. Gradient routing, audit, measured evidence and objective/checkpoint identity include the independent loss. Launcher checks D handoff and exact declared TRAIN/VAL population. No production default/weight change. Real First97 batch binding, partial skin and corpus measurement remain open; legacy 300–400 cohort size gate also needs an explicit First97 policy. New integration has not yet run CI.

- CI on ee91f50: unified integration 1715 passed, 27 skipped, 1 failed; learned ownership 1483 passed, 20 skipped, same native MIRA test. Tiny config has the legacy LOCKED_PREFIX_V1 policy string but no template; corrected guard to reject actual locked template only. New regression outcome pending.

### First97 cohort execution policy

- Added explicit `FIRST97_SCHEMA` (97 source identities, not 98 actor scopes), domain-separated cohort digest. Existing 300–400 default remains unchanged. All known live runner, D stationary export, E validation/resume and evidence requalification callers use the pinned cohort schema. No invented receipts, no automatic split, no permission to train on validation or unseen sources, no full pilot qualification. Regression uses 97 synthetic records for contract only; actual First97 manifest/splits and verified receipts still required. Full corpus source identities and per-scope binding remain to be reconciled with Native Truth. No actual teacher admission or training issued.

### Partial native skin support

- R3 teacher and sparse loader accept an explicit independently hash-bound vertex support mask. Retain raw unknown numeric rows, verify simplex on known vertices only, require all three corners for an admitted sample (conservative common support for skin/chain/probe/authored pose). Original full-skin receipt ABI unchanged when mask is absent. No repair/imputation, no relaxation of D full coverage. Full stationary D independent objective explicitly rejects partial vertex coverage until a separate causal predicted-code policy is integrated. Tests cover masked replay, raw rows, unsupported triangle and receipt drift. Actual partial archive adapter/early E causal-code path and corpus qualification remain open. No training or admission issued.

- Extended the existing real StructuralTrainer E1 extraction-recovery optimizer regression to run with native MIRA enabled on the same shared model and qualified synthetic fixture, check no M* build, actual MIRA hierarchy parameter update, fixed codec, measured ownership/exposure and exact gradient partition. No new trainer. CI not yet verified.

### Partial native MIRA causal suffix

- Fixed CI-reported unterminated string in E1 test fixture. Added separately receipt-bound partial R3 operator mode: full D labels absent; replay reviewed JOINT/FRAME scaffold, generate skin suffix with existing AXIS KV cache in eval/no-grad, restore exact training flags, rescore emitted sequence for STE through same MIRA. No source FSQ CE or placeholder conditioning in suffix. Partial mask pins R3 source and only known triangles contribute. Frozen codec must match completed D handoff from other complete sources. Test parameterizes existing real model optimizer diagnostic with partial evidence and rejects invalid policy. Not yet connected to production E launcher/batch binder; no real partial admission or GPU measurement. CI pending.

### Partial E runtime binding

- Added distinct SOURCE_NATIVE_PARTIAL_MIRA cohort family and separate partial policy registry. Real launcher joins independent R3 receipt, D handoff and frozen codec, checks disjoint full/partial populations over TRAIN/VAL. E trainer chooses exact source policy, forbids stationary sequence in partial mode and records actual partial/stationary objective exposure. Existing E1 recovery optimizer regression now includes partial mode. Prior 6e25653 unified regression passed; new changes pending CI. Archive reader, later E partial exposure, real corpus admission remain open.

- Materialized partial native R3 archive binder shares D's byte/hash, canonical frame, native indexed witness and palette-order replay; separate archive review schema plus independently pinned R3 teacher receipt mandatory. Conservative full-triangle sample support, no normalization or filling unknown skin, no stationary D labels; original full codec binder remains strict. Added synthetic archive regression for disjoint admission and exact support/reordering. CI pending. Actual First97 archive reviews and registry assembly are not issued here.

### P0-01 measured component census checkpoint

- Live Drive V4 progress: 86 verified native scopes/sources; 72,892 reported indexed shells across the 86 rows; 85 over 32, largest 12,908. Magmarex HOLD_TIMEOUT at receipt readback, Saydon active. Component Evidence v1 summary has 20 actors, conservative candidate counts 9..452, not admitted geometric or mechanical domain counts. Do not infer required slot count from shell statistics. Selectively imported standalone archived scope/inventory/import operators (not #742 model or trainer), retaining candidate-only authority, no weld, exact face partition, streaming pair budget. Added First97 census CLI requiring exact 97 sources/98 scopes and receipt SHA per scope; incomplete scopes explicit HOLD, no slot/admission claim. Synthetic contract regression added. Full 97 census not run; exact manifest assembly and native files still required. No architecture capacity change.

- Replaced production fixed-slot assignment's dense differentiable [C,R,Q] SmoothL1 allocation with bounded detached pair cost and exact matched differentiable replay, retaining UDF/kind/signed coefficients, Hungarian and complete-inventory unknown behavior. FP32/FP64 cost accumulation improves low precision stability (near-tie assignment may change). Regression compares exact masked costs under tiny chunk budgets and signed gradients. This does not increase slot count or eliminate all-slot field graph storage. Existing region slots also feed semantic membership and AXIS memory: do not enlarge indiscriminately. CI pending.

- Added opt-in variable geometric context sequence operator (GRU attention on same H, separate EMIT/STOP head, existing signed/UDF/kind decoder reused). Semantic region slots and AXIS memory unchanged. UNKNOWN topology retains a proposed context; no STOP on partial evidence; resource exhaustion abstains without truncation. Tests unroll 301 contexts and demonstrate field/gradient reuse and explicit STOP vs UNKNOWN, not real corpus learned cardinality. No production config switch, no native registry/matched objective or TESSA extraction integration yet. Full scope census and qualified field/complete-inventory receipts required before promoting. Adapted the useful context-only idea from archived research without importing its duplicate field heads or three-way STOP/OPEN/CLOSED conflation. CI pending.
