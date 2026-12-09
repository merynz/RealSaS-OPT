# Factory10 V3.1 — actual visual-first pilot evidence
2026-12-07. No qualification, no freeze, no bulk dispatch, no model ABI change.

Run: https://drive.google.com/drive/folders/1Cri8-JRXh3CzJrKaeqoFz892FnQhgDob (20261207T133617Z, six targeted actors; 55 renders, all returncode 0). Old V3 OIDN failure is superseded for these renders only. Contact: https://drive.google.com/file/d/1ylb96Wil0_jSc5hXXoeK1CCwI3kVQQj4/view. Actual six-view sheets inspected, not just summary. Raw normal EXR is not encoded Stage B or independent F06 normal qualification.

| Actor | Actual reviewed sheet | Visual disposition | Exact scope / blocker |
|---|---|---|---|
| Knight | https://drive.google.com/file/d/1xvWmBC7oSS_xwCDNR6vWIc4y1FzoQa9V/view | HOLD framing | Source rest T, 427/1024 vertical pixels; no material defect inferred from deliberately low-poly model |
| Pieta | https://drive.google.com/file/d/1L-8D2vxTPgWgWGvtDluDspf82bVLeKwG/view | HOLD full image readability | Four-joint source edit diagnostic, wings retained, 383/1024 total silhouette height; body much smaller, dark material. Not an admitted F07 state |
| Arcee | https://drive.google.com/file/d/1vfOOHa6jmwvWH9IyVDrD47ERp2RTteet/view | Positive six-view BASE candidate review | Keep 14,15; separate weapon nodes 8,10,12; source attachment evidence and complete-bank semantics remain |
| Bombshell | https://drive.google.com/file/d/1A43HK8yPpy4sjIfZMr6vBIojo1AFKZ4v/view | Positive six-view BASE candidate review | Keep 10,11,12; separate weapon nodes 8,14,16; one source action nonrigid diagnostic |
| Aqua | https://drive.google.com/file/d/1MdTKuC0LKvW8iBCpDeLE73BjUkbNN8OR/view | Original bank fails eyes; corrected two views visually promising | https://drive.google.com/file/d/1W9tLiRUba9sSZVQQs9vfqE5Saj5xMG8U/view outline-disabled front; keep original outline evidence; rerender all six on physical-surface candidate before positive bank review |
| Asuka | https://drive.google.com/file/d/1k8E5JnVuqGIYuJ2slR7c8k_IlWZkKg8-/view | Full bank HOLD; body-only front positive | https://drive.google.com/file/d/14HipNEUDMb-SkX6SHfbW1-f2rI26o_7k/view node 8 body; node 10 weapon (286 vertices, all support on node52 Bip01 Prop1_042). Derived support-only bind diagnostic, not F07 authority; exact scale/role review and remaining views |
| Faputa | V2 only | HOLD | reference and source affine actions; no V3.1 rerun |
| Palatak | V2 only | HOLD complete | unassembled oversized armor node16; no guessed unit correction accepted; body-only candidate not full |
| Cartoon Knight | V2 only | HOLD | sword occlusion and localized native import point-cloud disagreement 0.00270; raw action nonrigid |
| Po | V2 only | HOLD | separate staffs 86/92, source body 88/90; profile/front/pose and affine mechanics |

Source scene interpretation refined using original glTF bytes and exact V3.1 source edit program (Python FK/LBS diagnostic, not repo binder). Scope-specific positive palette support: Arcee 65/91 (9260 vertices), Bombshell 52/86 (13120), Aqua physical candidate 106/109 (14696), Asuka body 30/44 (2837), Pieta 456/495 (55794), Palatak body 76/684 (2682), Po body 63/79 (9295), Cartoon Knight 44/111, Faputa default 102/120 (prior support-only state can differ). Original archive source weight sum deviations <=1.35e-7 across nine glTF; no missing positive sum encountered. Common-scale action Gram diagnostic (divide source world*IB linear map by median supported cbrt(det)): Arcee 9.10e-7, Bombshell 5.97e-5 (1 >1e-5), Aqua 1.20e-6, Asuka derived body 1.15e-7, Pieta derived 6.92e-7, Palatak base 5.28e-7, Po default 3.97e-4 (25), Cartoon Knight 0.398 (11), Faputa default 0.143 (12). This is NOT the canonical owner rigid-frame gate or proof of valid source DOF; no independent indexed replay or admission claimed.

Attachment facts: Arcee 8,10,12 each have 100% support on different native joints 19,17,21; Bombshell 8,14,16 each have 100% support on 47,96,74 (wuqi); Aqua fans 28,30 100% on joints146,145. Keep their native bytes and relationships; separate configuration/scope review is different from deleting the accessory or labeling it absent. Never automatically call all skinned nodes one assembled actor. Aqua's black single-sided outline material1 is KHR_materials_unlit. Seven paired outline/physical node pairs (7/8,10/11,13/14,20/21,23/24,32/33,35/36): source default bidirectional nearest vertex distances relative to physical bbox diagonal median 0.00108–0.00620, identical positive joint-support sets (Jaccard 1). Together with actual corrected eyes this supports a render-only shell hypothesis, not exact native correspondence or topology equivalence. Preserve outline rows separately; do not classify as physical garment or duplicate skin targets without review.

Actual V3.1 point-cloud reports (nearest-point diagnostic, not indexed identity): Pieta 4.06e-7, Arcee 1.84e-6, Bombshell 1.47e-6, Aqua 2.50e-6, Asuka 5.75e-7. All five report qualification=false. Actual camera projection normalized sample max <=6.58e-7 for six bank candidates.

A19 provisional role overlay on actual front RGB (local source world and matched camera): Arcee/Bombshell/Aqua/Asuka respectively scale 0.49927/0.030077/0.77499/0.012070, leave-one-chord-out relative median deviations 8.59/1.80/2.80/20.53%. Candidate torso/limb angles within initial screen, but source role pivots are not always anatomical centers, and Bombshell chest attachment and Asuka chord sensitivity require independent review. All four proper cross-product frames have z pointing away from actual front camera (dot -0.986 to -1.000). Do not conflate right-handed frame z with outward-facing camera; correct independently documented facing convention. No owner ABI modification or A19 frame admission.

## Framing is a model constraint, not a source scale error
Using actual V3.1 projection extents, 90% occupancy common scale, height 1024:
| Actor | Actual portrait silhouette height px | Square counterfactual px |
|---|---:|---:|
| Knight |427|759|
| Pieta |383|681|
| Arcee |922|922|
| Bombshell |910|922|
| Aqua |917|922|
| Asuka full |431|767|

Square counterfactual is arithmetic on measured extents, not a new render or training result. Actual model stage_b_reference_hw_v1 enforces H x (9H//16) and canonical input is height-fit white-square then centered portrait crop; render-plan owner enforces aspect. Therefore do not silently switch to square or crop/stretches. Geometry scale and camera fit are different; never shrink wings/weapons relative to body. Legitimate assembled equipment configuration, true neutral posture, component/role-specific calibrated evidence and local detail are preferred first. If wide full actor still unreadable, retain image HOLD and identify representation-level limitation; any aspect ABI change requires checkpoint compatibility and explicit model review.

## Next limited work
No rerender Arcee/Bombshell just to repeat same result: proceed with source role/path review, scope configuration, F00 rights/family, F06 normal/alpha and exact typed owner evidence for them. For Aqua use physical surface candidate and reviewed appearance shell policy, all six with same camera; Asuka candidate body/weapon separately, legal reference-kind and scale review. For Knight seek source-native open but narrower valid pose; Pieta evaluate true wing articulation and/or calibrated detail without losing full shape, not arbitrary wing rescale. Four remaining cases remain part of ten-actor pilot. Render only changed target, at cheap visual preview before costly final 1024 bank. No claim all ten are valid; 0 F16 admitted, 2 positive six-view visual candidates. FLOW and legal derived-reference ABI remain open.
