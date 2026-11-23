---
title: "BUSTED / RSS.vNext — Truth Foundry Master Reçetesi"
version: "1.0 — karar ve teacher sözleşmesi"
date: "2026-11-23"
status: "Normatif üretim tasarımı; source corpus ve model başarı kabulü değildir"
canonical_path: "docs/rss_vnext/BUSTED_TRUTH_FOUNDRY_MASTER_v1.md"
---

# BUSTED / RSS.vNext
## TRUTH FOUNDRY — TEK KANONİK ÜRETİM REÇETESİ

**Sürüm:** v1.0 · **Tarih:** 23 Kasım 2026  
**Kapsam:** StdGEN / StdGEN++ S-LRM–SLR + TailorRig rig/skin öğretmeni + tek kanonik **M\*** + BUSTED Compiler/Mechanics.  
**Geçerlilik:** Yeni mimari veya loss kabul kararı **yalnızca ölçülmüş temsil boşluğuyla** açılır. Bu belge bir uygulama sözleşmesidir; eğitilmiş model, batch kabulü veya release PASS değildir.

> **Nihai ilke:** Kaynaktaki her ölçümü neural supervision'a dönüştürmeyiz. *Görselden çıkarılması gereken* geometri, SLR, rig ve skin tahminlerini öğretiriz; *model çıktısından deterministik hesaplanabilen* ilişkileri Compiler'a bırakırız; *hareket sonucu hesaplanabilen* davranışı Mechanics/Graphics'te yürütürüz; *öğrenilmeyen ama doğrulanması gereken* source kanıtını yalnız kabul testinde kullanırız. Genişletme ancak mevcut matematik başarısız olduğunda yapılır.

---

## 0. Kesin kararlar — artık bu belgeye göre çalışıyoruz

1. **Tek ürün ve tek mesh:** İki gerçek FRONT/BACK gözleminden **tek ortak `H(x)`**, bir **kanonik indeksli `M*`**, AXIS rig, MIRA skin, Mechanics, Graphics/2D Presentation. `M*` ayrı component'ler ve açık yüzeyler taşıyabilir; aynı karakter için birbiriyle uyuşmayan bağımsız final mesh'ler olamaz.
2. **StdGEN'in katkısı:** Katmanları kaldırıp aynı kamera ile yeniden render ederek gizli yüzeyi görünür kılan 3D **SLR/occlusion construction** ve semantik-eşdeğer yüzey çıkarımı. `armor` ve `garment` zorunlu ayrı SLR sınıfları **değildir**. İlgili nesneler gerçek component/layer ve kapama etkisine göre ele alınır.
3. **TailorRig'in katkısı:** Görünür/geometrik **explicit mesh + XYZ + normals** ve body template'i ile humanoid alignment; etikete koşullanan auxiliary **kemik ağacı**; otomatik unbranched-chain ayrıştırma; chain-to-bone weight ve LBS deformasyon supervision'ı. Body/auxiliary ayrımı aynı bağlanmış rig içinde geçerlidir.
4. **Kanat/kuyruk/pelerin:** Önce **aynı yardımcı ağaç matematiği** uygulanır; `WING`, `TAIL` vb. etiketi **rig taksonomisine** eklenebilir, SLR sınıfı olmak zorunda değildir. Pieta'nın dört kanadının 64/86-joint dalları yapısal olarak uyumludur; *öğrenilmiş üretim kalitesi* bu yoğunlukta henüz kanıtlanmamıştır.
5. **Yüzey ile rig'in bağlandığı gerçek yer:** Kaynak `M_source` ile üretilen `M*` aynı vertex/face indeksine sahip değildir. `source_face_id + barycentric + component/layer + pose` desteği, skin/pose/ray öğretmeninin `M*` üzerinde kullanılabilmesi için **ayrı kabul kapısıdır**. Yakın XYZ, kaynak-bazlı correspondence kanıtı değildir.
6. **Mechanics ≠ neural teacher:** FK, IK, joint-local TRS, retarget, LBS, z-buffer, collision ve onaylanmış solver işlemleri runtime/Compiler'da deterministiktir. Modelin *hangi yapı/kontrol ilişkisini* öngörmesi gerekiyorsa ona source-native veya müdahale kanıtı sağlanır; aksi durumda `UNKNOWN`.
7. **SLR ≠ mekanik etiketi:** Bir yüzeyin dış katmanda olması fiziksel olarak kumaş, rigid, pin veya attachment olduğunu göstermez. `surface_role`, `native_component`, `rig_auxiliary_kind`, `mechanical_part`, `authored_attachment`, `physics_material` ayrıdır.
8. **Teacher ayrımı:** Kaynak renderdan üretilmiş 6/8/10+ öğretmen görüntüsü **GT** olabilir; **öğrenciye verilen gerçek gözlem yalnız iki görüntüdür**. Üretilmiş ilave conditional görünümler asla source truth sayılmaz.
9. **Tüm kararlar versioned:** Taksonomi, normalize frame, input camera, train loss, topology/support ve inference contract değişiyorsa schema/checkpoint kimliği değişir. Sayısal sınır büyütmek otomatik başarı değildir.
10. **Yeni katman yasak, yeni kanıt serbest:** Bir fark gerçek source replay veya held-out ürün testinde mevcut representasyonla açıklanamıyorsa minimal tür/loss eklenir; bütün yöntem yeniden yazılmaz.

### Sistemi kim ne yapar?

| Sorumlu | Üreteceği veya kullanacağı bilgi | Kesinlikle yapmayacağı |
|:--|:--|:--|
| **Foundry (source tarafı)** | Lisans/sha, indexed native mesh, source camera, materyal, source animation, katman kaldırma renderı, native rig/skin, kaynak müdahale izleri | Source olmayan fizik veya görünmeyen vücut yüzeyini GT diye uydurmak |
| **IRIS / SLR + TESSA** | İki görüntüden sahne/geometri/katman ve ortak `M*` çıkarımını **öğrenmek** | Source joint veya source mesh'i inference girdisi almak |
| **AXIS / MIRA** | Aynı `M*` için joint/parent/chain/skin ve mümkünse kanıtlı kontrol ilişkilerini **öğrenmek** | Yalnız `wing` ismine bakıp joint ağaçları icat etmek |
| **Compiler** | Predicted typed yapıyı doğrulamak; kaynak teacher'ı eğitimde adreslemek; joint TRS/skin/program bütünlüğünü ve ürün kimliğini deterministik kurmak | Modelin cevabı bozukken gizlice rig üretmek/reparent yapmak |
| **Mechanics + Motion + Graphics** | FK/IK, retarget, LBS, kontrollü XPBD varsa fizik, görünürlük/kompozit, 2D görünüş | Solver varsayılanını source physical GT saymak |
| **ProductProof** | Source replay, held-out ve edit-save-reopen kontrolleri | Bir simülasyonun çalışmasını modelin öğrenmesiyle eşitlemek |

---

## 1. Mesh sözleşmesi: iki referansın birleştiği gerçek arayüz

Bu bölüm Foundry'nin **P0 mimari şartıdır**. Body template yalnız bir eklem şablonudur; mesh'in kendisi değildir.

| Özellik | StdGEN / StdGEN++ | TailorRig | BUSTED tek `M*` |
|:--|:--|:--|:--|
| İhtiyaç | Görüntülerden **mesh üretmek** | **Verilmiş mesh'i** riglemek/skinlemek | Görüntülerden **aynı final mesh'i** hem rekonstrükte hem riglemek |
| Kaynak temsil | Öğrenilen triplane + implicit geometry/color/semantic field | Explicit yüzey; XYZ/normals; örneklenmiş nokta özellikleri | Bir ortak `H(x)` ve kanonik `V*,F*`, component/layer kimliği |
| Çıkarım | Semantic-equivalent field + FlexiCubes yüzey çıkarımı; sonradan katman bazlı refinement | Mesh özellikleri + body template → joint/chain/weight | IRIS seed → TESSA **aynı** indexed `M*` → AXIS/MIRA aynı vertex/face/joint adreslerinde |
| Mesh örnekleme | Görüntü/ray, implicit grid, semantik layer yüzeyi | 16.384 yüzey noktası, unit-ball normalize (makale) | Native kaynak yüzey örnekleri ile student `M*` **farklı adreslerde**; birebir vertex beklentisi yok |
| Topoloji | Ayrılmış mesh/katmanlar elde edebilir; nihai retopo yeniden indeksleyebilir | Topoloji verme zorunluluğu yok; vertex-to-bone weight üretir | **Tek ürün topolojisi**; kopuk component/open sheet olabilir; sonradan indirgenmiş ayrı kozmetik mesh yok |
| Tehlike | İnce tüy / açık etek / layer-remesh ile sınırların kaybı | 3D noktadan yakın kemiklere yanlış ağırlık sızması | Source→`M*` yanlış correspondence ve discrete topology seçiminin rig/skin ile tutarsızlığı |

**Formel ayrım:**

- `M_src = (V_src, F_src, UV_src, material_src, source_component, node_owner)` değişmez orijinal kaynaktır.
- `G(x), p_s(x), C(x)` StdGEN-benzeri implicit geometry/semantic/appearance hedefleridir. Yalnız **suitable closed-solid** bileşen için signed SDF geçerlidir; açık/tüy/etek için component-aware UDF/surface patch.
- `M* = (V*, F*, components*, open_boundaries*, UV*, normals*)` tek ürün mesh'idir. Source-index düzeniyle aynı olması beklenmez.
- `A_{src→M*}(v*) = (source_asset_sha, component_id, source_face_id, barycentric, pose_domain, confidence)` **source-qualified**, tercihen bağımsız destekle kanıtlanan correspondence'tır. `M*` değişirse adres de geçersizleşir.
- `W_src(v,j)` yalnız native source vertex/joint domain'inde doğrudur. `W*(v*,j)` doğrulanmış yüzey destek ve joint-order aktarımından sonra **teacher target** olabilir; model tarafından üretilen `W_pred` ise ayrı tutulur.

**Kritik kural:** StdGEN'in parçalı mesh çıkarımı **teacher surface hedefi** üretir; BUSTED shipping tarafında yüzeyler **tek kanonik `M*` içinde** bileşenler olarak tutulur. TailorRig'in skin loss'u bu son adresler üzerinde hesaplanır. Source–student eşleme başarısızsa `ABSTAIN`; en yakın vertex'e rastgele transfer yok.

### Topoloji için gerçekten ekstra ne gerekiyor?

- **Hayır, şimdilik yeni neural yüzey matematiği gerekmiyor:** mevcut S-LRM semantic-equivalent extraction + source open/closed-aware distance + TESSA refined mesh adayları temel.
- **Evet, farklı bir *adres sözleşmesi* gerekiyor ve bizde mevcut:** kaynak yüzü/barycentric → exact `M*`, ayrı joint-order hash, pose replay ve source qualification. Bu yeni bir geometri başlığı değil; vazgeçilmez entegrasyon sözleşmesi.
- **Yalnız başarısız olursa yeni yöntem:** yırtılan açık tüy, kanat/giysi interpenetration, eksik gövde veya hareket sırasında kötü topoloji için önce çözünürlük/örnekleme/role/regularization, ardından gerçekten gerekirse alternatif open-surface operator veya topology loss. Çözüm, “kanat için otomatik ayrı ağ” değildir.

---

## 2. Teacher aileleri: tam veri sözleşmesi

**Şekil dili:** `V_s/F_s` source mesh; `V*/F*` student ürün; `J` source joint; `C` chain; `P` pose/time; `K` camera; `R` SLR role; `L` render-level. Her array **dtype/shape/frame/hash/valid-mask/provenance** ile gelir.

| ID | Alan / minimum teacher | Nereden türetilir? | Kim kullanır? | Yetki sınırı |
|:--|:--|:--|:--|:--|
| **F00** | Source identity, lisans, NoAI gözlemi, bağımlılık SHA, subject-family ID | Orijinal kaynak & doğrulanmış metadata | Intake / split / audit | Öğrenme hedefi değil |
| **F01** | Scene graph, original local/world TRS, animation channel map, source→canonical ve inverse | Native GLTF/FBX/VRM parse + bağımsız import parity | Tüm aileler | Kimlik ve normalize frame |
| **F02** | Native `V,F,normal,tangent,UV,material,component`, OPEN/closed/hem/nonmanifold | Immutable source mesh + topology audit | IRIS/TESSA, Graphics | SDF işareti yalnız kapalı solid için |
| **F03** | Source near-surface UDF / conditional signed SDF; surface normals | Orijinal triangle geometry / query points | IRIS geometry | Açık yüzeyi kapalıymış gibi işaretleme |
| **F04** | SLR `surface_role`, native layer/component, `keep/remove` setleri, source maskler | Kaynak mesh/face/material + denetimli sınıflandırma | SLR model | Rig kemik etiketi değil |
| **F05** | Aynı pose/kamera için `RGBA,alpha,depth,normal,role,face,barycentric,UV` render level'leri | StdGEN tarzı kaldır/yine render; 8+2 view, yakın plan opsiyonel | SLR + Graphics + multiview teacher | Renderın görünmeyen fiziksel yüzeyini uydurma |
| **F06** | All-hit visibility, alpha/transmittance, occlusion pair, source depth ties | Indexed source ray tracer + material parity | SLR/Graphics ve Compiler QA | Geometrik hit ≠ doğru alpha/RGB |
| **F07** | Body template mapping, body joint pos, bone projection support, source limb chains | TailorRig tarzı body template/ground-truth joint analysis | AXIS body fit | Şablon seçimi source-informed, inference'ta teacher değildir |
| **F08** | Auxiliary taxonomy + per-group DFS parent/coordinate tokens + full source joint hierarchy | Native rig, chain partition, mesh/skin co-evidence | AXIS auxiliary | `WING/TAIL` kategori; 86-joint üretim başarısı varsayılmaz |
| **F09** | Source skin matrix, joint palette/order, inverse-bind, chain membership and chain weights | Native `JOINTS/WEIGHTS` + chain sum | MIRA / AXIS | Source vertex düzeni ve joint hash korunur |
| **F10** | Native pose matrices, LBS vertex trajectory, source clip times, shape deformation | Authored animation + independent pose replay | MIRA loss ve TESSA dynamic feedback | Animasyon fiziksel kuvvet kanıtı değil |
| **F11** | Source→`M*` native-face barycentric support; transported skin/pose/role | Native-face admitted address + exact current M* | M* bridge / MIRA / Trainer | M* revision durumunda invalidation |
| **F12** | Source UV/rgb/alpha, visibility-aware appearance, posed native raster | Native textures and source material render | Graphics / UV | Gizli texture yoksa UNKNOWN |
| **F13** | Joint-local DOF/TRS, authored controller/constraint/socket, native one-control intervention (varsa) | Native rig controller + isolated source action | AXIS control, Mechanics qualification | Joint parent ≠ kaynak IK veya fizik truth |
| **F14** | Mechanical part (çok zincirli tek fiziksel kontrol birimi), rigid/nonrigid evidence | Kinematic graph, skin association, native pose differential, varsa intervention | AXIS part graph / Compiler | Aynı root'a bağlılık tek başına membership değil |
| **F15** | Surface separation/clearance, open hem, true pin/host evidence, contact candidate | Qualified source surface + authored pin/action varsa | Mechanics & ProductProof | Yakınlık/kesişme ≠ temas kuvveti |
| **F16** | Qualified asset/family receipt, negative/UNKNOWN masks, split, preflight, eval | Independent source replays and program validators | Model training / CI / release | Yalnız source yargısı ürün PASS değildir |

**F16 kararı binary değildir.** Her aile `QUALIFIED`, `CANDIDATE`, `UNKNOWN`, `UNAVAILABLE`, `REJECTED` durumlarından birini alır. Bir asset yalnız yüzey teacher'ı olarak kabul edilip rig teacher'ı kapalı kalabilir. `UNKNOWN` hiçbir zaman negatif örneğe dönüştürülmez.

---

## 3. StdGEN / SLR üretim reçetesi — gerçek yöntem, temiz genişletme

### 3.1 Kaynakta gerçekten yapılan

StdGEN makalesi ve yayımlanmış `blender/blender_lrm_script.py` yolu: VRoid/VRM-odaklı materyal/nesne adlarını (`Hair`, `Tops`, `Bottoms`, `Onepice`, `CLOTH`, `Face`, `Body/SKIN`) yorumlayıp body/clothes/hair render gruplarına atıyor. Kaynak A-pose/normalize, **tüm model → saç gizli → saç+giysi gizli** görünüm setlerini aynı kamera koşullarında tekrar render ediyor. RGB/alpha/depth/normal/semantic çıktılarından S-LRM çok katmanlı 3D alanı öğreniyor. Üretilen görünümlerden oluşturulan mesh'e FlexiCubes ve katman rafinasyonu uygulanıyor. Bu, *genel karakter semantik anlayıcısı* değil, VRoid kaynak şemasına uyarlanmış gerçek bir builder'dır. [S1, S3]

**Referans öğretmen kamerası:** 8 yatay yön (45° azimut), üst ve alt; ayrıca yüze yakın 5 view ve 20 random view ancak ihtiyaç/doğrulanmış kaynak varsa. StdGEN makalesinde orthographic camera, normalize karakter, A-pose ve 3 render seviyesi açıkça yer alır. **BUSTED source teacher kamerası** bu standardı kaynak bazında uyarlayabilir; **BUSTED öğrenci inputu** sabit iki gerçek görüntüdür. [S1]

### 3.2 BUSTED SLR render pass grupları

| Render set | İçerik | Kural |
|:--|:--|:--|
| `ALL` | Kaynak sahnedeki görünür tüm parçalar | Daima üret; referans |
| `NO_SECONDARY` | Kaynakça onaylı üst secondary stratum çıkarılır (çoğunlukla saç) | Secondary var ve kaynak adreslenebiliyorsa |
| `PRIMARY_ONLY` | Secondary ve outer covering çıkarılır | Alttaki primary body gerçekten kaynakta varsa; yoksa GT UNKNOWN |
| `ISOLATED_ROLE_<r>` | Bir belirli SLR surface role | Yüzeyin ayrı kaynak component/face adresi varsa |
| `WITHOUT_COMPONENT_<id>` | Örn. büyük kanat veya pelerin çıkarılarak arka yüzey açığa çıkarılır | **Ek SLR sınıfı değil**, gözlenebilir occlusion farkı/kalite kazanımı varsa opsiyonel |
| `POSED_ALL` / `POSED_REMOVAL` | Gerçek kaynak pozlarında aynı render mantığı | Pose source native; yeni hareket uydurma |

**Nihai varsayılan SLR role şeması:** `primary_form`, `outer_covering`, `secondary_form`, `focal_detail` (repo'daki dört sınıfı koruyoruz). Bu sınıflar **yüzeyin çıkarım/örtülme rolüdür**. `armor` ile `garment` arasındaki fark tek başına SLR kategorisi gerektirmez. `WING` ise AXIS auxiliary kategorisidir; **yalnız** mevcut SLR ile wing surface ayrı çıkarılamıyorsa `WING_SURFACE` rolü için ayrı ablation ve yeni schema açılabilir.

**Renderın gerçek supervision'ı:** Her frame için `camera_id, pose_id, keep_set_hash, rgba, depth, normal, alpha, semantic/role, source_face_id, barycentric, uv, first_hit, all_hits` ve raw renderer/geometry parity receipt. Aynı kameradaki `ALL`–`WITHOUT` farkı gizli yüzey kanıtı üretir; RGB farkının sıfır olması hidden geometry yokluğunu kanıtlamaz. Şeffaflık/material ile salt triangle hit ayrı tutulur.

**Geometrik alan:** StdGEN'in semantic-equivalent signed surface extraction fonksiyonu mevcut role sayısına göre çalışır; yeni `wing` adı tek başına yeni matematik gerektirmez. Ancak **açık kanat tüyü / etek / saç strand** için signed solid kabul etmiyoruz: component-aware UDF, open edge ve yüzey patch'leri aynı `M*` ürününe aktarılır.

### 3.3 SLR kabul kapıları

1. Kaldırılan source component'in tüm face'leri sahneden gerçekten gizlenmiş, geri kalanı aynı pose/kamera/materyal.
2. Source mesh/ray indeksleri ve Blender render kamera/world transform parity ile bağlanmış.
3. `PRIMARY_ONLY` gerçekten source face'lerini gösteriyor; altında gerçek body yoksa UNKNOWN.
4. Açık yüzeylerin closed-SDF işareti kapalı; hem/boundary edge'leri korunuyor.
5. Role etiketleri native face/material/review üzerinden gelmiş; isim heuristic'i **CANDIDATE** olabilir ama otomatik `QUALIFIED` değil.
6. `WING` için yalnız mekanik etiketi eklemek yeterliyse SLR decoder boyutu **değişmeyecek**.

---

## 4. TailorRig rig/skin üretim reçetesi — birebir matematik, doğru sınırlar

### 4.1 Kaynaktaki gerçek yöntem

TailorRig'in girişi: **explicit 3D mesh**, mesh yüzeyinden XYZ+normal/geometry features ve **body skeleton template**. Çalışma 16.384 yüzey noktasıyla input normalization yapar (unit ball), D=512; **11 body kinematic-chain** sınıfı ile template alignment (`L_pos + L_proj + L_sem`); sonrasında **10 auxiliary kategori** ile geometry-aware label embedding ve **DFS sıralı kuantize joint coordinate** dizisinin next-token otoregresif üretimi. Her source full skeleton `maximal unbranched` kinematic chain'lere bölünür. `W_chain(v,c)=Σ_{j∈c}W_bone(v,j)`. Skin loss = KL per-bone + random LBS deform + chain level + semantic. [S2]

**10 orijinal auxiliary kategori:** `twist`, `accessory`, `correction`, `muscle`, `skirt`, `hair`, `cape`, `sleeve`, `collar`, `face`. **Yeni BUSTED rig kategori adayları:** `wing`, `tail`, `extra_limb`, gerekirse `flexible_appendage`. Bunların tümü *aynı output grammar* üzerinde ilk denenir. `wing` ≠ yeni SLR layer, `wing` ≠ `body` şablonuna otomatik kemik eklemek. Kanatlar **ana rig'e parent'lı auxiliary subtree** olabilir.

### 4.2 Teacher extraction adımları

1. Kaynağın bütün glTF node parent grafını, skin joint palette'ini, inverse bind ve rest/pose local/global matrislerini **ayrı** oku. Animasyonlu `non-skin` ara TRS node'larını atma.
2. Source deform vs helper/controller joint rollerini `native bind + influence + pose` ile tespit et; isimler yalnız candidate. `all joint nodes` ile `all deform joints` aynı şey değildir.
3. Humanoid BODY template'ini bağlayıp **11 body class** için source joint correspondence üret; A-/T-pose rest reframe; `L_pos/L_proj/L_sem` hedefleri. Body kaynağı olmayan asset'te bu aile UNKNOWN.
4. BODY dışında kalan **auxiliary** subtree'leri source parent grafında ayrıştır. Her subtree için root parent, category candidate, yüzey skin support ve doğrulanmış multi-chain group kaydet.
5. Her auxiliary subtree için DFS joint tokens (`parent/event/quantized XYZ/END`) ve quantization scale + reconstruction residual üret. **Değişken sayıda joint**; dosya formatında düşük sabit `K` limiti yok, model token kapasitesi ayrı.
6. Tüm final skeleton için maximal unbranched chain partition; `(chain_id, ordered_joint_ids, root, support_geometry)`; chain–bone matrix ve native skin `W_src` üret.
7. Dört tailorrig loss ailesinin GT'sini üret: body alignment; auxiliary next-token; source vertex semantic/chain; bone weights + `N=3` random LBS poz **yalnız matematiksel augmentation olduğu açıkça işaretlenerek**. Source native authored clip ayrı ve daha güçlü davranış testidir.
8. Vertex/mesh surface sampling aşamasında 16.384 noktaya örnekleme yap; fakat **source vertex yüzey kimliklerini kaybetme**: tüm resample'lar `face+barycentric` geri adresi taşır.
9. Benzer character/rig variant kaynaklarını aynı family split altında tut; 50–100 elle seçilmiş özel rig adayını source doğrulaması tamamlanınca complexity lane'e al.

### 4.3 Pieta kapsam testi ve açıklığı

| Ölçüm | Native Pieta bulgusu | Model açısından karar |
|:--|:--|:--|
| Kaynak full skeleton | 495 skin-palette joint | Tek bağlı native source rig; **deform/control ayrımı ayrıca gerekli** |
| Wing | 4 subtree; joint adedi 86, 86, 64, 64 → toplam **300** | Auxiliary subtree cebiriyle **yapısal temsil** mümkün |
| Bağlantı | Dört wing root `spine_e` altında | BODY template'e auxiliary parent kökü ile bağlanabilir |
| Chain partition | 494 kenar → 216 maximal unbranched chain | Chain-to-bone toplama matematiği source testinden geçti |
| Skin | Kanat mesh weight'lerinin yaklaşık %98–99'u ilgili subtree üzerinde | Kaynak yüzey/kemik ilişkisi güçlü; `M*` transferi ayrı gate |
| Motion root | 4 non-skin animation node `translation`; shoulder node rotation | Source TRS bileşimi current matematikle ifade edilir; exporter adapter ve numerical scale kabulü gerektirir |
| TailorRig kıyas | Yayımlanan 50-asset evaluation'da 2–36 auxiliary kemik/karakter | **86 joint/kanat için learned quality henüz bilinmiyor** |

**Mühendislik kararı:** `WING` için şu anda yeni loss/new transformer ilan edilmez. Ancak *öğrenilme başarısı* yalnızca “matematik tanımlanıyor” diye doğrulanmış sayılmaz. **Aday eğitim:** complexity stratification, sequence/pointer capacity, 64/86-joint kanat dalları ve 300-joint toplam kanat ailesi; aynı loss ailesini tut ve held-out rig/joint/pose metrics ölç. Başarısızlık varsa prior/decoding/long-context araştır.

### 4.4 Kaynak translation node indirgeme

Kaynak iki düğümlü yol `M_parent(t) · M_intermediate(t) · M_shoulder(t)` **matris çarpım sırası korunarak** tek local joint TRS'ye indirgenebilir *ancak* Shear/scale-mismatch / static rest offset varsa sonuç salt TRS'den tam olarak ayrıştırılamayabilir. Pieta'nın source kanalında scale sapması ~10^-6 düzeyindeydi; mevcut `Motion V2` ölçeği `1e-9` içinde sabit varsayıyor. Bu gerçek **adapter/validation** sorunudur, otomatik `NEW_WING_MOTION_LOSS` gerekçesi değildir. Source replay max vertex/joint residual ile yeniden kabul gerektirir.

---

## 5. M* ile rig/skin'in aynı ürünü oluşturması — kritik entegrasyon

**En büyük açık konu farklı matematik değil, aynı varlığın doğru adreslenmesidir.** BUSTED Knight'ta görselden XYZ/normals üretip rig/skin bağlamayı çalıştırdı. Bugünkü mimari daha sıkı: aynı `H(x)` ve aynı final `M*` üzerinde AXIS/MIRA/TESSA cross-evidence.

**İki dünya arasındaki bağlantı:**

```
SOURCE (teacher-only)                       STUDENT / PRODUCT
immutable glTF/FBX/VRM  ──source render──▶ 2 observed RGBAs → shared H(x)
  M_source; face+barycentric                → IRIS SLR/Geometry/Graphics
  native rig / inverse bind                → TESSA final indexed M*
  native weights; pose replay              → AXIS parent/chain/control tokens
     │                                             │
     └─ independent source↔M* support court ────────┤
                       loss targets only      MIRA exact M* skin
                                                │
                                          Compiler: qualified program
                                                │
                                          Mechanics: FK/IK/LBS/XPBD*
                                                │
                                          Graphics / ProductProof

* XPBD only with admitted runtime policy and actual pin/contact inputs.
```

**Bridge algoritması (Foundry → training):**

- `SOURCE`: seed namespace `(asset_sha, component, source_face, barycentric, source_pose)`.
- `M*`: exact `mesh_revision_sha` + face/vertex order + role/component/OPEN provenance. Source target field `Y_src(x)` teacher-only.
- `SUPPORT`: source face–candidate M* correspondence **bağımsız qualifier** ile onaylanır; `M*` vertex'i başına barycentric `[3]`, mapped `component`, source distance/residual, `valid_mask`. Student nearest yüzey eşiğini kendi başına “doğru” ilan edemez.
- `TRANSPORT`: `W*(v*) = Σ_{i=1..3} b_i W_src(face_corner_i, joint)`; source joint palette → AXIS causal joint order; normal, pose ve layer aynı correspondence üzerinden.
- `SPARSITY`: en fazla 8 influence başlangıç kuralı; trim sonrası **kayıp kütlesi, deformasyon ve part bleed** ölçülür. Pieta proxy testinde top-8 P95 kayıp yaklaşık sıfır olsa da max ~%4.97; evrensel kabul değil.
- `DYNAMIC`: source 7 sampled real pose’da `LBS(M*,W*)` ve MIRA prediction replay; rim/OPEN, layer interpenetration, visibility ve material RGB ayrı test.
- `FREE-RUN`: öğretmen topoloji/rig verisini modele **vermeden**, generated M* + predicted joint/skin ile roundtrip. Teacher-forced kabul sadece ara testtir.

**Değişiklik politikası:** `M*` topology revision değişirse source correspondence, weights, normals, UV, all-hit ray ve posed-triangle adresleri otomatik invalidated. Inference'ta gerçek kaynak M olmadığından compiler onu aramayacak; yalnız predicted `M*`, rig ve skin'i doğrulayacak.

---

## 6. Learned, deterministic, runtime, yalnız test: bilinçli ayrım

Bu bölüm araştırmadan ürünleştirmeye geçişte kaybolmamalı. Her ölçümün **teacher üretimi** olması, modelde yeni bir head/loss açılması anlamına gelmez.

| Bilgi/işlem | İlk sahibi | Neden? | Yeni supervision gerekmesi için koşul |
|:--|:--|:--|:--|
| İki görüntüden geometry/occluded form | **Neural IRIS+SLR+TESSA** | GT kaynak geometri inference'ta yok | Mevcut reconstruction hedefi yetmezse |
| SLR role/semantic-conditioned surface | **Neural, StdGEN-benzeri** | İki görüntüde layer yorumlanmalı | Kanat/giysi için mevcut role ile ayrım başarısızsa |
| BODY alignment, aux subtree, bone location | **Neural AXIS, TailorRig-benzeri** | Kaynak joint graph inference'ta yok | Aynı grammar 86/300 joint'i öğrenemezse |
| M* üzerinde skin weights | **Neural MIRA** | Kaynak ağırlık inference'ta yok | Chain-to-bone ve LBS deformasyon fit'i başarısızsa |
| Source glTF parsing, node hierarchy, world/local TRS | **Foundry deterministik** | Native bytes doğrudan sayısal veridir | Gerekmez |
| Native source chain partition / class tokenization | **Foundry deterministik** | Tree graph'ından hesaplanır; semantik mapping review gerekir | Otomatik sınıf belirsizse annotation/provenance gerekir |
| Source face→M* teacher transport | **Foundry+independent court** | Eğitimde mevcut source kanıtı ve M* adresleri | Taşıma yanlışsa yeni correspondence yöntemi gerekir |
| FK, LBS, transform composition | **Compiler + Mechanics deterministik** | Predicted rig ve skin verilince kapalı-form işlem | Yeni matematik değil, numeric parity gerekir |
| IK chain validation ve solve | **Mechanics** | Gelen control programı üzerinde çözüm | Hangi kontrol/DOF üretilecekse source-qualified program teacher gerekir |
| XPBD secondary/contact | **Mechanics runtime** | Artist/runtime policy ile solved motion | Fiziksel parametreleri görselden tahmin edeceğimiz kanıtlanırsa |
| Occlusion z-buffer & visibility compositing | **Graphics deterministik** | Geometri/camera/material verilirse tanımlıdır | Görünmeyen appearance veya semantic prior için neural gerekir |
| Mechanical PART membership | **AXIS typed relation, yalnız kaynak kanıtlı** | Birden çok chain tek kanat olabilir; root paylaşımı yeterli değil | Kaynak multi-chain PART evidence + öğretilecek hedef doğrulanırsa |
| Sword/weapon parented motion | **Compiler frame graph + motion** | Parent link varsa local transform takip eder | Tutuluş yüzeyi, grip force veya unobserved socket için özel kanıt gerekir |
| Quality gate / abstain | **Compiler/ProductProof** | Güvensiz sonucu öğretmeden gizlemek doğru değil | Hiçbiri |

**Çıkarım:** Önce referansların yetkin olduğu geometri, layer, rig ve skin task'larını eksiksiz teacher'a dönüştür. Mimaride zaten deterministic olan solver/graphic/correspondence/replay hesaplarını ikinci kez neural loss'a çevirmeyi durdur. Şartlı olarak neural çıkış isteyen *seçim/ilişki* problemlerinde ayrı source authority kullan.

---

## 7. Versioned taksonomi (farklı ontolojileri karıştırma)

### 7.1 SLR: surface / extraction / rendering

- Dört mevcut roller: `primary_form`, `outer_covering`, `secondary_form`, `focal_detail`.
- Ayrı adresler: `component_id`, `material_id`, `removal_set_id`, `source_visibility`, `open_closed_domain`.
- `BODY`, `CLOTH`, `HAIR` StdGEN kaynak corpus'u için **render recipe mapping** olabilir; BUSTED'ın evrensel anatomik ontolojisi değil.
- `ARMOR` ancak ayrı bir extraction sorusu anlamlı ise yeni role; aksi halde source component; genelde `outer_covering` rolü yeterli olabilir.
- `WING` ve `TAIL` önce **rig role**. Kaynak yüzeyi gerektiğinde `WITHOUT_COMPONENT` ile bağımsız render edilir; ekstra SLR sınıfı başlangıçta **yok**.

### 7.2 AXIS BODY / AUX: kinematic role

- `BODY`: TailorRig 11 original body-chain role, semantik joint template correspondence. Yeni humanoid garmentli örnekte body template sabit tutulur.
- `AUX`: 10 orijinal TailorRig label; BUSTED v1 *aday eklentiler* `wing`, `tail`, `extra_limb`, `flexible_appendage`. Bunlar ilk testte mevcut label-aware token model ve chain-to-bone matematiğini kullanır.
- `CHAIN`: yapı gereği maximal unbranched. `MECHANICAL_PART`: birden çok chain'in source-qualified ortak kontrol birimi; ayrı ilişki grafı.
- `CONTROL_DOF`: TX/TY/TZ/RX/RY/RZ/SX/SY/SZ typed program; `AUTHORED vs DERIVED vs UNKNOWN` provenance.

### 7.3 Örnek: Pieta

- Dört kanat: `auxiliary_kind=wing`, `native_subtree_root=<source_node>`, `parent=spine_e`; her biri kendi joint/chain ağacıdır.
- Etek: `auxiliary_kind=skirt`; aynı kinematik ağaç işlem ailesi, farklı dallanma yoğunluğu ve veri dağılımı.
- Kanat mesh'i: `SLR surface_role` kaynak occlusion/role haritasıyla; wing motor label'ı otomatik SLR'ye kopyalanmaz.
- Kılıç: kaynak parent linki `r_arm...` üzerinde; ancak grip face, temas kuvveti, IK constraints kaynakta yoksa `UNKNOWN`.
- Zırh: `armor` kelimesi bir `SLR outer_covering` olasılığı, `rigid` olmasının matematiksel kanıtı değil. Pose-pair rigid-fit ve skin influence bölgesel ölçülür.

---

## 8. Foundry yürütme sırası — tek kaynak, resume edilebilir DAG

**Yeni bir monolitik notebook açılmayacak.** `tools/corpus/first328_native_truth_foundry_v1.py` mevcut immutable source/native builder'dır; alt aşamalar ek sürüm numaralı child outputs üretir. `notebooks/BUSTED_FIRST328_NATIVE_TRUTH_FOUNDRY_RUNALL_v1.ipynb` yürütme kabuğudur, normatif sözleşme bu dosyadır.

| Stage | İş ve çıktı | Bağımlılık | Tamamlanma / durma kapısı |
|:--|:--|:--|:--|
| **S00 Intake** | Source rights/NoAI, zip/dependencies, subject family/split, SHA | Orijinal kayıt | SOURCE_ACCEPTED veya RIGHTS/ARCHIVE_UNKNOWN |
| **S01 Native scene** | glTF/FBX node graph, local/global TRS, canonical transform, rest/pose, camera | S00 | Importer parity; yanlış joint/world transform blok |
| **S02 Native mesh** | V/F/UV/normals/material/source face ID; watertight/OPEN/hem; UDF/SDF | S01 | source triangle/ray reference karşılaştırma |
| **S03 SLR adapter** | Source face→role, component + layer/removal definitions; reviewed candidate | S02 | source role identity; UNKNOWN masquerade yok |
| **S04 SLR rendering** | 8 azimuth + top/bottom + optional face/motion, same-camera removal/visibility G-buffers | S03 | valid RGB/alpha/material parity, source rays, no hallucinated body |
| **S05 Native rig** | 11 body template / aux branch / DFS/chain, joint/order/inverse-bind | S01,S02 | inverse bind, parent reconstruction, body/aux mapping |
| **S06 Native skin/pose** | W native, chain sum, authored clip, LBS, TRS collapsed receipts | S05 | 7 pose replay/native Blender parity or skip family |
| **S07 M* teacher bridge** | source-face barycentric ↔ exact current `M*`, transported W/pose/role | S02,S04,S06 + current M* | independent support receipt + joint order + face revision hashes |
| **S08 Additional source evidence** | multi-chain part, authored control/constraint, pin, contact/clearance, material evidence | S05–S07 | only with authored/independent evidence; else UNKNOWN |
| **S09 Teacher package** | Typed F00–F16 arrays, masks, SHA/lineage, class counts, source-vs-student separation | S00–S08 | per-family QUALIFIED/CANDIDATE/UNKNOWN; diff report |
| **S10 Held-out consumer** | Train/val/test family splits, AXIS capacity probe, actual M*+rig+skin source pose/raster | S09 + checkpoint | teacher-free result, free-run, ProductProof separate |

**Aşamaların amacı:** S03/S04/S05/S06 asıl upstream-reproduction eksikleri. S07 ise Knight'tan beri bildiğimiz BUSTED-specific kritik entegrasyon. S08 bütün deneysel mekaniği teacher'a dönüştürme çağrısı değildir.

### 8.1 Reuse: repo'da hazır olan parçalar

| Mevcut kod / belge | Kullanım | Durum etiketi |
|:--|:--|:--|
| `tools/corpus/first328_native_truth_foundry_v1.py` | Native indexed geometry/UDF/skin/clip/source geometry rays | **VAR**, 328 kaynak tamamı qualified değil |
| `tools/corpus/first328_blender_source_render_v1.py` | Native material/alpha beauty renders | **VAR**, indexed pixel/material parity source bazında ayrıca |
| `models/rss_vnext/semantic_geometry_prior.py` | K-way semantic-equivalent extraction, role-layer spec | **VAR**, yeni `WING` surface sınıfı varsayımı yok |
| `models/rss_vnext/seeded_layer_source_court_v1.py` | Native source face/layer witness versus predicted layer | **VAR**, source-qualified labels gerekiyor |
| `models/rss_vnext/native_face_layer_truth_v1.py` | Native face+barycentric samples and replay | **VAR**, source qualification gerekiyor |
| `models/rss_vnext/native_skin_transport_v1.py` | Exact `M*` candidate source-face barycentric skin transfer | **VAR**, exact current M* receipt şart |
| `models/rss_vnext/native_pose_transport_v1.py` | Exact `M*` source pose replay | **VAR**, independent candidate support şart |
| `models/rss_vnext/unified_character_model.py` | IRIS/TESSA/AXIS/MIRA ortak H(x) ve conditioning | **VAR**, gerçek unseen kalite değil |
| `models/rss_vnext/dynamic_refinement.py` | Same M* üzerinde mechanics-aware continuous refinements | **VAR**, discrete topology repair değildir |
| `docs/rss_vnext/causal_axis_mechanical_part_teacher_contract.md` | Bileşik auxiliary multi-chain PART evidence | **VAR**, default UNKNOWN, kaynak proof lazım |
| `compiler/realsas_compiler_core/mechanics_control_solver_v1.py` | Deterministic control FK/IK/LBS | **VAR**, physics source teacher sayılmaz |
| `compiler/realsas_compiler_core/motion_compile_v2.py` | Non-root local translation; retarget | **VAR**, kaynak intermediate-node adapter ve scale policy proof gerekiyor |

### 8.2 Sıfırdan icat etmeyeceğimiz, **henüz net bağlanmamış** işler

- Source-native material/face → **SLR role** reviewer ve removal-set derivation; VRoid naming adapter'ı Pieta/Sketchfab kaynaklarına güvenle genelleştirme.
- Full `ALL / NO_SECONDARY / PRIMARY_ONLY` renderların same-camera material+indexed parity; first328 beauty resminin tek başına SLR GT sayılmaması.
- TailorRig sınıflarının **kaynak onaylı** BODY/AUX/chain öğretmenine dönüştürülmesi; `wing/tail` class extension ve deterministic DFS tokenizer.
- AXIS 2.048 token/256 pointer kapasite kısıtlarının 495-joint örneklerde ölçülmesi; 8.192/1.024 seçenekleri teorik bütçe, **test edilmiş ürün konfigürasyonu değil**.
- Native non-skin intermediate TRS → joint-local TRS folding + authored source pose parity; near-unit scale toleransı.
- Gerçek `M*` free-running source face/skin/pose karşılaştırması; P3 proxy tek başına yeterli değil.
- Unseen kalite / dropout / source layer ablation ile `SLR × TailorRig × M*` eşdeğerlik testi.

---

## 9. Minimal makine-okunabilir teacher manifest (örnek yapı)

Aşağıdaki blok şema örneğidir; **gerçek SHA veya PASS değeri içermez**. Üretici bundan türetilmiş, hashing ve schema validation'ı olan `TeacherPackage.v1` yaratır.

```yaml
schema: BUSTED.TruthFoundry.MasterTeacher.v1
asset:
  source_asset_sha256: "<verified-sha256>"
  subject_family_id: "<approved-family-id>"
  source_license_observation_sha256: "<source-evidence-sha256>"
  split: UNKNOWN            # User assigns TRAIN / VAL / TEST
frame:
  source_to_canonical_sha256: "<source-frame-hash>"
  cameras_sha256: "<source-camera-hash>"
source_domains:
  native_mesh: indexed_source_vertices_faces
  native_rig: source_joint_node_ids_and_inverse_bind
  observation: two_source_rgba_views
  source_teacher_views: multiview_source_render_not_student_input
slr:
  taxonomy_schema: RSS.vNext.SemanticPresentationRoles.FourWayResearch.v1
  source_face_role_status: CANDIDATE
  render_levels: [ALL, NO_SECONDARY, PRIMARY_ONLY]
  component_removals: []
  hidden_body_missing_policy: UNKNOWN
rig:
  body_template_status: UNKNOWN
  auxiliary_categories: [twist, accessory, correction, muscle, skirt, hair,
    cape, sleeve, collar, face, wing, tail, extra_limb, flexible_appendage]
  source_native_joint_graph_status: CANDIDATE
  intermediate_transform_nodes: PRESERVED
  chain_to_bone: NATIVE_WEIGHT_SUM
mesh_bridge:
  student_mesh_revision_sha256: null
  source_face_barycentric_receipt_sha256: null
  can_train_source_transport: false
mechanics:
  authored_ik: UNKNOWN
  source_attachment_parent: UNKNOWN
  physical_coefficients: UNKNOWN
  runtime_defaults_are_not_teacher: true
admission:
  family_states: {}          # each family has status+evidence+mask+producer
  trained_model_quality_claim: false
  product_release_claim: false
```

**Tamamlanma koşulu:** YAML'deki her `CANDIDATE` ve `UNKNOWN` alanı bilinçli olarak korunur; yalnız dış doğrulama kaydıyla `QUALIFIED` olur. Tüm ailelerin aynı anda PASS olması gerekmez.

---

## 10. Deney kapıları: mevcut yöntemin yetmediğini nasıl anlayacağız?

| Gate | Basit baseline / ölçü | Failure olduğunda ilk aksiyon | Yeni matematik ne zaman? |
|:--|:--|:--|:--|
| **G-SLR** | Source level removal, foreground/hidden geometry parity, normal/depth/mask | Camera/material/role ve open-surface işaretini düzelt | Aynı layer field kanat yüzeyini sistematik bozmaya devam ederse |
| **G-BODY** | 11 body mapping, template alignment pos/proj | Source template rest frame, sample density ve class mapping | Template anatomisi hiç uymuyorsa |
| **G-AUX** | 64/86-joint kanat DFS parse↔replay; parent topology correctness | Token cap, pointer cap, quantization ve class frequency | Çeşitli true source örnekleriyle üretim anlamlı biçimde çökmeye devam ederse |
| **G-SKIN** | Source chain sum↔bone, source LBS, K=8 mass/deform | Chain support ve weighted bridge, K sweeps (4/8/12/...) | Aynı chain-to-bone görevinde sistematik kapatılamayan hata varsa |
| **G-MSTAR** | Source native face↔M* role/weight/pose correspondence | Teacher support proof, topology revision, semantic component | M* ile native surface eşleştirilemediği ölçülebilirse |
| **G-MOTION** | 4 Pieta root intermediate TRS source↔fold↔joint runtime 518 time samples | Transform order, rest frame, scale tolerance | Affine/shear kaynak nedeniyle TRS formu matematiksel olarak yetersizse |
| **G-CONTROL** | Parent-only, wing-only, body-only intervention ve isolation | Existing FK/IK/controller program; part graph | Mevcut typed operator istenen hareketi ifade edemiyorsa |
| **G-PRODUCT** | Two-image teacher-free M*, 7 native poses, 8 views, edit-save-reopen | Hata geometriden mi skin'den mi renderer'dan mı ayrıştır | Açık bir temsil yetmezliği belirlenirse |

**Önemli:** G-AUX, G-MSTAR, G-CONTROL modelin öğrenmesini ispatlayan testleri de içerir; salt source graph roundtrip PASS, gerçek inference PASS değildir. Threshold'lar önceden belirlenir ve source unit/scale ile yazılır; PIETA verisine göre sonradan ayarlanıp “unseen success” ilan edilmez.

---

## 11. Uygulama kararı — bundan sonra görev sırası

1. **S00–S02 mevcut First328 native outputs'unu yeniden kullan**; her kaynak için `family status` ve eksik SLR/rig hedef alanını yaz. Raw source overwrite yok.
2. **S03–S04 SLR renderer/role adapter**: StdGEN'in exact removal semantics'ini cleanroom uygula; `armor/garment` için zorunlu farklı rol açma; kanat/pelerin yalnızca gerekirse component removal ile render al. Pieta + 2 farklı rigli humanoid regression.
3. **S05–S06 TailorRig teacher adapter**: source body mapping + aux taxonomy, DFS, chain weights, deformation; Pieta kanatları + source garment/etek + diğer karmaşık örnekler; 64/86 joint transfer.
4. **S07 mesh bridge**: source↔`M*` barkod/face barycentric/pose; 8 influence baseline ve gerçek `M*` yüzeyleri; Knight regression.
5. **S08 yalnız gerçekten kanıtlı yeni ilişkiler**: native controller, authored parent attachment, multi-chain part, open hem pin; fizik parametresi yoksa runtime varsayılanı.
6. **S09 batch teacher + S10 free-run qualification**: Student yalnız two-view; gerçek çapraz karakter/rig aileleri için split user-approved, 50–100 dense auxiliary adayları yeterlilik audit'inden sonra benchmark.

**İş tanımı:** Bu 6 aşama, yeni ağ yazma izni değildir. First328 notebookunu sıfırdan yazmadan mevcut kodun üstüne kaynak doğrulamalı, resumption/replay destekli producer modülleri ekleme talimatıdır. Her modül final manifestte aynı immutable source parent ve `M*` revision hash'ini paylaşır.

---

## 12. Nelerin kesinlikle kanıtlandığını iddia etmiyoruz?

- TailorRig'in kendi checkpoint'inin 86-joint kanat ürettiğini veya 300–500 joint'e genellendiğini.
- Kaynak `M_source` yüzeyinden **gerçek free-running** `M*` üzerinde kusursuz skin/pose aktarımını.
- Pieta'nın glTF node folding'inin full source render ve skin parity testini geçtiğini.
- SLR'nin saklı ama kaynak mesh'te hiç bulunmayan beden bölgelerini **ground truth** olarak yaratabildiğini.
- Native animasyondan gerçek XPBD materyal parametreleri, temas kuvvetleri, grip/IK niyeti öğrendiğimizi.
- 328 seçilmiş kaynağın 328'inin de teacher QUALIFIED veya gerçek GPU eğitimine hazır olduğunu.
- Referans sistemlerin **bütün orijinal eğitim kodunu ve private veri builder'ını** birebir yeniden ürettiğimizi. StdGEN'in yayımlı Blender render yolu görülebilir; tam S-LRM eğitim builder'ı ve TailorRig'in tüm sanitizasyon/annotasyon ayrıntıları kamu kodundan eksiksiz gözlenmiş değildir. Biz **belgelenmiş matematik, render düzeni, supervision family ve veri şemasını cleanroom uygulayacağız**.

---

## 13. Kaynaklar ve repo izleri

**Makale / resmi implementasyon**

- **[S1]** StdGEN, CVPR 2025; Method §3.2–3.3, Appendix E/F/G: https://arxiv.org/html/2411.05738
- **[S2]** TailorRig, 2026; §3.3–3.5, §4.1 ve §4.5: https://arxiv.org/abs/2611.02902
- **[S3]** StdGEN public renderer, `parse_material`, 3-level removal, RGBA/depth/normal/semantic: https://github.com/hyz317/StdGEN/blob/main/blender/blender_lrm_script.py
- **[S4]** StdGEN++, 2026; Anime3D-EX, Semantic-aware Surface Extraction, refinement: https://arxiv.org/html/2601.07660
- **[S5]** TailorRig Human-Mix release dataset card (version numbers may differ from paper): https://huggingface.co/datasets/tencent/TailorRig

**BUSTED mevcut kod ve audit (private repository)**

- `tools/corpus/first328_native_truth_foundry_v1.py`, `tools/corpus/first328_blender_source_render_v1.py`.
- `docs/corpus/FIRST328_NATIVE_TRUTH_FOUNDRY_20261122.md`, `docs/corpus/FIRST328_SOURCE_TRUTH_PREPARATION_V1_20261122.md`.
- `models/rss_vnext/semantic_geometry_prior.py`, `models/rss_vnext/seeded_layer_source_court_v1.py`, `models/rss_vnext/native_face_layer_truth_v1.py`.
- `models/rss_vnext/native_skin_transport_v1.py`, `models/rss_vnext/native_pose_transport_v1.py`, `models/rss_vnext/unified_character_model.py`, `models/rss_vnext/dynamic_refinement.py`.
- `models/rss_vnext/product_multitask_curriculum_v1.py`, `docs/rss_vnext/causal_axis_mechanical_part_teacher_contract.md`.
- `compiler/realsas_compiler_core/mechanics_control_solver_v1.py`, `compiler/realsas_compiler_core/motion_compile_v2.py`.
- Önceki Pieta diagnostic ve regülasyon testleri: `PIETA_WING_TAILORRIG_BRANCH_COURT_v1` / `PIETA_WING_LOCAL_TRS_AND_CAPACITY_PROBE_v1` (private Drive).

---

**Değişiklik denetimi:** Bu dosya **tek karar merkezi** olacak. Eski tarihli Foundry notları, deney raporları ve source audit'ler **kanıt eki** olarak korunacak fakat daha eski bir öneri bu belgedeki normatif kararı sessizce geçersiz kılamayacak. Gelecekte gerçek bir çelişki bulunursa yeni sürüm + migration + test diff açılacak.