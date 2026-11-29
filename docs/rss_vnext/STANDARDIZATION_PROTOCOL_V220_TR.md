# Repository continuity / current interpretation

This is the full historical V220 manual standardization procedure preserved
from the private protocol document. It is not a new standardization algorithm.
Earlier and later recipes, including the pre-V120 operators and V419 baseline,
remain authoritative through the verified private checkpoint lineage.
Do not publish private source locators, licensed assets, actor evidence arrays,
or access links. Follow TRUTH_FACTORY_V2.md for restore and registry ownership.

## Current scope and precedence (2026-11-29)

- The user selected First97 because manual standardization is already closed.
  Resume those exact source/scene/actor recipes; do NOT restart manual review
  or change the cohort as a prerequisite for the first model experiment.
  A targeted correction is permitted only for a demonstrated recipe/evidence
  conflict, with parent hash and review history retained.
- Assistant owns source review and standardization for future raw assets.
  Colab executes the already reviewed recipes and computes targets. It does
  not infer missing human review, mint admission, or change scope silently.
- Manual closure, native evidence completeness, field-level qualification,
  batch binding and training are distinct states. The First97 native gate
  records an older model contract; it must not be treated as current hybrid
  trainer eligibility. The live model/teacher ABI takes precedence over
  historical component cardinality and F11 M* training assumptions.
- Independent SDF/UDF scopes are not native indexed shells, SLR labels or
  mechanical parts. Unknown domain/SLR remains masked; a missing signed
  target does not block valid unsigned or unrelated native objectives.
- The hybrid recovery retains native address truth, supports pre-mesh
  geometry/skeleton/skin objectives and separate stationary codec training.
  Generated mesh behavioral supervision and final product admission remain
  separate open gates; see INDEPENDENT_FIELDS_RECOVERY_V1.md.
- Next execution: run one actual existing standardized source end-to-end
  through the pinned producer, independent receipt checks and actual model
  consumer; record concrete failures and measured gradients. Complete the
  native pending scope queue independently. Do not open another broad
  architecture redesign before an actual execution failure demonstrates need.

---

# BUSTED — Native Asset Standardization Protocol (V220)

> Önceki sohbetten aktarılan ayrıntılı protokol. V220 sözleşmesi; tamamlanmış teacher üretimi değildir. Güncel aktör kararları ve hash doğrulanmış reçeteler önceliklidir.

1. Genel yaklaşım
Her karakteri yalnızca bir 3D model olarak değil, birbirleriyle ilişkili birçok bilgi taşıyan bir kaynak sistem olarak değerlendiriyorum.

Native Source Asset

Orijinal geometri, sahne, rig, skin, materyal ve animasyonlar
Scene & Identity

Pose & Coordinates

Geometry & Topology

Semantic Components

Skeleton & Articulation

Skin & Deformation

Appearance & Visibility

Motion & Mechanics

Standardized Actor Recipe

Manuel kararlar + native adresler + kanıtlar + abstention maskeleri
Teacher Foundry

Truth hesaplama ve bağımsız doğrulama
Temel prensibimiz: Kaynakta bulunan bilgiyi kaybetmemek, kaynakta bulunmayan bilgiyi uydurmamak ve birbirinden farklı karakterleri ortak matematiksel sözleşmeye sokmak.

A. Sahne, poz ve koordinat standardizasyonu
2. Kaynak kimliği ve dosya bütünlüğü — F00
Her karakter için orijinal asset kimliğini, kaynak URL'sini, lisansı, attribution bilgisini, kaynak ZIP hash'ini, sahne hash'ini ve aktör adresini koruyorum.

Aynı karakterin farklı isimlerle yüklenmiş olması, aynı kaynağın birden fazla kayıtta bulunması veya tek sahnede birden fazla karakter olması gibi durumları birbirinden ayırıyorum.

101 farklı kaynak-sahne çiftimiz var. Bunların gerçekten 101 benzersiz karakter kimliği oluşturduğunu henüz kesinleştirmedik.

CC0, CC-BY ve MIT lisans politikamızı koruyorum. NoAI beyanı açıkça bulunan kaynaklar kapsam dışında. Harici lisans doğrulaması eksikse bunu ayrı bir kabul kapısı olarak tutuyorum.

3. Sahne yapısı ve aktör sahipliği — F01
Öncelikle sahnedeki her node'un ve mesh'in gerçekten karaktere ait olup olmadığına bakıyorum.

Sahne öğesi

Yapılacak işlem

Gövde

HOST

Saç, sakal, kuyruk, kanat

HOST

Giysi, pelerin, etek

HOST

Giyilen zırh, miğfer, takı

HOST

Bağımsız taşınan kılıç, balta, asa

EQUIPMENT

Zemin, dekor, sahne platformu

Scene context

Companion, başka karakter

Ayrı aktör/context

Outline kabuğu

Presentation-only adayı

Parçacık ve büyü efekti

Ayrı effect kapsamı

Kullanılmayan rig

Kaynakta korunur, aktif otorite olarak kabul edilmez

Belirsiz sahiplik

HOLD

Burada mesh'in ayrı bir obje olması veya karakterle aynı primitive içerisinde bulunması tek başına karar vermek için yeterli değil.

Örneğin Frost Giant'ın baltası gövdeyle aynı primitive içindeydi. Buna rağmen geometrik bileşenleri ve skin desteği üzerinden 696 üçgenlik ekipman kapsamını çıkarabildik.

Lizardman'ın miğferi ise ayrı bir mesh olmasına rağmen host üzerinde kalıyor.

4. Poz incelemesi
Her karakterde dört farklı poz kavramını birbirinden ayırıyorum.

Poz

Anlamı

Bind pose

Skin'in tanımlandığı matematiksel referans

Default pose

Kaynak sahnenin ilk durumu

Reference pose

Standardize edilmiş karakterin görsel/geometrik referansı

Animated pose

Bir clip'in belirli zamanındaki durum

Bunlar aynı olmak zorunda değil.


Referans poz seçerken şu özellikleri inceliyorum:

Omuz ve pelvis simetrisi.

Gövdenin dikliği ve baş yönü.

Kolların gövdeden ayrılması.

El, dirsek ve bilek konumları.

Bacakların birbirini örtmemesi.

Dizlerin anatomik bükülme yönü.

Ayak tabanlarının geometrik yüksekliği.

Kumaşların gövdeyi gereksiz yere örtmemesi.

Kanat, kuyruk ve yardımcı uzuvların doğal konumu.

Ekipmanın karakterin temel anatomisini gizlememesi.

Görsel olarak aşırı self-occlusion oluşturmaması.

Default poz uygun değilse animasyon kütüphanesini tarıyorum. Eklem açıları ve simetri üzerinden adaylar çıkarıp gerçek render'larını inceliyorum. En yüksek sayısal puanı alan pozu otomatik olarak seçmiyorum.

Uygun poz bulunamazsa karakteri zorla T-pose'a sokmuyorum. Mevcut duruşu kaynak referansı olarak kullanıp neutral pose supervision'ını kapalı tutuyorum.

Örneğin Baron'da uygun neutral poz bulunmadı. Dragon Warrior'ın digitigrade bacaklarını da insan bacaklarına benzetmek için düzleştirmedik.

5. Ölçek standardizasyonu
Ölçek konusunda en önemli kuralım, geometrik oranların korunmasıdır.


Kanonik dönüşümü genel olarak şu biçimde ele alıyoruz:

p
c
=
s
R
p
s
+
t
p 
c
​
 =sRp 
s
​
 +t
Burada 
s
s tek bir uniform ölçek, 
R
R koordinat ve yön rotasyonu, 
t
t ise konumsal dönüşüm.

Şunlara dikkat ediyorum: modelin kaynak birimi, karakterin gerçek geometrik yüksekliği, en-boy-derinlik oranı, scene node'larındaki inherited scale, negatif scale, parent transform zincirleri, ekipmanın karaktere göre ölçeği ve animasyon esnasındaki scale değişimleri.

Dönüşümün tersi de saklanıyor. Böylece model uzayındaki bir noktanın orijinal kaynak uzayındaki karşılığını geri bulabiliyoruz.

Karakterin başını, gövdesini, kanadını veya silahını bağımsız ölçeklemiyorum. Büyük bir karakteri daha kısa, uzun bir karakteri daha geniş yapmıyorum. Gerçek metre cinsinden boy bilgisi bulunmuyorsa onu da uydurmuyorum.

6. Konum, ön yön ve zemin
Karakterin scene origin'inden uzakta olması mümkündür. Bütün sahnenin bounding box'ını kullanmak bu durumda hatalı olabilir. Canonical merkez belirlenirken aktör kapsamını, pelvis konumunu, vücut geometrisini ve ayak desteklerini inceliyorum.

Ön yönü belirlerken omuz ve kalça eksenlerine, anatomik sağ-sol rollerine, yüzün yönüne, ayakların baktığı tarafa ve ön-arka render'ların gerçek görünümüne bakıyorum.

Plague Doctor'da kaynak sağ-sol kemik isimleri ters anatomik taraflara karşılık geliyordu. Matematiksel dönüşüm doğruydu ama karakterin sırtı ön görünüm olarak seçilmişti. Render incelemesi sayesinde bunu yakaladık.

Zemin için de üç kavramı ayırıyorum:

Sahne zemini: Kaynakta bulunan düzlem.

Geometrik destek: Ayak yüzeylerinin en alt konumları.

Fiziksel temas: Solver tarafından doğrulanması gereken gerçek temas.

Ayağın zemine yakın olması fiziksel temas kanıtı değildir.

B. Geometri, topology ve semantik standardizasyon
7. Mesh ve topology — F02
Karakterin kaynak geometrisini yalnızca vertex ve triangle sayısından ibaret görmüyorum. Geometrinin nasıl organize edildiğini ve hangi yüzeyin hangi parçaya ait olduğunu inceliyorum.

Kontrol

İnceleme amacı

Vertex ve face indeksleri

Native adreslerin korunması

Triangle alanları

Degenerate yüzeylerin tespiti

Edge incidence

Kenara bağlı yüzeylerin sayısı

Connected components

Geometrik olarak bağlı parçaların bulunması

Boundary edges

Açık yüzey sınırlarının belirlenmesi

Non-manifold edges

Geometrik domain problemlerinin tespiti

Winding ve normals

Yüzey yönü ve normal tutarlılığı

Duplicate vertices

Gerçek veya yapay geometrik ayrımlar

UV seams

Doku sınırlarından kaynaklanan vertex ayrımları

Primitive boundaries

Materyal ve mesh organizasyonundan gelen sınırlar

Self-intersection

Bağımsız doğrulamada yüzey kesişmelerinin tespiti

Özellikle UV seam konusu önemli. Bir karakterin kolu geometrik olarak kapalı olabilir fakat farklı UV adaları veya materyaller nedeniyle aynı konumdaki vertex'ler ayrı indeksler taşıyabilir.


Böyle durumlarda vertex'leri fiziksel olarak weld etmiyorum. Aralarında sanal bir geometrik eşleşme oluşturuyorum. Ardından animasyon sırasında da aynı konumda kalıp kalmadıklarını ölçüyorum.

Default pozda çakışan iki vertex animasyon sırasında ayrılıyorsa bunları aynı geometrik nokta kabul etmek hatalı olabilir.

Bu yöntem TESSA'nın native yüzey ile M* arasındaki ilişkiyi daha doğru öğrenmesi açısından önemli.

8. SDF ve UDF domain ayrımı — F03
Her mesh'in veya component'in kapalı hacim olduğunu varsaymıyorum.


SDF adayı

Kapalı kabuk

UDF adayı

Açık yüzey

HOLD

Belirsiz domain
Örneğin kapalı bir baş geometrisi SDF için aday olabilir. İnce bir pelerin, saç kartı veya tek taraflı kumaş paneli UDF için daha uygun olabilir.

Her geometrik bileşende açıklık, kenar bağlantıları, yön tutarlılığı, seam eşleşmeleri ve hareket boyunca kapanış davranışına bakıyorum.

Kesin SDF sign üretiminden önce notebook'un self-intersection, manifold vertex komşulukları ve iç-dış ilişkisini de doğrulaması gerekiyor.

Saç, pelerin ve giysi yüzeylerini sırf kapalı bir hacim oluşturabilmek için kalınlaştırmıyorum. Birden fazla kabuğu da otomatik olarak tek bir solid'e dönüştürmüyorum.

9. Component ve instance ayrıştırması
Burası mimarimiz açısından en önemli konulardan biri. Bir karakterin parçasını beş farklı bakımdan tanımlıyorum.

Ayrıştırma

Cevapladığı soru

Geometric component

Hangi yüzeyler geometrik olarak bağlı?

Semantic component

Bu yüzey neyi temsil ediyor?

Component instance

Hangi belirli parçaya ait?

Mechanical component

Nasıl ve ne tarafından hareket ettiriliyor?

Presentation scope

Hangi render kapsamında bulunmalı?

Örneğin bir karakterin sol omuz zırhı ile sağ omuz zırhı aynı semantik sınıfa ait olabilir fakat farklı component instance'larıdır. Farklı eklemlere bağlı olabilirler.

Tek bir geometrik component de birden fazla semantik sınıf içerebilir. Bipedal Cat'in tasması ile gövdesi buna örnek.

Dolayısıyla mesh ayrımı, semantik ayrım, mekanik ayrım ve 2D görünüm ayrımı aynı şey değil.

10. SLR — F04
Mevcut semantik yüzey sözleşmemiz:

0 — ANATOMY

Deri, organik uzuvlar, gözler, bütünleşik robot anatomisi
1 — GARMENT

Gömlek, pantolon, etek, kumaş, pelerin, ayakkabı
2 — EQUIPMENT

Zırh, takı, miğfer, silah ve diğer ekipmanlar
3 — HAIR / FUR

Saç, sakal ve ayrı tanımlanabilen kürk yüzeyleri
−1 — UNKNOWN

Kesin semantik otoritesi bulunmayan yüzeyler
Semantik ayrımı yaparken mesh isimlerini, materyal isimlerini, geometrik bileşenleri, UV adalarını, kaynak texture'ı, vertex konumlarını, skin desteğini ve izole render'ları birlikte kullanıyorum.

Örneğin aynı primitive içinde gövde, pantolon, zırh ve aksesuar bulunabilir. Böyle bir durumda bütün primitive'e tek sınıf vermek yanlış.

UV alanında hem ten hem giysi bulunan bir üçgeni de zorla etiketlemiyorum. Böyle yüzeyler hard semantic loss dışında tutuluyor. Daha sonra piksel düzeyinde bağımsız doğrulama yapılabilir.

Önemli: SLR katmanları sabit bir 2D draw order değildir. Her kamera açısından hangi semantik yüzeyin görünür olduğu derinlik ve görünürlük üzerinden hesaplanmalı.

C. Rig, skin ve mekanik standardizasyon
11. Ana anatomik roller — AXIS / F07
Her karakterde 11 ana anatomik rolü arıyorum.


Roller sabit, native zincirlerin uzunluğu ve bağlantı düzeni değişken.
Bir karakterin üç omurga eklemi, diğerinin yedi omurga eklemi olabilir. İkisini aynı kemik sayısına zorlamıyorum.

Kontrol ettiğim şeyler arasında eklemin parent ilişkisi, dünya ve lokal koordinatları, anatomik konumu, taşıdığı yüzeyler, skin ağırlıkları, animasyon kanalları ve hareket sırasında etkilediği deformasyonlar bulunuyor.

Parmakları anatomik alt zincir; twist ve roll kemiklerini deformasyon yardımcısı; IK ve pole düğümlerini ise kontrol otoritesi olarak ayrı tutuyorum.

Optimus Primal'ın ayakları native hiyerarşide paralel dallarda bulunuyor. Ayak rolü var diye bunları zorla ana bacak zincirinin child'ı yapmadım.

12. Yardımcı mekanik taksonomi — AXIS / F08
11 yardımcı sınıfımız var.

Sınıf

Kapsam

SKIRT

Etek zincirleri

CAPE

Pelerin zincirleri

GARMENT_OTHER

Diğer kumaş deformasyon dalları

HAIR

Saç ve saç tutamı zincirleri

WING

Kanat mekanizması

TAIL

Kuyruk

EXTRA_LIMB

Ek uzuvlar

FLEXIBLE_APPENDAGE

Anten ve benzeri esnek uzantılar

HORN

Boynuz mekanizması

ORNAMENT

Süs, kurdele ve takı bağlantıları

EQUIPMENT

Ekipman mekanizması

Her yardımcı mekanik grup için native node adreslerini, zincir kökünü, dallanma ilişkisini, parent ve ancestor ilişkilerini, taşıdığı yüzeyleri ve bunların semantik sınıflarını kaydediyorum.

Bir parçanın saç olması bağımsız saç rig'i bulunduğu anlamına gelmez. Kanat biçimli bir süsün de gerçek WING mekanizması olduğunu varsaymıyorum.

Örneğin Erin'in sırtındaki dört anonim kemik turuncu dekoratif şeritleri taşıyordu. Bunları ORNAMENT olarak ayırdım.

13. Skin ve deformasyon otoritesi — MIRA / F09
Her skinned mesh için orijinal skin palette'ini, JOINTS ve WEIGHTS verisini, inverse bind matrislerini, mesh world transform'unu ve gerçek vertex desteğini inceliyorum.

Native ham ağırlıkları ve normalize edilmiş hesaplama ağırlıklarını ayrı tutuyorum.

Kontrol ettiğim konular:

Kontrol

Amaç

Weight toplamı

Normalizasyon tutarlılığı

Joint indeksleri

Doğru palette adresi

Pozitif skin desteği

Gerçek deformasyon eklemlerinin bulunması

Ağırlık taşımayan eklemler

Kontrol, ancestor veya kullanılmayan node ayrımı

Inverse bind

Referans uzayı ve deformasyon tutarlılığı

Animated vertex replay

Kaynak hareketinin gerçekten yeniden üretilebilmesi

Rigid attachment

Skin yerine node dönüşümüyle taşınan yüzeylerin ayrımı

Morph targets

Rig dışındaki native deformasyon otoritesi

Rig'in anatomik anlamını yeniden eşleştirmek, skin ağırlıklarının kaynaktaki değerlerini değiştirmemizi gerektirmiyor. Ancak yeni rol eşleştirmesine göre türetilen rol ağırlıkları yeniden hesaplanmalı.

Rigid bir robot parçasına yapay skin üretmiyorum. Morph target ile hareket eden bir kaynağa da sırf AXIS sözleşmesini doldurmak için sahte rig oluşturmuyorum.

14. Mekanik parça grafiği ve attachment — F14
Her parçanın karakterin geri kalanına nasıl bağlandığını ayrı olarak inceliyorum.


Örnek mekanik ilişki grafiği. Gerçek grafikte kaynak node ve yüzey adresleri saklanır.
Ekipmanın rigid olup olmadığını, hangi eklem tarafından taşındığını, birden fazla eklemden ağırlık alıp almadığını ve hareket sırasında bağıl dönüşümünü koruyup korumadığını inceliyorum.

Frost Giant'ın baltası tek eklemden %100 skin ağırlığı alıyor ve örneklenen pozlarda rijit hizalaması tutarlı.

Shaman'ın kitabı ise beş eklemle kapağını ve sayfalarını hareket ettiriyor. Karakterin eline değil hareket köküne bağlı. Bu iki ekipman aynı mekanik sözleşmeye zorlanamaz.

Attachment'ın native kaynakta bulunması, fiziksel kavrama constraint'inin doğrulandığı anlamına da gelmiyor.

15. Kontrol mekanizmaları ve fizik — F13/F15
Kaynakta IK, pole targets, kontrol düğümleri, constraint veya mekanik limit bulunuyorsa bunları koruyorum. Ancak isimlerinden yola çıkarak gerçekten çalışan bir solver bulunduğunu varsaymıyorum.

Gözlemlenen animasyon hareketi ile fiziksel DOF limiti de farklı kavramlar.

Bir pelerin kemik zincirinin kaynak animasyonlarda hareket ediyor olması, bize doğrudan XPBD compliance, kütle, damping veya collision parametreleri vermiyor.

Fizik tarafında kaynak kanıtı varsa aktarıyoruz; yoksa Mechanics aşamasına hesaplama ve doğrulama görevi veriyoruz.

D. Appearance, Graphics ve Motion
16. Materyal, texture ve görünüm otoritesi — F12
Her karakterin nasıl göründüğünü belirleyen kaynak bilgilerini koruyorum.

Kaynak bilgisi

Kullanım amacı

UV koordinatları

Geometri ile texture eşleşmesi

Base color / diffuse

Kaynak renk otoritesi

Normal map

Yüzey yönü ve görünüm detayları

Metallic / roughness

PBR materyal özellikleri

Specular / glossiness

Alternatif PBR materyal sözleşmesi

Ambient occlusion

Kaynak yüzey gölgelendirme bilgisi

Emissive

Işık yayan yüzeyler

Alpha texture

Şeffaflık ve görünürlük

Vertex color

Vertex düzeyindeki renkler

Texture transforms

UV offset, rotation, scale

Texture sampler

Repeat, clamp ve filtreleme

Double-sided

İki taraflı görünüm otoritesi

Dragon Warrior'da örneğin base color ve normal map için [0,-1] UV offset'i bulunuyor. Bunu görmezden gelirsek geometri doğru olsa bile karakter yanlış görünebilir.

Shaman ise tamamen gri ve texturesız. Normal shading ile inceleme yapabiliyorum fakat bu diagnostik görüntüyü gerçek kaynak albedo'su olarak kullanmıyorum.

17. Alpha, depth, visibility ve occlusion — F06
Bu alan yalnızca görüntünün arka planını şeffaf yapmakla ilgili değil.

Bir üçgenin hangi semantik sınıfa ait olduğunu bilmemiz, o üçgenin belirli bir kamera açısından görünür olduğu anlamına gelmez.


Temsili semantik katmanlar. Gizli anatomi yalnızca kaynakta gerçekten mevcutsa supervision'a konu olabilir.
Her materyalin OPAQUE, MASK veya BLEND davranışını inceliyorum. Alpha cutoff, texture alpha, double-sided ve UV transform değerleri de buna dahil.

Nihai hesaplamada her piksel için görünür face owner, depth, alpha, semantik sınıf, component instance ve belirsiz occlusion bilgisine ihtiyacımız var.

Eşit derinlikte bulunan yüzeyler veya güvenilir biçimde çözülemeyen görünürlük ilişkileri maskelenmeli.

Bu bilgiler IRIS, TESSA ve Graphics arasındaki tutarlılık açısından son derece önemli.

18. Kamera ve render incelemesi — F05
Karakter başına birden fazla inceleme türü kullanıyorum.

Render türü

Neyi denetliyorum?

Source atlas

Orijinal karakter gerçekten nasıl görünüyor?

Canonical front

Ön yön, simetri ve konum

Side / back

Derinlik, arka yüzeyler, yardımcı parçalar

Component isolation

Geometrik ve semantik parça kimliği

SLR masks

Katman etiketlerinin doğruluğu

Host / equipment

Aktör sahipliğinin doğruluğu

Rig overlay

Kemiklerin geometriyle ilişkisi

Skin support

Eklemin taşıdığı gerçek yüzeyler

Domain preview

SDF/UDF/HOLD ayrımı

Animated pose

Hareket sırasında geometri ve görünüm

Scope comparison

Düzeltme öncesi ve sonrası

Görselleri açtığımda karakterin çok küçük kalıp kalmadığına, ters bakıp bakmadığına, ayaklarının veya başının kadraj dışında olup olmadığına, kaybolan parçalara, yanlış konuma ve hatalı semantik izolasyona bakıyorum.

Nihai sunum için sekiz yönlü kamera sözleşmemiz var:


Modelin altı view'lu construction ABI'si ile sekiz yönlü 1024 × 1024 ürün sunumu ayrı sözleşmeler olarak korunuyor.

Bugüne kadar oluşturduğum düşük çözünürlüklü render'lar inceleme içindi. Nihai teacher görüntülerini üretmiş değiliz.

19. Animasyon kütüphanesi — F10
Her kaynak animasyonunun adını, index'ini, süresini, animasyon kanallarını, interpolation türünü ve animasyonun etkilediği node'ları koruyorum.

Clip'leri yalnızca isimlerine göre sınıflandırmıyorum. Gerçek hareketi de inceliyorum.

Hareket sırasında özellikle şunları kontrol ediyorum:

Vertex konumlarının geçerliliği.

Seam'lerin ayrılıp ayrılmadığı.

Anormal kenar uzamaları ve deformasyonlar.

Rigid parçaların bağıl hareketi.

Root motion ve dünya koordinatlarındaki yer değiştirme.

Kadrajdan taşma.

Ayak, el ve ekipman ilişkileri.

Yüz ifadesi ve yardımcı zincir hareketleri.

Parçalanma, ölüm veya özel efekt davranışları.

Son aktörlerde clip başına çoğunlukla 17, 33 veya 65 zaman noktası inceliyorum. Bunlar diagnostik örneklemeler; bütün zaman aralığının doğrulandığı anlamına gelmiyor.

Root motion ile kamera hareketi

Karakterin hareketi sırasında kameradan çıkmasını engellemek için karakteri her karede yeniden ölçeklemiyorum.

Sabit clip kamera zarfı, yatay root takibi veya üç eksenli takip gibi yöntemlerin uygunluğunu ayrı ayrı değerlendiriyorum. Kamera dönüşümü gerçek dünya hareketinden bağımsız olarak saklanmalı.

Shaman'ın runRootMotion ve runNoRootMotion animasyonlarının aynı artikülasyonu taşıdığını ölçtük. Bu tür eşleşmeleri eğitimde değerlendirmeliyiz; ancak aynı artikülasyonu iki bağımsız hareket örneği gibi gereksiz ağırlıklandırmamalıyız.

E. Ortak M* ve öğretim sözleşmesi
20. Source-to-M* correspondence — F11
Bu bizim önceki Ar-Ge'mizde karşılaştığımız temel problemlerden biri.

Native modelin topology'siyle TESSA'nın ürettiği topology aynı olmayacak. AXIS ve MIRA'nın kaynak mesh üzerinde öğrendiği bilgilerin M* üzerinde de anlamlı olması gerekiyor.


Native mesh

Kaynak face + barycentric

M*

Farklı topology, eşleşen yüzey
Geometrik eşleşme + semantik uyum + mekanik destek + deformasyon kanıtı

Bu sebeple native face adreslerini, barycentric eşleşme için gerekli geometriyi, semantik maskeleri, mekanik otoriteyi ve source skin verisini kayıpsız saklıyorum.

Notebook'un seeded correspondence hesabında yüzey mesafesi, normal uyumu, component uyumu, semantik uyum, skin transferi ve pozlanmış yüzey hatası gibi kontroller bulunmalı.

Bu alanı manuel olarak hesaplanmış göstermiyorum. Şu anda yaptığımız iş doğru correspondence oluşturabilmek için güvenilir kaynak otoritesini hazırlamak.

F. Bir karakter ne zaman tamamlanmış sayılıyor?
21. F00–F16 kontrol tablosu
Her karakteri aşağıdaki 17 alanın tamamı üzerinden kapatıyoruz.

ID

Alan

Manuel hazırlık

Hesaplama ve kabul

F00

Identity & Rights

Kaynak kimliği, lisans politikası

Nihai hak doğrulaması

F01

Scene & TRS

Aktör, poz, scale, yön

Coordinate parity

F02

Indexed Topology

Native yüzey ve seam reçetesi

Topology doğrulaması

F03

SDF/UDF

Domain ayrımı

Distance ve sign

F04

SLR

Semantik yüzey kararları

Transfer ve piksel maskeleri

F05

Aligned Render

Kamera ve kapsam

1024 render üretimi

F06

Visibility & Alpha

Materyal otoritesi

Owner, depth, alpha

F07

Body Chains

11 anatomik rol

Zincir supervision

F08

Auxiliary Graph

Yardımcı mekanik roller

Branch ve support truth

F09

Native Skin

Kaynak otoritesini koruma

Skin ve deformasyon doğrulaması

F10

Dynamic Replay

Clip ve hareket politikası

Tam zaman aralığı doğrulaması

F11

M*

Correspondence sözleşmesi

Seeded binding

F12

Appearance

Materyal, UV, texture

Aligned appearance truth

F13

DOF & Controls

Kaynak kontrol otoritesi

Constraint doğrulaması

F14

Mechanical Graph

Parça ve attachment ilişkileri

Mekanik yürütme kanıtı

F15

Contact & Clearance

Temas adayları ve sınırlar

Physics doğrulaması

F16

Admission

Kararlar ve abstention politikası

Nihai teacher kabulü

Bir alanın hesaplamasını notebook'a bırakmamız, manuel hazırlığı eksik yaptığımız anlamına gelmez.

Fakat çözebileceğimiz bir semantik veya mekanik problemi hiç incelemeden HOLD işaretleyip tamamlanmış saymak da doğru olmaz.

HOLD bir kaçış mekanizması değil, eğitim güvenliği mekanizması.

22. Karakter başına gerçek çalışma sıram
Kaynak doğrulama

Dosya, hash, lisans, önceki kararlar
Sahne incelemesi

Aktör, ekipman, efekt, dekor ve rig sahipliği
Poz ve koordinatlar

Reference, scale, orientation, origin, ground
Geometrik inceleme

Topology, components, seam, SDF/UDF
Semantik inceleme

SLR, UV, texture, native face kararları
Mekanik inceleme

Body chains, auxiliary, skin ve attachment
Animasyon incelemesi

Replay, root motion, seam, rigid residual
Görsel son kontrol

Maskeler, kamera, renkli ve izole render'lar
Reçete kapanışı

17 alan, exact mask, compute tasks, abstentions
Checkpoint

Manifest, hash, index ve geçmiş kararların korunması
Bu aşamaların bazılarında tekrar önceki adıma dönüyorum. Örneğin skin support render'ı semantik kararın yanlış olduğunu gösterebilir. Yeni ekipman ayrımı kamera kapsamının yeniden hesaplanmasını gerektirebilir.

23. Her karakter için saklanan dosyalar
Dosya

Görevi

ACTOR_RECIPE.json

Ana aktör reçetesi

FACE_RECIPE.npz

Native yüzey kararları ve maskeler

REFERENCE_DECISION.json

Poz ve koordinat kararları

SEMANTIC_DECISION.json

Semantik yüzey kararları

DOMAIN_DECISION.json

Geometrik domain politikası

MECHANICAL_DECISION.json

Rig ve mekanik roller

MOTION.json

Clip ve kamera reçeteleri

SEAM_WITNESS.npz

Geometrik hareket kanıtları

FIELD_PLAN_17.csv

F00–F16 alanlarının durumu

CLOSURE_DECISION.json

Manuel kapanış kararı

*_REVIEW.jpg

Gerçek görsel inceleme kanıtları

Dosya isimleri geçmiş versiyonlarda yer yer farklılık gösteriyor. Bunlar son aktör kapanışlarında kullandığımız yapıyı temsil ediyor; henüz tek ve tamamen birleşik bir dosya şemamız yok.

G. Şimdiye kadar tamamlanan karakterlerde özel olarak nelere dikkat ettim?
Karakter

Karaktere özgü kritik kararlar

Robot Expressive

Rigid ve skinned mekanik parçalar, paralel ayak zincirleri, materyal seam'leri, parçalanma animasyonu

Bipedal Cat

Kuyruk, kullanılmayan ikinci rig, gövdeye işlenmiş tasma, zemin ayrımı

Lowpoly Girl

Saç, etek, kurdele, bağcık, karışık UV semantiği ve alternatif yüz ifadeleri

Shaman

Bağımsız hareketli kitap, kumaş zincirleri, texturesız materyal, root motion eşleşmesi

Dragon Warrior

Digitigrade anatomi, kuyruk, antenler, yüzgeçler, zırh boynuzları, UV offset

Frost Giant King

Aynı primitive içindeki balta, zırh, sakal, kumaş zinciri, dinamik seam ayrılması

Baron

Ağır zırh, gizli anatomi abstention'ı, iki kumaş zinciri, neutral pose eksikliği, baltanın rijitlik sapması

Knight

Animasyondan referans poz seçimi, beş parçalı rigid kılıç, tam kapalı zırh, özel ölüm animasyonları

Warrior

Animasyondan referans poz, göz kürelerinin semantiği, bağımsız yardımcı rig bulunmaması

Her karakter için ortak sözleşme aynı ama uygulanan inceleme karakterin gerçek kaynak özelliklerine göre değişiyor.

## Kabul sınırı
Bağımsız DCC doğrulaması, kesin SDF sign, M* binding ve nihai supervision hesaplamaları açık. Manuel kapanış teacher admission değildir.