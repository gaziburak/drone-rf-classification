# DroneRF Projesi – Süreç Günlüğü

Bu dosya projenin adım adım ilerleyişini tutar. Her adımda: ne yapıldı, neden yapıldı, parametreler, sonuçlar, yorum ve sıradaki adım yazılır. Sayılar yalnızca gerçekten çalıştırılan koddan alınmıştır.

> **Burak'ın önceliği (2026-12-03):** Burak için sonuçlardan (sayılardan) çok, bunları **nasıl elde ettiğimiz** ve kullanılan yöntemlerin **özellikleri, nasıl çalıştıkları ve ne işe yaradıkları** önemli. Sonraki adımlarda ve genel raporda ağırlık buna verilmeli; sonuçlar bu açıklamaları destekleyen kanıt olarak kullanılmalı. Ayrıntılı yöntem anlatımları: `RAPOR\yontemler_rehberi.md`.

---

## Önceki adımların özeti (Adım 1–4, günlük açılmadan önce yapılmıştı)

*Bu bölüm 2026-12-03'te, mevcut kod dosyaları okunarak geriye dönük yazıldı.*

- **Adım 1 – `adim1_sinyali_gor.py` → `adim1_grafik.png`:** Ham RF kaydı zaman ekseninde çizildi; sinyalin neye benzediği görüldü.
- **Adım 2 – `adim2_welch.py` → `adim2_welch.png`:** Welch yöntemiyle güç spektral yoğunluğu (PSD) çıkarıldı. *Welch:* sinyali üst üste binen parçalara bölüp her parçanın FFT'sini alır ve ortalar; tek FFT'ye göre çok daha az gürültülü bir spektrum verir.
- **Adım 3 – `adim3_oznitelik.py` → `ozellikler/`, `ozellikler_tum.npz`:** Tüm kayıtlar 100.000 örneklik pencerelere bölündü, her pencere için L (alçak bant) ve H (yüksek bant) Welch PSD'si (nperseg=2048 → 1025 bin) yan yana konarak **2050 öznitelik** elde edildi. Sonuç: **22.700 pencere × 2050 öznitelik**, 227 segment. Her pencerenin hangi segmentten geldiği (`grup`) de kaydedildi.
  - Sınıf başına pencere: Yok 4100, Bebop modları 4×2100, AR modları 2100/2100/2100/1800, Phantom 2100.
- **Adım 4 – `adim4_random_forest.py` → `adim4_karisiklik_matrisi.png`:** Random Forest (100 ağaç, random_state=0), öznitelikler log10 ölçeğinde. Değerlendirme: **StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)** – yani aynı segmentin pencereleri hem eğitimde hem testte olamaz (sızıntısız).
  - Sonuçlar (2026-12-03'te bulutta aynı kodla yeniden çalıştırılarak doğrulandı):

| Problem | Accuracy | Macro F1 |
|---|---|---|
| Drone var mı (2 sınıf) | %99,7 | %99,6 |
| Drone modeli (4 sınıf) | %85,8 | %87,4 |
| Uçuş modu (10 sınıf) | %75,8 | %73,7 |

  - Not: Adım 4'teki "rastgele bölme (sızıntılı)" bonus deneyi bu yeniden çalıştırmada süre nedeniyle tamamlanmadı; o sayı günlüğe yazılmadı.

---

## Adım 5 – SVM ve k-NN (2026-12-03)

**Dosyalar:** `adim5_svm_knn.py`, `adim5_sonuclar.json`, `adim5_karisiklik_svm.png`, `adim5_karisiklik_knn.png`

### Ne yapıldı?
Random Forest'a ek olarak iki klasik model daha denendi:
- **SVM (Destek Vektör Makinesi):** Sınıfları birbirinden en geniş "boşlukla" ayıran sınırı arar. RBF çekirdeği sayesinde düz çizgi yerine eğri sınırlar çizebilir.
- **k-NN (k En Yakın Komşu):** Yeni bir pencereyi, eğitim verisindeki en yakın 5 pencereye bakıp çoğunluk oyuyla sınıflar. "Eğitim" aslında sadece veriyi ezberlemektir.

### Neden?
RF ağaç tabanlı bir model; SVM ve k-NN ise tamamen farklı mantıkla (mesafe/geometri) çalışıyor. Hangi yaklaşımın RF spektrum özniteliklerine daha uygun olduğunu görmek ve sonraki MLP adımı için referans oluşturmak istedik.

### Ön işleme (ikisinde de aynı, `Pipeline` içinde)
1. **log10** – Adım 4 ile aynı (güç değerleri çok geniş aralıkta).
2. **StandardScaler** – Her özniteliği ortalama 0, std 1 yapar. SVM ve k-NN mesafeye dayandığı için bu şart; RF'de gerek yoktu.
3. **PCA(100)** – 2050 özniteliği varyansı en çok taşıyan 100 bileşene indirir. Nedeni: k-NN yüksek boyutta kötüleşir ("boyutun laneti": her nokta herkese neredeyse eşit uzaklıkta olur) ve SVM 2 çekirdekli bulut makinesinde makul sürede çalışsın.
- Ölçekleme ve PCA her katta **sadece eğitim kısmına** fit edildi → test verisinden bilgi sızmaz.

### Parametreler
- SVM: `kernel="rbf", C=10, gamma="scale"`
- k-NN: `n_neighbors=5`
- Değerlendirme: Adım 4 ile birebir aynı – `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`, aynı 3 problem.
- Hiperparametre araması yapılmadı (ilk deneme değerleri); alt örnekleme gerekmedi.

### Sonuçlar (5 katın ortalaması, ± = katlar arası std)

| Problem | Model | Accuracy | Macro F1 |
|---|---|---|---|
| Drone var mı (2) | **RF** | %99,7 | %99,6 |
| | SVM | **%99,9** (±0,1) | **%99,9** |
| | k-NN | %99,8 (±0,1) | %99,7 |
| Drone modeli (4) | **RF** | **%85,8** | **%87,4** |
| | SVM | %79,7 (±0,7) | %82,8 |
| | k-NN | %84,2 (±1,2) | %86,4 |
| Uçuş modu (10) | **RF** | **%75,8** | **%73,7** |
| | SVM | %70,8 (±1,2) | %68,7 |
| | k-NN | %69,0 (±1,5) | %66,5 |

Süreler (bulut, 2 çekirdek): SVM 28–94 sn/problem, k-NN ~30 sn/problem.

### Yorum
- **Drone var/yok** problemi üç model için de neredeyse çözülmüş durumda (%99,7+). Arka plan ile drone sinyali spektrumda çok net ayrışıyor.
- **Model ve mod** problemlerinde **Random Forest hâlâ en iyisi.** k-NN modelde RF'ye yakın (%84,2), SVM ise geride kaldı.
- Karışıklık matrislerine bakınca (10 sınıf):
  - "Yok", "AR-video" ve "Bb-bağlı" sınıfları kolay (%85–100).
  - Asıl zorluk **Bebop ve AR'nin bağlı/asılı/uçuş modları**. SVM özellikle Bebop modlarını AR'nin asılı/uçuş modlarıyla karıştırıyor (ör. Bb-video'nun %34'ü AR-asılı tahmin edilmiş, AR-bağlı'nın %35'i AR-uçuş). k-NN'nin hataları daha dağınık ama Bebop↔AR karışması daha az.
  - Bu, drone modelinin (4 sınıf) SVM'de neden düşük kaldığını da açıklıyor.
- Olası nedenler: PCA'nın 100 bileşene indirmesi bazı ince ayırt edici bantları atmış olabilir; ayrıca C/gamma ayarlanmadı. Yine de bu adımın amacı aynı koşullarda kıyas yapmaktı.

### Sıradaki adım
**Adım 6 – Basit sinir ağı (MLP):** `adim6_mlp.py`. Aynı log10 + StandardScaler ön işleme, küçük bir ağ (ör. 2 gizli katman), aynı StratifiedGroupKFold bölmesi ve aynı 3 problem. Ardından Adım 7'de tüm modeller tek tabloda karşılaştırılacak.

---

## Adım 6 – Basit sinir ağı: MLP (2026-12-03)

**Dosyalar:** `adim6_mlp.py`, `adim6_sonuclar.json`, `adim6_karisiklik_mlp.png`

### Ne yapıldı?
**MLP (Çok Katmanlı Algılayıcı)** denendi: en basit yapay sinir ağı türü. Girişteki 2050 öznitelik, ara katmanlardaki "nöronlardan" geçer; her nöron gelen değerlerin ağırlıklı toplamını alıp **ReLU** (negatifse 0, pozitifse kendisi) fonksiyonundan geçirir. Son katman her sınıf için bir olasılık verir (softmax). Ağırlıklar, tahmin hatası küçülecek şekilde **geri yayılım** (backpropagation) ve **Adam** optimizasyonuyla adım adım ayarlanır.

### Neden?
Proje planındaki son model buydu. RF/SVM/k-NN'den farklı olarak ağ, spektrumdaki bantlar arasındaki doğrusal olmayan ilişkileri kendisi öğrenebilir. Literatürde DroneRF verisi için de MLP/DNN kullanılıyor, kıyaslamak anlamlı.

### Ağ yapısı ve parametreler
- Mimari: **2050 → 256 → 128 → sınıf sayısı** (2 gizli katman, ReLU). "Küçük ağ" seçildi: 2 çekirdekli makinede makul sürede eğitilsin ve 18 bin civarı eğitim örneğiyle ezberlemesin.
- Ön işleme: log10 (Adım 4–5 ile aynı) + **StandardScaler** (sinir ağları ölçeklenmiş girişle daha kararlı öğrenir). **PCA kullanılmadı**, ağ öznitelik seçimini kendisi yapabiliyor.
- `solver="adam"`, `learning_rate_init=1e-3`, `batch_size=256`, `alpha=1e-3` (L2 düzenlileştirme: ağırlıkları küçük tutup ezberlemeyi azaltır), `max_iter=200`, `random_state=0`.
- **Early stopping (erken durdurma):** Her katın eğitim verisinin %10'u doğrulama için ayrıldı; 10 tur üst üste iyileşme olmazsa eğitim durdu. Not: bu %10 pencere bazlı rastgele ayrılıyor (segment bazlı değil); yalnızca "ne zaman dursun" kararını etkiler, test katına dokunmaz.
- Değerlendirme: Adım 4 ve 5 ile birebir aynı – `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`.
- Kütüphane: scikit-learn `MLPClassifier` (bulutta PyTorch yoktu ve paket kurulamıyordu; bu boyutta bir ağ için sklearn yeterli).

### Sonuçlar (5 katın ortalaması, ± = katlar arası std)

| Problem | Accuracy | Macro F1 | Süre | Eğitim turu (katlara göre) |
|---|---|---|---|---|
| Drone var mı (2) | %99,5 (±0,8) | %99,1 | 65 sn | 13, 17, 13, 13, 18 |
| Drone modeli (4) | %85,7 (±1,7) | %87,7 | 280 sn | 84, 44, 47, 44, 48 |
| Uçuş modu (10) | **%77,7** (±1,5) | **%75,6** | 422 sn | 74, 66, 68, 71, 58 |

### Şu ana kadarki tüm modeller (aynı bölme, aynı öznitelikler)

| Problem | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Drone var mı (2) – acc / F1 | %99,7 / %99,6 | **%99,9 / %99,9** | %99,8 / %99,7 | %99,5 / %99,1 |
| Drone modeli (4) – acc / F1 | **%85,8** / %87,4 | %79,7 / %82,8 | %84,2 / %86,4 | %85,7 / **%87,7** |
| Uçuş modu (10) – acc / F1 | %75,8 / %73,7 | %70,8 / %68,7 | %69,0 / %66,5 | **%77,7 / %75,6** |

### Yorum
- **En zor problem olan 10 sınıflı uçuş modunda MLP en iyi sonuç** (%77,7 accuracy, %75,6 macro F1); RF'yi yaklaşık 2 puan geçti.
- Drone modelinde MLP ve RF başa baş (accuracy'de RF, macro F1'de MLP önde, fark katlar arası std içinde).
- Drone var/yok probleminde MLP biraz geride ve bir katta düşük kalmış (std ±0,8); erken durdurma çok erken (13–18 tur) devreye girmiş olabilir. Pratikte dört model de bu problemi çözüyor.
- Karışıklık matrisi (10 sınıf): MLP, SVM'deki büyük Bebop↔AR karışmasını belirgin şekilde azaltmış (Bb-video → AR-asılı %34'ten %15'e düştü). En zor sınıflar hâlâ **AR-bağlı (%55)** ve **Bb-uçuş (%58)**; en kolaylar Yok (%99), AR-video (%98), Bb-bağlı (%91).
- Dezavantaj: MLP en yavaş eğitilen model (10 sınıf için 5 katta ~7 dk) ve sonucu başlangıç ağırlıklarına biraz bağlı (random_state sabitlendi).

### Sıradaki adım
**Adım 7 – Karşılaştırma:** `adim7_karsilastirma.py` ile `adim5_sonuclar.json`, `adim6_sonuclar.json` ve RF sonuçlarını tek tabloya/grafiğe dökmek, dört modelin 10 sınıflı karışıklık matrislerini yan yana koymak. Ardından genel rapor (`RAPOR\genel_rapor.md`).

---

## Adım 7 – Dört modelin karşılaştırılması ve yöntem deneyleri (2026-12-03)

**Dosyalar:** `adim7_karsilastirma.py`, `adim7_sonuclar.json`, `adim7_karisiklik_4model.png`, `adim7_sinif_bazli_f1.png`, `adim7_sizinti_deneyi.png`, ayrıca **`RAPOR\yontemler_rehberi.md`** (yeni)

### Ne yapıldı ve neden?
Bu adımda amaç sadece "hangi model kazandı" sorusu değildi. Asıl soru **yöntemlerin nasıl davrandığı**ydı. Bunun için dört model (RF, SVM, k-NN, MLP) Adım 4–6'daki ayarların birebir aynısıyla, aynı segment bazlı 5 katlı bölmede yeniden çalıştırıldı. Üç ek bilgi toplandı:

1. **Eğitim ve tahmin süreleri:** Her yöntemin maliyetinin nerede olduğunu (eğitimde mi, tahminde mi) görmek için. Gerçek bir tespit cihazında tahmin süresi kritik.
2. **Sınıf bazlı F1:** Ortalama skor, hangi sınıfta neyin iyi gittiğini gizler. Sınıf bazında bakınca zorluğun modelden mi veriden mi geldiği anlaşılıyor.
3. **Sızıntı deneyi:** RF ve k-NN bir de pencereleri **rastgele** bölerek değerlendirildi. Segment bazlı bölmeyle arasındaki fark, aynı kayıttan gelen pencerelerin eğitim ve teste dağılmasının skoru ne kadar şişirdiğini gösteriyor. k-NN teoride buna en duyarlı model olduğu için, RF de Adım 4'te planlanıp tamamlanamayan bonus deney olduğu için seçildi. Süre nedeniyle SVM ve MLP'de yapılmadı.

Yan ürün: Adım 4'te RF sonuçları dosyaya kaydedilmiyordu. Bu adımda RF'nin üç problemdeki sonuçları da `adim7_sonuclar.json`'a yazıldı (Adım 4 ile aynı sayılar çıktı: %99,7 / %85,8 / %75,8).

Ayrıca projenin bütün yöntemleri `RAPOR\yontemler_rehberi.md` dosyasında baştan sona anlatıldı. Rehber pencereleme, Welch, log, çapraz doğrulama, metrikler, StandardScaler, PCA ve dört modelin her birinin nasıl çalıştığını, parametrelerinin ne işe yaradığını ve artılarını/eksilerini içeriyor.

### Parametreler
Hiçbir model ayarı değiştirilmedi (Adım 4–6 ile aynı). Bölme: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`. Sızıntı deneyi için `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`. Süreler bulut makinesinde (2 çekirdek) ölçüldü, kendi bilgisayarında farklı olabilir; önemli olan modeller arası oran.

### Sonuçlar – Uçuş modu (10 sınıf), segment bazlı

| Model | Accuracy | Macro F1 | Eğitim (sn/kat) | Tahmin (ms/pencere) |
|---|---|---|---|---|
| RF | %75,8 | %73,7 | 35,5 | 0,029 |
| SVM | %70,8 | %68,7 | 12,4 | 0,868 |
| k-NN | %69,0 | %66,5 | 2,8 | 0,088 |
| MLP | **%77,7** | **%75,6** | 90,2 | **0,023** |

Doğruluk ve F1, Adım 4–6 ile birebir aynı çıktı. Bu, kodun tekrarlanabilir olduğunu (`random_state` işe yarıyor) doğruluyor.

**Sınıf bazlı F1** (`adim7_sinif_bazli_f1.png`):

| Sınıf | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Yok | 0,99 | 1,00 | 0,99 | 1,00 |
| Bb-bağlı | 0,86 | 0,89 | 0,77 | 0,89 |
| Bb-asılı | 0,66 | 0,57 | 0,50 | 0,66 |
| Bb-uçuş | 0,60 | 0,54 | 0,45 | 0,59 |
| Bb-video | 0,58 | 0,57 | 0,59 | 0,67 |
| AR-bağlı | 0,64 | 0,44 | 0,53 | 0,60 |
| AR-asılı | 0,56 | 0,49 | 0,52 | 0,66 |
| AR-uçuş | 0,67 | 0,56 | 0,55 | 0,69 |
| AR-video | 0,96 | 0,97 | 0,91 | 0,98 |
| Phantom | 0,86 | 0,86 | 0,85 | 0,84 |

**Sızıntı deneyi** (`adim7_sizinti_deneyi.png`):

| Model | Rastgele bölme (sızıntılı) | Segment bazlı (dürüst) | Fark |
|---|---|---|---|
| RF | %77,5 | %75,8 | +1,7 puan |
| k-NN | %72,2 | %69,0 | +3,2 puan |

Not: Rastgele bölmede katlar arası std çok daha küçük (RF ±0,4'e karşı ±1,5). Segment bazlı bölmede hangi segmentlerin teste düştüğü sonucu daha çok oynatıyor.

### Yorum – yöntemler hakkında ne öğrendik?
- **Zorluk veriden geliyor, modelden değil.** Dört model de aynı sınıflarda iyi (Yok, AR-video, Bb-bağlı, Phantom), aynı sınıflarda zayıf (Bebop/AR'nin asılı-uçuş-bağlı modları). Model değiştirmek zor sınıfları ancak birkaç puan iyileştiriyor. Daha büyük bir sıçrama için muhtemelen öznitelik tarafında bir şey değişmeli (ör. daha uzun pencere, zaman içindeki değişim bilgisi).
- **PCA'nın bedeli:** Ölçeklenmiş verimizde ilk 10 PCA bileşeni varyansın %98,9'unu açıklıyor. PCA "en çok değişen" yönleri tutar, "sınıfları en iyi ayıran" yönleri değil. PCA kullanan SVM ve k-NN'in zor sınıflarda geride kalması (AR-bağlı'da SVM 0,44) bununla uyumlu. Ama bu bir yorum, ayrıca test edilmedi.
- **Maliyet nerede?** MLP bütün bedeli eğitimde ödüyor (en yavaş eğitim, en hızlı tahmin). SVM'nin tahmini en yavaş (MLP'den ~40 kat), çünkü her tahminde çok sayıda destek vektörüyle hesap yapıyor ve 45 ikili SVM'i oylatıyor. Gerçek zamanlı tespit için MLP ve RF daha uygun.
- **Sızıntı beklenenden küçük.** Bu veri setinde bir segmentin kendi pencereleri, aynı sınıfın diğer segmentlerine göre çok daha benzer değil. Olası neden: aynı moddaki segmentler zaten aynı uçuş kaydının ardışık parçaları. Bu, raporda yazılması gereken bir **kısıt**: gerçekten yeni bir uçuşta başarı biraz daha düşük olabilir, ama veri setinde uçuş/oturum bilgisi olmadığı için bunu test edemiyoruz. k-NN'in RF'den daha çok etkilenmesi teoriyle uyumlu.

### Sıradaki adım
**Genel rapor – `RAPOR\genel_rapor.md`.** Ağırlık yöntemlerde olacak: problem, veri, ön işleme ve öznitelikler (Welch neden, nasıl), değerlendirme yöntemi (segment bazlı CV neden), dört modelin çalışma mantığı ve projedeki davranışı, karşılaştırma, kısıtlar (sızıntı/oturum, PCA, ayar araması yapılmaması) ve geliştirme önerileri.

---

## Adım 8 – Genel rapor (2026-12-04)

**Dosya:** `RAPOR\genel_rapor.md` (yeni)

### Ne yapıldı?
Bütün model adımları (RF, SVM, k-NN, MLP ve karşılaştırma) tamamlandığı için projenin genel raporu yazıldı. Yeni bir model eğitilmedi, kod çalıştırılmadı. Rapordaki bütün sayılar bu günlükteki ve `adim5_sonuclar.json`, `adim6_sonuclar.json`, `adim7_sonuclar.json` dosyalarındaki gerçek çalıştırma sonuçlarından alındı.

### Neden?
Proje planının son adımı rapordu. Burak'ın önceliğine uygun olarak rapor sayılardan çok yöntemlere ağırlık veriyor: sinyalin neden frekans ekseninde incelendiği, Welch'in nasıl çalıştığı, pencereleme, log10/StandardScaler/PCA'nın ne işe yaradığı, segment bazlı çapraz doğrulamanın neden şart olduğu ve dört modelin çalışma mantığı.

### Raporun bölümleri
1. Problem (2/4/10 sınıflı üç soru) · 2. Veri seti (227 segment, 22.700 pencere) · 3. Ön işleme ve öznitelikler (Welch, 2050 öznitelik) · 4. Değerlendirme (StratifiedGroupKFold, metrikler) · 5. Modeller (mantık, parametreler, projedeki davranış) · 6. Karşılaştırma tabloları ve en iyi model · 7. Yöntem dersleri · 8. Hatalar/kısıtlar · 9. Sonuç · 10. Geliştirme önerileri.

### Ana sonuç (rapordan)
- Drone var/yok: dört model de %99,5–99,9.
- Drone modeli: RF (%85,8) ve MLP (%85,7 / F1 %87,7) başa baş.
- Uçuş modu: en iyi **MLP, %77,7 doğruluk / %75,6 macro F1**. Genel seçim MLP, güçlü ikinci RF.

### Sıradaki adım
Planlanan bütün adımlar bitti. Zamanlanmış görev kapatılabilir. İstenirse rapordaki geliştirme önerilerinden (ör. spektrogram + CNN, hiperparametre araması) biri yeni bir çalışma olarak ele alınabilir.
