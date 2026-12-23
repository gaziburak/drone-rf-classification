# DroneRF – RF Sinyallerinden Drone Tespiti ve Sınıflandırma
## Genel Proje Raporu

**Hazırlayan:** Gazi Burak Deveci – Kocaeli Üniversitesi, Elektronik ve Haberleşme Mühendisliği
**Tarih:** 2026-12-04
**Kod ve çıktılar:** bu repodaki `adim1`–`adim8` dosyaları ([github.com/gaziburak/drone-rf-classification](https://github.com/gaziburak/drone-rf-classification)). Yöntemlerin ayrıntılı anlatımı: [`yontemler_rehberi.md`](yontemler_rehberi.md).

> Bu raporda ağırlık sonuçlardan çok **yöntemlerdedir**: her adımda ne yapıldığı, neden yapıldığı ve kullanılan tekniğin nasıl çalıştığı anlatılır. Sayılar bu açıklamaları destekleyen kanıt olarak verilir. Tablodaki bütün sayılar projede gerçekten çalıştırılan koddan (`adim4`–`adim7`) alınmıştır.

---

## 1. Problem

Drone'lar kumandalarıyla ve görüntü aktarımı için radyo frekansı (RF) üzerinden haberleşir. Bu haberleşme ortamda bir "parmak izi" bırakır: hangi frekanslarda ne kadar güç olduğu, drone'un markasına/modeline ve o an ne yaptığına (bağlanıyor, havada asılı, uçuyor, video kaydediyor) göre değişir.

Projenin sorusu: **Yalnızca ortamdaki RF sinyalini dinleyerek** şu üç soruyu cevaplayabilir miyiz?

| Problem | Sınıflar | Sınıf sayısı |
|---|---|---|
| Drone var mı? | Yok / Var | 2 |
| Hangi drone? | Yok / Bebop / AR / Phantom | 4 |
| Hangi drone ve hangi modda? | Yok, Bebop×4 mod, AR×4 mod, Phantom | 10 |

Modlar: **bağlı** (kumandaya bağlanmış, motor kapalı), **asılı** (havada sabit duruyor), **uçuş** (video kaydı olmadan uçuyor), **video** (uçarken video kaydı/aktarımı).

Bu bir **gözetimli sınıflandırma** problemidir: elimizde etiketli örnekler var, model bu örneklerden "spektrum → sınıf" eşlemesini öğrenir.

---

## 2. Veri seti

**DroneRF** açık veri seti kullanıldı. 2,4 GHz ISM bandı iki alıcıyla kaydedilmiştir: biri bandın **alt yarısını (L)**, diğeri **üst yarısını (H)** dinler. Her kayıt bir **BUI kodu** ile adlandırılır (ör. `10111` = drone var, AR, video modu); etiketler bu koddan üretildi (`adim3_oznitelik.py`, `etiketler()` fonksiyonu).

- Kayıtlar "segment" denen parçalar halinde; her segment için bir L ve bir H dosyası var (`<BUI><L/H>_<no>.csv`).
- Projede L ve H'si tam olan **227 segment** kullanıldı.
- Her segment 100.000 örneklik pencerelere bölündükten sonra toplam **22.700 pencere** elde edildi.

Sınıf başına pencere sayısı:

| Sınıf | Pencere |
|---|---|
| Yok (arka plan) | 4.100 |
| Bebop – bağlı / asılı / uçuş / video | 2.100'er |
| AR – bağlı / asılı / uçuş / video | 2.100 / 2.100 / 2.100 / 1.800 |
| Phantom | 2.100 |

Dağılım dengeye yakın; yalnızca "Yok" iki kat fazla. Yine de dengesizliğin etkisini görmek için doğruluğun yanında **macro F1** de raporlandı (bkz. Bölüm 5).

---

## 3. Ön işleme: sinyalden spektruma

### 3.1 Önce sinyale bakmak (Adım 1)
`adim1_sinyali_gor.py` → `adim1_grafik.png`. Ham kayıt zaman ekseninde çizildi. Zaman ekseninde sinyal gürültüye benzer; drone olup olmadığını gözle ayırmak zordur. Bu yüzden bilgiyi **frekans ekseninde** aramaya karar verildi.

### 3.2 Neden frekans? Neden Welch? (Adım 2)
`adim2_welch.py` → `adim2_welch.png`.

- **FFT (Hızlı Fourier Dönüşümü)** bir sinyali frekans bileşenlerine ayırır. Drone'ların haberleştiği kanallar spektrumda belirgin "tepeler" olarak görünür.
- Tek bir uzun FFT'nin sonucu çok **gürültülüdür** (her frekans noktası tek bir tahmin olduğu için oynaktır).
- **Welch yöntemi** bunu çözer: sinyali üst üste binen kısa parçalara böler, her parçaya pencere fonksiyonu uygulayıp FFT'sini alır, sonra bu spektrumların **ortalamasını** alır. Sonuç: **Güç Spektral Yoğunluğu (PSD)**, yani "hangi frekansta ne kadar güç var" bilgisinin pürüzsüz bir tahmini.
- Bedeli: frekans çözünürlüğü parça uzunluğuyla sınırlı. Burada `nperseg=2048` seçildi → **1025 frekans noktası (bin)**. Bu, ayrıntı ile gürültü arasında bir dengedir.

### 3.3 Pencereleme ve öznitelik vektörü (Adım 3)
`adim3_oznitelik.py` → `ozellikler/` ve `ozellikler_tum.npz`.

1. Her segment **100.000 örneklik pencerelere** bölündü. Neden? Bir segmentin tamamını tek örnek saymak sadece 227 örnek verirdi; pencereleme sayesinde model eğitimi için 22.700 örnek elde edildi. Ayrıca gerçek bir tespit sisteminde karar kısa bir dinleme süresinde verilmelidir.
2. Her pencerenin L ve H kayıtları için ayrı ayrı Welch PSD'si alındı (1025 + 1025).
3. İkisi yan yana konarak pencere başına **2050 öznitelikli** bir vektör oluştu. Böylece bandın her iki yarısı aynı anda görülür.
4. Her pencerenin hangi segmentten geldiği (`grup`) ayrıca kaydedildi. Bu bilgi değerlendirme için kritiktir (Bölüm 4).

Sonuç tablosu: **22.700 satır × 2050 sütun**.

### 3.4 log10 dönüşümü (tüm modellerde)
PSD değerleri çok geniş bir aralığa yayılır (güçlü bir taşıyıcı, gürültü tabanından binlerce kat büyük olabilir). **log10** alınınca bu değerler dB benzeri bir ölçeğe iner; zayıf ama ayırt edici bantlar da modelin "görebileceği" büyüklüğe gelir. Mühendislikte spektrumların dB ile çizilmesinin nedeni de budur.

### 3.5 Modele özel ön işleme
| Adım | RF | SVM | k-NN | MLP | Neden? |
|---|---|---|---|---|---|
| log10 | ✔ | ✔ | ✔ | ✔ | Geniş dinamik aralığı sıkıştırmak |
| StandardScaler | – | ✔ | ✔ | ✔ | Her özniteliği ortalama 0, std 1 yapar. Mesafe ve gradyan tabanlı yöntemler ölçeğe duyarlıdır; ağaçlar değildir. |
| PCA (100 bileşen) | – | ✔ | ✔ | – | 2050 boyutu 100'e indirir: k-NN'deki "boyutun laneti"ni azaltmak ve SVM'i makul sürede çalıştırmak için |

Ölçekleme ve PCA, scikit-learn `Pipeline` içinde **her katta yalnızca eğitim verisine** uyduruldu (fit). Böylece test verisinin ortalaması/varyansı eğitime sızmadı.

---

## 4. Değerlendirme yöntemi: neden segment bazlı çapraz doğrulama?

**Çapraz doğrulama (cross-validation):** Veri 5 parçaya (kat) bölünür. Model 4 katla eğitilip kalan 1 katla test edilir; bu 5 kez tekrarlanır ve sonuçların ortalaması alınır. Tek bir eğitim/test ayrımına göre daha güvenilirdir, çünkü her örnek bir kez test edilir ve sonucun ne kadar oynadığı (std) da görülür.

**Asıl tuzak – veri sızıntısı:** Aynı segmentten gelen 100 pencere birbirine çok benzer (aynı drone, aynı an, aynı ortam). Pencereler rastgele bölünürse, bir segmentin bir penceresi eğitimde, "kardeşi" testte olur. Model o zaman sınıfı değil, o kaydın kendisini tanıyarak yüksek skor alabilir. Bu, gerçek kullanımda karşılaşılmayacak kadar iyimser bir sonuç verir.

**Çözüm:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`.
- *Group:* Aynı segmentin bütün pencereleri ya tamamen eğitimde ya tamamen testte.
- *Stratified:* Her katta sınıf oranları mümkün olduğunca korunur.
- *random_state=0:* Bütün modeller **birebir aynı bölmelerle** test edildi; karşılaştırma adil ve tekrarlanabilir. (Adım 7'de modeller yeniden çalıştırıldığında Adım 4–6 ile aynı sayılar çıktı.)

### Metrikler
- **Accuracy (doğruluk):** Doğru tahmin edilen pencerelerin oranı.
- **F1 skoru:** Bir sınıf için *precision* (o sınıf dediklerimizin ne kadarı gerçekten o sınıf) ile *recall* (o sınıfın ne kadarını yakaladık) değerlerinin harmonik ortalaması.
- **Macro F1:** Her sınıfın F1'inin basit ortalaması. Kalabalık sınıf ("Yok") ortalamayı tek başına sürükleyemez, her sınıf eşit ağırlıktadır.
- **Karışıklık matrisi:** Satırlar gerçek sınıf, sütunlar tahmin. Köşegen dışındaki hücreler hangi sınıfın hangisiyle karıştığını gösterir.

---

## 5. Denenen modeller: nasıl çalışıyorlar, projede nasıl davrandılar?

Ayrıntılı anlatım `RAPOR\yontemler_rehberi.md` dosyasındadır; burada özet verilir.

### 5.1 Random Forest (Adım 4) – `adim4_random_forest.py`
- **Mantık:** Çok sayıda karar ağacı eğitilir. Her ağaç verinin rastgele bir alt örneğini ve her bölünmede özniteliklerin rastgele bir alt kümesini görür. Her ağaç "şu frekans binindeki güç eşikten büyük mü?" gibi sorularla dallanır. Son karar ağaçların **oy çokluğu** ile verilir. Ağaçları farklılaştırıp ortalamak, tek ağacın ezberleme eğilimini azaltır.
- **Parametreler:** 100 ağaç, `random_state=0`, girişte yalnızca log10 (ölçekleme gerekmez).
- **Artısı:** Ölçeklemeye ihtiyaç duymaz, yüksek boyutta iyi çalışır, ayarı kolaydır, tahmini hızlıdır. Projede güçlü bir başlangıç noktası (baseline) oldu.
- **Eksisi:** Bantlar arasındaki ince, birleşik ilişkileri tek tek eşiklerle yakalamakta sınırlıdır.

### 5.2 SVM – Destek Vektör Makinesi (Adım 5) – `adim5_svm_knn.py`
- **Mantık:** Sınıfları birbirinden **en geniş boşlukla (marj)** ayıran sınırı arar. **RBF çekirdeği** veriyi örtük olarak daha yüksek boyutlu bir uzaya taşır; böylece düz çizgi yerine eğri sınırlar çizilebilir. 10 sınıf için ikili SVM'ler kurulur (bire-bir, 45 tane) ve oylanır.
- **Parametreler:** `kernel="rbf", C=10, gamma="scale"`; log10 + StandardScaler + PCA(100).
- `C`: hatalara ne kadar ceza verileceği (büyük C → eğitim verisine daha sıkı uyum). `gamma`: tek bir örneğin etki yarıçapı.
- **Projedeki davranışı:** Drone var/yok'ta en iyi (%99,9), ama zor modlarda geride kaldı. En büyük zaafı Bebop ile AR'nin modlarını karıştırmasıydı (ör. Bb-video pencerelerinin %34'ü AR-asılı tahmin edildi). Tahmin süresi en yavaş model.

### 5.3 k-NN – k En Yakın Komşu (Adım 5) – `adim5_svm_knn.py`
- **Mantık:** "Eğitim" yalnızca veriyi saklamaktır. Yeni bir pencere geldiğinde, ona (öklid mesafesiyle) **en yakın 5** eğitim penceresine bakılır ve çoğunluğun sınıfı seçilir.
- **Parametreler:** `n_neighbors=5`; log10 + StandardScaler + PCA(100).
- **Neden ölçekleme ve PCA şart?** Mesafe hesabında büyük değerli öznitelikler baskın çıkar (ölçekleme bunu düzeltir). 2050 boyutta ise bütün noktalar birbirine neredeyse eşit uzaklıkta olur ("boyutun laneti"); PCA boyutu düşürür.
- **Projedeki davranışı:** Eğitimi en hızlı, 4 sınıfta RF'ye yakın (%84,2), ama 10 sınıfta en düşük (%69,0). Sızıntıya en duyarlı model (Bölüm 7).

### 5.4 MLP – Çok Katmanlı Algılayıcı / basit sinir ağı (Adım 6) – `adim6_mlp.py`
- **Mantık:** 2050 giriş, iki gizli katmandaki nöronlardan geçer. Her nöron girişlerin ağırlıklı toplamını alır ve **ReLU** (negatifse 0) fonksiyonundan geçirir. Çıkış katmanı softmax ile her sınıfa bir olasılık verir. Ağırlıklar, tahmin hatasını azaltacak yönde **geri yayılım (backpropagation)** ile hesaplanan gradyanlar ve **Adam** optimizasyonu ile adım adım güncellenir.
- **Mimari ve parametreler:** 2050 → 256 → 128 → sınıf sayısı; `solver="adam"`, `learning_rate_init=1e-3`, `batch_size=256`, `alpha=1e-3` (L2 düzenlileştirme: ağırlıkları küçük tutarak ezberlemeyi azaltır), `max_iter=200`, **erken durdurma** (eğitim verisinin %10'u doğrulamaya ayrıldı, 10 tur iyileşme olmazsa durdu), `random_state=0`. Giriş: log10 + StandardScaler, PCA yok.
- **Neden küçük ağ?** Yaklaşık 18 bin eğitim penceresiyle büyük bir ağ ezberlemeye eğilimli olur; ayrıca eğitim süresi makul kalsın istendi.
- **Projedeki davranışı:** 10 sınıfta en iyi model. Bantlar arasındaki doğrusal olmayan ilişkileri kendisi öğrenebildiği için SVM'deki Bebop↔AR karışmasını belirgin şekilde azalttı (Bb-video → AR-asılı %34'ten %15'e). Eğitimi en yavaş, tahmini en hızlı.

---

## 6. Karşılaştırma (Adım 7) – `adim7_karsilastirma.py`

Hepsi aynı öznitelikler, aynı segment bazlı 5 katlı bölme. Değerler 5 katın ortalamasıdır.

### 6.1 Üç problemde dört model (accuracy / macro F1)

| Problem | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Drone var mı (2) | %99,7 / %99,6 | **%99,9 / %99,9** | %99,8 / %99,7 | %99,5 / %99,1 |
| Drone modeli (4) | **%85,8** / %87,4 | %79,7 / %82,8 | %84,2 / %86,4 | %85,7 / **%87,7** |
| Uçuş modu (10) | %75,8 / %73,7 | %70,8 / %68,7 | %69,0 / %66,5 | **%77,7 / %75,6** |

### 6.2 Uçuş modu (10 sınıf): skor ve maliyet

| Model | Accuracy (± std) | Macro F1 | Eğitim (sn/kat) | Tahmin (ms/pencere) |
|---|---|---|---|---|
| RF | %75,8 (±1,5) | %73,7 | 35,5 | 0,029 |
| SVM | %70,8 (±1,2) | %68,7 | 12,4 | 0,868 |
| k-NN | %69,0 (±1,5) | %66,5 | 2,8 | 0,088 |
| **MLP** | **%77,7 (±1,5)** | **%75,6** | 90,2 | **0,023** |

Süreler 2 çekirdekli bir bulut makinesinde ölçüldü; mutlak değerler bilgisayara göre değişir, modeller arası oran önemlidir.

### 6.3 Sınıf bazlı F1 (10 sınıf)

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

Görseller: `adim7_karisiklik_4model.png` (dört modelin karışıklık matrisi yan yana), `adim7_sinif_bazli_f1.png`, ayrıca tek tek `adim4_karisiklik_matrisi.png`, `adim5_karisiklik_svm.png`, `adim5_karisiklik_knn.png`, `adim6_karisiklik_mlp.png`.

### 6.4 En iyi model
- **Drone var/yok:** Dört model de problemi pratikte çözüyor (%99,5–99,9). Hız ve sadelik açısından **RF** yeterli.
- **Drone modeli (4 sınıf):** **RF ve MLP başa baş** (fark katlar arası std içinde).
- **Uçuş modu (10 sınıf):** **MLP** en iyisi (%77,7 / %75,6), RF yaklaşık 2 puan geride.
- **Genel seçim: MLP.** En zor problemde en iyi, tahmin süresi en kısa. Eğitim maliyeti yüksek ama bu tek seferlik bir bedel. RF ise neredeyse aynı başarıyı çok daha az ayarla verdiği için güçlü ikinci seçenek.

---

## 7. Yöntemler hakkında ne öğrendik?

1. **Zorluk veriden geliyor, modelden değil.** Dört model de aynı sınıflarda iyi (Yok, AR-video, Bb-bağlı, Phantom), aynı sınıflarda zayıf (Bebop ve AR'nin bağlı/asılı/uçuş modları). Model değiştirmek zor sınıfları birkaç puan iyileştiriyor, ama büyük sıçrama yapmıyor. Bu modlarda drone'un RF davranışı benzer olduğu için 100.000 örneklik kısa tek bir pencerenin ortalama spektrumu farkı tam yakalayamıyor olabilir.
2. **Spektrumun "ne kadar değiştiği" ile "neyi ayırdığı" farklı şeyler.** Ölçeklenmiş verimizde ilk 10 PCA bileşeni varyansın %98,9'unu açıklıyor. PCA en çok değişen yönleri tutar, sınıfları en iyi ayıran yönleri değil. PCA kullanan SVM ve k-NN'in zor sınıflarda geride kalması bununla uyumlu (bu bir yorumdur, ayrıca test edilmedi).
3. **Her yöntemin maliyeti farklı yerde.** k-NN eğitimde hiçbir şey yapmaz ama tahminde bütün veriyle mesafe hesaplar. SVM tahminde çok sayıda destek vektörü ve 45 ikili model kullanır, bu yüzden en yavaş tahmin onun. MLP bütün maliyeti eğitimde öder, tahmin birkaç matris çarpımıdır. Gerçek zamanlı bir drone dedektörü için **MLP ve RF** uygundur.
4. **Değerlendirme biçimi sonucu değiştirir (sızıntı deneyi).** Pencereler rastgele bölününce skor yükseldi: RF %75,8 → %77,5 (+1,7 puan), k-NN %69,0 → %72,2 (+3,2 puan). Görülen fark beklenenden küçük, ama yön doğru. Ezber tabanlı k-NN'in daha çok etkilenmesi teoriyle uyumlu. Rastgele bölmede katlar arası std de yapay olarak küçülüyor (RF ±0,4'e karşı ±1,5). Bu yüzden projede bütün sonuçlar segment bazlı bölmeyle raporlandı.

---

## 8. Hatalar ve kısıtlar

- **Oturum/uçuş bilgisi yok:** Segment bazlı bölme, aynı kaydın pencerelerinin eğitim ve teste dağılmasını önlüyor. Ancak aynı moddaki segmentler muhtemelen aynı uçuş kaydının ardışık parçaları. Veri setinde "hangi uçuş / hangi gün" bilgisi olmadığı için **tamamen yeni bir uçuşta** başarının ne olacağı test edilemedi; gerçek başarı biraz daha düşük olabilir.
- **Tek ortam, tek cihaz örneği:** Her drone modelinden bir cihaz ve tek bir kayıt ortamı var. Başka bir ortamda (farklı Wi-Fi yoğunluğu, mesafe) başarı düşebilir.
- **Hiperparametre araması yapılmadı:** SVM (`C`, `gamma`), k-NN (`k`), PCA bileşen sayısı, MLP mimarisi ilk makul değerlerle kullanıldı. Amaç aynı koşullarda adil kıyastı; ayar yapılsa özellikle SVM ve k-NN iyileşebilir.
- **PCA etkisi ayrıca ölçülmedi:** SVM/k-NN'in PCA'sız veya farklı bileşen sayısıyla sonucu denenmedi.
- **MLP erken durdurma ayrımı pencere bazlı:** Her katın içindeki %10'luk doğrulama kısmı segment bazlı değil, rastgele ayrıldı. Bu sadece "ne zaman dursun" kararını etkiler, test katına dokunmaz; ama erken durdurmanın bazen erken devreye girmesine (drone var/yok'ta 13–18 tur) yol açmış olabilir.
- **Sızıntı deneyi kısmi:** Süre nedeniyle yalnızca RF ve k-NN için yapıldı.
- **Hesaplama kısıtları:** Eğitimler 2 çekirdekli bulut makinesinde yapıldı; PyTorch yoktu ve paket kurulamadığı için MLP scikit-learn `MLPClassifier` ile eğitildi. Bu boyutta bir ağ için yeterli olsa da daha büyük/derin ağlar denenmedi.
- **Adım 4'ün ilk hali sonuç dosyası yazmıyordu;** RF sonuçları Adım 7'de aynı kodla yeniden üretilip `adim7_sonuclar.json`'a kaydedildi (sayılar aynı çıktı).

---

## 9. Sonuç

- RF spektrumundan **drone varlığı neredeyse kusursuz** tespit edilebiliyor (%99,5–99,9, dört modelde de).
- **Drone modeli** %86 civarında doğrulukla ayırt edilebiliyor (RF ve MLP).
- **Uçuş modu** (10 sınıf) en zor problem; en iyi sonuç **MLP ile %77,7 doğruluk, %75,6 macro F1**. Hatalar ağırlıklı olarak Bebop ve AR'nin bağlı/asılı/uçuş modları arasında.
- Proje boyunca en önemli yöntem dersi: **doğru değerlendirme kurgusu** (segment bazlı çapraz doğrulama, aynı bölmeler, aynı ön işleme) modeller arası farkın gerçek olup olmadığını anlamak için modelin kendisi kadar önemli.

---

## 10. Geliştirme önerileri

1. **Zamansal bilgi eklemek:** Ardışık birkaç pencerenin spektrumunu birlikte vermek veya spektrogram (zaman–frekans görüntüsü) üzerinde küçük bir **CNN** (evrişimli sinir ağı) eğitmek. Asılı/uçuş farkı zaman içindeki değişimde saklı olabilir.
2. **Pencere uzunluğunu denemek:** 100.000 yerine 200.000–500.000 örnek; daha uzun dinleme daha kararlı spektrum verir (karşılığında daha geç karar).
3. **Pencere kararlarını birleştirmek:** Bir segmentteki birkaç pencerenin tahminini oylamak; gerçek sistemde "son 0,1 saniyede çoğunluk" gibi.
4. **Hiperparametre araması:** Segment bazlı bölmeyi koruyarak `GridSearchCV` / `RandomizedSearchCV` ile SVM `C`/`gamma`, k-NN `k`, MLP katman boyutları.
5. **PCA yerine/yanında denetimli boyut indirme:** LDA veya RF öznitelik önemlerine göre seçilmiş frekans binleri; ayrıca hangi frekans bantlarının önemli olduğunu göstermek raporu güçlendirir.
6. **Hiyerarşik sınıflandırma:** Önce drone var mı → sonra hangi drone → sonra o drone'a özel mod sınıflandırıcı. Her alt problem daha basit hale gelir.
7. **Gürültü ve mesafe dayanıklılığı:** Spektrumlara yapay gürültü ekleyerek (farklı SNR seviyeleri) modellerin ne kadar dayanıklı olduğunu ölçmek.
