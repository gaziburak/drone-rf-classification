# Adım 6 – Basit sinir ağı (MLP)

**Dosyalar:** `adim6_mlp.py`, `adim6_sonuclar.json`, `adim6_karisiklik_mlp.png`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

#### Ne yapıldı?
**MLP (Çok Katmanlı Algılayıcı)** denendi: en basit yapay sinir ağı türü. Girişteki 2050 öznitelik, ara katmanlardaki "nöronlardan" geçer; her nöron gelen değerlerin ağırlıklı toplamını alıp **ReLU** (negatifse 0, pozitifse kendisi) fonksiyonundan geçirir. Son katman her sınıf için bir olasılık verir (softmax). Ağırlıklar, tahmin hatası küçülecek şekilde **geri yayılım** (backpropagation) ve **Adam** optimizasyonuyla adım adım ayarlanır.

#### Neden?
Proje planındaki son model buydu. RF/SVM/k-NN'den farklı olarak ağ, spektrumdaki bantlar arasındaki doğrusal olmayan ilişkileri kendisi öğrenebilir. Literatürde DroneRF verisi için de MLP/DNN kullanılıyor, kıyaslamak anlamlı.

#### Ağ yapısı ve parametreler
- Mimari: **2050 → 256 → 128 → sınıf sayısı** (2 gizli katman, ReLU). "Küçük ağ" seçildi: 2 çekirdekli makinede makul sürede eğitilsin ve 18 bin civarı eğitim örneğiyle ezberlemesin.
- Ön işleme: log10 (Adım 4–5 ile aynı) + **StandardScaler** (sinir ağları ölçeklenmiş girişle daha kararlı öğrenir). **PCA kullanılmadı**, ağ öznitelik seçimini kendisi yapabiliyor.
- `solver="adam"`, `learning_rate_init=1e-3`, `batch_size=256`, `alpha=1e-3` (L2 düzenlileştirme: ağırlıkları küçük tutup ezberlemeyi azaltır), `max_iter=200`, `random_state=0`.
- **Early stopping (erken durdurma):** Her katın eğitim verisinin %10'u doğrulama için ayrıldı; 10 tur üst üste iyileşme olmazsa eğitim durdu. Not: bu %10 pencere bazlı rastgele ayrılıyor (segment bazlı değil); yalnızca "ne zaman dursun" kararını etkiler, test katına dokunmaz.
- Değerlendirme: Adım 4 ve 5 ile birebir aynı – `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`.
- Kütüphane: scikit-learn `MLPClassifier` (bulutta PyTorch yoktu ve paket kurulamıyordu; bu boyutta bir ağ için sklearn yeterli).

#### Sonuçlar (5 katın ortalaması, ± = katlar arası std)

| Problem | Accuracy | Macro F1 | Süre | Eğitim turu (katlara göre) |
|---|---|---|---|---|
| Drone var mı (2) | %99,5 (±0,8) | %99,1 | 65 sn | 13, 17, 13, 13, 18 |
| Drone modeli (4) | %85,7 (±1,7) | %87,7 | 280 sn | 84, 44, 47, 44, 48 |
| Uçuş modu (10) | **%77,7** (±1,5) | **%75,6** | 422 sn | 74, 66, 68, 71, 58 |

#### Şu ana kadarki tüm modeller (aynı bölme, aynı öznitelikler)

| Problem | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Drone var mı (2) – acc / F1 | %99,7 / %99,6 | **%99,9 / %99,9** | %99,8 / %99,7 | %99,5 / %99,1 |
| Drone modeli (4) – acc / F1 | **%85,8** / %87,4 | %79,7 / %82,8 | %84,2 / %86,4 | %85,7 / **%87,7** |
| Uçuş modu (10) – acc / F1 | %75,8 / %73,7 | %70,8 / %68,7 | %69,0 / %66,5 | **%77,7 / %75,6** |

#### Yorum
- **En zor problem olan 10 sınıflı uçuş modunda MLP en iyi sonuç** (%77,7 accuracy, %75,6 macro F1); RF'yi yaklaşık 2 puan geçti.
- Drone modelinde MLP ve RF başa baş (accuracy'de RF, macro F1'de MLP önde, fark katlar arası std içinde).
- Drone var/yok probleminde MLP biraz geride ve bir katta düşük kalmış (std ±0,8); erken durdurma çok erken (13–18 tur) devreye girmiş olabilir. Pratikte dört model de bu problemi çözüyor.
- Karışıklık matrisi (10 sınıf): MLP, SVM'deki büyük Bebop↔AR karışmasını belirgin şekilde azaltmış (Bb-video → AR-asılı %34'ten %15'e düştü). En zor sınıflar hâlâ **AR-bağlı (%55)** ve **Bb-uçuş (%58)**; en kolaylar Yok (%99), AR-video (%98), Bb-bağlı (%91).
- Dezavantaj: MLP en yavaş eğitilen model (10 sınıf için 5 katta ~7 dk) ve sonucu başlangıç ağırlıklarına biraz bağlı (random_state sabitlendi).

#### Sıradaki adım
**Adım 7 – Karşılaştırma:** `adim7_karsilastirma.py` ile `adim5_sonuclar.json`, `adim6_sonuclar.json` ve RF sonuçlarını tek tabloya/grafiğe dökmek, dört modelin 10 sınıflı karışıklık matrislerini yan yana koymak. Ardından genel rapor (`RAPOR\genel_rapor.md`).

### 5. Denenen modeller: nasıl çalışıyorlar, projede nasıl davrandılar?

Ayrıntılı anlatım `RAPOR\yontemler_rehberi.md` dosyasındadır; burada özet verilir.

#### 5.1 Random Forest (Adım 4) – `adim4_random_forest.py`
- **Mantık:** Çok sayıda karar ağacı eğitilir. Her ağaç verinin rastgele bir alt örneğini ve her bölünmede özniteliklerin rastgele bir alt kümesini görür. Her ağaç "şu frekans binindeki güç eşikten büyük mü?" gibi sorularla dallanır. Son karar ağaçların **oy çokluğu** ile verilir. Ağaçları farklılaştırıp ortalamak, tek ağacın ezberleme eğilimini azaltır.
- **Parametreler:** 100 ağaç, `random_state=0`, girişte yalnızca log10 (ölçekleme gerekmez).
- **Artısı:** Ölçeklemeye ihtiyaç duymaz, yüksek boyutta iyi çalışır, ayarı kolaydır, tahmini hızlıdır. Projede güçlü bir başlangıç noktası (baseline) oldu.
- **Eksisi:** Bantlar arasındaki ince, birleşik ilişkileri tek tek eşiklerle yakalamakta sınırlıdır.

#### 5.2 SVM – Destek Vektör Makinesi (Adım 5) – `adim5_svm_knn.py`
- **Mantık:** Sınıfları birbirinden **en geniş boşlukla (marj)** ayıran sınırı arar. **RBF çekirdeği** veriyi örtük olarak daha yüksek boyutlu bir uzaya taşır; böylece düz çizgi yerine eğri sınırlar çizilebilir. 10 sınıf için ikili SVM'ler kurulur (bire-bir, 45 tane) ve oylanır.
- **Parametreler:** `kernel="rbf", C=10, gamma="scale"`; log10 + StandardScaler + PCA(100).
- `C`: hatalara ne kadar ceza verileceği (büyük C → eğitim verisine daha sıkı uyum). `gamma`: tek bir örneğin etki yarıçapı.
- **Projedeki davranışı:** Drone var/yok'ta en iyi (%99,9), ama zor modlarda geride kaldı. En büyük zaafı Bebop ile AR'nin modlarını karıştırmasıydı (ör. Bb-video pencerelerinin %34'ü AR-asılı tahmin edildi). Tahmin süresi en yavaş model.

#### 5.3 k-NN – k En Yakın Komşu (Adım 5) – `adim5_svm_knn.py`
- **Mantık:** "Eğitim" yalnızca veriyi saklamaktır. Yeni bir pencere geldiğinde, ona (öklid mesafesiyle) **en yakın 5** eğitim penceresine bakılır ve çoğunluğun sınıfı seçilir.
- **Parametreler:** `n_neighbors=5`; log10 + StandardScaler + PCA(100).
- **Neden ölçekleme ve PCA şart?** Mesafe hesabında büyük değerli öznitelikler baskın çıkar (ölçekleme bunu düzeltir). 2050 boyutta ise bütün noktalar birbirine neredeyse eşit uzaklıkta olur ("boyutun laneti"); PCA boyutu düşürür.
- **Projedeki davranışı:** Eğitimi en hızlı, 4 sınıfta RF'ye yakın (%84,2), ama 10 sınıfta en düşük (%69,0). Sızıntıya en duyarlı model (Bölüm 7).

#### 5.4 MLP – Çok Katmanlı Algılayıcı / basit sinir ağı (Adım 6) – `adim6_mlp.py`
- **Mantık:** 2050 giriş, iki gizli katmandaki nöronlardan geçer. Her nöron girişlerin ağırlıklı toplamını alır ve **ReLU** (negatifse 0) fonksiyonundan geçirir. Çıkış katmanı softmax ile her sınıfa bir olasılık verir. Ağırlıklar, tahmin hatasını azaltacak yönde **geri yayılım (backpropagation)** ile hesaplanan gradyanlar ve **Adam** optimizasyonu ile adım adım güncellenir.
- **Mimari ve parametreler:** 2050 → 256 → 128 → sınıf sayısı; `solver="adam"`, `learning_rate_init=1e-3`, `batch_size=256`, `alpha=1e-3` (L2 düzenlileştirme: ağırlıkları küçük tutarak ezberlemeyi azaltır), `max_iter=200`, **erken durdurma** (eğitim verisinin %10'u doğrulamaya ayrıldı, 10 tur iyileşme olmazsa durdu), `random_state=0`. Giriş: log10 + StandardScaler, PCA yok.
- **Neden küçük ağ?** Yaklaşık 18 bin eğitim penceresiyle büyük bir ağ ezberlemeye eğilimli olur; ayrıca eğitim süresi makul kalsın istendi.
- **Projedeki davranışı:** 10 sınıfta en iyi model. Bantlar arasındaki doğrusal olmayan ilişkileri kendisi öğrenebildiği için SVM'deki Bebop↔AR karışmasını belirgin şekilde azalttı (Bb-video → AR-asılı %34'ten %15'e). Eğitimi en yavaş, tahmini en hızlı.

## Yöntem anlatımı (yöntemler rehberinden)

### 9. Sınıflandırma modelleri

#### 9.1 Random Forest (Rastgele Orman) – Adım 4

**Temel parça: karar ağacı.** Veriye bir dizi evet/hayır sorusu sorar: "L bandının 312. bininin gücü 4,1'den büyük mü?" Her düğümde, sınıfları en iyi ayıran soruyu seçer. Ölçüt **Gini safsızlığı**dır: bir düğümdeki sınıflar ne kadar karışıksa Gini o kadar yüksektir. Yaprağa gelindiğinde bir sınıf kararı verilir.
- Tek ağacın sorunu şu: eğitim verisini çok iyi ezberler ve yeni veride kararsızdır (yüksek varyans).

**Orman nasıl kurulur?**
1. **Bagging (bootstrap):** Her ağaç, eğitim verisinden **yerine koyarak** rastgele seçilmiş bir örneklemle eğitilir. Her ağaç verinin biraz farklı bir halini görür.
2. **Rastgele öznitelik alt kümesi:** Her düğümde 2050 özniteliğin hepsine değil, rastgele √2050 ≈ **45** tanesine bakılır (`max_features="sqrt"`, varsayılan). Bu ağaçları birbirinden farklılaştırır: hep aynı "en güçlü" bandı seçmezler.
3. **Oylama:** 100 ağacın her biri bir tahmin yapar, çoğunluk kazanır.

**Neden işe yarar?** Birbirinden bağımsız hatalar yapan çok sayıda ağacın ortalaması, tek ağaçtan çok daha kararlıdır. Ağaçlardan biri yanılsa bile diğerleri düzeltir.

**Parametreler:** `n_estimators=100` (ağaç sayısı: arttıkça sonuç kararlılaşır ama yavaşlar), `random_state=0` (tekrarlanabilirlik), `n_jobs=-1` (bütün işlemci çekirdeklerini kullan).

**Özellikleri:**
- ✅ Ölçekleme gerektirmez, 2050 öznitelikle doğrudan çalışır.
- ✅ Az ayarla iyi sonuç verir. İlk denenecek model olarak seçilmesinin nedeni bu.
- ✅ Hangi frekans binlerinin önemli olduğunu söyleyebilir (feature importance). Projede henüz kullanılmadı, iyi bir geliştirme fikri.
- ⚠️ Model dosyası büyük olabilir. Tahmin, 100 ağacın hepsinden geçmeyi gerektirir.

#### 9.2 SVM (Destek Vektör Makinesi) – Adım 5

**Temel fikir:** İki sınıfı ayıran sınırlardan, iki sınıfa da **en uzak** olanı seçer (en geniş "güvenlik koridoru" = marj). Sınırı belirleyen, sınıra en yakın birkaç noktadır. Bunlara **destek vektörleri** denir, model aslında yalnızca bunları hatırlar.

**Çekirdek hilesi (kernel trick):** Veri düz bir çizgiyle (hiper-düzlemle) ayrılamıyorsa, SVM veriyi dolaylı olarak daha yüksek boyutlu bir uzaya taşır ve orada düz ayırır. Orijinal uzaya bakınca bu, eğri bir sınır olur. **RBF (Gauss) çekirdeği** iki nokta arasındaki benzerliği `exp(−γ·mesafe²)` ile ölçer: yakın noktalar benzer, uzak noktalar ilgisiz sayılır.

**Parametreler:**
- **`C=10`:** Hatalara ne kadar ceza verileceği. Büyük C, eğitim verisini daha sıkı ayırmaya çalışır (karmaşık sınır, ezber riski). Küçük C geniş marja razı olur ve birkaç hatayı tolere eder (basit sınır).
- **`gamma="scale"`:** Bir noktanın etki alanının ne kadar geniş olduğu. Büyük γ çok "kıvrımlı" sınırlar çizer, küçük γ yumuşak sınırlar. "scale" değeri bunu verinin varyansına göre otomatik seçer.
- **Çok sınıf:** SVM aslında iki sınıflıdır. 10 sınıf için scikit-learn her sınıf çifti için ayrı bir SVM eğitir (one-vs-one: 45 tane) ve oylatır.

**Özellikleri:**
- ✅ Matematiksel olarak sağlam, orta boyutlu verilerde çok güçlü.
- ⚠️ Ölçeklemeye çok duyarlı. C ve γ'ya da duyarlı: biz ayar araması (grid search) yapmadık, ilk deneme değerlerini kullandık.
- ⚠️ Eğitim süresi örnek sayısıyla hızla büyür (kabaca n² – n³). Büyük veride yavaşlar, PCA ile hızlandırdık.

#### 9.3 k-NN (k En Yakın Komşu) – Adım 5

**Temel fikir:** "Bana arkadaşını söyle, sana kim olduğunu söyleyeyim." Yeni bir pencere geldiğinde eğitim verisinde ona **en yakın k=5 pencere** bulunur (Öklid mesafesiyle) ve çoğunluk hangi sınıftaysa tahmin o olur.

**"Eğitim" yok:** k-NN bütün eğitim verisini olduğu gibi saklar, öğrenme aşaması yoktur ("tembel öğrenme"). Bütün iş tahmin anında yapılır.

**Parametreler:**
- **`n_neighbors=5`:** k küçükse model gürültüye duyarlıdır (tek bir yanlış komşu kararı değiştirir). k büyükse sınırlar bulanıklaşır, küçük sınıflar yutulur.
- **Mesafe:** Öklid. Bu yüzden ölçekleme ve PCA burada **zorunlu** gibi.

**Özellikleri:**
- ✅ En basit ve en sezgisel yöntem. Parametresi az, eğitimi anında.
- ⚠️ Tahmin pahalıdır: her yeni pencere için bütün eğitim verisine mesafe hesaplanır.
- ⚠️ Yüksek boyutta zayıflar (boyutun laneti).
- ⚠️ **Sızıntıya en duyarlı model (teoride):** Test penceresinin "ikizi" eğitimdeyse k-NN onu doğrudan bulur ve doğru cevabı kopyalar. Adım 7'deki sızıntı deneyinde k-NN'i bu yüzden seçtik. Ölçünce gerçekten RF'den daha çok etkilendi (+3,2 puana karşı +1,7), ama fark beklediğimizden küçüktü (bkz. 6.4).

#### 9.4 MLP (Çok Katmanlı Algılayıcı – basit sinir ağı) – Adım 6

**Yapı:** 2050 giriş → 256 nöron → 128 nöron → çıkış (sınıf sayısı kadar).
- Her **nöron**, bir önceki katmandaki bütün değerlerin **ağırlıklı toplamını** alır, bir sabit (bias) ekler ve sonucu bir **aktivasyon fonksiyonundan** geçirir.
- **ReLU** (`max(0, x)`): Negatifi sıfırlar, pozitifi geçirir. Ağa doğrusal olmama kazandırır. ReLU olmasaydı katmanlar ne kadar çok olursa olsun ağ tek bir doğrusal işlem gibi davranırdı.
- **Çıkış:** Çok sınıflı problemde **softmax** her sınıf için toplamı 1 olan olasılıklar üretir. 2 sınıflı problemde tek bir sigmoid çıkış kullanılır.
- Toplam öğrenilen parametre (10 sınıf için): 2050·256 + 256 + 256·128 + 128 + 128·10 + 10 = **559.242**.

**Nasıl öğrenir?**
1. **İleri geçiş:** Girişten çıkışa hesaplama yapılır, tahmin olasılıkları bulunur.
2. **Kayıp (loss):** Doğru sınıfa verilen olasılık ne kadar düşükse ceza o kadar büyük olur (çapraz entropi / log-loss).
3. **Geri yayılım (backpropagation):** Zincir kuralıyla her ağırlığın kayba katkısı (gradyan) hesaplanır.
4. **Adam optimizasyonu:** Ağırlıklar gradyanın tersi yönünde küçük adımlarla güncellenir. Adam her ağırlık için adım büyüklüğünü geçmiş gradyanlara bakarak kendisi ayarlar, düz gradyan inişinden daha hızlı ve kararlıdır.

**Parametreler ve görevleri:**
- **`hidden_layer_sizes=(256, 128)`:** Ağın kapasitesi. Daha büyük ağ daha karmaşık ilişkiler öğrenebilir ama daha çok veri ister ve ezberleme riski artar. ~18 bin eğitim penceresi ve 2 çekirdekli makine için "küçük ağ" seçtik.
- **`learning_rate_init=1e-3`:** Adım büyüklüğü. Büyükse ağ salınır ve ıraksar, küçükse çok yavaş öğrenir.
- **`batch_size=256`:** Ağırlıklar her 256 pencerede bir güncellenir (mini-batch). Bütün veriyi beklemekten hızlıdır. Bir parça gürültü içerdiği için yerel tuzaklardan kaçmaya da yardım eder.
- **`alpha=1e-3` (L2 düzenlileştirme):** Büyük ağırlıklara ceza verir. Ağ tek tek binlere aşırı güvenemez, daha genel kurallar öğrenir.
- **`early_stopping` (erken durdurma):** Eğitim verisinin %10'u kenara ayrılır. Her turdan (epoch) sonra bu kısımdaki başarıya bakılır. 10 tur üst üste iyileşme olmazsa eğitim durur. Ağın ezberlemeye başladığı noktada durmasını sağlar. Projede 2 sınıflı problemde 13–18 turda, 10 sınıflı problemde 58–74 turda durdu: zor problem daha uzun öğrenmeye ihtiyaç duydu.

**Özellikleri:**
- ✅ Öznitelikler arası karmaşık, doğrusal olmayan ilişkileri kendisi öğrenir. PCA gibi bir ön seçime ihtiyaç duymadı.
- ✅ Tahmin hızlıdır: birkaç matris çarpımı.
- ⚠️ Eğitimi en yavaş model. Ayarlanacak parametre çok. Sonuç başlangıç ağırlıklarına biraz bağlı (`random_state` ile sabitledik).
- ⚠️ "Kara kutu": neden o kararı verdiğini RF kadar kolay söyleyemez.

## Kod: `adim6_mlp.py`

```python
# ADIM 6: Basit sinir ağı - MLP (Çok Katmanlı Algılayıcı)
#
# Adım 4 ve 5 ile BİREBİR aynı değerlendirme düzeni (sonuçlar karşılaştırılabilsin diye):
#   - aynı öznitelikler (ozellikler_tum.npz, log10 ölçeği)
#   - aynı 3 problem: drone var mı (2), drone modeli (4), uçuş modu (10)
#   - aynı segment bazlı 5 katlı çapraz doğrulama: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
#
# Ağ: 2050 giriş -> 256 nöron (ReLU) -> 128 nöron (ReLU) -> sınıf sayısı kadar çıkış (softmax)
#   - StandardScaler: sinir ağları ölçeklenmiş girişle çok daha hızlı ve kararlı öğrenir
#   - PCA YOK: ağ 2050 özniteliğin hangisinin önemli olduğunu kendisi öğrenebilir
#   - alpha=1e-3: L2 düzenlileştirme (ağırlıkları küçük tutar -> ezberlemeyi azaltır)
#   - early_stopping: eğitim verisinin %10'u doğrulama için ayrılır, 10 tur iyileşme olmazsa eğitim durur
# Ölçekleme her katta SADECE eğitim verisine fit edilir (Pipeline sayesinde) -> sızıntı yok.

import json
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# --- 1) Veriyi yükle (adım 4 ve 5 ile aynı) ---
d = np.load("ozellikler_tum.npz")
X = np.log10(d["X"].astype(np.float64) + 1e-12).astype(np.float32)
grup = d["grup"]
GOREVLER = {
    "Drone var mı (2 sınıf)": d["var_mi"],
    "Drone modeli (4 sınıf)": d["model"],
    "Uçuş modu (10 sınıf)":   d["mod"],
}
print("Tablo boyutu:", X.shape)

GIZLI_KATMANLAR = (256, 128)


def model_yap():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=GIZLI_KATMANLAR, activation="relu", solver="adam",
                      alpha=1e-3, batch_size=256, learning_rate_init=1e-3, max_iter=200,
                      early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                      random_state=0),
    )


def degerlendir(X, y, gruplar):
    bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    tahmin_tum = np.zeros_like(y)
    acc, f1, turlar = [], [], []
    for egitim, test in bolucu.split(X, y, gruplar):
        model = model_yap()
        model.fit(X[egitim], y[egitim])
        tahmin = model.predict(X[test])
        tahmin_tum[test] = tahmin
        acc.append(accuracy_score(y[test], tahmin))
        f1.append(f1_score(y[test], tahmin, average="macro"))
        turlar.append(model[-1].n_iter_)
    return float(np.mean(acc)), float(np.std(acc)), float(np.mean(f1)), tahmin_tum, turlar


# --- 2) Her problem ---
sonuc_json = {}
tahminler = {}
for g_isim, y in GOREVLER.items():
    t0 = time.time()
    acc, acc_std, f1, tahmin, turlar = degerlendir(X, y, grup)
    sure = time.time() - t0
    tahminler[g_isim] = tahmin
    sonuc_json[g_isim] = {"accuracy": acc, "accuracy_std": acc_std, "macro_f1": f1,
                          "sure_sn": sure, "egitim_turu_katlara_gore": [int(t) for t in turlar]}
    print(f"MLP {GIZLI_KATMANLAR} | {g_isim:24s} | accuracy: {acc*100:5.1f}% (±{acc_std*100:.1f}) "
          f"| macro F1: {f1*100:5.1f}% | {sure:.0f} sn | tur: {turlar}")

with open("adim6_sonuclar.json", "w", encoding="utf-8") as f:
    json.dump({f"MLP {GIZLI_KATMANLAR}": sonuc_json}, f, ensure_ascii=False, indent=2)

# --- 3) 10 sınıflı problemin karışıklık matrisi ---
siniflar = ["Yok", "Bb-bağlı", "Bb-asılı", "Bb-uçuş", "Bb-video",
            "AR-bağlı", "AR-asılı", "AR-uçuş", "AR-video", "Phantom"]
y10 = GOREVLER["Uçuş modu (10 sınıf)"]
cm = confusion_matrix(y10, tahminler["Uçuş modu (10 sınıf)"], normalize="true")
fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay(cm, display_labels=siniflar).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                          xticks_rotation=45, colorbar=False)
ax.set_title(f"MLP {GIZLI_KATMANLAR} - uçuş modu, segment bazlı (satır = gerçek sınıf)")
plt.tight_layout()
plt.savefig("adim6_karisiklik_mlp.png", dpi=120)
plt.close(fig)
print("Karışıklık matrisi kaydedildi: adim6_karisiklik_mlp.png")
```
