# Adım 7 – Dört modelin karşılaştırılması

**Dosyalar:** `adim7_karsilastirma.py`, `adim7_sonuclar.json`, `adim7_karisiklik_4model.png`, `adim7_sinif_bazli_f1.png`, `adim7_sizinti_deneyi.png`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

#### Ne yapıldı ve neden?
Bu adımda amaç sadece "hangi model kazandı" sorusu değildi. Asıl soru **yöntemlerin nasıl davrandığı**ydı. Bunun için dört model (RF, SVM, k-NN, MLP) Adım 4–6'daki ayarların birebir aynısıyla, aynı segment bazlı 5 katlı bölmede yeniden çalıştırıldı. Üç ek bilgi toplandı:

1. **Eğitim ve tahmin süreleri:** Her yöntemin maliyetinin nerede olduğunu (eğitimde mi, tahminde mi) görmek için. Gerçek bir tespit cihazında tahmin süresi kritik.
2. **Sınıf bazlı F1:** Ortalama skor, hangi sınıfta neyin iyi gittiğini gizler. Sınıf bazında bakınca zorluğun modelden mi veriden mi geldiği anlaşılıyor.
3. **Sızıntı deneyi:** RF ve k-NN bir de pencereleri **rastgele** bölerek değerlendirildi. Segment bazlı bölmeyle arasındaki fark, aynı kayıttan gelen pencerelerin eğitim ve teste dağılmasının skoru ne kadar şişirdiğini gösteriyor. k-NN teoride buna en duyarlı model olduğu için, RF de Adım 4'te planlanıp tamamlanamayan bonus deney olduğu için seçildi. Süre nedeniyle SVM ve MLP'de yapılmadı.

Yan ürün: Adım 4'te RF sonuçları dosyaya kaydedilmiyordu. Bu adımda RF'nin üç problemdeki sonuçları da `adim7_sonuclar.json`'a yazıldı (Adım 4 ile aynı sayılar çıktı: %99,7 / %85,8 / %75,8).

Ayrıca projenin bütün yöntemleri `RAPOR\yontemler_rehberi.md` dosyasında baştan sona anlatıldı. Rehber pencereleme, Welch, log, çapraz doğrulama, metrikler, StandardScaler, PCA ve dört modelin her birinin nasıl çalıştığını, parametrelerinin ne işe yaradığını ve artılarını/eksilerini içeriyor.

#### Parametreler
Hiçbir model ayarı değiştirilmedi (Adım 4–6 ile aynı). Bölme: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`. Sızıntı deneyi için `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`. Süreler bulut makinesinde (2 çekirdek) ölçüldü, kendi bilgisayarında farklı olabilir; önemli olan modeller arası oran.

#### Sonuçlar – Uçuş modu (10 sınıf), segment bazlı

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

#### Yorum – yöntemler hakkında ne öğrendik?
- **Zorluk veriden geliyor, modelden değil.** Dört model de aynı sınıflarda iyi (Yok, AR-video, Bb-bağlı, Phantom), aynı sınıflarda zayıf (Bebop/AR'nin asılı-uçuş-bağlı modları). Model değiştirmek zor sınıfları ancak birkaç puan iyileştiriyor. Daha büyük bir sıçrama için muhtemelen öznitelik tarafında bir şey değişmeli (ör. daha uzun pencere, zaman içindeki değişim bilgisi).
- **PCA'nın bedeli:** Ölçeklenmiş verimizde ilk 10 PCA bileşeni varyansın %98,9'unu açıklıyor. PCA "en çok değişen" yönleri tutar, "sınıfları en iyi ayıran" yönleri değil. PCA kullanan SVM ve k-NN'in zor sınıflarda geride kalması (AR-bağlı'da SVM 0,44) bununla uyumlu. Ama bu bir yorum, ayrıca test edilmedi.
- **Maliyet nerede?** MLP bütün bedeli eğitimde ödüyor (en yavaş eğitim, en hızlı tahmin). SVM'nin tahmini en yavaş (MLP'den ~40 kat), çünkü her tahminde çok sayıda destek vektörüyle hesap yapıyor ve 45 ikili SVM'i oylatıyor. Gerçek zamanlı tespit için MLP ve RF daha uygun.
- **Sızıntı beklenenden küçük.** Bu veri setinde bir segmentin kendi pencereleri, aynı sınıfın diğer segmentlerine göre çok daha benzer değil. Olası neden: aynı moddaki segmentler zaten aynı uçuş kaydının ardışık parçaları. Bu, raporda yazılması gereken bir **kısıt**: gerçekten yeni bir uçuşta başarı biraz daha düşük olabilir, ama veri setinde uçuş/oturum bilgisi olmadığı için bunu test edemiyoruz. k-NN'in RF'den daha çok etkilenmesi teoriyle uyumlu.

#### Sıradaki adım
**Genel rapor – `RAPOR\genel_rapor.md`.** Ağırlık yöntemlerde olacak: problem, veri, ön işleme ve öznitelikler (Welch neden, nasıl), değerlendirme yöntemi (segment bazlı CV neden), dört modelin çalışma mantığı ve projedeki davranışı, karşılaştırma, kısıtlar (sızıntı/oturum, PCA, ayar araması yapılmaması) ve geliştirme önerileri.

### 6. Karşılaştırma (Adım 7) – `adim7_karsilastirma.py`

Hepsi aynı öznitelikler, aynı segment bazlı 5 katlı bölme. Değerler 5 katın ortalamasıdır.

#### 6.1 Üç problemde dört model (accuracy / macro F1)

| Problem | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Drone var mı (2) | %99,7 / %99,6 | **%99,9 / %99,9** | %99,8 / %99,7 | %99,5 / %99,1 |
| Drone modeli (4) | **%85,8** / %87,4 | %79,7 / %82,8 | %84,2 / %86,4 | %85,7 / **%87,7** |
| Uçuş modu (10) | %75,8 / %73,7 | %70,8 / %68,7 | %69,0 / %66,5 | **%77,7 / %75,6** |

#### 6.2 Uçuş modu (10 sınıf): skor ve maliyet

| Model | Accuracy (± std) | Macro F1 | Eğitim (sn/kat) | Tahmin (ms/pencere) |
|---|---|---|---|---|
| RF | %75,8 (±1,5) | %73,7 | 35,5 | 0,029 |
| SVM | %70,8 (±1,2) | %68,7 | 12,4 | 0,868 |
| k-NN | %69,0 (±1,5) | %66,5 | 2,8 | 0,088 |
| **MLP** | **%77,7 (±1,5)** | **%75,6** | 90,2 | **0,023** |

Süreler 2 çekirdekli bir bulut makinesinde ölçüldü; mutlak değerler bilgisayara göre değişir, modeller arası oran önemlidir.

#### 6.3 Sınıf bazlı F1 (10 sınıf)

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

#### 6.4 En iyi model
- **Drone var/yok:** Dört model de problemi pratikte çözüyor (%99,5–99,9). Hız ve sadelik açısından **RF** yeterli.
- **Drone modeli (4 sınıf):** **RF ve MLP başa baş** (fark katlar arası std içinde).
- **Uçuş modu (10 sınıf):** **MLP** en iyisi (%77,7 / %75,6), RF yaklaşık 2 puan geride.
- **Genel seçim: MLP.** En zor problemde en iyi, tahmin süresi en kısa. Eğitim maliyeti yüksek ama bu tek seferlik bir bedel. RF ise neredeyse aynı başarıyı çok daha az ayarla verdiği için güçlü ikinci seçenek.

## Yöntem anlatımı (yöntemler rehberinden)

### 10. Yöntemlerin karşılaştırmalı özellikleri

| Özellik | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Temel mantık | Çok ağacın oylaması | En geniş marjlı sınır | En yakın komşuların oylaması | Katmanlı ağırlıklı toplamlar + öğrenme |
| Ölçekleme gerekir mi? | Hayır | Evet (kritik) | Evet (kritik) | Evet |
| Bu projede PCA | Yok | 100 bileşen | 100 bileşen | Yok |
| Ana parametreler | Ağaç sayısı, max_features | C, γ, çekirdek | k, mesafe | Katman boyutu, öğrenme hızı, alpha |
| Eğitim maliyeti (teori) | Orta | Örnek sayısıyla hızla artar | Yok (veriyi saklar) | En yüksek |
| **Ölçülen eğitim süresi** (10 sınıf, kat başına, 2 çekirdek) | 35,5 sn | 12,4 sn | 2,8 sn (yalnızca ölçekleme + PCA) | 90,2 sn |
| **Ölçülen tahmin süresi** (pencere başına) | 0,029 ms | 0,868 ms | 0,088 ms | 0,023 ms |
| Yorumlanabilirlik | İyi (öznitelik önemi) | Düşük | Orta ("şu örneklere benziyor") | Düşük |
| Sızıntı deneyi (rastgele − segment bazlı, 10 sınıf) | +1,7 puan | ölçülmedi | +3,2 puan | ölçülmedi |

**Ölçümler teoriyle ne kadar uyuşuyor?**
- **MLP** eğitimde en yavaş, tahminde en hızlı model. Bütün maliyeti eğitimde ödüyor, sonrasında birkaç matris çarpımıyla karar veriyor. Gerçek zamanlı bir tespit cihazı için bu iyi bir özellik.
- **SVM** tahminde açık ara en yavaş model (MLP'den yaklaşık 40 kat). Her tahminde çok sayıda destek vektörüyle çekirdek hesabı yapıyor ve 45 ikili SVM'i oylatıyor.
- **k-NN** teoride tahminde pahalı, ama burada 100 boyuta indirilmiş ~18 bin eğitim penceresi küçük bir veri. Bu yüzden SVM'den hızlı çıktı. Eğitim verisi büyüdükçe bu süre doğrusal olarak artar.
- **RF** her iki tarafta da dengeli.

### 11. Bu projede yöntemler ne gösterdi? (Adım 4–7 özeti)

- **Hangi bilgi spektrumda ne kadar kolay saklı?** Drone var/yok sorusunu dört model de ~%99,5+ ile çözdü: drone haberleşmesi spektrumda çok belirgin bir iz bırakıyor. Modelin kimliği ~%80–86'da kaldı, uçuş modu ~%69–78'de. Mod bilgisi spektrumda ince bir fark.
- **Sınıf bazlı bakış (adim7_sinif_bazli_f1.png):** Bütün modellerde kolay sınıflar aynı: Yok (~1,00), AR-video (0,91–0,98), Bb-bağlı ve Phantom (~0,85–0,89). Zorluk Bebop ve AR'nin **asılı/uçuş/bağlı** modlarında (F1 ~0,44–0,69). Yani zorluk modelden değil **veriden** geliyor: bu modlarda drone'un yaydığı sinyal birbirine çok benziyor. Video modunun kolay olması da mantıklı, çünkü video yayını belirgin bir ek veri trafiği demek.
- **PCA'nın etkisi:** PCA kullanan SVM ve k-NN, zor sınıflarda (özellikle AR-bağlı: 0,44 ve 0,53) PCA kullanmayan RF ve MLP'nin (0,64 ve 0,60) gerisinde kaldı. Bölüm 8.2'deki yorumla uyumlu: modları ayıran ince detay, varyansı küçük yönlerde kalıyor olabilir.
- **MLP neden 10 sınıfta öne geçti?** 2050 binin hepsini görüp bantlar arası ilişkileri kendisi öğreniyor. RF de 2050 bini görüyor, ama her düğümde tek bir binin eşiğine bakıyor. MLP en büyük farkı Bb-video (0,67 vs ~0,58) ve AR-asılı (0,66 vs ≤0,56) sınıflarında açtı.

## Kod: `adim7_karsilastirma.py`

```python
# ADIM 7: Dört modelin aynı koşullarda karşılaştırılması ve "yöntem" deneyleri
#
# Bu adımın amacı sadece "hangisi kazandı" değil, yöntemlerin NASIL davrandığını görmek:
#   (a) Aynı bölme ile 4 model (RF, SVM, k-NN, MLP) -> 10 sınıflı uçuş modu problemi
#       - her katta eğitim süresi ve tahmin süresi ölçülür (yöntemlerin maliyet farkı)
#       - sınıf bazlı F1 hesaplanır (hangi yöntem hangi sınıfta iyi/kötü)
#       - 4 karışıklık matrisi yan yana çizilir
#   (b) RF'nin 3 problem için sonuçları JSON'a yazılır (adım 4 sayıları dosyada dursun diye)
#   (c) Sızıntı deneyi: RF ve k-NN'i bir de pencereleri RASTGELE bölerek değerlendiririz.
#       Aynı kayıttan (segmentten) gelen komşu pencereler birbirine çok benzer; rastgele bölmede
#       bunlar hem eğitimde hem testte olur ve model "ezberden" yüksek skor alır. Segment bazlı
#       bölme ile arasındaki fark = sızıntının ne kadar yanıltıcı olabileceği.
#
# Bütün ayarlar adım 4, 5, 6 ile birebir aynı (random_state=0, 5 kat, aynı ön işleme).

import json
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# --- 1) Veri (adım 4-6 ile aynı) ---
d = np.load("ozellikler_tum.npz")
X = np.log10(d["X"].astype(np.float64) + 1e-12).astype(np.float32)
grup = d["grup"]
GOREVLER = {
    "Drone var mı (2 sınıf)": d["var_mi"],
    "Drone modeli (4 sınıf)": d["model"],
    "Uçuş modu (10 sınıf)":   d["mod"],
}
y10 = d["mod"]
siniflar = ["Yok", "Bb-bağlı", "Bb-asılı", "Bb-uçuş", "Bb-video",
            "AR-bağlı", "AR-asılı", "AR-uçuş", "AR-video", "Phantom"]

# --- 2) Modeller (adım 4, 5, 6'daki ayarların aynısı) ---
MODELLER = {
    "RF": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0),
    "SVM": lambda: make_pipeline(StandardScaler(), PCA(n_components=100, random_state=0),
                                 SVC(kernel="rbf", C=10, gamma="scale")),
    "k-NN": lambda: make_pipeline(StandardScaler(), PCA(n_components=100, random_state=0),
                                  KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
    "MLP": lambda: make_pipeline(StandardScaler(),
                                 MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
                                               alpha=1e-3, batch_size=256, learning_rate_init=1e-3, max_iter=200,
                                               early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                                               random_state=0)),
}


def degerlendir(model_yap, X, y, bolucu, gruplar=None):
    """5 katlı CV. Katların dışındaki (out-of-fold) tahminleri, skorları ve süreleri döndürür."""
    tahmin_tum = np.zeros_like(y)
    acc, f1, t_fit, t_pred = [], [], [], []
    for egitim, test in bolucu.split(X, y, gruplar):
        model = model_yap()
        t0 = time.time(); model.fit(X[egitim], y[egitim]); t_fit.append(time.time() - t0)
        t0 = time.time(); tahmin = model.predict(X[test]); t_pred.append(time.time() - t0)
        tahmin_tum[test] = tahmin
        acc.append(accuracy_score(y[test], tahmin))
        f1.append(f1_score(y[test], tahmin, average="macro"))
    return {"accuracy": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
            "macro_f1": float(np.mean(f1)),
            "egitim_suresi_sn_kat_ort": float(np.mean(t_fit)),
            "tahmin_suresi_ms_pencere_basi": float(np.sum(t_pred) / len(y) * 1000)}, tahmin_tum


grup_bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
rastgele_bolucu = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
sonuc = {"segment_bazli_10_sinif": {}, "rf_tum_gorevler": {}, "sizinti_deneyi_10_sinif": {}, "sinif_bazli_f1": {}}
tahminler = {}

# (a) 4 model, 10 sınıf, segment bazlı
for isim, yap in MODELLER.items():
    s, tahmin = degerlendir(yap, X, y10, grup_bolucu, grup)
    tahminler[isim] = tahmin
    sonuc["segment_bazli_10_sinif"][isim] = s
    sonuc["sinif_bazli_f1"][isim] = dict(zip(siniflar, map(float, f1_score(y10, tahmin, average=None))))
    print(f"[segment] {isim:5s} | acc {s['accuracy']*100:5.1f}% | F1 {s['macro_f1']*100:5.1f}% "
          f"| eğitim {s['egitim_suresi_sn_kat_ort']:.1f} sn/kat | tahmin {s['tahmin_suresi_ms_pencere_basi']:.3f} ms/pencere")

# (b) RF: 2 ve 4 sınıflı problemler (10 sınıflı zaten yukarıda)
sonuc["rf_tum_gorevler"]["Uçuş modu (10 sınıf)"] = sonuc["segment_bazli_10_sinif"]["RF"]
for g_isim in ["Drone var mı (2 sınıf)", "Drone modeli (4 sınıf)"]:
    s, _ = degerlendir(MODELLER["RF"], X, GOREVLER[g_isim], grup_bolucu, grup)
    sonuc["rf_tum_gorevler"][g_isim] = s
    print(f"[RF] {g_isim} | acc {s['accuracy']*100:5.1f}% | F1 {s['macro_f1']*100:5.1f}%")

# (c) Sızıntı deneyi: RF ve k-NN, pencereleri rastgele bölerek
for isim in ["RF", "k-NN"]:
    s, _ = degerlendir(MODELLER[isim], X, y10, rastgele_bolucu)
    sonuc["sizinti_deneyi_10_sinif"][isim] = {"rastgele_bolme": s,
                                             "segment_bazli": sonuc["segment_bazli_10_sinif"][isim]}
    print(f"[rastgele - SIZINTILI] {isim:5s} | acc {s['accuracy']*100:5.1f}% | F1 {s['macro_f1']*100:5.1f}%")

with open("adim7_sonuclar.json", "w", encoding="utf-8") as f:
    json.dump(sonuc, f, ensure_ascii=False, indent=2)

# --- 3) Grafikler ---
# 3a) 4 karışıklık matrisi yan yana
fig, eksenler = plt.subplots(2, 2, figsize=(15, 13))
for ax, isim in zip(eksenler.ravel(), MODELLER):
    cm = confusion_matrix(y10, tahminler[isim], normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=siniflar).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                              xticks_rotation=45, colorbar=False)
    s = sonuc["segment_bazli_10_sinif"][isim]
    ax.set_title(f"{isim}  (acc %{s['accuracy']*100:.1f}, macro F1 %{s['macro_f1']*100:.1f})")
fig.suptitle("Uçuş modu (10 sınıf) - segment bazlı 5 katlı CV, satır = gerçek sınıf", fontsize=14)
plt.tight_layout()
plt.savefig("adim7_karisiklik_4model.png", dpi=110)
plt.close(fig)

# 3b) Sınıf bazlı F1 (hangi yöntem hangi sınıfta iyi?)
fig, ax = plt.subplots(figsize=(13, 5))
genislik = 0.2
x_ekseni = np.arange(len(siniflar))
for i, isim in enumerate(MODELLER):
    ax.bar(x_ekseni + (i - 1.5) * genislik, list(sonuc["sinif_bazli_f1"][isim].values()), genislik, label=isim)
ax.set_xticks(x_ekseni)
ax.set_xticklabels(siniflar, rotation=30)
ax.set_ylabel("F1")
ax.set_ylim(0, 1.05)
ax.set_title("Sınıf bazlı F1 - uçuş modu (10 sınıf), segment bazlı CV")
ax.legend(ncol=4)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("adim7_sinif_bazli_f1.png", dpi=120)
plt.close(fig)

# 3c) Sızıntı deneyi: rastgele bölme vs segment bazlı bölme
fig, ax = plt.subplots(figsize=(7, 5))
isimler = list(sonuc["sizinti_deneyi_10_sinif"])
seg = [sonuc["sizinti_deneyi_10_sinif"][m]["segment_bazli"]["accuracy"] for m in isimler]
rst = [sonuc["sizinti_deneyi_10_sinif"][m]["rastgele_bolme"]["accuracy"] for m in isimler]
xe = np.arange(len(isimler))
ax.bar(xe - 0.2, rst, 0.4, label="Rastgele pencere bölme (sızıntılı)", color="#d98c3f")
ax.bar(xe + 0.2, seg, 0.4, label="Segment bazlı bölme (dürüst)", color="#3f7fbf")
for i in range(len(isimler)):
    ax.text(xe[i] - 0.2, rst[i] + 0.01, f"%{rst[i]*100:.1f}", ha="center")
    ax.text(xe[i] + 0.2, seg[i] + 0.01, f"%{seg[i]*100:.1f}", ha="center")
ax.set_xticks(xe)
ax.set_xticklabels(isimler)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Accuracy")
ax.set_title("Bölme yöntemi sonucu nasıl değiştiriyor? (10 sınıf)")
ax.legend(loc="lower center")
plt.tight_layout()
plt.savefig("adim7_sizinti_deneyi.png", dpi=120)
plt.close(fig)
print("Bitti: adim7_sonuclar.json, adim7_karisiklik_4model.png, adim7_sinif_bazli_f1.png, adim7_sizinti_deneyi.png")
```
