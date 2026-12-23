# Adım 4 – Random Forest

**Dosyalar:** `adim4_random_forest.py`, `adim4_karisiklik_matrisi.png`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

**Adım 4 – `adim4_random_forest.py` → `adim4_karisiklik_matrisi.png`:** Random Forest (100 ağaç, random_state=0), öznitelikler log10 ölçeğinde. Değerlendirme: **StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)** – yani aynı segmentin pencereleri hem eğitimde hem testte olamaz (sızıntısız).
  - Sonuçlar (2026-12-03'te bulutta aynı kodla yeniden çalıştırılarak doğrulandı):

| Problem | Accuracy | Macro F1 |
|---|---|---|
| Drone var mı (2 sınıf) | %99,7 | %99,6 |
| Drone modeli (4 sınıf) | %85,8 | %87,4 |
| Uçuş modu (10 sınıf) | %75,8 | %73,7 |

  - Not: Adım 4'teki "rastgele bölme (sızıntılı)" bonus deneyi bu yeniden çalıştırmada süre nedeniyle tamamlanmadı; o sayı günlüğe yazılmadı.

### 4. Değerlendirme yöntemi: neden segment bazlı çapraz doğrulama?

**Çapraz doğrulama (cross-validation):** Veri 5 parçaya (kat) bölünür. Model 4 katla eğitilip kalan 1 katla test edilir; bu 5 kez tekrarlanır ve sonuçların ortalaması alınır. Tek bir eğitim/test ayrımına göre daha güvenilirdir, çünkü her örnek bir kez test edilir ve sonucun ne kadar oynadığı (std) da görülür.

**Asıl tuzak – veri sızıntısı:** Aynı segmentten gelen 100 pencere birbirine çok benzer (aynı drone, aynı an, aynı ortam). Pencereler rastgele bölünürse, bir segmentin bir penceresi eğitimde, "kardeşi" testte olur. Model o zaman sınıfı değil, o kaydın kendisini tanıyarak yüksek skor alabilir. Bu, gerçek kullanımda karşılaşılmayacak kadar iyimser bir sonuç verir.

**Çözüm:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`.
- *Group:* Aynı segmentin bütün pencereleri ya tamamen eğitimde ya tamamen testte.
- *Stratified:* Her katta sınıf oranları mümkün olduğunca korunur.
- *random_state=0:* Bütün modeller **birebir aynı bölmelerle** test edildi; karşılaştırma adil ve tekrarlanabilir. (Adım 7'de modeller yeniden çalıştırıldığında Adım 4–6 ile aynı sayılar çıktı.)

#### Metrikler
- **Accuracy (doğruluk):** Doğru tahmin edilen pencerelerin oranı.
- **F1 skoru:** Bir sınıf için *precision* (o sınıf dediklerimizin ne kadarı gerçekten o sınıf) ile *recall* (o sınıfın ne kadarını yakaladık) değerlerinin harmonik ortalaması.
- **Macro F1:** Her sınıfın F1'inin basit ortalaması. Kalabalık sınıf ("Yok") ortalamayı tek başına sürükleyemez, her sınıf eşit ağırlıktadır.
- **Karışıklık matrisi:** Satırlar gerçek sınıf, sütunlar tahmin. Köşegen dışındaki hücreler hangi sınıfın hangisiyle karıştığını gösterir.

## Yöntem anlatımı (yöntemler rehberinden)

### 4. Logaritmik ölçek (log10) (Adım 4'ten itibaren)

**Ne yapar?** Her güç değerinin log10'unu alır. Bu, dB ölçeğinin 1/10'u gibi düşünülebilir. Tablomuzda değerler log10 sonrası 0,04 ile 8,55 arasında, yani ham güçte yaklaşık **8 mertebe** fark var.

**Neden?**
- Ham güçte birkaç dev tepe her şeye hükmeder. Zayıf ama ayırt edici bantlar (ör. video yayınının küçük bir yan bandı) görünmez kalır.
- Log, çarpımsal farkları toplamsal farklara çevirir. "Bu bant ötekinden 100 kat güçlü" bilgisi, "2 birim yüksek" bilgisine dönüşür. Mesafe kullanan modeller (SVM, k-NN) ve sinir ağları bu ölçekte çok daha sağlıklı çalışır.
- `+1e-12`, log(0) hatasını önlemek için eklenen çok küçük bir sayı.
- Random Forest aslında logdan etkilenmez: ağaçlar yalnızca "değer eşikten büyük mü?" diye sorar, log da sıralamayı değiştirmez. Yine de bütün modellerde aynı girişi kullanmak için log her yerde uygulandı.

### 6. Değerlendirme yöntemi: segment bazlı çapraz doğrulama

#### 6.1 Eğitim / test ayrımı neden var?
Model, eğitimde gördüğü verilerde her zaman iyidir. Asıl soru, **hiç görmediği** veride ne kadar iyi olduğu. Bu yüzden verinin bir kısmı test için saklanır.

#### 6.2 k katlı çapraz doğrulama (k-fold CV)
Tek bir eğitim/test ayrımı şansa bağlı olabilir. Veriyi **5 parçaya (kat)** bölüyoruz. Her turda 4 katla eğitip kalan 1 katla test ediyoruz. 5 tur sonunda her pencere **tam bir kez** test edilmiş oluyor. Sonuç 5 turun ortalaması, "±" değeri de katlar arası standart sapma, yani sonucun ne kadar oynak olduğu.

#### 6.3 Stratified (katmanlı)
Her katta sınıf oranları yaklaşık aynı tutulur. Böylece bir katta Phantom'un hiç olmadığı ya da çok fazla olduğu bir durum oluşmaz.

#### 6.4 Group (grup bazlı): projenin en kritik kararı
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`, her pencerenin hangi segmentten geldiğine (`grup`) bakar. **Bir segmentin 100 penceresinin hepsi aynı kata düşer.**

**Neden?** Aynı segmentin pencereleri aynı anın, aynı drone'un, aynı ortamın kayıtları, dolayısıyla birbirine benzer. Rastgele bölseydik, segmentin bazı pencereleri eğitimde bazıları testte olurdu. Model test penceresinin "ikizini" eğitimde görmüş olur ve kısmen **ezberden** skor alırdı. Buna **veri sızıntısı (data leakage)** denir. Sızıntılı skor, modelin yeni bir kayıtta, yani gerçek hayatta ne yapacağını abartır.

**Projede ölçtüğümüz (Adım 7):** Rastgele bölme, 10 sınıflı problemde RF'yi %75,8'den %77,5'e (+1,7 puan), k-NN'i %69,0'dan %72,2'ye (+3,2 puan) çıkardı. Fark beklenenden **küçük**: bu veri setinde bir segmentin kendi pencereleri, aynı sınıfın diğer segmentlerinden çok daha fazla birbirine benzemiyor. Bunun olası nedeni şu: aynı moddaki segmentler zaten aynı uçuş kaydının ardışık parçaları. Yani segment bazlı bölme bile "aynı oturum" benzerliğini tamamen ortadan kaldırmıyor olabilir. Gerçekten yeni bir uçuşta başarı biraz daha düşük çıkabilir. Bu da bir kısıt: oturum/uçuş bilgisi veri setinde olmadığı için bunu test edemiyoruz. Yine de doğru yöntem segment bazlı bölme. Sızıntının küçük olduğunu ancak ölçünce öğrendik.

**`random_state=0`:** Katlara dağıtımdaki rastgeleliği sabitler. Bütün modeller **aynı katlarla, aynı test pencereleriyle** değerlendiriliyor. Karşılaştırma ancak böyle adil olur.

#### 6.5 Ön işleme de katın içinde öğrenilir (Pipeline)
Ölçekleme ve PCA da veriden bir şeyler "öğrenir" (ortalama, std, ana yönler). Bunlar bütün veride hesaplansaydı test verisinden bilgi sızardı. scikit-learn `Pipeline` sayesinde her katta **yalnızca eğitim kısmında** öğrenilip teste uygulanıyorlar.

### 7. Başarı ölçütleri

- **Accuracy (doğruluk):** Doğru tahmin / toplam tahmin. Anlaşılır bir ölçüt. Ama sınıflar dengesizse yanıltabilir: arka plan 4100 pencereyle en kalabalık sınıf, onu iyi bilen model accuracy'yi şişirebilir.
- **Precision (kesinlik):** "Phantom" dediklerimin ne kadarı gerçekten Phantom?
- **Recall (duyarlılık):** Gerçek Phantom'ların ne kadarını yakaladım?
- **F1:** Precision ile recall'un harmonik ortalaması. İkisinden biri düşükse F1 de düşük çıkar.
- **Macro F1:** Her sınıfın F1'i ayrı hesaplanır, sonra **sınıf büyüklüğüne bakmadan** ortalaması alınır. Küçük ve zor sınıflar da eşit söz hakkına sahip olur. Bu yüzden accuracy'nin yanında hep macro F1'e bakıyoruz.
- **Karışıklık matrisi (confusion matrix):** Satır gerçek sınıf, sütun tahmin edilen sınıf. Satır bazında normalize ettik, yani köşegen o sınıfın recall'u. Köşegen dışındaki hücreler **hangi sınıfın hangisiyle karıştırıldığını** gösterir. Tek bir sayının söyleyemediği hata yapısını gösterdiği için en öğretici çıktı bu.

## Kod: `adim4_random_forest.py`

```python
# ADIM 4: Öznitelik tablosuyla ilk gerçek model - Random Forest
#
# 3 problemi çözer:  (1) drone var mı? (2 sınıf)  (2) hangi model? (4 sınıf)  (3) hangi mod? (10 sınıf)
# Değerlendirme: segment bazlı 5 katlı çapraz doğrulama (StratifiedGroupKFold)
# Bonus deney: aynı modeli pencereleri RASTGELE bölerek de değerlendirir -> sızıntının etkisini görürüz.

import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# --- 1) Veriyi yükle ---
d = np.load("ozellikler_tum.npz")
X = d["X"]
grup = d["grup"]                                   # her pencerenin geldiği segment
GOREVLER = {
    "Drone var mı (2 sınıf)": d["var_mi"],
    "Drone modeli (4 sınıf)": d["model"],
    "Uçuş modu (10 sınıf)":   d["mod"],
}
print("Tablo boyutu:", X.shape)

# Güç değerleri çok geniş aralıkta (10^1 ile 10^4 arası gördük) -> logaritma al (dB benzeri ölçek).
# Böylece zayıf ama ayırt edici bantlar, dev tepelerin gölgesinde kalmaz.
X = np.log10(X + 1e-12)


def degerlendir(X, y, bolucu, gruplar=None):
    """Çapraz doğrulama yapar; ortalama accuracy, macro F1 ve tüm tahminleri döndürür."""
    tahmin_tum = np.zeros_like(y)
    acc, f1 = [], []
    for egitim, test in bolucu.split(X, y, gruplar):
        model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0)
        model.fit(X[egitim], y[egitim])
        tahmin = model.predict(X[test])
        tahmin_tum[test] = tahmin
        acc.append(accuracy_score(y[test], tahmin))
        f1.append(f1_score(y[test], tahmin, average="macro"))
    return np.mean(acc), np.mean(f1), tahmin_tum


# --- 2) Segment bazlı (sızıntısız) değerlendirme ---
grup_bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
sonuclar = {}
for isim, y in GOREVLER.items():
    t0 = time.time()
    acc, f1, tahmin = degerlendir(X, y, grup_bolucu, grup)
    sonuclar[isim] = tahmin
    print(f"{isim:24s} | accuracy: {acc*100:5.1f}% | macro F1: {f1*100:5.1f}% | {time.time()-t0:.0f} sn")

# --- 3) Bonus: pencereleri RASTGELE bölersek ne olur? (sadece 10 sınıflı problemde) ---
rastgele_bolucu = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
acc, f1, _ = degerlendir(X, GOREVLER["Uçuş modu (10 sınıf)"], rastgele_bolucu)
print(f"\n[Rastgele bölme - SIZINTILI] Uçuş modu | accuracy: {acc*100:5.1f}% | macro F1: {f1*100:5.1f}%")

# --- 4) 10 sınıflı problemin karışıklık matrisi ---
siniflar = ["Yok", "Bb-bağlı", "Bb-asılı", "Bb-uçuş", "Bb-video",
            "AR-bağlı", "AR-asılı", "AR-uçuş", "AR-video", "Phantom"]
y10 = GOREVLER["Uçuş modu (10 sınıf)"]
cm = confusion_matrix(y10, sonuclar["Uçuş modu (10 sınıf)"], normalize="true")  # satır başına oran
ConfusionMatrixDisplay(cm, display_labels=siniflar).plot(cmap="Blues", values_format=".2f",
                                                          xticks_rotation=45)
plt.title("Uçuş modu - segment bazlı değerlendirme (satır = gerçek sınıf)")
plt.tight_layout()
plt.savefig("adim4_karisiklik_matrisi.png", dpi=120)
plt.show()
```
