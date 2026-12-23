# Adım 5 – SVM ve k-NN

**Dosyalar:** `adim5_svm_knn.py`, `adim5_sonuclar.json`, `adim5_karisiklik_svm.png`, `adim5_karisiklik_knn.png`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

#### Ne yapıldı?
Random Forest'a ek olarak iki klasik model daha denendi:
- **SVM (Destek Vektör Makinesi):** Sınıfları birbirinden en geniş "boşlukla" ayıran sınırı arar. RBF çekirdeği sayesinde düz çizgi yerine eğri sınırlar çizebilir.
- **k-NN (k En Yakın Komşu):** Yeni bir pencereyi, eğitim verisindeki en yakın 5 pencereye bakıp çoğunluk oyuyla sınıflar. "Eğitim" aslında sadece veriyi ezberlemektir.

#### Neden?
RF ağaç tabanlı bir model; SVM ve k-NN ise tamamen farklı mantıkla (mesafe/geometri) çalışıyor. Hangi yaklaşımın RF spektrum özniteliklerine daha uygun olduğunu görmek ve sonraki MLP adımı için referans oluşturmak istedik.

#### Ön işleme (ikisinde de aynı, `Pipeline` içinde)
1. **log10** – Adım 4 ile aynı (güç değerleri çok geniş aralıkta).
2. **StandardScaler** – Her özniteliği ortalama 0, std 1 yapar. SVM ve k-NN mesafeye dayandığı için bu şart; RF'de gerek yoktu.
3. **PCA(100)** – 2050 özniteliği varyansı en çok taşıyan 100 bileşene indirir. Nedeni: k-NN yüksek boyutta kötüleşir ("boyutun laneti": her nokta herkese neredeyse eşit uzaklıkta olur) ve SVM 2 çekirdekli bulut makinesinde makul sürede çalışsın.
- Ölçekleme ve PCA her katta **sadece eğitim kısmına** fit edildi → test verisinden bilgi sızmaz.

#### Parametreler
- SVM: `kernel="rbf", C=10, gamma="scale"`
- k-NN: `n_neighbors=5`
- Değerlendirme: Adım 4 ile birebir aynı – `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`, aynı 3 problem.
- Hiperparametre araması yapılmadı (ilk deneme değerleri); alt örnekleme gerekmedi.

#### Sonuçlar (5 katın ortalaması, ± = katlar arası std)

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

#### Yorum
- **Drone var/yok** problemi üç model için de neredeyse çözülmüş durumda (%99,7+). Arka plan ile drone sinyali spektrumda çok net ayrışıyor.
- **Model ve mod** problemlerinde **Random Forest hâlâ en iyisi.** k-NN modelde RF'ye yakın (%84,2), SVM ise geride kaldı.
- Karışıklık matrislerine bakınca (10 sınıf):
  - "Yok", "AR-video" ve "Bb-bağlı" sınıfları kolay (%85–100).
  - Asıl zorluk **Bebop ve AR'nin bağlı/asılı/uçuş modları**. SVM özellikle Bebop modlarını AR'nin asılı/uçuş modlarıyla karıştırıyor (ör. Bb-video'nun %34'ü AR-asılı tahmin edilmiş, AR-bağlı'nın %35'i AR-uçuş). k-NN'nin hataları daha dağınık ama Bebop↔AR karışması daha az.
  - Bu, drone modelinin (4 sınıf) SVM'de neden düşük kaldığını da açıklıyor.
- Olası nedenler: PCA'nın 100 bileşene indirmesi bazı ince ayırt edici bantları atmış olabilir; ayrıca C/gamma ayarlanmadı. Yine de bu adımın amacı aynı koşullarda kıyas yapmaktı.

#### Sıradaki adım
**Adım 6 – Basit sinir ağı (MLP):** `adim6_mlp.py`. Aynı log10 + StandardScaler ön işleme, küçük bir ağ (ör. 2 gizli katman), aynı StratifiedGroupKFold bölmesi ve aynı 3 problem. Ardından Adım 7'de tüm modeller tek tabloda karşılaştırılacak.

## Yöntem anlatımı (yöntemler rehberinden)

### 8. Ön işleme yöntemleri (SVM, k-NN, MLP için)

#### 8.1 StandardScaler (standartlaştırma)
**Ne yapar?** Her özniteliği `(x − ortalama) / std` dönüşümüyle ortalaması 0, standart sapması 1 olan bir öznitelik haline getirir.

**Neden?** SVM ve k-NN noktalar arası **mesafeye** bakar. Bir bandın değerleri 0–8 aralığında, diğerininki 0–0,5 aralığında oynasa mesafeyi tek başına ilki belirler. Ölçekleme bütün bantlara eşit söz hakkı verir. Sinir ağları da ölçekli girişle daha hızlı ve kararlı öğrenir. **RF'de gerekmez**: ağaç eşikleri ölçekten bağımsızdır.

#### 8.2 PCA (Temel Bileşen Analizi)
**Ne yapar?** 2050 boyutlu veride **varyansın en büyük olduğu yönleri** bulur ve veriyi bu yönlere izdüşürür. Biz ilk 100 yönü (bileşeni) tuttuk, yani 2050 → 100.

**Nasıl çalışır?** Özniteliklerin kovaryans matrisinin özvektörleri hesaplanır. En büyük özdeğerlere sahip özvektörler en çok "yayılımın" olduğu yönlerdir.

**Neden kullandık (SVM ve k-NN'de)?**
- **Boyutun laneti:** Çok boyutlu uzayda bütün noktalar birbirine neredeyse eşit uzaklıkta olur. Bu, "en yakın komşu" kavramını anlamsızlaştırır. Boyutu düşürmek k-NN'e yardım eder.
- **Hız:** SVM ve k-NN mesafe hesaplarını 2050 yerine 100 boyutta yapar.
- Komşu frekans binleri birbirine çok benzediği için (çok yüksek korelasyon) özniteliklerin büyük kısmı tekrar eden bilgi taşıyor.

**Projede ne gördük?** Ölçeklenmiş verimizde **ilk 10 bileşen varyansın %98,9'unu**, ilk 100 bileşen %99,5'ini açıklıyor. Yani verideki değişimin neredeyse tamamı birkaç yönde, büyük ihtimalle toplam güç seviyesi gibi kaba farklarda. Bu da PCA'nın bir **sınırını** gösteriyor: PCA "en çok değişen" yönleri tutar, "sınıfları en iyi ayıran" yönleri değil. Modları ayıran ince spektral detaylar küçük varyanslı yönlerde kalmış olabilir. PCA kullanan SVM ve k-NN'in 10 sınıfta, PCA kullanmayan RF ve MLP'nin gerisinde kalmasının olası bir nedeni bu. (Bu bir yorum, ayrıca test edilmedi.)

## Kod: `adim5_svm_knn.py`

```python
# ADIM 5: Random Forest'tan sonraki iki klasik model - SVM ve k-NN
#
# Adım 4 ile BİREBİR aynı değerlendirme düzeni kullanılır (sonuçlar karşılaştırılabilsin diye):
#   - aynı öznitelikler (ozellikler_tum.npz, log10 ölçeği)
#   - aynı 3 problem: drone var mı (2), drone modeli (4), uçuş modu (10)
#   - aynı segment bazlı 5 katlı çapraz doğrulama: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
#
# RF'den farkı: SVM ve k-NN "mesafe" ile çalışır, o yüzden
#   1) StandardScaler: her özniteliği ortalaması 0, std'si 1 olacak şekilde ölçekler
#      (yoksa büyük sayılı bantlar mesafeye hükmeder)
#   2) PCA(100): 2050 özniteliği en çok bilgi taşıyan 100 bileşene indirir
#      (k-NN yüksek boyutta kötüleşir - "boyutun laneti"; SVM de çok hızlanır)
# Ölçekleme ve PCA her katta SADECE eğitim verisine fit edilir (Pipeline sayesinde) -> sızıntı yok.

import json
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# --- 1) Veriyi yükle (adım 4 ile aynı) ---
d = np.load("ozellikler_tum.npz")
X = np.log10(d["X"].astype(np.float64) + 1e-12)
grup = d["grup"]
GOREVLER = {
    "Drone var mı (2 sınıf)": d["var_mi"],
    "Drone modeli (4 sınıf)": d["model"],
    "Uçuş modu (10 sınıf)":   d["mod"],
}
print("Tablo boyutu:", X.shape)

PCA_BILESEN = 100
MODELLER = {
    "SVM (RBF, C=10)": lambda: make_pipeline(StandardScaler(), PCA(n_components=PCA_BILESEN, random_state=0),
                                             SVC(kernel="rbf", C=10, gamma="scale")),
    "k-NN (k=5)":      lambda: make_pipeline(StandardScaler(), PCA(n_components=PCA_BILESEN, random_state=0),
                                             KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
}


def degerlendir(model_yap, X, y, gruplar):
    bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    tahmin_tum = np.zeros_like(y)
    acc, f1 = [], []
    for egitim, test in bolucu.split(X, y, gruplar):
        model = model_yap()
        model.fit(X[egitim], y[egitim])
        tahmin = model.predict(X[test])
        tahmin_tum[test] = tahmin
        acc.append(accuracy_score(y[test], tahmin))
        f1.append(f1_score(y[test], tahmin, average="macro"))
    return float(np.mean(acc)), float(np.std(acc)), float(np.mean(f1)), tahmin_tum


# --- 2) Her model x her problem ---
sonuc_json = {}
tahminler = {}
for m_isim, m_yap in MODELLER.items():
    sonuc_json[m_isim] = {}
    for g_isim, y in GOREVLER.items():
        t0 = time.time()
        acc, acc_std, f1, tahmin = degerlendir(m_yap, X, y, grup)
        sure = time.time() - t0
        tahminler[(m_isim, g_isim)] = tahmin
        sonuc_json[m_isim][g_isim] = {"accuracy": acc, "accuracy_std": acc_std, "macro_f1": f1, "sure_sn": sure}
        print(f"{m_isim:16s} | {g_isim:24s} | accuracy: {acc*100:5.1f}% (±{acc_std*100:.1f}) "
              f"| macro F1: {f1*100:5.1f}% | {sure:.0f} sn")

with open("adim5_sonuclar.json", "w", encoding="utf-8") as f:
    json.dump(sonuc_json, f, ensure_ascii=False, indent=2)

# --- 3) 10 sınıflı problemin karışıklık matrisleri ---
siniflar = ["Yok", "Bb-bağlı", "Bb-asılı", "Bb-uçuş", "Bb-video",
            "AR-bağlı", "AR-asılı", "AR-uçuş", "AR-video", "Phantom"]
y10 = GOREVLER["Uçuş modu (10 sınıf)"]
for m_isim, dosya in [("SVM (RBF, C=10)", "adim5_karisiklik_svm.png"), ("k-NN (k=5)", "adim5_karisiklik_knn.png")]:
    cm = confusion_matrix(y10, tahminler[(m_isim, "Uçuş modu (10 sınıf)")], normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=siniflar).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                              xticks_rotation=45, colorbar=False)
    ax.set_title(f"{m_isim} - uçuş modu, segment bazlı (satır = gerçek sınıf)")
    plt.tight_layout()
    plt.savefig(dosya, dpi=120)
    plt.close(fig)
print("Karışıklık matrisleri kaydedildi.")
```
