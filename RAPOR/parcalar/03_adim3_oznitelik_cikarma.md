# Adım 3 – Öznitelik çıkarma

**Dosyalar:** `adim3_oznitelik.py`, `ozellikler/`, `ozellikler_tum.npz`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

**Adım 3 – `adim3_oznitelik.py` → `ozellikler/`, `ozellikler_tum.npz`:** Tüm kayıtlar 100.000 örneklik pencerelere bölündü, her pencere için L (alçak bant) ve H (yüksek bant) Welch PSD'si (nperseg=2048 → 1025 bin) yan yana konarak **2050 öznitelik** elde edildi. Sonuç: **22.700 pencere × 2050 öznitelik**, 227 segment. Her pencerenin hangi segmentten geldiği (`grup`) de kaydedildi.
  - Sınıf başına pencere: Yok 4100, Bebop modları 4×2100, AR modları 2100/2100/2100/1800, Phantom 2100.

### 3. Ön işleme: sinyalden spektruma

#### 3.1 Önce sinyale bakmak (Adım 1)
`adim1_sinyali_gor.py` → `adim1_grafik.png`. Ham kayıt zaman ekseninde çizildi. Zaman ekseninde sinyal gürültüye benzer; drone olup olmadığını gözle ayırmak zordur. Bu yüzden bilgiyi **frekans ekseninde** aramaya karar verildi.

#### 3.2 Neden frekans? Neden Welch? (Adım 2)
`adim2_welch.py` → `adim2_welch.png`.

- **FFT (Hızlı Fourier Dönüşümü)** bir sinyali frekans bileşenlerine ayırır. Drone'ların haberleştiği kanallar spektrumda belirgin "tepeler" olarak görünür.
- Tek bir uzun FFT'nin sonucu çok **gürültülüdür** (her frekans noktası tek bir tahmin olduğu için oynaktır).
- **Welch yöntemi** bunu çözer: sinyali üst üste binen kısa parçalara böler, her parçaya pencere fonksiyonu uygulayıp FFT'sini alır, sonra bu spektrumların **ortalamasını** alır. Sonuç: **Güç Spektral Yoğunluğu (PSD)**, yani "hangi frekansta ne kadar güç var" bilgisinin pürüzsüz bir tahmini.
- Bedeli: frekans çözünürlüğü parça uzunluğuyla sınırlı. Burada `nperseg=2048` seçildi → **1025 frekans noktası (bin)**. Bu, ayrıntı ile gürültü arasında bir dengedir.

#### 3.3 Pencereleme ve öznitelik vektörü (Adım 3)
`adim3_oznitelik.py` → `ozellikler/` ve `ozellikler_tum.npz`.

1. Her segment **100.000 örneklik pencerelere** bölündü. Neden? Bir segmentin tamamını tek örnek saymak sadece 227 örnek verirdi; pencereleme sayesinde model eğitimi için 22.700 örnek elde edildi. Ayrıca gerçek bir tespit sisteminde karar kısa bir dinleme süresinde verilmelidir.
2. Her pencerenin L ve H kayıtları için ayrı ayrı Welch PSD'si alındı (1025 + 1025).
3. İkisi yan yana konarak pencere başına **2050 öznitelikli** bir vektör oluştu. Böylece bandın her iki yarısı aynı anda görülür.
4. Her pencerenin hangi segmentten geldiği (`grup`) ayrıca kaydedildi. Bu bilgi değerlendirme için kritiktir (Bölüm 4).

Sonuç tablosu: **22.700 satır × 2050 sütun**.

#### 3.4 log10 dönüşümü (tüm modellerde)
PSD değerleri çok geniş bir aralığa yayılır (güçlü bir taşıyıcı, gürültü tabanından binlerce kat büyük olabilir). **log10** alınınca bu değerler dB benzeri bir ölçeğe iner; zayıf ama ayırt edici bantlar da modelin "görebileceği" büyüklüğe gelir. Mühendislikte spektrumların dB ile çizilmesinin nedeni de budur.

#### 3.5 Modele özel ön işleme
| Adım | RF | SVM | k-NN | MLP | Neden? |
|---|---|---|---|---|---|
| log10 | ✔ | ✔ | ✔ | ✔ | Geniş dinamik aralığı sıkıştırmak |
| StandardScaler | – | ✔ | ✔ | ✔ | Her özniteliği ortalama 0, std 1 yapar. Mesafe ve gradyan tabanlı yöntemler ölçeğe duyarlıdır; ağaçlar değildir. |
| PCA (100 bileşen) | – | ✔ | ✔ | – | 2050 boyutu 100'e indirir: k-NN'deki "boyutun laneti"ni azaltmak ve SVM'i makul sürede çalıştırmak için |

Ölçekleme ve PCA, scikit-learn `Pipeline` içinde **her katta yalnızca eğitim verisine** uyduruldu (fit). Böylece test verisinin ortalaması/varyansı eğitime sızmadı.

## Yöntem anlatımı (yöntemler rehberinden)

### 2. Pencereleme (Adım 3)

**Ne yapar?** 10 milyonluk kaydı 100.000 örneklik ardışık dilimlere böler. Her kayıttan 100 pencere çıkar.

**Neden?**
- **Daha çok örnek:** 227 segment, makine öğrenmesi için çok az. 22.700 pencere ise yeterli.
- **Gerçekçilik:** Gerçek bir tespit sisteminde 0,25 sn bekleyemezsin, kısa bir dilimden karar vermen gerekir. 100.000 örnek, yukarıdaki varsayımla yaklaşık 2,5 ms ediyor.
- **Bedeli:** Aynı segmentten gelen pencereler birbirine çok benzer (aynı drone, aynı an, aynı ortam). Bu yüzden eğitim/test ayrımı **segment bazlı** yapılmak zorunda (bkz. Bölüm 6).

## Kod: `adim3_oznitelik.py`

```python
# ADIM 3: Tüm ham RF kayıtlarını öznitelik tablosuna çevir.
#
# Ne yapar?
#   - data/ klasörünü (alt klasörleri dahil) tarar, tüm <BUI><L/H>_<no>.csv dosyalarını bulur
#   - Her segment için L ve H dosyasını okur
#   - Her kaydı 100.000 örneklik pencerelere böler (10 milyon örnek -> 100 pencere)
#   - Her pencerenin Welch spektrumunu (PSD) çıkarır: L için 1025 + H için 1025 = 2050 öznitelik
#   - Her segmentin sonucunu ozellikler/ klasörüne küçük bir .npz dosyası olarak kaydeder
#   - En sonda hepsini tek bir dosyada birleştirir: ozellikler_tum.npz
#
# Yarıda kesersen sorun değil: tekrar çalıştırınca bitmiş segmentleri atlar, kaldığı yerden devam eder.

import os
import re
import time
import numpy as np
from scipy.signal import welch

VERI_KLASORU = "data"
CIKTI_KLASORU = "ozellikler"
PENCERE = 100_000          # bir penceredeki örnek sayısı
NPERSEG = 2048             # Welch parça uzunluğu -> 2048/2 + 1 = 1025 frekans bini

# BUI kodu -> etiketler
BUI_LISTESI = ["00000",                              # arka plan
               "10000", "10001", "10010", "10011",   # Bebop: 4 mod
               "10100", "10101", "10110", "10111",   # AR: 4 mod
               "11000"]                              # Phantom: 1 mod


def etiketler(bui):
    """BUI kodundan 3 etiketi üretir: (drone var mı, drone modeli, 10 sınıflı mod)."""
    var_mi = int(bui[0])                     # 0: drone yok, 1: drone var
    if bui == "00000":
        model = 0                            # Yok
    elif bui.startswith("100"):
        model = 1                            # Bebop
    elif bui.startswith("101"):
        model = 2                            # AR
    else:
        model = 3                            # Phantom
    mod = BUI_LISTESI.index(bui)             # 0..9
    return var_mi, model, mod


def csv_oku(yol):
    with open(yol) as f:
        metin = f.read().replace("\n", ",")
    return np.fromstring(metin, sep=",")


def pencere_psd(x):
    """Sinyali pencerelere böl, her pencerenin Welch PSD'sini döndür. Çıktı: (pencere sayısı, 1025)"""
    n_pencere = len(x) // PENCERE
    sonuc = []
    for i in range(n_pencere):
        parca = x[i * PENCERE:(i + 1) * PENCERE]
        _, psd = welch(parca, fs=1.0, nperseg=NPERSEG)   # welch her parçanın ortalamasını kendisi çıkarır
        sonuc.append(psd)
    return np.array(sonuc, dtype=np.float32)


# --- 1) Dosyaları bul ve segmentlere göre eşleştir ---
desen = re.compile(r"^(\d{5})([LH])_(\d+)\.csv$")
dosyalar = {}                                # (bui, segment_no) -> {"L": yol, "H": yol}
for kok, _, isimler in os.walk(VERI_KLASORU):
    for isim in isimler:
        m = desen.match(isim)
        if m:
            bui, bant, no = m.group(1), m.group(2), int(m.group(3))
            dosyalar.setdefault((bui, no), {}).setdefault(bant, os.path.join(kok, isim))

tam = {k: v for k, v in dosyalar.items() if "L" in v and "H" in v}
eksik = sorted(k for k in dosyalar if k not in tam)
print(f"Bulunan segment: {len(dosyalar)} | L ve H'si tam olan: {len(tam)}")
if eksik:
    print("L veya H dosyası eksik olduğu için atlanacak segmentler:", eksik)

# --- 2) Her segmenti işle ---
os.makedirs(CIKTI_KLASORU, exist_ok=True)
baslangic = time.time()
for sira, (bui, no) in enumerate(sorted(tam), start=1):
    cikti = os.path.join(CIKTI_KLASORU, f"{bui}_{no}.npz")
    if os.path.exists(cikti):
        continue                             # daha önce işlenmiş, atla

    psd_L = pencere_psd(csv_oku(tam[(bui, no)]["L"]))
    psd_H = pencere_psd(csv_oku(tam[(bui, no)]["H"]))
    n = min(len(psd_L), len(psd_H))
    X = np.hstack([psd_L[:n], psd_H[:n]])    # yan yana birleştir -> (pencere sayısı, 2050)

    var_mi, model, mod = etiketler(bui)
    np.savez(cikti, X=X, var_mi=var_mi, model=model, mod=mod, bui=bui, segment=no)

    gecen = time.time() - baslangic
    print(f"[{sira}/{len(tam)}] {bui}_{no}: {n} pencere | geçen süre {gecen/60:.1f} dk")

# --- 3) Hepsini tek bir tabloda birleştir ---
X_list, var_list, model_list, mod_list, grup_list = [], [], [], [], []
for (bui, no) in sorted(tam):
    d = np.load(os.path.join(CIKTI_KLASORU, f"{bui}_{no}.npz"))
    n = len(d["X"])
    X_list.append(d["X"])
    var_list += [int(d["var_mi"])] * n
    model_list += [int(d["model"])] * n
    mod_list += [int(d["mod"])] * n
    grup_list += [f"{bui}_{no}"] * n        # hangi segmentten geldiği (sızıntısız bölme için şart!)

X = np.vstack(X_list)
np.savez_compressed("ozellikler_tum.npz", X=X,
                    var_mi=np.array(var_list), model=np.array(model_list),
                    mod=np.array(mod_list), grup=np.array(grup_list))
print("\nBitti! Tablo boyutu:", X.shape, "-> ozellikler_tum.npz")
print("Sınıf başına pencere sayısı (10 sınıf):", np.bincount(mod_list, minlength=10))
```
