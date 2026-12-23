# Adım 2 – Welch ile güç spektrumu

**Dosyalar:** `adim2_welch.py`, `adim2_welch.png`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

**Adım 2 – `adim2_welch.py` → `adim2_welch.png`:** Welch yöntemiyle güç spektral yoğunluğu (PSD) çıkarıldı. *Welch:* sinyali üst üste binen parçalara bölüp her parçanın FFT'sini alır ve ortalar; tek FFT'ye göre çok daha az gürültülü bir spektrum verir.

## Yöntem anlatımı (yöntemler rehberinden)

### 3. Welch güç spektral yoğunluğu (PSD) (Adım 2–3)

**Ne yapar?** Bir pencerenin gücünün frekanslara nasıl dağıldığını tahmin eder.

**Nasıl çalışır?**
1. 100.000 örneklik pencere 2048 örneklik **parçalara** bölünür. Parçalar **%50 üst üste biner** (her biri 1024 örnek kayar), böylece 96 parça çıkar.
2. Her parçanın ortalaması çıkarılır (`detrend="constant"`, yani DC bileşen atılır). Ardından parça bir **Hann penceresiyle** çarpılır: bu, kenarları yumuşakça sıfıra indiren çan biçimli bir eğri.
3. Her parçanın **FFT**'si alınır ve genliğin karesi hesaplanır (periodogram).
4. 96 periodogramın **ortalaması** alınır. Sonuç 2048/2 + 1 = **1025 frekans bini**.

**Parçaların görevleri:**
- **Ortalama alma:** Tek bir FFT'nin spektrumu çok gürültülüdür (her bin rastgele oynar). 96 tanesinin ortalaması bu oynamayı kabaca √96 ≈ 10 kat azaltır. Welch'in asıl kazancı bu: **daha düzgün, daha güvenilir spektrum.**
- **Hann penceresi:** Parçayı keskin biçimde kesmek, spektrumda olmayan frekansların "sızmasına" yol açar (spektral sızıntı). Hann bunu azaltır.
- **%50 örtüşme:** Hann kenarları bastırdığı için kenardaki bilgi kaybolur. Örtüşme o bilgiyi bir sonraki parçada geri kazandırır.
- **`nperseg=2048` (frekans çözünürlüğü ↔ gürültü dengesi):** Parça büyüdükçe frekans çözünürlüğü incelir ama ortalanacak parça sayısı azalır, spektrum gürültülenir. 2048 ile çözünürlük, 40 MHz varsayımıyla 40 MHz / 2048 ≈ 19,5 kHz. Wi-Fi kanal yapısını görmeye yeterli, 96 parçalık ortalama için de yeterince kısa.

**Neden ham sinyal yerine PSD?** RF sinyalinin fazı ve anlık değeri her an değişir. Oysa "hangi bantta ne kadar güç var" bilgisi drone ve moda göre **tutarlı** bir imza bırakır. PSD, modelin işini bu imzaya indirger.

**L + H birleştirme:** Her pencerenin L ve H spektrumları yan yana konarak 2050 sayılık tek bir öznitelik vektörü oluşur. Böylece model bütün 2,4 GHz bandını birlikte görür.

## Kod: `adim2_welch.py`

```python
# ADIM 2: Drone olan ve olmayan kaydın spektrumunu Welch yöntemiyle karşılaştır.
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch     # Welch PSD fonksiyonu

DOSYALAR = {
    "Arka plan (drone yok)": "data/00000H_0.csv",
    "Phantom":               "data/11000H_0.csv",
}


def csv_oku(yol):
    with open(yol) as f:
        metin = f.read().replace("\n", ",")
    return np.fromstring(metin, sep=",")


plt.figure(figsize=(12, 5))

for isim, yol in DOSYALAR.items():          # sözlükteki her kayıt için döngü
    print(isim, "okunuyor...")
    x = csv_oku(yol)
    x = x[1000:]                             # baştaki geçici bölgeyi at
    x = x - x.mean()                         # DC bileşeni at

    # Welch: sinyali 2048'lik parçalara böl, her parçanın FFT'sini al, ortalamasını hesapla.
    # fs=1 -> frekans ekseni "örnekleme frekansının kesri" olarak 0 ile 0.5 arası çıkar.
    f, psd = welch(x, fs=1.0, nperseg=2048)

    plt.semilogy(f, psd, label=isim)         # y ekseni logaritmik

plt.title("Güç spektral yoğunluğu (Welch) - H bandı")
plt.xlabel("Frekans (örnekleme frekansının kesri)")
plt.ylabel("Güç (log ölçek)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("adim2_welch.png", dpi=120)
plt.show()
```
