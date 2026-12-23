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