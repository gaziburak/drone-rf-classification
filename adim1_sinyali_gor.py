# ADIM 1: Bir DroneRF kaydını aç, zaman sinyalini ve spektrumunu çiz.
import numpy as np                 # sayılarla/dizilerle çalışma kütüphanesi
import matplotlib.pyplot as plt    # grafik çizme kütüphanesi

DOSYA = "data/00000H_0.csv"        # okunacak kayıt (arka plan - drone yok, üst bant H, segment 0)


def csv_oku(yol):
    """CSV'deki tüm sayıları tek boyutlu bir diziye çevirir."""
    with open(yol) as f:
        metin = f.read().replace("\n", ",")
    return np.fromstring(metin, sep=",")


x = csv_oku(DOSYA)

# 1) Sinyal hakkında temel bilgiler
print("Örnek sayısı      :", len(x))
print("En küçük / büyük  :", x.min(), "/", x.max())
print("Ortalama          :", x.mean())
print("İlk 10 örnek      :", x[:10])

# 2) Zaman domeni: ilk 2000 örnek
plt.figure(figsize=(12, 7))
plt.subplot(2, 1, 1)
plt.plot(x[:2000])
plt.title("Zaman domeni (ilk 2000 örnek) - " + DOSYA)
plt.xlabel("Örnek no")
plt.ylabel("Genlik")

# 3) Frekans domeni: ilk 100.000 örneğin FFT'si
parca = x[:100_000]
parca = parca - parca.mean()               # DC bileşeni at
spektrum = np.abs(np.fft.rfft(parca))
plt.subplot(2, 1, 2)
plt.plot(spektrum)
plt.title("Frekans domeni (FFT genliği)")
plt.xlabel("Frekans bini")
plt.ylabel("|X(f)|")

plt.tight_layout()
plt.savefig("adim1_grafik.png", dpi=120)
plt.show()