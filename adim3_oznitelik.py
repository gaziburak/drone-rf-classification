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
