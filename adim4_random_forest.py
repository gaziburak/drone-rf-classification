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
