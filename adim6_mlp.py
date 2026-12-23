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
