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
