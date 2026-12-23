# ADIM 8a: Grafikler için modelleri adım 7 ile BİREBİR aynı ayarlarla yeniden çalıştırır
# ve katlar dışı (out-of-fold) tahminleri küçük bir dosyaya kaydeder: adim8_tahminler.npz
#
# Neden? Adım 7 karışıklık matrislerini çizmişti ama tahminleri kaydetmemişti. README için
# yeni (İngilizce, daha detaylı) grafikler çizebilmek için tahminlere tekrar ihtiyaç var.
# Ayarlar adım 4-7 ile aynı: aynı öznitelikler, log10, StratifiedGroupKFold(5, shuffle, random_state=0).
#
# Ek olarak:
#   - MLP'nin her kattaki eğitim kaybı ve doğrulama skoru eğrileri (öğrenme eğrisi grafiği için)
#   - Tüm veriyle eğitilmiş bir RF'nin öznitelik önemleri (hangi frekanslar önemli grafiği için)

import sys
import time
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

d = np.load("ozellikler_tum.npz")
X = np.log10(d["X"].astype(np.float64) + 1e-12).astype(np.float32)
grup = d["grup"]
GOREVLER = {"10": d["mod"], "4": d["model"]}

MODELLER = {
    "RF": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0),
    "SVM": lambda: make_pipeline(StandardScaler(), PCA(n_components=100, random_state=0),
                                 SVC(kernel="rbf", C=10, gamma="scale")),
    "kNN": lambda: make_pipeline(StandardScaler(), PCA(n_components=100, random_state=0),
                                 KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
    "MLP": lambda: make_pipeline(StandardScaler(),
                                 MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
                                               alpha=1e-3, batch_size=256, learning_rate_init=1e-3, max_iter=200,
                                               early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                                               random_state=0)),
}

bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
kayit = {}
gorevler = sys.argv[1:] or ["10", "4"]
for g in gorevler:
    y = GOREVLER[g]
    for isim, yap in MODELLER.items():
        t0 = time.time()
        tahmin = np.zeros_like(y)
        acc, f1 = [], []
        for k, (egitim, test) in enumerate(bolucu.split(X, y, grup)):
            model = yap()
            model.fit(X[egitim], y[egitim])
            tahmin[test] = model.predict(X[test])
            acc.append(accuracy_score(y[test], tahmin[test]))
            f1.append(f1_score(y[test], tahmin[test], average="macro"))
            if isim == "MLP" and g == "10":
                kayit[f"mlp_kayip_kat{k}"] = np.array(model[-1].loss_curve_)
                kayit[f"mlp_dogrulama_kat{k}"] = np.array(model[-1].validation_scores_)
        kayit[f"tahmin_{g}_{isim}"] = tahmin
        kayit[f"kat_acc_{g}_{isim}"] = np.array(acc)
        print(f"[{g} sınıf] {isim:4s} | acc {np.mean(acc)*100:5.2f}% | F1 {np.mean(f1)*100:5.2f}% "
              f"| {time.time()-t0:.0f} sn", flush=True)
        np.savez_compressed(f"adim8_tahminler_{'_'.join(gorevler)}.npz", **kayit)

if "10" in gorevler:
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0).fit(X, GOREVLER["10"])
    kayit["rf_onem_10"] = rf.feature_importances_
    np.savez_compressed(f"adim8_tahminler_{'_'.join(gorevler)}.npz", **kayit)
    print(f"RF öznitelik önemleri kaydedildi | {time.time()-t0:.0f} sn", flush=True)
print("Bitti.")
