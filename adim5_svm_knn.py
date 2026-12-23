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
