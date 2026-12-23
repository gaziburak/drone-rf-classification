# STEP 8b: Detailed, English figures for the README  ->  figures/*.png
#
# Inputs (all produced by earlier steps):
#   ozellikler_tum.npz        features (adim3)
#   adim5/6/7_sonuclar.json   results (adim5-7)
#   adim8_tahminler_10.npz    out-of-fold predictions, 10-class (adim8_tahminleri_kaydet.py 10)
#   adim8_tahminler_4.npz     out-of-fold predictions, 4-class  (adim8_tahminleri_kaydet.py 4)
#   data/**/00000H_0.csv, 10111H_0.csv, 11000H_0.csv   (optional, only for the raw-signal figure)
#
# Every number in the figures comes from these files; nothing is typed in by hand.

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import spectrogram, find_peaks
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ---------- style ----------
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
MODEL_COLORS = {"Random Forest": "#257de0", "SVM": "#f47230", "k-NN": "#00b894", "MLP": "#6a4ce2"}
DRONE_COLORS = {"Background": "#8c8c8c", "Bebop": "#257de0", "AR": "#f47230", "Phantom": "#00b894"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 150,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print("saved", name)


def note(fig, text):
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=8.5, color=INK2)


CLASSES_10 = ["Background", "Bebop · on", "Bebop · hover", "Bebop · fly", "Bebop · video",
              "AR · on", "AR · hover", "AR · fly", "AR · video", "Phantom · on"]
CLASSES_4 = ["Background", "Bebop", "AR", "Phantom"]
MODELS = ["Random Forest", "SVM", "k-NN", "MLP"]
KEY = {"Random Forest": "RF", "SVM": "SVM", "k-NN": "kNN", "MLP": "MLP"}
J7KEY = {"Random Forest": "RF", "SVM": "SVM", "k-NN": "k-NN", "MLP": "MLP"}
TASKS = [("Drone var mı (2 sınıf)", "Drone present?\n(2 classes)"),
         ("Drone modeli (4 sınıf)", "Drone model\n(4 classes)"),
         ("Uçuş modu (10 sınıf)", "Model + flight mode\n(10 classes)")]

# ---------- data ----------
d = np.load("ozellikler_tum.npz")
X = np.log10(d["X"].astype(np.float64) + 1e-12).astype(np.float32)
y10, y4, grup = d["mod"], d["model"], d["grup"]
j5 = json.load(open("adim5_sonuclar.json", encoding="utf-8"))
j6 = json.load(open("adim6_sonuclar.json", encoding="utf-8"))
j7 = json.load(open("adim7_sonuclar.json", encoding="utf-8"))
p10 = np.load("adim8_tahminler_10.npz")
p4 = np.load("adim8_tahminler_4.npz") if os.path.exists("adim8_tahminler_4.npz") else None


def score(model, task, metric):
    if model == "Random Forest":
        return j7["rf_tum_gorevler"][task][metric]
    if model == "MLP":
        return j6["MLP (256, 128)"][task][metric]
    k = "SVM (RBF, C=10)" if model == "SVM" else "k-NN (k=5)"
    return j5[k][task][metric]


# =====================================================================
# 01 - pipeline diagram
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 5.0))
ax.set_axis_off(); ax.set_xlim(0, 11); ax.set_ylim(0, 5.0)
steps = [("1  Raw RF recording", "2.4 GHz band, two receivers\nL (lower) + H (upper)\n227 segments"),
         ("2  Windowing", "100 000 samples / window\n100 windows per segment\n22 700 windows"),
         ("3  Welch PSD", "nperseg = 2048\n1 025 bins per band\nL ‖ H → 2 050 features"),
         ("4  Pre-processing", "log10 of power\nStandardScaler*\nPCA(100)**"),
         ("5  Classifiers", "Random Forest · SVM\nk-NN · MLP"),
         ("6  Evaluation", "StratifiedGroupKFold\n5 folds, grouped by segment\naccuracy · macro-F1")]
w, h, gx = 3.2, 1.75, 0.5
pos = [(0.15 + c * (w + gx), 2.85) for c in range(3)] + [(0.15 + c * (w + gx), 0.6) for c in range(3)]
for i, ((title, body), (x0, y0)) in enumerate(zip(steps, pos)):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#f4f8fe", ec="#b6d5f8", lw=1.3))
    ax.text(x0 + w / 2, y0 + h - 0.32, title, ha="center", va="center", fontsize=13, weight="bold", color=INK)
    ax.text(x0 + w / 2, y0 + 0.68, body, ha="center", va="center", fontsize=11, color=INK2, linespacing=1.45)
arrow = dict(arrowstyle="-|>", color="#338ced", lw=1.8)
for i in [0, 1, 3, 4]:
    (x0, y0) = pos[i]
    ax.annotate("", xy=(x0 + w + gx - 0.05, y0 + h / 2), xytext=(x0 + w + 0.05, y0 + h / 2), arrowprops=arrow)
xa, xb, ym = pos[2][0] + w / 2, pos[3][0] + w / 2, (pos[2][1] + pos[3][1] + h) / 2
ax.plot([xa, xa, xb], [pos[2][1] - 0.05, ym, ym], color="#338ced", lw=1.8, solid_capstyle="round")
ax.annotate("", xy=(xb, pos[3][1] + h + 0.04), xytext=(xb, ym), arrowprops=arrow)
ax.text(0.15, 0.2, "*  SVM, k-NN, MLP      **  SVM, k-NN only      Scaler and PCA are fitted on the training folds only.",
        fontsize=10, color=INK2)
save(fig, "01_pipeline.png")

# =====================================================================
# 02 - raw signal: time domain + spectrogram (needs raw CSVs)
# =====================================================================
def find(name):
    for root, _, files in os.walk("data"):
        if name in files:
            return os.path.join(root, name)
    return None


def read_csv(path):
    with open(path) as f:
        return np.array(f.read().replace("\n", ",").strip(",").split(","), dtype=np.float32)


raw = [("Background (no drone)", "00000H_0.csv"), ("AR drone · video recording", "10111H_0.csv"),
       ("Phantom drone · on & connected", "11000H_0.csv")]
paths = [find(f) for _, f in raw]
if all(paths):
    N = 2_000_000
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.2), gridspec_kw={"width_ratios": [1, 1.35]})
    for r, ((label, fname), path) in enumerate(zip(raw, paths)):
        x = read_csv(path)[1000:1000 + N]   # skip the start-up transient, as in step 2
        x = x - x.mean()
        a = axes[r, 0]
        a.plot(np.arange(3000), x[:3000], color="#257de0", lw=0.7)
        a.set_title(label, fontsize=11)
        a.set_ylabel("Amplitude")
        if r == 2:
            a.set_xlabel("Sample index (3 000 samples)")
        f, t, S = spectrogram(x, fs=1.0, nperseg=1024, noverlap=0)
        S = 10 * np.log10(S + 1e-12)
        b = axes[r, 1]
        im = b.pcolormesh(t / 1e6, f, S, shading="auto", cmap=BLUES,
                          vmin=np.percentile(S, 5), vmax=np.percentile(S, 99.5), rasterized=True)
        b.grid(False)
        b.set_ylabel("Norm. frequency (× fs)")
        b.set_title(f"Spectrogram · {fname.replace('.csv', '')} (H band)", fontsize=11)
        if r == 2:
            b.set_xlabel("Time (million samples)")
        cb = fig.colorbar(im, ax=b, pad=0.01)
        cb.outline.set_visible(False); cb.set_label("Power (dB)", color=INK2)
    fig.suptitle("Raw RF recordings: noise-like in time, structured in frequency", x=0.0, ha="left",
                 fontsize=14, weight="bold")
    fig.tight_layout()
    note(fig, "2 million samples (after the first 1 000) of segment 0 of each class (upper half of the band). Spectrogram: 1 024-sample frames, no overlap.")
    fig.savefig(os.path.join(OUT, "02_raw_signal_spectrogram.png"), bbox_inches="tight", facecolor=SURF, dpi=110)
    plt.close(fig)
else:
    print("raw CSVs not found -> 02_raw_signal_spectrogram.png skipped")

# =====================================================================
# 03 - mean Welch spectrum per drone type (L and H band)
# =====================================================================
fbin = np.linspace(0, 0.5, 1025)
bands = [("L receiver (lower half of band)", slice(0, 1025)), ("H receiver (upper half of band)", slice(1025, 2050))]
bg = {b: X[y4 == 0][:, sl] * 10 for b, (_, sl) in enumerate(bands)}
fig, axes = plt.subplots(3, 2, figsize=(13, 8.4), sharex=True)
for r, (k, name) in enumerate([(1, "Bebop"), (2, "AR"), (3, "Phantom")]):
    for b, (band, sl) in enumerate(bands):
        a = axes[r, b]
        Xi = X[y4 == k][:, sl] * 10  # log10 -> dB
        a.plot(fbin, bg[b].mean(axis=0), color=DRONE_COLORS["Background"], lw=1.2, label="Background (no drone)")
        a.fill_between(fbin, np.percentile(Xi, 10, axis=0), np.percentile(Xi, 90, axis=0),
                       color=DRONE_COLORS[name], alpha=0.16, lw=0, label=f"{name}: 10–90th percentile")
        a.plot(fbin, Xi.mean(axis=0), color=DRONE_COLORS[name], lw=1.4, label=f"{name}: mean")
        a.set_xlim(0, 0.5)
        if r == 0:
            a.set_title(band)
        if b == 0:
            a.set_ylabel(f"{name}\nPSD (dB)")
        if b == 1:
            a.legend(loc="upper right", fontsize=8.5)
        if r == 2:
            a.set_xlabel("Normalized frequency (× fs)")
fig.suptitle("Welch spectrum of each drone vs. background: the features the models learn from", x=0.0, ha="left",
             fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Mean and 10–90th percentile of the log-power over all windows of each drone type. "
          "Drone transmissions are bursty, so the spread is wide; Phantom stands out, Bebop and AR differ more subtly.")
save(fig, "03_class_spectra.png")

# =====================================================================
# 04 - dataset: windows per class
# =====================================================================
counts = np.bincount(y10, minlength=10)
seg_counts = [len(np.unique(grup[y10 == k])) for k in range(10)]
fam = ["Background"] + ["Bebop"] * 4 + ["AR"] * 4 + ["Phantom"]
fig, ax = plt.subplots(figsize=(10, 4.6))
ypos = np.arange(10)[::-1]
ax.barh(ypos, counts, color=[DRONE_COLORS[f] for f in fam], height=0.62)
for yy, c, s in zip(ypos, counts, seg_counts):
    ax.text(c + 40, yy, f"{c:,} windows  ·  {s} segments", va="center", fontsize=9, color=INK2)
ax.set_yticks(ypos); ax.set_yticklabels(CLASSES_10)
ax.set_xlim(0, counts.max() * 1.45)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Number of 100 000-sample windows")
ax.set_title(f"Dataset: {len(np.unique(grup))} segments → {len(X):,} windows in 10 classes")
save(fig, "04_dataset.png")

# =====================================================================
# 05 - results overview: accuracy and macro-F1 per task and model
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for a, (metric, mname) in zip(axes, [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
    xg = np.arange(len(TASKS))
    bw = 0.19
    for i, m in enumerate(MODELS):
        vals = [score(m, t, metric) * 100 for t, _ in TASKS]
        xs = xg + (i - 1.5) * (bw + 0.02)
        a.bar(xs, vals, bw, color=MODEL_COLORS[m], label=m)
        if metric == "accuracy":
            stds = [score(m, t, "accuracy_std") * 100 for t, _ in TASKS]
            a.errorbar(xs, vals, yerr=stds, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
        top = [v + (sd if metric == "accuracy" else 0) for v, sd in
               zip(vals, [score(m, t, "accuracy_std") * 100 for t, _ in TASKS])]
        for xx, v, tp in zip(xs, vals, top):
            a.text(xx, tp + 0.8, f"{v:.1f}", ha="center", fontsize=7.4, color=INK2)
    a.set_xticks(xg); a.set_xticklabels([n for _, n in TASKS])
    a.set_ylim(50, 104)
    a.grid(axis="x", visible=False)
    a.set_title(mname + " (%)")
axes[0].set_ylabel("Score (%), mean of 5 grouped folds")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper right", ncol=4, bbox_to_anchor=(1.0, 1.0))
fig.suptitle("Detection is solved; telling flight modes apart is the hard part", x=0.0, ha="left",
             fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Error bars: standard deviation of accuracy across the 5 folds. Y-axis starts at 50 %.")
save(fig, "05_results_overview.png")


# =====================================================================
# 06 / 07 / 13 - confusion matrices
# =====================================================================
def draw_cm(ax, y_true, y_pred, labels, title, big=False):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap=BLUES, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cmn[i, j]
            if v < 0.005:
                continue
            txt = f"{v*100:.0f}" if not big else f"{v*100:.0f}%\n({cm[i, j]})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.6 if big else 7.4,
                    color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.6)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title, fontsize=11.5)
    for s in ax.spines.values():
        s.set_visible(False)


pred = {m: p10[f"tahmin_10_{KEY[m]}"] for m in MODELS}
seg10 = j7["segment_bazli_10_sinif"]

fig, ax = plt.subplots(figsize=(8.6, 7.6))
s = seg10["MLP"]
draw_cm(ax, y10, pred["MLP"], CLASSES_10,
        f"MLP (256-128) · accuracy {s['accuracy']*100:.1f} % · macro-F1 {s['macro_f1']*100:.1f} %", big=True)
fig.suptitle("Best model: confusion matrix, 10 classes", x=0.0, ha="left", fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Row-normalized: each row shows where the windows of one true class ended up. "
          "Count of windows in brackets. Out-of-fold predictions, segment-grouped 5-fold CV.")
save(fig, "06_confusion_mlp.png")

fig, axes = plt.subplots(2, 2, figsize=(14, 12.5))
for a, m in zip(axes.ravel(), MODELS):
    s = seg10[J7KEY[m]]
    draw_cm(a, y10, pred[m], CLASSES_10, f"{m} · acc {s['accuracy']*100:.1f} % · F1 {s['macro_f1']*100:.1f} %")
fig.suptitle("All four models make the same kind of mistakes (10 classes, % of true class)", x=0.0, ha="left",
             fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.98))
save(fig, "07_confusion_all_models.png")

if p4 is not None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.9))
    for a, m in zip(axes, MODELS):
        pr = p4[f"tahmin_4_{KEY[m]}"]
        acc = (pr == y4).mean() * 100
        draw_cm(a, y4, pr, CLASSES_4, f"{m} · acc {acc:.1f} %")
        a.set_ylabel("True class" if m == MODELS[0] else "")
    fig.suptitle("Drone model (4 classes): a drone is almost never taken for background; the errors are between drone types",
                 x=0.0, ha="left", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.text(0.0, -0.06, "Row-normalized (%). Accuracy here is pooled over all out-of-fold predictions, "
              "so it can differ by ~0.1 point from the fold-averaged numbers in the tables.", fontsize=8.5, color=INK2)
    save(fig, "13_confusion_4class.png")

# =====================================================================
# 08 - per-class F1 heatmap
# =====================================================================
F = np.array([[j7["sinif_bazli_f1"][J7KEY[m]][k] for k in j7["sinif_bazli_f1"][J7KEY[m]]] for m in MODELS])
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.imshow(F, cmap=BLUES, vmin=0.3, vmax=1, aspect="auto")
ax.grid(False)
best = F.argmax(axis=0)
for i in range(F.shape[0]):
    for j in range(F.shape[1]):
        ax.text(j, i, f"{F[i, j]:.2f}", ha="center", va="center", fontsize=9.5,
                color="white" if F[i, j] > 0.8 else INK, weight="bold" if best[j] == i else "normal")
ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES_10, rotation=30, ha="right")
ax.set_yticks(range(4)); ax.set_yticklabels(MODELS)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.set_title("Per-class F1 score (10 classes) · bold = best model for that class")
fig.text(0.0, -0.2, "Hover / on / fly modes of Bebop and AR are the hard classes for every model; background, AR video and Phantom are easy.", fontsize=8.5, color=INK2)
save(fig, "08_per_class_f1.png")

# =====================================================================
# 09 - accuracy vs. cost
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for a, (key, xl, title) in zip(axes, [
        ("tahmin_suresi_ms_pencere_basi", "Inference time per window (ms, log scale)", "Accuracy vs. inference time"),
        ("egitim_suresi_sn_kat_ort", "Training time per fold (s, log scale)", "Accuracy vs. training time")]):
    for m in MODELS:
        s = seg10[J7KEY[m]]
        a.scatter(s[key], s["accuracy"] * 100, s=110, color=MODEL_COLORS[m], edgecolor="white", lw=2, zorder=3)
        a.annotate(m, (s[key], s["accuracy"] * 100), xytext=(9, -4), textcoords="offset points",
                   fontsize=10, color=INK)
    a.set_xscale("log")
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel(xl)
    a.set_title(title)
axes[0].set_ylabel("Accuracy, 10 classes (%)")
axes[0].set_ylim(66, 80)
fig.suptitle("MLP: most accurate and fastest at prediction, but the slowest to train", x=0.0, ha="left",
             fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Times measured on the author's PC during step 7 (same 5-fold split). Upper-left is better.")
save(fig, "09_cost_vs_accuracy.png")

# =====================================================================
# 10 - leakage experiment
# =====================================================================
lk = j7["sizinti_deneyi_10_sinif"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
a = axes[0]
names = ["Random Forest", "k-NN"]
xs = np.arange(2)
rnd = [lk[J7KEY[n]]["rastgele_bolme"]["accuracy"] * 100 for n in names]
grp = [lk[J7KEY[n]]["segment_bazli"]["accuracy"] * 100 for n in names]
a.bar(xs - 0.18, rnd, 0.34, color="#f47230", label="Random window split (leaky)")
a.bar(xs + 0.18, grp, 0.34, color="#257de0", label="Segment-grouped split (honest)")
for x_, r_, g_ in zip(xs, rnd, grp):
    a.text(x_ - 0.18, r_ + 0.4, f"{r_:.1f}", ha="center", fontsize=9.5)
    a.text(x_ + 0.18, g_ + 0.4, f"{g_:.1f}", ha="center", fontsize=9.5)
    a.text(x_, max(r_, g_) + 2.4, f"+{round(r_, 1) - round(g_, 1):.1f} pts", ha="center", fontsize=10, weight="bold", color="#c4521a")
a.set_xticks(xs); a.set_xticklabels(names)
a.set_ylim(60, 90); a.grid(axis="x", visible=False)
a.set_ylabel("Accuracy, 10 classes (%)")
a.set_title("A random split inflates the score")
a.legend(loc="upper right", ncol=1, fontsize=9)
b = axes[1]
for i, n in enumerate(names):
    sr = lk[J7KEY[n]]["rastgele_bolme"]["accuracy_std"] * 100
    sg = lk[J7KEY[n]]["segment_bazli"]["accuracy_std"] * 100
    yy = 1 - i
    b.barh([yy + 0.18], [sr], 0.34, color="#f47230")
    b.barh([yy - 0.18], [sg], 0.34, color="#257de0")
    b.text(sr + 0.03, yy + 0.18, f"±{sr:.1f}", va="center", fontsize=9.5)
    b.text(sg + 0.03, yy - 0.18, f"±{sg:.1f}", va="center", fontsize=9.5)
b.set_yticks([1, 0]); b.set_yticklabels(names)
b.set_xlim(0, 2.1); b.grid(axis="y", visible=False)
b.set_xlabel("Std. of accuracy across folds (pts)")
b.set_title("…and hides the real uncertainty")
fig.suptitle("Data-leakage experiment: why every result uses grouped cross-validation", x=0.0, ha="left",
             fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Leaky: windows of the same recording appear in both training and test folds. "
          "Honest: all 100 windows of a segment stay on one side. Y-axis of the left panel starts at 60 %.")
save(fig, "10_leakage.png")

# =====================================================================
# 11 - Random Forest feature importance over frequency
# =====================================================================
imp = p10["rf_onem_10"]
fig, axes = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)
for a, (band, sl) in zip(axes, [("L receiver (lower half)", slice(0, 1025)),
                                ("H receiver (upper half)", slice(1025, 2050))]):
    v = imp[sl] * 100
    a.fill_between(fbin, 0, v, color="#257de0", alpha=0.25, lw=0)
    a.plot(fbin, v, color="#257de0", lw=1.0)
    pk, _ = find_peaks(v, distance=15)
    top = pk[np.argsort(v[pk])[-3:]]
    for t in top:
        a.annotate(f"{fbin[t]:.3f}", (fbin[t], v[t]), xytext=(0, 5), textcoords="offset points",
                   ha="center", fontsize=8.5, color=INK2)
    a.set_ylabel("Importance (%)")
    a.set_title(f"{band} · share of total importance: {v.sum():.0f} %", fontsize=11)
    a.set_xlim(0, 0.5)
    a.set_ylim(0, v.max() * 1.25)
axes[1].set_xlabel("Normalized frequency (× fs)")
fig.suptitle("Which frequencies matter? Random Forest feature importance (10 classes)", x=0.0, ha="left",
             fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Mean decrease in impurity of a 100-tree forest trained on all windows. Labels mark the three highest peaks per band (at least 15 bins apart).")
save(fig, "11_rf_importance.png")

# =====================================================================
# 12 - MLP learning curves
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
fold_cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
for k in range(5):
    lc = p10[f"mlp_kayip_kat{k}"]
    vs = p10[f"mlp_dogrulama_kat{k}"]
    ep = np.arange(1, len(lc) + 1)
    axes[0].plot(ep, lc, color=fold_cols[k], lw=1.4, label=f"Fold {k + 1}")
    axes[1].plot(ep, vs * 100, color=fold_cols[k], lw=1.4)
    best = int(np.argmax(vs))
    axes[1].scatter(best + 1, vs[best] * 100, color=fold_cols[k], s=36, edgecolor="white", lw=1.5, zorder=3)
axes[0].set_title("Training loss (cross-entropy + L2)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(ncol=5, loc="upper right", fontsize=8.5)
axes[1].set_title("Early-stopping validation accuracy")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
fig.suptitle("MLP training (10 classes): each fold stops after 10 epochs without improvement",
             x=0.0, ha="left", fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Validation set = random 10 % of the training windows of each fold (used only to decide when to stop). Dots: best epoch.")
save(fig, "12_mlp_learning_curve.png")

# =====================================================================
# 14 - PCA projection
# =====================================================================
rng = np.random.default_rng(0)
Z = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(X))
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
idx = rng.permutation(len(X))
for k, name in [(1, "Bebop"), (2, "AR"), (3, "Phantom"), (0, "Background")]:
    m = idx[y4[idx] == k]
    axes[0].scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.45, color=DRONE_COLORS[name], lw=0, label=name)
axes[0].set_title("All windows, coloured by drone type")
lg = axes[0].legend(markerscale=3.5, loc="best")
for h in lg.legend_handles:
    h.set_alpha(1)
ar_modes = [("AR · on", 5, "#257de0"), ("AR · hover", 6, "#f47230"), ("AR · fly", 7, "#00b894")]
for name, k, c in ar_modes:
    m = idx[y10[idx] == k]
    axes[1].scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, color=c, lw=0, label=name)
axes[1].set_title("Only AR on / hover / fly: heavily overlapping")
lg = axes[1].legend(markerscale=3.5, loc="best")
for h in lg.legend_handles:
    h.set_alpha(1)
for a in axes:
    a.set_xlabel("Principal component 1"); a.set_ylabel("Principal component 2")
fig.suptitle("2-D PCA view of the 2 050 spectral features", x=0.0, ha="left", fontsize=14, weight="bold")
fig.tight_layout()
note(fig, "Standardized log-PSD features projected on the first two principal components (fitted on all windows, for visualization only).")
save(fig, "14_pca_projection.png")
print("done")
