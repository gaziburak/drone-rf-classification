# Drone Detection & Classification from RF Signals (DroneRF)

**Gazi Burak Deveci** · Electronics & Communication Engineering, Kocaeli University · [@gaziburak](https://github.com/gaziburak)

This project detects drones from raw 2.4 GHz radio-frequency recordings and recognises their **model** and **flight mode**. It uses Welch power-spectrum features and compares four machine-learning models (Random Forest, SVM, k-NN, MLP) under a leakage-free evaluation.

![Pipeline](figures/01_pipeline.png)

| | |
|---|---|
| **Data** | [DroneRF](https://data.mendeley.com/datasets/f4c2b4n755/1) · 227 recordings → 22 700 windows · 2 050 spectral features per window |
| **Tasks** | Drone present? (2 classes) · Which drone? (4) · Which drone **and** flight mode? (10) |
| **Evaluation** | 5-fold `StratifiedGroupKFold`, grouped by recording, so no window of a test recording is ever seen in training |
| **Best result** | **MLP, 77.7 % accuracy / 75.6 % macro-F1 on the 10-class task**. Drone detection ≥ 99.5 % for all models. |

> Semester project. Code comments and file names are in Turkish (`adim` = step). Everything is explained here in English.

---

## 1. The data

The DroneRF dataset (Al-Sa'd et al., Qatar University, 2019) records the 2.4 GHz ISM band with two receivers. One records the **lower half (L)** of the band and the other the **upper half (H)**. It contains recordings of three drones (Parrot Bebop, Parrot AR, DJI Phantom) in up to four modes (*on & connected, hovering, flying, video recording*), plus background recordings with no drone. Each file name starts with a binary code (BUI) that gives the labels, e.g. `10111` = drone present, AR, video recording.

![Dataset](figures/04_dataset.png)

In the time domain a recording looks like noise. In a spectrogram, the drone's transmissions show up as structure in frequency and time. This is why every feature in this project comes from the frequency domain.

![Raw signal and spectrogram](figures/02_raw_signal_spectrogram.png)

---

## 2. Features: Welch power spectrum

1. Every recording segment (10 million samples per receiver) is cut into **100 windows of 100 000 samples**. This turns 227 recordings into 22 700 examples and mimics a detector that has to decide after a short listening time.
2. For each window, **Welch's method** estimates the power spectral density (PSD). It splits the window into chunks of 2 048 samples, applies a window function, takes the FFT of each chunk and averages the results. The output is a much smoother spectrum than a single FFT, with **1 025 frequency bins**.
3. The L and H spectra are concatenated into **2 050 features**, and `log10` is applied to compress the very large dynamic range of the power values.

![Class spectra](figures/03_class_spectra.png)

The Phantom sits far above the background in both bands. Bebop and AR are clearly visible in the L band, but in the H band they barely differ from the background apart from a few narrow peaks. Telling their *flight modes* apart therefore depends on subtle spectral differences, and that is where all models struggle (see below).

A 2-D PCA view of the features shows the same picture: drone types fall into different regions, but the modes of one drone overlap heavily.

![PCA projection](figures/14_pca_projection.png)

---

## 3. Models

| Model | Settings | Pre-processing (fitted on training folds only) |
|---|---|---|
| **Random Forest** | 100 trees | log10 |
| **SVM** | RBF kernel, C = 10, gamma = "scale" | log10 → StandardScaler → PCA(100) |
| **k-NN** | k = 5, Euclidean distance | log10 → StandardScaler → PCA(100) |
| **MLP** | 2050 → 256 → 128 → classes, ReLU, Adam, L2 α = 1e-3, batch 256, early stopping | log10 → StandardScaler |

Why the different pre-processing? Distance-based (SVM, k-NN) and gradient-based (MLP) models are sensitive to feature scale, so they need standardisation. Tree-based models are not. PCA reduces the 2 050 dimensions to 100, which keeps k-NN out of the "curse of dimensionality" and makes the SVM fast enough to train. All of this sits inside an sklearn `Pipeline`, so nothing is fitted on test data.

![MLP learning curves](figures/12_mlp_learning_curve.png)

---

## 4. Evaluation: why grouped cross-validation?

The 100 windows of one recording are very similar to each other. If windows were split randomly, a test window's "siblings" from the same recording would be in the training set, and a model could score well by recognising *the recording* instead of *the class*. To prevent this, every experiment uses **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)` with the recording ID as the group**: all windows of a recording are either in training or in test. The metrics are **accuracy** and **macro-F1** (the average F1 over classes, so small classes count as much as large ones).

The cost of getting this wrong was measured directly:

![Leakage experiment](figures/10_leakage.png)

A random split makes the results look better (+1.7 points for RF, +3.2 for k-NN) and hides the real fold-to-fold uncertainty. The memory-based k-NN gains the most, as theory predicts.

---

## 5. Results

![Results overview](figures/05_results_overview.png)

| Task | Random Forest | SVM | k-NN | MLP |
|---|---|---|---|---|
| Drone present? (2) | 99.7 % / 99.6 % | **99.9 % / 99.9 %** | 99.8 % / 99.7 % | 99.5 % / 99.1 % |
| Drone model (4) | **85.8 %** / 87.4 % | 79.7 % / 82.8 % | 84.2 % / 86.4 % | 85.7 % / **87.7 %** |
| Model + flight mode (10) | 75.8 % / 73.7 % | 70.8 % / 68.7 % | 69.0 % / 66.5 % | **77.7 % / 75.6 %** |

*Accuracy / macro-F1, mean of 5 segment-grouped folds.*

### Where the errors are

![Confusion matrix MLP](figures/06_confusion_mlp.png)

- **Background (99 %), AR video (98 %) and Bebop on (91 %)** are recognised reliably.
- The **hover / on / fly modes of Bebop and AR** are confused with each other, and sometimes across the two drones (e.g. 15 % of *Bebop video* windows are predicted as *AR hover*).
- The other three models show the **same error pattern**. The difficulty comes from the data (a single 100 000-sample spectrum looks similar across these modes), not from one particular model.

![Per-class F1](figures/08_per_class_f1.png)

<details>
<summary><b>Confusion matrices of all four models (10 classes and 4 classes)</b></summary>

![All confusion matrices](figures/07_confusion_all_models.png)

![4-class confusion matrices](figures/13_confusion_4class.png)

</details>

### Accuracy vs. cost

![Cost vs accuracy](figures/09_cost_vs_accuracy.png)

| Model (10 classes) | Accuracy (± std) | Macro-F1 | Training (s / fold) | Inference (ms / window) |
|---|---|---|---|---|
| Random Forest | 75.8 % (± 1.5) | 73.7 % | 35.5 | 0.029 |
| SVM | 70.8 % (± 1.2) | 68.7 % | 12.4 | 0.868 |
| k-NN | 69.0 % (± 1.5) | 66.5 % | 2.8 | 0.088 |
| **MLP** | **77.7 % (± 1.5)** | **75.6 %** | 90.2 | **0.023** |

The MLP pays its cost once, during training, and is the fastest at prediction. The SVM is the slowest at prediction (about 40× slower than the MLP), because every prediction is computed against many support vectors in 45 one-vs-one classifiers.

### Which frequencies matter?

![RF feature importance](figures/11_rf_importance.png)

The Random Forest relies mostly on a narrow region of the **H band (≈ 0.13–0.17 × fs)**, where the drones' narrow-band peaks are, and on two sharp lines in the L band (0.100 and 0.125 × fs).

---

## 6. Conclusions

1. **Detecting a drone is easy**: every model reaches ≥ 99.5 %. **Identifying the flight mode is hard**: the best model reaches 77.7 %.
2. **The MLP is the best overall** (highest 10-class accuracy and F1, fastest inference). **Random Forest is a strong second**: no scaling needed, quick to train and its feature importances are interpretable.
3. **The evaluation design matters as much as the model.** Without grouping by recording, every number in this project would be inflated.

## 7. Limitations

- **No flight/session ID in the dataset.** Segments of the same mode probably come from the same recording session, so performance on a completely new flight could be lower than reported.
- **No hyper-parameter search.** All models use reasonable fixed settings, so the comparison is fair but not tuned.
- **MLP early stopping** uses a random (window-level) 10 % validation split inside each training fold. It only decides when to stop and never touches the test fold.
- Frequencies are shown as fractions of the sampling rate (× fs) and not converted to MHz.

## 8. Future work

- **Time–frequency models:** a small CNN on spectrograms, or several consecutive windows as one input. Mode differences may lie in how the spectrum changes over time.
- **Longer windows** (200k–500k samples) and **majority voting** over consecutive windows.
- **Grouped hyper-parameter search** (`GridSearchCV` with `StratifiedGroupKFold`).

---

## How to run

```bash
git clone https://github.com/gaziburak/drone-rf-classification.git
cd drone-rf-classification
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

1. Download DroneRF from [Mendeley Data](https://data.mendeley.com/datasets/f4c2b4n755/1) and extract the `.csv` files anywhere under a `data/` folder (sub-folders are fine). The raw data is not part of this repository because it is too large.
2. Run the steps in order:

| Step | Script | Output |
|---|---|---|
| 1 | `adim1_sinyali_gor.py` | first look at one recording |
| 2 | `adim2_welch.py` | Welch PSD: background vs. Phantom |
| 3 | `adim3_oznitelik.py` | `ozellikler_tum.npz` (22 700 × 2 050 features). Slow, but it can be stopped and resumed. |
| 4 | `adim4_random_forest.py` | Random Forest, all three tasks |
| 5 | `adim5_svm_knn.py` | SVM and k-NN → `adim5_sonuclar.json` |
| 6 | `adim6_mlp.py` | MLP → `adim6_sonuclar.json` |
| 7 | `adim7_karsilastirma.py` | 4-model comparison, timings, leakage experiment → `adim7_sonuclar.json` |
| 8a | `adim8_tahminleri_kaydet.py 10` and `adim8_tahminleri_kaydet.py 4` | out-of-fold predictions for the figures |
| 8b | `adim8_grafikler.py` | all figures in `figures/` |

Tested with Python 3.13; package versions are in `requirements.txt`.

## Repository structure

```
├── adim1_ … adim8_*.py     # pipeline steps (see the table above)
├── adim*_sonuclar.json     # raw results written by the scripts
├── adim8_tahminler_*.npz   # saved out-of-fold predictions (small)
├── figures/                # figures used in this README
├── adim*.png               # original step-by-step figures (Turkish labels)
└── RAPOR/                  # full project report and process log (Turkish)
```

## Reference

M. S. Allahham, M. F. Al-Sa'd, A. Al-Ali, A. Mohamed, T. Khattab, A. Erbad, "DroneRF dataset: A dataset of drones for RF-based detection, classification and identification," *Data in Brief*, vol. 26, 104313, 2019. [doi:10.1016/j.dib.2019.104313](https://doi.org/10.1016/j.dib.2019.104313)

## License

Code: [MIT](LICENSE) © 2026 Gazi Burak Deveci. The DroneRF dataset belongs to its authors and is not redistributed here.
