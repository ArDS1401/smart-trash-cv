## 7.3 Perbandingan Model pada Test Set

Evaluasi dilakukan satu kali pada Test Set (4.463 sampel) dengan threshold 0,5.

### Metrik Klasifikasi

| Model | Accuracy | Precision | Recall | F1-Binary | F1-Macro | ROC-AUC |
|---|---|---|---|---|---|---|
| Model 1: Logistic Regression (Tuned) | 0,7927 | 0,7751 | 0,8647 | 0,8174 | 0,7889 | 0,8596 |
| Model 2: Random Forest (Tuned) | 0,8396 | 0,8333 | 0,8764 | 0,8543 | 0,8379 | 0,9199 |
| Model 3: MobileNetV2 (Optimized) | 0,9599 | 0,9548 | 0,9712 | 0,9629 | 0,9596 | 0,9916 |
| Model 4: EfficientNetB0 (Optimized) | 0,9673 | 0,9691 | 0,9699 | 0,9695 | 0,9671 | 0,9940 |

### Komponen Confusion Matrix

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| Model 1: Logistic Regression (Tuned) | 1.467 | 601 | 324 | 2.071 |
| Model 2: Random Forest (Tuned) | 1.648 | 420 | 296 | 2.099 |
| Model 3: MobileNetV2 (Optimized) | 1.958 | 110 | 69 | 2.326 |
| Model 4: EfficientNetB0 (Optimized) | 1.994 | 74 | 72 | 2.323 |

### Efisiensi Komputasi

| Model | Waktu Latih (s) | Waktu Inferensi 4.463 Sampel (s) | Latensi (ms/gambar) | Ukuran Model (MB) |
|---|---|---|---|---|
| Model 1: Logistic Regression (Tuned) | 1,65 | 0,01 | 0,0012 | 0,00 |
| Model 2: Random Forest (Tuned) | 849,37 | 0,42 | 0,0950 | 12,12 |
| Model 3: MobileNetV2 (Optimized) | 953,69 | 189,99 | 42,5703 | 22,66 |
| Model 4: EfficientNetB0 (Optimized) | 1198,43 | 381,92 | 85,5753 | 29,53 |

Model CNN terbaik berdasarkan F1-Macro: **Model 4: EfficientNetB0 (Optimized)**.
