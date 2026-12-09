# Tabel Bab 6.3 — Optimisasi Deep Learning (Validation Set)

## Tabel 1. Eksperimen A vs B — Model 3 (MobileNetV2)

| model | exp | lr | dropout | l2 | unfreeze | epochs_run | best_epoch | val_loss | val_accuracy | val_auc | val_f1_macro | train_accuracy | gap_acc | waktu_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mobilenetv2 | A | 0.0010 | 0.3/0.2 | 0.0000 | 0 | 5 | 4 | 0.1244 | 0.9574 | 0.9895 | 0.9572 | 0.9426 | -0.0148 | 1963.0000 |
| mobilenetv2 | B | 0.0001 | 0.4/0.3 | 0.0001 | 30 | 5 | 4 | 0.1215 | 0.9592 | 0.9900 | 0.9589 | 0.9476 | -0.0116 | 1769.2000 |

## Tabel 2. Eksperimen A vs B — Model 4 (EfficientNetB0)

| model | exp | lr | dropout | l2 | unfreeze | epochs_run | best_epoch | val_loss | val_accuracy | val_auc | val_f1_macro | train_accuracy | gap_acc | waktu_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| efficientnetb0 | A | 0.0010 | 0.3/0.2 | 0.0000 | 0 | 5 | 4 | 0.1138 | 0.9583 | 0.9913 | 0.9580 | 0.9424 | -0.0159 | 376.6000 |
| efficientnetb0 | B | 0.0001 | 0.4/0.3 | 0.0001 | 30 | 5 | 5 | 0.1068 | 0.9632 | 0.9925 | 0.9630 | 0.9595 | -0.0037 | 388.1000 |

## Tabel 3. Metrik Final pada Validation Set

| Model | Accuracy | Precision | Recall | F1-Binary | F1-Macro | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 0.9588 | 0.9566 | 0.9670 | 0.9618 | 0.9585 | 0.9908 | 1963 | 105 | 79 | 2315 |
| EfficientNetB0 | 0.9700 | 0.9708 | 0.9733 | 0.9720 | 0.9698 | 0.9940 | 1998 | 70 | 64 | 2330 |

Patokan Model 2 (Random Forest Tuned): ROC-AUC = 0.9117

## Tabel 4. Informasi Pelatihan Model Final (Bab 6.3.6 & 6.3.7)

Perangkat: Tesla T4 | Mixed precision: float32

| Model | Epoch berjalan | Best epoch | Waktu (detik) | Waktu (menit) | Total params | Trainable | Non-trainable | Ukuran .keras (MB) | Konfigurasi |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 15 | 6 | 953.69 | 15.89 | 2427201 | 1677377 | 749824 | 22.66 | B (Partial Fine-Tuning + Reg) |
| EfficientNetB0 | 15 | 7 | 1198.43 | 19.97 | 4218788 | 1650017 | 2568771 | 29.53 | B (Partial Fine-Tuning + Reg) |
