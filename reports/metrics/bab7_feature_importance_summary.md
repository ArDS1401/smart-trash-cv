## 7.2 Interpretabilitas Random Forest (Tuned)

### Kontribusi Kumulatif per Kelompok Fitur

| Kelompok Fitur | Jumlah Fitur | Kontribusi Kumulatif (%) | Rata-rata per Fitur |
|---|---|---|---|
| Color Histogram RGB [0:96] | 96 | 18,15 | 0,001891 |
| Color Histogram HSV [96:192] | 96 | 1,36 | 0,000142 |
| HOG Texture & Edge [192:6180] | 5.988 | 80,49 | 0,000134 |

### Top-15 Fitur Paling Berpengaruh

| Peringkat | Fitur | Indeks | Importance |
|---|---|---|---|
| 1 | RGB-Hist[1] | 1 | 0,01663 |
| 2 | RGB-Hist[0] | 0 | 0,01567 |
| 3 | RGB-Hist[3] | 3 | 0,01379 |
| 4 | RGB-Hist[2] | 2 | 0,01262 |
| 5 | RGB-Hist[5] | 5 | 0,01113 |
| 6 | RGB-Hist[6] | 6 | 0,01034 |
| 7 | RGB-Hist[7] | 7 | 0,00837 |
| 8 | RGB-Hist[4] | 4 | 0,00753 |
| 9 | RGB-Hist[9] | 9 | 0,00644 |
| 10 | RGB-Hist[8] | 8 | 0,00603 |
| 11 | HOG[2803] | 2995 | 0,00531 |
| 12 | RGB-Hist[25] | 25 | 0,00385 |
| 13 | RGB-Hist[23] | 23 | 0,00378 |
| 14 | HOG[889] | 1081 | 0,00354 |
| 15 | RGB-Hist[26] | 26 | 0,00345 |
