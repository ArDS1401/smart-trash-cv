# Smart Trash CV — Klasifikasi Sampah Recyclable vs Non-Recyclable

## Identitas Proyek

| Informasi | Keterangan |
|---|---|
| Judul | Penerapan Computer Vision dalam Klasifikasi Biner Citra Sampah Recyclable vs Non-Recyclable untuk Pemilahan Otomatis pada Bank Sampah |
| Anggota | Arie Dwi Sulistyo (244311005), Jimli Dwi Assiddiqi (244311015) |
| Program Studi | Teknologi Rekayasa Perangkat Lunak |
| Mata Kuliah | Data Science |
| Dosen | Gus Nanang Syaifuddiin, S.Kom., M.Kom. |
| Tahun Akademik | 2026/2027 — Semester 5 |
| Repository | [ArDS1401/smart-trash-cv](https://github.com/ArDS1401/smart-trash-cv) |
| Laporan Lengkap | [Laporan Proyek ML (L-M-O-P)](docs/Laporan_Proyek_ML_LMOP.md) |
| Model di Hugging Face | [mrards14/smart-cv-trash](https://huggingface.co/mrards14/smart-cv-trash) |
| Video Pembahasan | [Link Video GDrive](https://drive.google.com/file/d/1WkkftiFI1ETho1aeGTEkqY9VnfzamUzS/view?usp=sharing) |

## Deskripsi

Proyek ini menggunakan *computer vision* untuk mengklasifikasikan citra sampah ke dalam dua kelas: **Non-Recyclable (`0`)** dan **Recyclable (`1`)**. Tujuannya adalah membantu proses pemilahan awal di Bank Sampah secara lebih cepat dan konsisten. Aplikasi Streamlit menerima gambar, menjalankannya melalui model terbaik yang tersedia, lalu menampilkan kelas prediksi dan confidence.

Proyek mendukung **SDG 12 — Konsumsi dan Produksi yang Bertanggung Jawab**, khususnya **Target 12.5**: mengurangi timbulan sampah melalui pencegahan, pengurangan, daur ulang, dan penggunaan kembali. Aplikasi ini masih berupa prototipe; prediksi perlu diverifikasi petugas, terutama untuk sampah kotor, tertutup, atau bertumpuk.

## Dataset

Dataset menggabungkan tiga sumber citra publik:

1. [Waste Classification Data](https://www.kaggle.com/datasets/techsash/waste-classification-data/)
2. [TrashNet](https://github.com/garythung/trashnet)
3. [MJU-Waste](https://github.com/realwecan/mju-waste)

Setelah pembersihan dan deduplikasi, dataset berisi **29.750 citra RGB**: 13.788 Non-Recyclable dan 15.962 Recyclable. Data dibagi secara *stratified* dengan rasio 70:15:15:

| Partisi | Jumlah citra |
|---|---:|
| Training | 20.825 |
| Validation | 4.462 |
| Test | 4.463 |

Gambar distandarkan ke RGB dan ukuran `224 × 224`. Pemisahan data dikunci sebelum transformasi yang dipelajari dari data, untuk mencegah *data leakage*.

## Metode

Eksperimen membandingkan model Machine Learning klasik dan Deep Learning:

1. **Baseline — Logistic Regression:** 96 fitur histogram warna RGB; `StandardScaler` di-fit pada data latih.
2. **Advanced — Random Forest:** 6.180 fitur histogram warna dan HOG untuk merepresentasikan warna, tekstur, dan tepi.
3. **Deep Learning — MobileNetV2 dan EfficientNetB0:** *Transfer learning* dari ImageNet, dengan input citra RGB berukuran `224 × 224`.

Pemilihan model terbaik berdasarkan **F1-Macro validation**; **EfficientNetB0** memperoleh skor tertinggi. Untuk prediksi di aplikasi, threshold keputusan mengikuti evaluasi final, yaitu `0.5`.

## Hasil Evaluasi Test Set

Evaluasi akhir dilakukan satu kali pada 4.463 citra test. F1-Macro digunakan untuk membandingkan performa kedua kelas secara seimbang.

| Model | Accuracy | F1-Binary | F1-Macro | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (Tuned) | 0.7927 | 0.8174 | 0.7889 | 0.8596 |
| Random Forest (Tuned) | 0.8396 | 0.8543 | 0.8379 | 0.9199 |
| MobileNetV2 (Optimized) | 0.9599 | 0.9629 | 0.9596 | 0.9916 |
| **EfficientNetB0 (Optimized)** | **0.9673** | **0.9695** | **0.9671** | **0.9940** |

EfficientNetB0 menjadi model terbaik pada test set. Namun, evaluasi dilakukan pada dataset publik; performanya di kondisi operasional Bank Sampah perlu divalidasi dengan citra nyata.

## Menjalankan Aplikasi Streamlit

Gunakan Python 3.12 agar cocok dengan `scikit-learn==1.6.1` yang digunakan oleh artefak model. Di PowerShell, jalankan perintah berikut dari folder repository:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Aktivasi `.venv` tidak diperlukan. Aplikasi mencoba mengambil model dan laporan dari [Hugging Face](https://huggingface.co/mrards14/smart-cv-trash), lalu memakai folder `models/` lokal jika unduhan tidak tersedia.

## Struktur Repository

```text
smart-trash-cv/
├── app.py
├── requirements.txt
├── readme.md
├── docs/
│   └── Laporan_Proyek_ML_LMOP.md
├── models/                  # Model .keras/.joblib dan scaler
├── notebooks/               # EDA, persiapan data, desain, tuning, evaluasi
└── reports/
    ├── figures/             # Grafik evaluasi
    └── metrics/             # Metrik validation dan test
```

## Catatan Etika dan Batasan

- Dataset berasal dari sumber publik untuk keperluan akademik; hindari mengunggah gambar yang memuat alamat, label identitas, atau informasi pribadi.
- *Domain shift* seperti pencahayaan, latar, kondisi basah, dan objek yang bertumpuk dapat menurunkan akurasi.
- *False Positive* dapat mencemari fraksi daur ulang; *False Negative* dapat membuang material daur ulang sebagai residu. Gunakan hasil model sebagai bantuan sortir, bukan keputusan tanpa pemeriksaan.
