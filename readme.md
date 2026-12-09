## INFORMASI PROYEK

**Judul Proyek:**  
Penerapan Computer Vision dalam Klasifikasi Biner Citra Sampah Recyclable vs Non-Recyclable Guna Pemilahan Otomatis pada Bank Sampah

**Anggota Kelompok:**

| No | Nama Mahasiswa | NIM |
|:--:|---|---|
| 1 | Arie Dwi Sulistyo | 244311005 |
| 2 | Jimli Dwi Assiddiqi | 244311015 |

**Program Studi:** Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026/2027  Semester 5  
**Link GitHub Repository:** [https://github.com/ArDS1401/smart-trash-cv](https://github.com/ArDS1401/smart-trash-cv)  
**Link Video Pembahasan:** [URL Video (YouTube/Drive)]  
**SDG yang Dipilih:** [SDG 12 – Konsumsi dan Produksi yang Bertanggung Jawab (*Responsible Consumption and Production*)](https://sdgs.un.org/goals/goal12)  
**Target SDG yang Relevan:** [Target 12.5 – *By 2030, substantially reduce waste generation through prevention, reduction, recycling and reuse* (Pada tahun 2030, secara substansial mengurangi produksi limbah melalui pencegahan, pengurangan, daur ulang, dan penggunaan kembali)](https://sdgs.un.org/2030agenda)
## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan | 
| ----- | ----- | ----- | ----- | 
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 | 
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) | 
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) | 
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 | 

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘

```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **\[L\]**, **\[M\]**, **\[O\]**, atau **\[P\]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:

1. **\[L\]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas

2. **\[L\]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)

3. **\[L\]** Melakukan data preparation yang sesuai dengan karakteristik dataset

4. **\[M\]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):

   * Model baseline

   * Model machine learning / advanced

   * Model deep learning (**WAJIB**)

5. **\[O\]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)

6. **\[P\]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya

7. Melaporkan hasil eksperimen secara ilmiah dan sistematis

8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)

9. Menerapkan prinsip software engineering dalam pengembangan proyek

## 2. PROJECT OVERVIEW  **\[L\]**

### 2.1 Latar Belakang

**Isi bagian ini dengan:**

* Mengapa proyek ini penting?

* Permasalahan umum pada domain terkait (misal: kesehatan, pendidikan, keuangan, pertanian, NLP, computer vision, dll.)

* Manfaat proyek untuk pengguna, bisnis, atau penelitian

* Studi literatur atau referensi ilmiah (minimal 1–2 sumber wajib)

* Keterkaitan masalah dengan SDGs yang dipilih (dijabarkan di Bab 2.2)

**Contoh referensi (berformat APA/IEEE):**

> Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

Peningkatan volume timbulan sampah rumah tangga menjadi tantangan krusial bagi pengelolaan lingkungan perkotaan dan fasilitas **Bank Sampah**. Pada domain *Computer Vision* dan pengelolaan limbah, proses pemilahan antara sampah yang dapat didaur ulang (*recyclable*, seperti botol plastik, kaca, logam, kertas, dan kardus bersih) dengan sampah yang tidak dapat didaur ulang secara langsung di fasilitas daur ulang anorganik (*non-recyclable*, seperti sampah organik basah dan residu terkontaminasi) di banyak Bank Sampah masih dilakukan secara manual oleh petugas. Pemilahan manual membutuhkan waktu lama, rentan terhadap kelelahan dan subjektivitas manusia, serta menimbulkan risiko kesehatan kerja. Selain itu, tercampurnya sampah organik atau residu ke dalam fraksi *recyclable* menurunkan nilai jual material daur ulang akibat kontaminasi silang (tingkat penerimaan pilahan awal yang bersih sering kali hanya berkisar 30%).

Proyek **"Penerapan Computer Vision dalam Klasifikasi Biner Citra Sampah Recyclable vs Non-Recyclable Guna Pemilahan Otomatis pada Bank Sampah"** ini penting karena pemanfaatan *Computer Vision* berbasis *Machine Learning* (ML) dan *Deep Learning* (DL) memungkinkan otomatisasi identifikasi jenis sampah dari citra kamera secara cepat, konsisten, dan objektif. Manfaat proyek ini bagi operasional Bank Sampah dan masyarakat adalah mempercepat proses *pre-sorting* saat penerimaan setoran sampah, menekan tingkat kontaminasi pada fraksi daur ulang, serta mendukung pencapaian [SDG 12 Target 12.5](https://sdgs.un.org/goals/goal12). Studi oleh [Nnamoko et al. (2022)](https://www.mdpi.com/2412-3811/7/4/47) menunjukkan bahwa arsitektur *Convolutional Neural Network* (CNN) mampu memisahkan citra sampah padat rumah tangga menjadi kelas organik dan *recyclable* secara akurat pada dataset [Waste Classification Data](https://data.mendeley.com/datasets/n3gtgm9jxj/2). Sejalan dengan itu, penelitian [Bircanoğlu et al. (2018)](https://open.metu.edu.tr/handle/11511/67997), [Wang et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7411711/), dan [Yang & Thung (2016)](https://github.com/garythung/trashnet) membuktikan efektivitas ekstraksi fitur spasial dan *transfer learning* pada citra sampah untuk mendukung sistem pemilahan otomatis (*intelligent waste sorting*).

**Referensi Ilmiah (Format APA):**

> 1. Nnamoko, N., Barrowclough, J., & Procter, J. (2022). Solid Waste Image Classification Using Deep Convolutional Neural Network. *Informatics*, 7(4), 47. <https://www.mdpi.com/2412-3811/7/4/47>
>
> 2. Bircanoğlu, C., Atay, M., Beşer, F., Genç, Ö., & Kızrak, M. A. (2018). RecycleNet: Intelligent Waste Sorting Using Deep Neural Networks. In *2018 IEEE International Conference on Innovations in Intelligent Systems and Applications (INISTA)* (pp. 1–7). IEEE. <https://open.metu.edu.tr/handle/11511/67997>
>
> 3. Wang, T., Cai, Y., Liang, L., & Ye, D. (2020). A Multi-Level Approach to Waste Object Segmentation. *Sensors*, 20(14), 3816. <https://pmc.ncbi.nlm.nih.gov/articles/PMC7411711/>
>
> 4. Yang, M., & Thung, G. (2016). Classification of Trash for Recyclability Status. *CS229 Project Report*, Stanford University. <https://github.com/garythung/trashnet>

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen | Pertanyaan Panduan | Jawaban Anda | 
| ----- | ----- | ----- | 
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | [SDG 12 – Konsumsi dan Produksi yang Bertanggung Jawab (*Ensure sustainable consumption and production patterns*)](https://sdgs.un.org/goals/goal12) | 
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | **Target 12.5**: *"By 2030, substantially reduce waste generation through prevention, reduction, recycling and reuse"* (Pada tahun 2030, secara substansial mengurangi produksi limbah melalui pencegahan, pengurangan, daur ulang, dan penggunaan kembali), khususnya mendukung [Indikator 12.5.1 (*National recycling rate, tons of material recycled*)](https://know-sdgs.jrc.ec.europa.eu/sdg/12). | 
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Proses pemilahan sampah di tingkat rumah tangga dan Bank Sampah masih lambat dan kurang akurat sehingga material bernilai daur ulang (*recyclable*) sering tercampur dengan sampah organik/residu (*non-recyclable*). Pihak yang terdampak adalah petugas dan nasabah Bank Sampah, pengelola TPS3R, serta masyarakat di sekitar TPA akibat tingginya volume residu yang gagal didaur ulang. | 
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Karakteristik visual objek sampah (tekstur permukaan, pantulan cahaya, bentuk tepi, dan warna) sangat beragam sehingga tidak dapat diselesaikan dengan aturan pemrograman statis (*rule-based*). Model *Computer Vision* berbasis ML/DL mampu mempelajari pola representasi visual dari ribuan citra untuk mengotomatisasi keputusan klasifikasi biner (*Recyclable* vs *Non-Recyclable*) pada proses sortir awal di Bank Sampah. | 
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | **Kontribusi langsung:** Mempercepat proses identifikasi dan mengurangi kontaminasi silang antara sampah organik/residu dan sampah daur ulang di Bank Sampah. **Kontribusi tidak langsung:** Meningkatkan persentase tonase material yang layak didaur ulang sesuai [Indikator SDG 12.5.1](https://know-sdgs.jrc.ec.europa.eu/sdg/12) serta menekan volume timbulan sampah yang dibuang ke TPA. | 
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | **1. Risiko Bias (*Domain Shift*):** Dataset publik umumnya memiliki latar belakang yang bersih dan pencahayaan terkontrol, sehingga model berisiko mengalami penurunan akurasi pada sampah yang kotor, penyok, atau bertumpuk di kondisi nyata. **2. Privasi:** Kamera pemilah sampah berpotensi menangkap label resi/alamat paket, dokumen pribadi, atau bagian tubuh warga, sehingga sistem harus membatasi tangkapan citra pada area objek sampah dan tidak menyimpan informasi identitas pribadi. **3. Dampak Salah Prediksi:** *False Positive* (sampah *non-recyclable* diprediksi *recyclable*) mengontaminasi wadah daur ulang, sedangkan *False Negative* (sampah *recyclable* diprediksi *non-recyclable*) menyebabkan hilangnya material bernilai ekonomis ke jalur residu. | 

**Sumber ide:** Pengamatan terhadap permasalahan pemilahan sampah di lingkungan sekitar dan operasional Bank Sampah lokal, di mana pencampuran sampah organik/residu dengan sampah daur ulang masih tinggi sehingga menurunkan efisiensi daur ulang (rata-rata tingkat penerimaan pilahan yang benar baru sekitar 30%).

### 2.3 Ringkasan Alur Lifecycle Proyek

Jelaskan dalam 1 paragraf pendek bagaimana proyek Anda melewati tahap L → M → O → P (dan iterasi apa yang direncanakan).

Proyek pada repositori [ArDS1401/smart-trash-cv](https://www.google.com/search?q=https://github.com/ArDS1401/smart-trash-cv) ini diawali pada tahap **Learning Problem \[L\]** dengan merumuskan masalah pemilahan otomatis di Bank Sampah sebagai tugas *Computer Vision* klasifikasi biner citra (*Recyclable* vs *Non-Recyclable*) yang mendukung [SDG 12 Target 12.5](https://sdgs.un.org/goals/goal12), disertai eksplorasi dan *data preparation* (pembersihan mode warna RGB, *resizing*, ekstraksi fitur warna/tekstur, augmentasi, serta *stratified splitting* tanpa *data leakage*) pada dataset citra sampah ([Waste Classification Data](https://www.kaggle.com/datasets/techsash/waste-classification-data/), [MJU-Waste](https://github.com/realwecan/mju-waste), dan [TrashNet](https://huggingface.co/datasets/garythung/trashnet/viewer/default/train)). Selanjutnya pada tahap **Model Design \[M\]**, dirancang tiga model dengan *hypothesis space* dan *inductive bias* berbeda, yaitu *Logistic Regression* sebagai model *baseline* linear, *Random Forest Classifier* berbasis ekstraksi fitur HOG dan *Color Histogram* sebagai model *advanced*, serta *Convolutional Neural Network* (CNN / *Transfer Learning MobileNetV2*) sebagai model *deep learning*. Pada tahap **Optimization \[O\]**, model dilatih dengan meminimalkan *binary cross-entropy loss* (dan *Gini impurity* pada *Random Forest*) disertai pencarian *hyperparameter* (*Grid/Random Search* pada model ML serta eksperimen *learning rate*, *batch size*, dan regularisasi *Dropout* pada CNN) menggunakan *validation set*. Terakhir, pada tahap **Predict & Evaluate \[P\]**, performa ketiga model dievaluasi secara objektif pada *test set* menggunakan metrik Accuracy, Precision, Recall, F1-Score, dan ROC-AUC, di mana hasil *error analysis* akan digunakan sebagai umpan balik iterasi perbaikan menuju tahap **L**, **M**, atau **O** (misalnya penyesuaian *class weight*, penambahan variasi augmentasi pencahayaan, atau *fine-tuning* layer konvolusi).

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **\[L\]**

### 3.1 Problem Statements

Tuliskan 2–4 pernyataan masalah yang jelas dan spesifik.

**Contoh (universal):**

1. Model perlu mampu memprediksi nilai target dengan akurasi tinggi

2. Sistem harus dapat mengidentifikasi pola pada citra secara otomatis

3. Dataset memiliki noise sehingga perlu preprocessing yang tepat

4. Dibutuhkan model deep learning yang mampu belajar representasi fitur kompleks

**Problem Statements Proyek:**

1. Pemilahan sampah manual di Bank Sampah membutuhkan waktu lama dan rentan terhadap kesalahan manusia, sehingga diperlukan penerapan *Computer Vision* dengan model klasifikasi biner yang mampu memisahkan citra sampah **Recyclable** dan **Non-Recyclable** secara otomatis dengan tingkat akurasi dan F1-Score yang tinggi.

2. Citra sampah memiliki variasi resolusi, pencahayaan, orientasi, serta inkonsistensi mode warna (seperti adanya citra mode palet pada dataset mentah), sehingga diperlukan tahapan *data preparation* dan ekstraksi fitur yang tepat tanpa menimbulkan *data leakage*.

3. Model linear sederhana memiliki keterbatasan dalam menangkap pola spasial dan tekstur kompleks pada citra sampah, sehingga diperlukan perbandingan sistematis antara model *baseline* (*Logistic Regression*), model *advanced* (*Random Forest*), dan model *deep learning* (CNN / *Transfer Learning*) untuk menemukan arsitektur dengan *inductive bias* paling sesuai.

4. Kesalahan prediksi berupa *False Positive* (sampah non-daur ulang masuk ke kategori daur ulang) dapat mengontaminasi material di Bank Sampah, sedangkan *False Negative* mengurangi volume material yang berhasil didaur ulang, sehingga model harus dioptimalkan untuk menyeimbangkan *Precision* dan *Recall* guna mendukung [Target SDG 12.5](https://sdgs.un.org/goals/goal12).

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | **Klasifikasi Biner Citra (*Binary Image Classification*)**: Memprediksi label kelas biner (`0` atau `1`) dari input citra berwarna RGB (ukuran Tinggi × Lebar × 3 channel warna), di mana label **`1` = Recyclable** (sampah dapat didaur ulang) dan label **`0` = Non-Recyclable** (sampah organik atau residu yang tidak dapat didaur ulang). |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | **Fungsi Objektif Matematis:** Meminimalkan nilai kesalahan prediksi menggunakan **Binary Cross-Entropy Loss (Log-Loss)** dengan rumus rata-rata `-(y * log(p) + (1 - y) * log(1 - p))` pada model *Logistic Regression* dan *Deep Learning* (CNN), serta meminimalkan nilai **Gini Impurity** pada percabangan pohon *Random Forest*. **Metrik Keberhasilan Utama:** **F1-Score**, **Precision**, dan **Recall** (untuk menjaga keseimbangan antara pencegahan kontaminasi wadah daur ulang dan penyelamatan material bernilai jual), dilengkapi **Accuracy** dan **ROC-AUC**. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | **Jenis Data:** Citra digital berwarna (RGB format `.jpg`/`.png`). **Sumber & Ukuran:** (1) [Waste Classification Data – Sashaank Sekar (Kaggle)](https://www.kaggle.com/datasets/techsash/waste-classification-data/) / [Kurasi Mendeley Data](https://data.mendeley.com/datasets/n3gtgm9jxj/2) berukuran **~427 MB** dengan **25.077 citra** (22.564 *train* dan 2.513 *test*; terdiri dari 13.966 *Organic/Non-Recyclable* dan 11.111 *Recyclable*, atau 24.705 citra RGB bersih setelah pembersihan 372 citra mode palet); (2) [MJU-Waste (GitHub)](https://github.com/realwecan/mju-waste) berisi **2.475 pasang citra** RGB-D sampah (1.485 *train*, 248 *val*, 742 *test*); serta (3) [TrashNet Dataset (Hugging Face)](https://huggingface.co/datasets/garythung/trashnet/viewer/default/train) / [GitHub TrashNet](https://github.com/garythung/trashnet) berisi **2.527 citra** dalam 6 kelas (*glass, paper, cardboard, plastic, metal, trash*). **Asumsi Data:** Sampel citra diasumsikan *independent and identically distributed* (i.i.d.) dengan proporsi kelas pada *training*, *validation*, dan *test set* dijaga tetap seimbang (~55,7% *Non-Recyclable* : ~44,3% *Recyclable*) melalui pembagian terstratifikasi (*stratified splitting*). |

### 3.3 Goals

Tujuan harus spesifik, terukur, dan selaras dengan problem statement.
**Contoh tujuan:**

1. Membangun model ML untuk memprediksi variabel target dengan akurasi > 80%

2. Mengukur performa tiga pendekatan model (baseline, advanced, deep learning)

3. Menentukan model terbaik berdasarkan metrik evaluasi yang relevan

4. Menghasilkan sistem yang dapat bekerja secara reproducible

> Sertakan minimal satu goal yang menunjukkan kontribusi terhadap target SDG yang dipilih (Bab 2.2).

**Goals Proyek:**

1. Membangun model *Computer Vision* untuk klasifikasi biner citra sampah (*Recyclable* vs *Non-Recyclable*) yang mampu mencapai **Accuracy > 85%** dan **F1-Score** >= **0,85** pada *test set*.

2. Mengimplementasikan dan membandingkan performa tiga pendekatan model (**Model 1 Baseline**: *Logistic Regression*, **Model 2 Advanced**: *Random Forest Classifier*, dan **Model 3 Deep Learning**: *Convolutional Neural Network / Transfer Learning MobileNetV2*) dari segi metrik evaluasi serta efisiensi waktu komputasi.

3. Menentukan model terbaik berdasarkan analisis komprehensif terhadap *F1-Score*, *Precision*, *Recall*, *ROC-AUC*, dan kesesuaian *inductive bias* terhadap karakteristik data citra sampah.

4. Menghasilkan sistem dan *pipeline* eksperimen yang *reproducible* pada repositori [ArDS1401/smart-trash-cv](https://www.google.com/search?q=https://github.com/ArDS1401/smart-trash-cv) guna mendukung otomatisasi pemilahan sampah pada Bank Sampah sebagai kontribusi nyata terhadap [SDG 12 Target 12.5](https://sdgs.un.org/goals/goal12) dalam menekan tingkat kontaminasi material daur ulang dan mengurangi timbulan residu ke TPA.

### 3.4 Solution Approach  **\[M\]**

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:

#### **Model 1 – Baseline Model**

Model sederhana sebagai pembanding dasar.
**Pilihan model:**

* Linear Regression (untuk regresi)

* Logistic Regression (untuk klasifikasi)

* K-Nearest Neighbors (KNN)

* Decision Tree

* Naive Bayes

**Model Baseline yang Dipilih:** **Logistic Regression**

**Alasan Pemilihan:** *Logistic Regression* dipilih sebagai model *baseline* karena merupakan pengklasifikasi biner probabilistik dengan kompleksitas komputasi rendah dan batas keputusan linear (*linear decision boundary*). Dengan menggunakan input berupa fitur statistik warna dasar (histogram warna RGB/HSV atau piksel citra yang telah direduksi), model ini memberikan tolok ukur dasar (*lower-bound benchmark*) untuk mengetahui seberapa baik klasifikasi sampah dapat dilakukan hanya dengan pemisahan linear sebelum menerapkan model non-linear dan *deep learning*.

#### **Model 2 – Advanced / ML Model**

Model machine learning yang lebih kompleks.
**Pilihan model:**

* Random Forest

* Gradient Boosting (XGBoost, LightGBM, CatBoost)

* Support Vector Machine (SVM)

* Ensemble methods

* Clustering (K-Means, DBSCAN) - untuk unsupervised

* PCA / dimensionality reduction (untuk preprocessing)

**Model Advanced yang Dipilih:** **Random Forest Classifier** (dikombinasikan dengan ekstraksi fitur *Histogram of Oriented Gradients* / HOG dan *Color Histogram*)

**Alasan Pemilihan:** *Random Forest* merupakan algoritma *ensemble* berbasis *bagging* dari banyak pohon keputusan (*decision trees*) yang mampu mempelajari batas keputusan non-linear serta interaksi kompleks antara fitur bentuk/tepi objek (HOG) dan distribusi warna (HSV/RGB). Dibandingkan *Logistic Regression*, *Random Forest* lebih tangguh terhadap *noise* pada latar belakang citra, tidak sensitif terhadap skala fitur, serta memiliki mekanisme pengurangan variansi (*variance reduction*) untuk menekan risiko *overfitting*.

#### **Model 3 – Deep Learning Model (WAJIB)**

Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**
**A. Tabular Data:**

* Multilayer Perceptron (MLP) / Neural Network

* Minimum: 2 hidden layers

* Contoh: prediksi harga, klasifikasi binary/multiclass

**B. Image Data:**

* CNN sederhana (minimum 2 convolutional layers) **ATAU**

* Transfer Learning (ResNet, VGG, MobileNet, EfficientNet) - **recommended**

* Contoh: klasifikasi gambar, object detection

**C. Text Data:**

* LSTM/GRU (minimum 1 layer) **ATAU**

* Embedding + Dense layers **ATAU**

* Pre-trained model (BERT, DistilBERT, Word2Vec)

* Contoh: sentiment analysis, text classification

**D. Time Series:**

* LSTM/GRU untuk sequential prediction

* Contoh: forecasting, anomaly detection

**E. Recommender Systems:**

* Neural Collaborative Filtering (NCF)

* Autoencoder-based Collaborative Filtering

* Deep Matrix Factorization

**Minimum Requirements untuk Deep Learning:**

* ✅ Model harus training minimal 10 epochs

* ✅ Harus ada plot loss dan accuracy/metric per epoch

* ✅ Harus ada hasil prediksi pada test set

* ✅ Training time dicatat (untuk dokumentasi)

**Tidak Diperbolehkan:**

* ❌ Copy-paste kode tanpa pemahaman

* ❌ Model tidak di-train (hanya define arsitektur)

* ❌ Tidak ada evaluasi pada test set

**Model Deep Learning yang Dipilih:** **Convolutional Neural Network (CNN) berbasis Transfer Learning (MobileNetV2)**

**Alasan Pemilihan:** Sesuai karakteristik **B. Image Data**, arsitektur CNN memiliki *inductive bias* berupa *spatial locality* dan *translation invariance* yang mampu mengekstrak representasi fitur visual secara hierarkis (mulai dari tepi dan tekstur lokal hingga bentuk utuh objek sampah) langsung dari piksel citra. Pendekatan *Transfer Learning* menggunakan **MobileNetV2** (*pre-trained* pada ImageNet) dipilih karena menggunakan *depthwise separable convolutions* yang ringan dan efisien untuk dilatih di Google Colab/Kaggle (minimal >= 10 epochs), namun memberikan akurasi tinggi dan kecepatan inferensi yang sangat ideal untuk skenario penerapan *Computer Vision* di Bank Sampah.

## 4. DATA UNDERSTANDING  **[L]**

### 4.1 Informasi Dataset

#### 4.1.1. Waste Classification Data

**Sumber Dataset:**  
Dataset diperoleh dari repositori publik **Kaggle** pada proyek *Waste Classification Data* oleh Sashaank Sekar.  
- **URL**: [https://www.kaggle.com/datasets/techsash/waste-classification-data/](https://www.kaggle.com/datasets/techsash/waste-classification-data/)
- **Lisensi**: CC BY-SA 4.0 (*Creative Commons Attribution-ShareAlike 4.0 International*)

**Deskripsi Dataset:**

- **Jumlah baris (rows / sampel citra)**: 25.077 citra mentah.
- **Jumlah kolom (columns/features)**: Terdiri dari **data piksel citra RGB** dan **2 label kelas folder** (`O`: *Organic*, `R`: *Recyclable*) yang diturunkan menjadi **8 kolom metadata** (termasuk target biner `0`/`1`).
- **Tipe data**: Image Data (Citra Digital RGB, mencakup 372 citra non-RGB sebelum standardisasi warna).
- **Ukuran dataset**: ± 427 MB.
- **Format file**: `.jpg`.

---

#### 4.1.2. TrashNet Dataset

**Sumber Dataset:**  
Dataset diperoleh dari repositori publik **GitHub** pada proyek *TrashNet* oleh Gary Thung dan Mindy Yang (Stanford CS 229).  
- **URL**: [https://github.com/garythung/trashnet](https://github.com/garythung/trashnet)
- **Lisensi**: MIT License

**Deskripsi Dataset:**

- **Jumlah baris (rows / sampel citra)**: 2.527 citra mentah.
- **Jumlah kolom (columns/features)**: Terdiri dari **data piksel citra RGB** dan **6 label kelas folder** (*paper, glass, plastic, metal, cardboard, trash*) yang diturunkan menjadi **8 kolom metadata** (termasuk target biner `0`/`1`).
- **Tipe data**: Image Data (Citra Digital RGB).
- **Ukuran dataset**: ± 42,8 MB.
- **Format file**: `.jpg`.

---

#### 4.1.3. MJU-Waste Dataset v1.0

**Sumber Dataset:**  
Dataset diperoleh dari repositori publik **GitHub** pada proyek *MJU-Waste* oleh Tao Wang et al. (*Minjiang University*).  
- **URL**: [https://github.com/realwecan/mju-waste](https://github.com/realwecan/mju-waste)
- **Lisensi**: MIT License

**Deskripsi Dataset:**

- **Jumlah baris (rows / sampel citra)**: **2.475 citra bersih** (`JPEGImages`).
- **Jumlah kolom (columns/features)**: Terdiri dari **citra RGB**, *depth map*, dan *segmentation mask*, dengan **citra RGB** diambil dan diturunkan menjadi **8 kolom metadata** (target biner `1`: *Recyclable*).
- **Tipe data**: Image Data (Citra Digital RGB).
- **Ukuran dataset**: ± 1,45 GB (arsip lengkap multi-modalitas).
- **Format file**: `.jpg` (citra RGB), `.png` (*depth map* & masker segmentasi), dan `.txt` (indeks partisi).

**Distribusi Sampel Citra RGB Mentah Berdasarkan Sumber Dataset:**

| Sumber Dataset | Jumlah Citra Mentah | Persentase | Citra Bersih (Pasca-Deduplikasi) |
|:---|:---:|:---:|:---:|
| **Waste Classification (Kaggle)** | 25.077 | 83,37% | 24.751 |
| **TrashNet (GitHub)** | 2.527 | 8,40% | 2.524 |
| **MJU-Waste (Google Drive)** | 2.475 | 8,23% | 2.475 |
| **Total Keseluruhan** | **30.079** | **100,00%** | **29.750** |

> *Catatan: Arsip mentah MJU-Waste memuat total 7.425 berkas, namun 4.950 berkas di antaranya merupakan peta kedalaman (`DepthImages`) dan masker segmentasi (`SegmentationClass`) sehingga hanya 2.475 citra warna RGB pada folder `JPEGImages` yang digunakan.*

---

### 4.2 Deskripsi Fitur

Jelaskan setiap fitur/kolom yang ada dalam dataset.
**Contoh tabel:**
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| id | Integer | ID unik data | 1, 2, 3 |
| age | Integer | Usia (tahun) | 25, 30, 45 |
| income | Float | Pendapatan (juta) | 5.5, 10.2 |
| category | Categorical | Kategori produk | A, B, C |
| text | String | Teks ulasan | "Produk bagus..." |
| image | Image | Citra 224x224 RGB | Array 224x224x3 |
| label | Categorical | Label target | 0, 1 atau "positif", "negatif" |

**[Buat tabel deskripsi fitur Anda di sini]**

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| `image` | Image (3D Array) | Citra digital sampah dalam ruang warna RGB 3-channel | Array `(H, W, 3)` dengan intensitas `0–255` |
| `filename` | String | Nama berkas citra `.jpg` yang telah tervalidasi | `"O_12568.jpg"`, `"cardboard12.jpg"` |
| `filepath` | String | Lokasi path berkas citra pada direktori penyimpanan sistem | `"/content/data/converted_rgb/..."` |
| `source` | Categorical | Nama repositori sumber dataset asal | `"Waste_Classification"`, `"TrashNet"`, `"MJU_Waste"` |
| `raw_class` | Categorical | Nama kelas atau kategori asli dari folder dataset sumber | `"O"`, `"R"`, `"plastic"`, `"JPEGImages"` |
| `width` | Integer | Lebar resolusi citra dalam satuan piksel | `225`, `259`, `512` |
| `height` | Integer | Tinggi resolusi citra dalam satuan piksel | `183`, `194`, `384` |
| `target` *(target)* | Integer (Binary) | Label target numerik untuk klasifikasi biner | `0` (*Non-Recyclable*), `1` (*Recyclable*) |
| `severity_label` *(target)* | Categorical | Label deskriptif kelas target hasil pemetaan biner | `"Non-Recyclable"`, `"Recyclable"` |

---

### 4.3 Kondisi Data

Berdasarkan hasil pemindaian terprogram pada seluruh 35.029 citra gabungan[cite: 19], ditemukan kondisi dan permasalahan data sebagai berikut:

- **Missing Values:** **Sangat minim / hampir tidak ada**. Hanya terdapat **1 file** yang terdeteksi *corrupted* atau bermasalah dari total 35.029 citra.
- **Duplicate Data:** **Ada, sebanyak 336 citra duplikat (0,96% dari total data gabungan)** berdasarkan pemeriksaan nilai *hash* MD5 yang identik antar file. Citra duplikat ini dibersihkan pada tahap *Data Cleaning* untuk mencegah kebocoran data (*data leakage*) antar subset.
- **Outliers:** **Ada, pada atribut dimensi resolusi (`width`, `height`) dan `aspect_ratio`**. Mayoritas citra berada pada rentang kuartil 25%–75% (`width` 225–512 px, `height` 183–384 px). Namun, ditemukan nilai ekstrem (*outliers*) dengan rasio aspek (*aspect ratio*) mencapai **8,70** maupun ukuran file maksimum hingga **559,59 KB**, sehingga proses penyeragaman ukuran (*resizing*) mutlak diperlukan sebelum masuk ke tahap pemodelan.
- **Imbalanced Data:** **Ada (ketidakseimbangan kelas ringan / *mild imbalance*)** dengan total **14.103 citra Non-Recyclable (40,3%)** berbanding **20.926 citra Recyclable (59,7%)**. Kondisi ini dikelola melalui strategi *stratified splitting*, penyesuaian bobot kelas (*class weight*), serta penggunaan metrik evaluasi **F1-Score**.
- **Noise & Variasi Lingkungan:** **Ada**. Citra gabungan memiliki latar belakang yang beragam (seperti kondisi ruangan, alam, meja, hingga variasi pencahayaan dan sudut ambil gambar).
- **Data Quality Issues:** **Inkonsistensi Mode Warna (*Color Mode*)**. Sebagian kecil citra menggunakan format selain standar RGB 3-channel, yang memerlukan penanganan konversi otomatis agar tidak menimbulkan *error* dimensi matriks saat ekstraksi fitur maupun pelatihan model CNN.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Sampel citra diasumsikan *independent and identically distributed* (i.i.d.). Potensi *data leakage* diantisipasi dengan mendeteksi dan menghapus duplikat *hash* MD5 serta memastikan proses *scaling* atau normalisasi hanya diterapkan setelah pemisahan data latih dan uji.

---

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

### Visualisasi 1: Distribusi Kelas Citra Sampah (Non-Recyclable vs Recyclable)
![Distribusi Kelas Citra Sampah](reports/figures/01_class_distribution.png)

**Insight:**  
Berdasarkan grafik batang di atas, kelas **Non-Recyclable (0)** memiliki jumlah sampel sebanyak **14.103 citra (40,3%)**, sedangkan kelas **Recyclable (1)** berjumlah **20.926 citra (59,7%)**. Ketidakseimbangan kelas ini menunjukkan bahwa evaluasi performa model tidak boleh hanya bergantung pada *Accuracy*, melainkan wajib dilengkapi dengan **Precision, Recall, dan F1-Score**, serta pembagian data harus menggunakan teknik **Stratified Split** agar proporsi kelas tetap terjaga di setiap subset.

### Visualisasi 2: Sebaran Resolusi Citra (Width vs Height) dan Deteksi Outliers Rasio Aspek
![Sebaran Resolusi Citra](reports/figures/02_image_resolution_outliers.png)

**Insight:**  
Plot sebaran (*scatter plot*) di sebelah kiri memperlihatkan variasi sebaran dimensi piksel dari gabungan berbagai sumber dataset eksternal. Sementara itu, *boxplot* di sebelah kanan mendeteksi sejumlah titik *outliers* dengan *aspect ratio* ekstrem (mencapai batas atas hingga 8,70). Temuan ini memperkuat alasan mengapa tahap *Data Transformation* wajib menerapkan proses **Resizing** ke dimensi seragam (misalnya `224x224` piksel) agar ukuran tensor input ke model menjadi konsisten.

#### Visualisasi 3: Sampel Citra Dataset per Kelas (Non-Recyclable vs Recyclable)
![Sampel Citra Dataset per Kelas](reports/figures/03_sample_images_grid.png)

**Insight:**  
Dari perbandingan sampel visual kedua kelas, terlihat perbedaan karakteristik warna dan struktur bentuk yang jelas:
1. **Kelas Non-Recyclable (0)** (baris atas: sayuran, buah jeruk, daun, biji-bijian) didominasi oleh tekstur organik yang tidak beraturan serta spektrum warna hangat/alami (cokelat, hijau daun, oranye).
2. **Kelas Recyclable (1)** (baris bawah: botol plastik, gelas kaca, serpihan plastik biru, kemasan) memiliki garis tepi geometris yang tegas, permukaan yang memantulkan cahaya (kilap plastik/kaca), serta kontras warna buatan yang tajam.
Perbedaan karakteristik ini memvalidasi keputusan desain fitur pada proyek kami, yaitu menggabungkan **Color Histogram** (untuk menangkap perbedaan spektrum warna organik vs anorganik) dan **HOG / Convolutional Layers** (untuk menangkap pola garis tepi geometris pada objek daur ulang).

## 5. DATA PREPARATION  **\[L\]**

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data yang dilakukan.

### 5.1 Data Cleaning

**Aktivitas:**

* Handling missing values

* Removing duplicates

* Handling outliers

* Data type conversion
  **Contoh:**

```
Missing Values:
- Fitur 'age' memiliki 50 missing values (5% dari data)
- Strategi: Imputasi dengan median karena distribusi skewed
- Alasan: Median lebih robust terhadap outliers dibanding mean

```

**\[Jelaskan langkah-langkah data cleaning yang Anda lakukan\]**

```
1. Validasi Direktori & Integritas Berkas Citra:
  - Menyaring hanya direktori citra RGB yang valid, lalu memeriksa keterbacaan seluruh file.
2. Standarisasi Ruang Warna (RGB 3-Channel):
  - Mengonversi citra berformat non-RGB (mode palet `P`, transparan `RGBA`, dan *grayscale* `L`) ke standar RGB 3-channel serta menyimpan hasil konversinya agar tidak memicu error decoding pada pipeline TensorFlow.
3. Penghapusan Duplikat:
  - Melakukan pengecekan MD5 hash pada byte piksel RGB setiap citra untuk menghapus citra duplikat identik yang berpotensi menyebabkan bias evaluasi atau kebocoran data (data leakage) lintas partisi.
```

### 5.2 Feature Engineering

**Aktivitas:**

* Creating new features

* Feature extraction

* Feature selection

* Dimensionality reduction

**\[Jelaskan feature engineering yang Anda lakukan\]**

Pada tahap ini dilakukan pembentukan label target biner serta ekstraksi fitur numerik terstruktur dari citra sampah untuk kebutuhan pelatihan model *Machine Learning* klasik:

1. **Creating New Features (*Target Derivation*):**
   - Menyeragamkan seluruh label kategori asal dari tiga repositori dataset ke dalam variabel target klasifikasi biner baru (`target` $\in \{0, 1\}$) beserta label deskriptifnya (`severity_label`):
     - **Kelas `0` (*Non-Recyclable*):** Dipetakan dari kategori `O` (*Organic*) pada *Waste Classification Data* dan kategori `trash` pada *TrashNet* (total **13.788 citra**).
     - **Kelas `1` (*Recyclable*):** Dipetakan dari kategori `R` (*Recyclable*) pada *Waste Classification Data*, lima kategori daur ulang (`cardboard`, `glass`, `metal`, `paper`, `plastic`) pada *TrashNet*, serta seluruh citra pada folder `JPEGImages` *MJU-Waste* (total **15.962 citra**).

2. **Feature Extraction (Vektor Fitur Klasik 6.180 Dimensi):**
   - Setiap citra diseragamkan ukurannya menjadi $224 \times 224$ piksel dan diekstrak menjadi vektor fitur numerik bertipe `float32` dengan total **6.180 fitur**:
     - **Color Histogram RGB (96 fitur — indeks `0:96`):** Menghitung distribusi intensitas warna pada 3 kanal warna (B, G, R) dengan masing-masing 32 *bins* ($3 \times 32 = 96$ fitur) yang dinormalisasi menggunakan `cv2.normalize`. Fitur ini digunakan secara khusus sebagai input **Model 1 (*Baseline Logistic Regression*)**.
     - **Histogram of Oriented Gradients / HOG (6.084 fitur — indeks `96:6180`):** Mengekstrak informasi bentuk, kontur, dan gradien tepi objek pada citra *grayscale* menggunakan `skimage.feature.hog` (`orientations=9`, `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`). Gabungan **96 fitur warna + 6.084 fitur HOG (total 6.180 fitur)** digunakan oleh **Model 2 (*Advanced Random Forest*)**.

---

### 5.3 Data Transformation

**Untuk Data Tabular:**

* Encoding (Label Encoding, One-Hot Encoding, Ordinal Encoding)

* Scaling (Standardization, Normalization, MinMaxScaler)

**Untuk Data Text:**

* Tokenization

* Lowercasing

* Removing punctuation/stopwords

* Stemming/Lemmatization

* Padding sequences

* Word embedding (Word2Vec, GloVe, fastText)

**Untuk Data Image:**

* Resizing

* Normalization (pixel values 0-1 atau -1 to 1)

* Data augmentation (rotation, flip, zoom, brightness, etc.)

* Color space conversion

**Untuk Time Series:**

* Creating time windows

* Lag features

* Rolling statistics

* Differencing

**\[Jelaskan transformasi yang Anda lakukan\]**

1. **Transformasi Data Tabular (`StandardScaler`):**
   - Matriks fitur klasik mentah berukuran `(20825, 6180)` distandardisasi menggunakan `StandardScaler()` ($\mu = 0, \sigma = 1$) agar seluruh fitur histogram warna dan gradien HOG memiliki skala seragam sebelum dilatih pada algoritma berbasis optimasi gradien (*Logistic Regression*).
   - Proses `fit_transform()` dijalankan **hanya pada `X_train_raw`**, sedangkan `X_val_raw` `(4462, 6180)` dan `X_test_raw` `(4463, 6180)` hanya dikenai `transform()`. Seluruh matriks hasil transformasi disimpan ke `classical_features.npz` dan objek *scaler* disimpan ke `standard_scaler.joblib`.

2. **Transformasi & Augmentasi Data Image (`tf.data` Pipeline):**
   - **Color Space Conversion & Resizing:** Sebanyak 372 citra non-RGB dikonversi menjadi RGB 3-channel pada tahap pembersihan, kemudian seluruh citra diubah ukurannya menjadi `(224, 224, 3)` dengan konfigurasi `BATCH_SIZE = 32` dan `prefetch(tf.data.AUTOTUNE)`.
   - **Normalization:** Intensitas piksel `[0, 255]` dinormalisasi ke rentang **`[-1.00, 1.00]`** menggunakan `tf.keras.applications.mobilenet_v2.preprocess_input` agar sesuai dengan distribusi pralatih arsitektur *MobileNetV2*.
   - **Data Augmentation (*Training Only*):** Diterapkan secara *on-the-fly* hanya pada `train_ds` (`seed=42`) menggunakan lapisan `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.2)`, `RandomZoom(0.15)`, dan `RandomContrast(0.15)` untuk memperkaya variasi orientasi serta pencahayaan objek sampah, sementara `val_ds` dan `test_ds` dibiarkan tanpa augmentasi.

---

### 5.4 Data Splitting

**Strategi pembagian data:**

```
- Training set: [X]% ([jumlah] samples)
- Validation set: [X]% ([jumlah] samples) - jika ada
- Test set: [X]% ([jumlah] samples)

```

**Contoh:**

```
Menggunakan stratified split untuk mempertahankan distribusi kelas:
- Training: 80% (8000 samples)
- Test: 20% (2000 samples)
- Random state: 42 untuk reproducibility

```

> **Penting:** Test set hanya digunakan **sekali** pada tahap P (evaluasi akhir). Tuning pada tahap O hanya boleh memakai validation set / cross-validation. Fit scaler/encoder hanya pada data training untuk menghindari data leakage.

**\[Jelaskan strategi splitting Anda dan alasannya\]**

```
Dataset dibagi menjadi tiga partisi terpisah dengan random_state = 42 untuk menjamin reproducibility:
- Training set   : 70% (20.825 samples) -> Non-Recyclable: 9.652 | Recyclable: 11.173
- Validation set : 15% (4.462 samples)  -> Non-Recyclable: 2.068 | Recyclable: 2.394
- Test set       : 15% (4.463 samples)  -> Non-Recyclable: 2.068 | Recyclable: 2.395
```

> Pembagian dataset dilakukan **sebelum** proses *feature scaling* dan perhitungan bobot kelas menggunakan fungsi `train_test_split` dua tahap (`70% : 30%`, lalu `30%` dibagi `50% : 50%` menjadi `15%` validasi dan `15%` uji). Stratifikasi diterapkan pada kolom gabungan **`source + "_" + target`** agar setiap partisi (`train_meta.csv`, `val_meta.csv`, dan `test_meta.csv`) memiliki proporsi sampel yang identik baik dari sisi asal repositori maupun kelas biner (*46,35% Non-Recyclable* dan *53,65% Recyclable*).

---

### 5.5 Data Balancing (jika diperlukan)

**Teknik yang digunakan:**

* SMOTE (Synthetic Minority Over-sampling Technique)

* Random Undersampling

* Class weights

* Ensemble sampling

**\[Jelaskan jika Anda melakukan data balancing\]**

Setelah penggabungan tiga sumber dataset, proporsi kelas pada *training set* tergolong relatif seimbang (**46,35% *Non-Recyclable*** berbanding **53,65% *Recyclable***). 
Oleh karena itu, penyeimbangan data dilakukan tanpa menduplikasi atau menghapus sampel fisik, melainkan menggunakan pembobotan kelas otomatis (`compute_class_weight(class_weight="balanced")`) yang dihitung **hanya dari label training (`y_train`)** dan disimpan ke `class_weights.json`:

- **Class Weight `0` (*Non-Recyclable*):** **`1.0788`** (memberikan penalti kesalahan sedikit lebih besar karena jumlah sampelnya lebih sedikit).
- **Class Weight `1` (*Recyclable*):** **`0.9319`** (menyesuaikan penalti secara proporsional terhadap kelas mayoritas).

---

### 5.6 Ringkasan Data Preparation

**Per langkah, jelaskan:**

1. **Data Cleaning**
   - **Apa yang dilakukan:** Menyaring direktori citra RGB yang valid dari 3 sumber dataset (30.079 citra mentah), memeriksa integritas file (0 rusak), mengonversi 372 citra non-RGB ke RGB 3-channel, serta menghapus 329 citra duplikat identik hingga tersisa **29.750 citra bersih**.
   - **Mengapa penting:** Mencegah *error* pembacaan dimensi kanal warna pada *pipeline* TensorFlow serta menghilangkan risiko kebocoran data (*data leakage*) akibat gambar kembar identik yang masuk ke partisi *train* dan *test*.
   - **Bagaimana implementasinya:** Memvalidasi file dengan `PIL.Image`, mengonversi mode warna selain `RGB` ke `/content/data/converted_rgb/`, dan menyaring duplikat berdasarkan nilai *hash* MD5 dari *byte* piksel RGB.

2. **Feature Engineering & Target Derivation**
   - **Apa yang dilakukan:** Menyeragamkan 8 label kategori asal menjadi label biner `0` (*Non-Recyclable*) dan `1` (*Recyclable*), serta mengekstrak **6.180 fitur numerik** (96 fitur *Color Histogram RGB* dan 6.084 fitur *HOG*) untuk setiap citra.
   - **Mengapa penting:** Menyelaraskan skema label yang berbeda antar-dataset serta menyediakan representasi fitur distribusi warna dan bentuk tepi objek bagi model *Machine Learning* klasik.
   - **Bagaimana implementasinya:** Pemetaan aturan berbasis folder sumber (`O`/`trash` -> `0`; `R`/material daur ulang/`MJU-Waste` -> `1`), serta ekstraksi histogram 32 *bins* per kanal (`OpenCV`) dan gradien tepi HOG (`scikit-image`) pada citra 224 x 224.

3. **Data Splitting**
   - **Apa yang dilakukan:** Membagi 29.750 citra bersih menjadi **20.825 *Training* (70%)**, **4.462 *Validation* (15%)**, dan **4.463 *Test* (15%)** sebelum transformasi statistik dilakukan.
   - **Mengapa penting:** Memastikan evaluasi hyperparameter pada *validation set* berlangsung objektif serta menjaga *test set* terisolasi sepenuhnya untuk pengujian akhir.
   - **Bagaimana implementasinya:** Menggunakan `train_test_split` (`random_state=42`) dengan stratifikasi gabungan kolom `source + "_" + target`, lalu menyimpan metadata masing-masing partisi ke `train_meta.csv`, `val_meta.csv`, dan `test_meta.csv`.

4. **Data Transformation & Augmentation**
   - **Apa yang dilakukan:** Melakukan standardisasi skala (`StandardScaler`) pada 6.180 fitur klasik, serta mengubah ukuran citra ke `(224, 224, 3)`, menormalisasi nilai piksel ke `[-1.00, 1.00]`, dan menerapkan augmentasi spasial/warna pada *pipeline* citra *training*.
   - **Mengapa penting:** Mempercepat konvergensi model linier, menyesuaikan skala input citra dengan bobot pralatih *MobileNetV2*, dan meningkatkan ketahanan model terhadap variasi orientasi maupun pencahayaan.
   - **Bagaimana implementasinya:** Menjalankan `fit_transform` `StandardScaler` hanya pada `X_train_raw` (`classical_features.npz`), serta menyusun *pipeline* `tf.data.Dataset` dengan `mobilenet_v2.preprocess_input` dan layer `RandomFlip`, `RandomRotation`, `RandomZoom`, serta `RandomContrast` khusus `train_ds`.

5. **Data Balancing**
   - **Apa yang dilakukan:** Menghitung bobot kelas seimbang untuk fungsi kerugian (*loss function*), menghasilkan bobot **`1.0788`** untuk kelas `0` (*Non-Recyclable*) dan **`0.9319`** untuk kelas `1` (*Recyclable*).
   - **Mengapa penting:** Mengatasi selisih proporsi kelas (*46,35% vs 53,65%*) agar model tidak bias memprediksi kelas mayoritas tanpa merusak distribusi asli data validasi dan pengujian.
   - **Bagaimana implementasinya:** Menggunakan `compute_class_weight(class_weight="balanced")` secara eksklusif pada `y_train` dan menyimpan hasilnya ke berkas `class_weights.json`.

## 6. MODELING  **\[M + O\]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design \[M\]** (sub-bagian .1–.3) dan **Optimization \[O\]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **\[M\]**

**Nama Model: Logistic Regression** 

**Teori Singkat:**

*Logistic Regression* adalah algoritma klasifikasi biner probabilistik yang menghitung kombinasi linear dari vektor fitur input $z = \mathbf{w}^\top \mathbf{x} + b$, kemudian memetakannya ke dalam rentang probabilitas $[0, 1]$ menggunakan fungsi aktivasi *sigmoid*:

$$P(y = 1 \mid \mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$$

Parameter bobot $\mathbf{w}$ dan bias $b$ dipelajari dengan meminimalkan *Binary Cross-Entropy Loss* (*log-loss*) yang disertai penalti regularisasi L2. Kelas prediksi ditentukan dengan membandingkan probabilitas keluaran terhadap ambang batas keputusan (*decision threshold*), secara bawaan $\tau = 0,5$.

**Alasan Pemilihan:**

- Sederhana, sangat cepat dilatih pada CPU tanpa memerlukan GPU, dan koefisien bobotnya mudah diinterpretasikan.
- Menggunakan 96 fitur **Color Histogram RGB** sebagai representasi visual dasar, sehingga berfungsi sebagai tolak ukur batas bawah (*lower-bound benchmark*) untuk mengukur seberapa jauh pemisahan linear berbasis warna mampu membedakan sampah *Recyclable* dan *Non-Recyclable* sebelum beralih ke model non-linear dan *Deep Learning*.

#### 6.1.2 Hypothesis Space & Inductive Bias  **\[M\]**

* **Model family / arsitektur:** Model linear probabilistik (*Generalized Linear Model* dengan fungsi *link logit*).

* **Hypothesis space:** Himpunan seluruh fungsi pemisah linear berbentuk *hyperplane* di ruang fitur berdimensi 96: $$\mathcal{H} = \{ h(\mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) \mid \mathbf{w} \in \mathbb{R}^{96}, \; b \in \mathbb{R} \}$$ Model tidak dapat membentuk batas keputusan melengkung (*non-linear*) maupun menangkap interaksi antar-kanal warna tanpa rekayasa fitur polinomial.

* **Inductive bias / asumsi:** **Inductive bias / asumsi:**
  1. **Linear Separability:** Mengasumsikan kelas *Recyclable* dan *Non-Recyclable* dapat dipisahkan secara memadai oleh satu bidang datar di ruang histogram warna.
  2. **Additive Feature Independence:** Mengasumsikan kontribusi setiap *bin* intensitas warna bersifat aditif dan saling independen terhadap log-odds kelas target.
  3. **Smoothness via L2 Penalty:** Regularisasi L2 mengutamakan vektor bobot yang kecil dan tersebar merata untuk mencegah sensitivitas berlebih terhadap *noise* piksel.

* **Implikasi terhadap dataset Anda:** Meskipun sampah organik cenderung memiliki spektrum warna alami (hijau, cokelat) dan sampah anorganik cenderung cerah atau metalik, *Color Histogram* membuang seluruh informasi spasial dan bentuk objek. Akibatnya, model mudah terkecoh oleh botol plastik bening, kertas putih/cokelat, atau pencahayaan latar belakang, sehingga performanya terbatas sesuai peran dari *baseline*.

#### 6.1.3 Implementasi (Ringkas)  **\[M\]**

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# Muat 96 fitur Color Histogram RGB hasil preprocessing
data = np.load("classical_features.npz")
X_train, y_train = data["X_train"][:, :96], data["y_train"]
X_val,   y_val   = data["X_val"][:, :96],   data["y_val"]

# Model 1: Baseline Logistic Regression
model_baseline = LogisticRegression(
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)
model_baseline.fit(X_train, y_train)

# Prediksi awal pada validation set (4.462 citra)
y_val_proba = model_baseline.predict_proba(X_val)[:, 1]
y_val_pred  = model_baseline.predict(X_val)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **\[O\]**

**Objective/loss yang dioptimalkan:** *Weighted Binary Cross-Entropy* (*Log-Loss*) dengan regularisasi **L2 (*Ridge*)** untuk menekan besar bobot koefisien pada 96 fitur histogram warna RGB dan mencegah *overfitting*. Fungsi objektif yang diminimalkan dirumuskan sebagai:

$$\mathcal{L}(w, b) = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right] + \frac{1}{2C} \Vert{}w\Vert{}_2^2$$

dengan bobot kelas $w_{y_i}$ dihitung secara proporsional terbalik terhadap distribusi kelas pada *training set* (`{0: 1.0788, 1: 0.9319}`). Selain konfigurasi awal, dilakukan eksplorasi *Hyperparameter Grid Search* sebanyak **60 kombinasi** pada *validation set* untuk menguji variasi invers kekuatan regularisasi $C \in [0.001, 100.0]$, jenis penalti (`L1` vs. `L2`), algoritma *solver* (`lbfgs` vs. `liblinear`), serta skema pembobotan kelas (`balanced` vs. `None`).

**Parameter yang digunakan:**

```text
# Konfigurasi Baseline Awal (03_baseline_model)
- solver: 'lbfgs'
- penalty: 'l2'
- C (regularization): 1.0
- class_weight: 'balanced' ({0: 1.0788, 1: 0.9319})
- max_iter: 1000 (konvergen pada iterasi ke-74)
- random_state: 42

# Konfigurasi Terbaik Hasil Grid Search (04_optimization_tuning)
- solver: 'lbfgs'
- penalty: 'l2'
- C (regularization): 10.0
- class_weight: 'balanced' ({0: 1.0788, 1: 0.9319})
- max_iter: 1000
- random_state: 42
```

#### 6.1.5 Hasil Awal  **\[O → P\]**

1. **Generalisasi Stabil (Bebas *Overfitting*):** Selisih skor latih dan validasi bernilai negatif kecil, menunjukkan model linear tidak mengalami *overfitting* terhadap data latih.
2. **Batas Kapasitas Fitur Linear (*Capacity Ceiling*):** Optimasi hyperparameter hanya meningkatkan `Val F1-Macro` sebesar `+0.0005` (`0.8012` $\rightarrow$ `0.8017`). Hal ini mengonfirmasi bahwa model linear telah mencapai batas optimal representasi 96 fitur histogram warna RGB (tanpa informasi bentuk maupun tekstur spasial).
3. **Dampak *Decision Threshold Tuning*:** Pergeseran ambang keputusan dari $\tau = 0.500$ ke **$\tau = 0.515$** menyeimbangkan sensitivitas prediksi antar kelas sehingga mendorong peningkatan skor akhir validasi menjadi **`Accuracy = 0.8055`** dan **`F1-Macro = 0.8041`** (`+0.0029` dari *baseline* awal).
4. **Artefak Model Terkunci untuk Bab 7:** Model optimal beserta parameter ambang $\tau = 0.515$ telah disimpan ke dalam artefak `tuned_logreg.joblib`, `tuned_val_metrics.json`, dan `tuned_val_preds.npz` sebagai tolok ukur (*benchmark*) *Classical ML* sebelum dibandingkan dengan arsitektur *Deep Learning*.

### 6.2 Model Advanced (Machine Learning)

#### 6.2.1 Pemilihan Model Advanced & Justifikasi Karakteristik Data

Untuk meningkatkan kapasitas pemodelan dibandingkan Model 1 (*Baseline*), dipilih algoritma **Random Forest Classifier** sebagai Model 2 (*Advanced*). Pemilihan ini didasarkan pada kesesuaian karakteristik algoritma terhadap representasi fitur tabular hasil ekstraksi citra gabungan dataset **Kaggle Waste Classification**, **MJU-Waste**, dan **TrashNet** (resolusi standar `128x128` piksel) berdimensi **6.180 fitur** per sampel:

* **Komposisi Fitur Berdimensi Tinggi:** Vektor fitur terdiri atas **Color Histogram (RGB & HSV)** (3 kanal RGB dan 3 kanal HSV, masing-masing 32 *bin* yang dinormalisasi ke proporsi untuk menangkap spektrum warna material organik vs anorganik) serta **Histogram of Oriented Gradients (HOG)** pada citra *grayscale* (`orientations=9`, `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`) untuk menangkap kontur tepi dan bentuk geometris objek. Random Forest menangani ruang 6.180 fitur yang saling berkorelasi secara efektif melalui *random feature subsampling* (`max_features='sqrt'`) di setiap pemisahan simpul.
* **Pemodelan Decision Boundary Non-Linear:** Kelas *Recyclable* (plastik, logam, kaca, kertas) dan *Non-Recyclable* (residu organik dan material non-daur ulang) memiliki distribusi visual yang *multi-modal*, sehingga membutuhkan partisi non-linear yang dibangun oleh agregasi banyak pohon keputusan.
* **Ketahanan terhadap Noise Latar Belakang:** Kombinasi *Bootstrap Aggregating (Bagging)* dan *majority voting* mereduksi varians prediksi akibat perbedaan pencahayaan, sudut pengambilan gambar, dan latar belakang antarsumber dataset.
* **Kompensasi Mild Class Imbalance:** Parameter `class_weight='balanced'` menyeimbangkan bobot kelas secara otomatis sesuai proporsi sampel tanpa mengubah distribusi asli data validasi.
* **Invariansi terhadap Skala Fitur:** Karena pemisahan pohon berbasis ambang batas (*threshold*) tiap fitur secara independen, proses standardisasi tidak diperlukan (`USE_SCALER = False`).

---

#### 6.2.2 Teori, Keunggulan, Kelemahan, Hypothesis Space, & Inductive Bias

* **Teori Algoritma:** Random Forest adalah metode *ensemble learning* berbasis *Bootstrap Aggregating (Bagging)* yang melatih *B* pohon keputusan (*CART*) secara independen pada sampel acak dengan pengembalian (*bootstrap samples*). Pada setiap simpul internal, pohon hanya mengevaluasi sub-himpunan acak berukuran `m = ⌊√p⌋` dari total `p = 6.180` fitur untuk mencari pemisahan terbaik berdasarkan penurunan *Gini Impurity*:

  ```text
  G(t) = 1 - Σ [ p(c | t)² ],   untuk c ∈ {0, 1}
  ```

  Prediksi akhir kelas ditentukan melalui *majority voting* dari seluruh pohon dalam ensemble.

* **Keunggulan:**
  * Jauh lebih tahan terhadap *overfitting* dibandingkan pohon keputusan tunggal berkat mekanisme *bagging* dan dekorrelasi antarpohon.
  * Mampu menangkap interaksi kompleks dan non-linear antarfitur warna (RGB/HSV) dan tekstur tepi (HOG) tanpa memerlukan transformasi skala fitur.
  * Stabil terhadap *outlier* dan *noise* pada latar belakang citra sampah.

* **Kelemahan:**
  * Durasi pelatihan meningkat signifikan seiring bertambahnya jumlah pohon dan dimensi fitur (`6.180` fitur).
  * Ukuran file model tersimpan relatif lebih besar dibandingkan model linear karena menyimpan struktur seluruh pohon keputusan.
  * Interpretabilitas model secara menyeluruh lebih rendah dibandingkan satu pohon keputusan tunggal (*black-box ensemble*).

* **Hypothesis Space (H):** Himpunan fungsi partisi *piecewise-constant* pada ruang fitur `ℝ⁶¹⁸⁰` yang dibentuk oleh agregasi (*voting*) dari *B* pohon keputusan ortogonal, di mana setiap pohon membagi ruang fitur menjadi region hiper-persegi panjang (*hyper-rectangles*) yang saling lepas.

* **Inductive Bias:**
  * Memprioritaskan pemisahan berbasis sumbu (*axis-aligned splits*) yang memaksimalkan penurunan *Gini impurity* secara lokal (*greedy top-down partitioning*).
  * Mengasumsikan bahwa kombinasi banyak pohon keputusan bervarians tinggi yang tidak saling berkorelasi (*decorrelated trees*) akan menurunkan varians generalisasi tanpa meningkatkan bias secara signifikan.

---

#### 6.2.3 Pelatihan Model Advanced (Parameter Awal) & Evaluasi Validation Set

Seluruh proses pelatihan dan evaluasi awal pada notebook `03_model_design_advanced_ml.ipynb` dijalankan dengan menjaga **Zero Data Leakage** (fitur dimuat langsung dari `classical_features.npz`, `USE_SCALER = False`), menggunakan *stratified split* (`random_state=42`) yang identik dengan tahap *Data Preparation* (Bab 5) dan Model *Baseline* (Bab 6.1), serta **tidak menyentuh Test Set** (`4.463` sampel pada `X_test` tetap dikunci).

**Distribusi Partisi Data (Train & Validation)**

| Kelas | Train (n) | Train (%) | Validation (n) | Validation (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Non-Recyclable (0)** | 9.652 | 46,35% | 2.068 | 46,35% |
| **Recyclable (1)** | 11.173 | 53,65% | 2.394 | 53,65% |
| **Total Sampel** | **20.825** | **100,00%** | **4.462** | **100,00%** |

**Konfigurasi Parameter Awal**

| Parameter | Nilai | Keterangan |
| :--- | :---: | :--- |
| `n_estimators` | `100` | Jumlah pohon keputusan (*CART*) dalam ensemble |
| `class_weight` | `'balanced'` | Penyeimbangan bobot kelas secara otomatis |
| `max_features` | `'sqrt'` | Jumlah fitur acak yang dievaluasi pada tiap *split* (*default*) |
| `criterion` | `'gini'` | Fungsi pengukuran *impurity* simpul (*default*) |
| `random_state` | `42` | *Seed* untuk reproduktibilitas hasil |
| `n_jobs` | `-1` | Paralelisasi pelatihan menggunakan seluruh *core* CPU |

**Hasil Evaluasi pada Validation Set**

* **Accuracy:** `0.8221` (82,21%)
* **Precision:** `0.8157`
* **Recall:** `0.8634`
* **F1-Score (Binary):** `0.8389`
* **F1-Score (Macro):** `0.8201`
* **ROC-AUC:** `0.9053`
* **Waktu Pelatihan (Training Time):** `271,16 detik` (~4,52 menit)
* **Waktu Inferensi (Validation Set):** `0,40 detik` (untuk 4.462 sampel)
* **Ukuran Artefak Model:** `7,19 MB`

**Classification Report (Validation Set)**

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Non-Recyclable (0)** | 0.8304 | 0.7742 | 0.8013 | 2.068 |
| **Recyclable (1)** | 0.8157 | 0.8634 | 0.8389 | 2.394 |
| **Accuracy** | — | — | **0.8221** | **4.462** |
| **Macro Avg** | 0.8231 | 0.8188 | 0.8201 | 4.462 |
| **Weighted Avg** | 0.8225 | 0.8221 | 0.8215 | 4.462 |

**Confusion Matrix (Validation Set)**

![Confusion Matrix Random Forest (Parameter Awal) — Validation Set](reports/figures/04_rf_initial_val_cm.png)

| Aktual \ Prediksi | Prediksi: Non-Recyclable (0) | Prediksi: Recyclable (1) |
| :--- | :---: | :---: |
| **Aktual: Non-Recyclable (0)** | **1.601** (0,77 / 77,42%) | 467 (0,23 / 22,58%) |
| **Aktual: Recyclable (1)** | 327 (0,14 / 13,66%) | **2.067** (0,86 / 86,34%) |

Berdasarkan visualisasi *Confusion Matrix* di atas:
* **Confusion Matrix (Jumlah):** Dari `2.068` sampel aktual *Non-Recyclable (0)*, model memprediksi benar sebanyak `1.601` (*True Negative*) dan salah mengklasifikasikan `467` sampel sebagai *Recyclable* (*False Positive*). Dari `2.394` sampel aktual *Recyclable (1)*, model memprediksi benar sebanyak `2.067` (*True Positive*) dan salah memprediksi `327` sampel sebagai *Non-Recyclable* (*False Negative*).
* **Confusion Matrix (Ternormalisasi per Kelas Aktual):** Tingkat sensitivitas (*Recall*) pada kelas *Recyclable (1)* mencapai `0,86` (`86,34%`), lebih tinggi dibandingkan spesifisitas pada kelas *Non-Recyclable (0)* sebesar `0,77` (`77,42%`).

**Perbandingan Awal: Model 1 (Baseline) vs Model 2 (Random Forest — Parameter Awal)**

| Metrik (Validation Set) | Model 1 — Baseline | Model 2 — Random Forest (Awal) | Selisih (Model 2 − Model 1) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.8039 | **0.8221** | `+0.0182` |
| **Precision** | 0.7938 | **0.8157** | `+0.0219` |
| **Recall** | 0.8571 | **0.8634** | `+0.0063` |
| **F1-Score (Binary)** | 0.8243 | **0.8389** | `+0.0146` |
| **F1-Score (Macro)** | 0.8012 | **0.8201** | `+0.0189` |
| **ROC-AUC** | 0.8799 | **0.9053** | `+0.0254` |
| **Training Time (detik)** | 1.6463 | 271.1598 | `+269.5135` |

**Artefak yang Dihasilkan (`03_model_design_advanced_ml.ipynb`)**

```text
smart-trash-cv/
├── models/
│   └── rf_advanced_initial.joblib          # Model Random Forest awal terkompresi (7.19 MB)
└── reports/
    ├── figures/
    │   └── 04_rf_initial_val_cm.png        # Plot Confusion Matrix (jumlah & ternormalisasi)
    └── metrics/
        └── rf_initial_val_metrics.json     # Log metrik evaluasi, parameter, dan waktu komputasi
```

#### 6.2.4 Optimization: Hyperparameter Tuning

**Parameter yang digunakan:**

```text
- n_estimators: 200
- max_depth: 60
- min_samples_split: 5
- min_samples_leaf: 2
- max_features: 0.02
- class_weight: 'balanced_subsample'
- random_state: 42
```

**Hyperparameter Tuning:**

* **Metode:** `RandomizedSearchCV` (`n_iter=8` kandidat kombinasi acak dengan `random_state=42` dan `n_jobs=-1`).
* **Search space:**
  * `n_estimators`: `[100, 150, 200]`
  * `max_depth`: `[25, 40, 60, None]`
  * `min_samples_split`: `[2, 5, 10]`
  * `min_samples_leaf`: `[1, 2, 4]`
  * `max_features`: `['sqrt', 0.015, 0.02]`
  * `class_weight`: `['balanced', 'balanced_subsample']`
* **Skema validasi:** `3-Fold Stratified Cross-Validation` pada *Training Set* (`20.825` sampel) menggunakan metrik optimasi utama `f1_macro` (`refit='f1_macro'`), diikuti evaluasi pada *Validation Set* (`4.462` sampel) tanpa menyentuh *Test Set* (`4.463` sampel).
* **Best parameters:** `{'n_estimators': 200, 'max_depth': 60, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 0.02, 'class_weight': 'balanced_subsample'}` dengan rata-rata skor CV `F1-Macro = 0.8280 ± 0.0077` (total waktu pencarian `7.094,18 detik` / ~1,97 jam dan waktu *refit* `849,37 detik` / ~14,16 menit).
* **Skor validasi sebelum vs sesudah tuning:** Seluruh metrik evaluasi pada *Validation Set* meningkat secara konsisten — `Accuracy` naik dari `0.8221` menjadi `0.8319` (`+0.0098`), `F1-Score (Binary)` naik dari `0.8389` menjadi `0.8472` (`+0.0083`), `F1-Score (Macro)` naik dari `0.8201` menjadi `0.8302` (`+0.0101`), dan `ROC-AUC` meningkat dari `0.9053` menjadi `0.9117` (`+0.0064`), disertai penurunan *False Positive* sebanyak `32` kasus (dari `467` menjadi `435`).

---

#### 6.2.5 Kontrol Overfitting

Untuk menjaga keseimbangan antara kapasitas belajar pada ruang `6.180` fitur dan kemampuan generalisasi pada data baru, diterapkan empat mekanisme pembatasan kompleksitas pada model Random Forest hasil *tuning*:

1. **Pembatasan Kedalaman Pohon (`max_depth=60`):** Membatasi pertumbuhan maksimum setiap pohon keputusan agar tidak melakukan pemisahan hingga kedalaman tak terbatas (`None`), sehingga mengurangi risiko pohon menghafal *noise* latar belakang pada *training set*.
2. **Batasan Ukuran Simpul dan Daun (`min_samples_split=5`, `min_samples_leaf=2`):** Mewajibkan minimal `5` sampel untuk memecah simpul internal dan minimal `2` sampel pada setiap *leaf node*, sehingga mencegah terbentuknya daun ekstrem berisi satu sampel tunggal (*over-partitioning*).
3. **Subsampling Fitur Acak (`max_features=0.02`):** Pada setiap pemisahan simpul, pohon hanya mengevaluasi `2%` dari `6.180` fitur (`123` fitur kandidat secara acak). Nilai ini mempertahankan dekorrelasi antarpohon sekaligus memberi ruang pencarian fitur warna dan gradien yang lebih informatif dibandingkan `'sqrt'` (`78` fitur).
4. **Ensemble Bagging & Subsample Class Weighting (`n_estimators=200`, `class_weight='balanced_subsample'`):** Mengagregasi `200` pohon keputusan yang dilatih pada sampel *bootstrap* berbeda dengan perhitungan bobot kelas yang disesuaikan ulang di setiap *bootstrap sample*, sehingga menstabilkan varians prediksi antar-*fold* (`CV F1-Macro = 0.8280 ± 0.0077`).

---

#### 6.2.6 Hasil Model

Evaluasi pada bagian ini difokuskan pada **Validation Set** (`4.462` sampel), sedangkan evaluasi akhir menggunakan **Test Set** (`4.463` sampel) dijelaskan terpisah pada **Bab 7**.

**Ringkasan Performa Train vs Validation Set (Model Tuned)**

| Metrik | Training Set (n = 20.825) | Validation Set (n = 4.462) |
| :--- | :---: | :---: |
| **Accuracy** | 0.9992 | **0.8319** |
| **Precision** | 0.9998 | **0.8270** |
| **Recall** | 0.9987 | **0.8684** |
| **F1-Score (Binary)** | 0.9992 | **0.8472** |
| **F1-Score (Macro)** | 0.9992 | **0.8302** |
| **ROC-AUC** | 1.0000 | **0.9117** |

* **Waktu Pelatihan (*Refit Time*):** `849,37 detik` (~14,16 menit)
* **Ukuran Artefak Model:** `12,12 MB` (`models/rf_advanced_tuned.joblib`)

**Classification Report (Validation Set — Sesudah Tuning)**

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Non-Recyclable (0)** | 0.8383 | 0.7897 | 0.8132 | 2.068 |
| **Recyclable (1)** | 0.8270 | 0.8684 | 0.8472 | 2.394 |
| **Accuracy** | — | — | **0.8319** | **4.462** |
| **Macro Avg** | 0.8326 | 0.8290 | 0.8302 | 4.462 |
| **Weighted Avg** | 0.8322 | 0.8319 | 0.8315 | 4.462 |

**Perbandingan Performa Sebelum vs Sesudah Tuning (Validation Set)**

| Metrik (Validation Set) | Sebelum Tuning | Sesudah Tuning | Selisih (Delta) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.8221 | **0.8319** | `+0.0098` |
| **Precision** | 0.8157 | **0.8270** | `+0.0113` |
| **Recall** | 0.8634 | **0.8684** | `+0.0050` |
| **F1-Score (Binary)** | 0.8389 | **0.8472** | `+0.0083` |
| **F1-Score (Macro)** | 0.8201 | **0.8302** | `+0.0101` |
| **ROC-AUC** | 0.9053 | **0.9117** | `+0.0064` |
| **False Positive (FP)** | 467 | **435** | `-32` |
| **Training Time (detik)** | 271.16 | 849.37 | `+578.21` |

**Perbandingan Confusion Matrix (Validation Set)**

![Perbandingan Confusion Matrix Random Forest Sebelum vs Sesudah Tuning — Validation Set](reports/figures/05_rf_tuned_vs_initial_cm.png)

| Komponen Confusion Matrix | Sebelum Tuning | Sesudah Tuning | Perubahan |
| :--- | :---: | :---: | :---: |
| **True Negative (TN)** — *Non-Recyclable* benar | 1.601 (77,42%) | **1.633** (78,97%) | `+32` |
| **False Positive (FP)** — *Non-Recyclable* diprediksi *Recyclable* | 467 (22,58%) | **435** (21,03%) | `-32` |
| **False Negative (FN)** — *Recyclable* diprediksi *Non-Recyclable* | 327 (13,66%) | **315** (13,16%) | `-12` |
| **True Positive (TP)** — *Recyclable* benar | 2.067 (86,34%) | **2.079** (86,84%) | `+12` |

**Artefak yang Dihasilkan (`04_tuning_advanced_ml.ipynb`)**

```text
smart-trash-cv/
├── models/
│   └── rf_advanced_tuned.joblib                  # Model Random Forest hasil tuning (12.12 MB)
└── reports/
    ├── figures/
    │   └── 05_rf_tuned_vs_initial_cm.png         # Plot perbandingan Confusion Matrix sebelum vs sesudah tuning
    └── metrics/
        ├── rf_tuned_val_metrics.json             # Log parameter terbaik & metrik evaluasi train/validation
        ├── rf_cv_results.csv                     # Hasil lengkap 3-Fold CV untuk seluruh 8 kandidat
        └── rf_before_after_table.md              # Tabel ringkasan perbandingan sebelum vs sesudah tuning
```

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model **\[M\]**

**Nama Model:** MobileNetV2 (`MobileNetV2_TrashClassifier` — Transfer Learning CNN)

(Centang) Jenis Deep Learning:

- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [x] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [x] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**
Arsitektur **MobileNetV2** dengan pendekatan *Transfer Learning* dipilih karena karakteristik dataset berupa citra visual sampah beresolusi tinggi (20.825 citra latih dan 4.462 citra validasi) untuk klasifikasi biner. MobileNetV2 memanfaatkan blok *Inverted Residual* dan operasi *Depthwise Separable Convolution* yang membuat jumlah parameternya sangat ringan (~2,43 juta parameter), sehingga efisien secara komputasi, cepat dilatih pada GPU, serta ideal untuk skenario *deployment* pada perangkat *edge* maupun aplikasi *mobile* klasifikasi sampah. Selain itu, penggunaan bobot *pre-trained* dari dataset **ImageNet** memungkinkan model mengekstraksi fitur visual tingkat rendah hingga tingkat tinggi secara optimal sejak awal pelatihan tanpa harus mempelajari representasi dasar dari nol.

---

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias **\[M\]**

**Inductive bias arsitektur:**
* **Locality & Spatial Translation Equivariance (CNN):** Operasi konvolusi 2D mengasumsikan bahwa ciri visual suatu objek sampah ditentukan oleh pola keterkaitan piksel lokal yang saling berdekatan, serta objek sampah tetap dapat dikenali secara konsisten meskipun posisi atau orientasinya bergeser di dalam bingkai citra.
* **Hierarchical Feature Composition:** Representasi visual yang kompleks (seperti bentuk botol plastik penyok, lipatan kardus, atau tekstur sisa makanan) dibangun secara hierarkis dari komposisi fitur sederhana pada layer-layer awal (seperti tepi, sudut, gradien warna, dan tekstur permukaan) menuju fitur semantik abstrak pada layer yang lebih dalam.

**Hypothesis space:**
Kapasitas model mencakup keseluruhan fungsi pemetaan non-linear dari ruang input citra RGB berdimensi $224 \times 224 \times 3$ ke ruang probabilitas biner $[0, 1]$. Arsitektur ini menggabungkan *backbone* `MobileNetV2` (alpha = `1.00`, tanpa *top layer*, bobot *ImageNet* dibekukan/`trainable=False`) dengan *custom classification head* yang terdiri atas *Global Average Pooling*, *Batch Normalization*, dua layer *Dropout* (rate `0.3` dan `0.2`), serta dua layer *Fully Connected* (`Dense` 128 unit ReLU dan `Dense` 1 unit Sigmoid). Pada tahap pelatihan awal (*initial training / sanity check*), hanya bobot pada *classification head* yang diperbarui, sementara parameter ekstraktor fitur pada *backbone* dipertahankan.

**Deskripsi Layer:**

| No. | Nama Layer (`Type`) | Konfigurasi Utama | Output Shape | Jumlah Parameter |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `input_image` (`InputLayer`) | Input citra RGB | `(None, 224, 224, 3)` | `0` |
| 2 | `gpu_data_augmentation` (`Sequential`) | RandomFlip, Rotation (`0.2`), Zoom (`0.15`), Contrast (`0.15`) | `(None, 224, 224, 3)` | `0` |
| 3 | `mobilenet_rescaling` (`Rescaling`) | `scale=1.0/127.5`, `offset=-1.0` (rentang `[-1.0, 1.0]`) | `(None, 224, 224, 3)` | `0` |
| 4 | `mobilenetv2_1.00_224` (`Functional`) | Pre-trained ImageNet (`include_top=False`, `trainable=False`) | `(None, 7, 7, 1280)` | `2,257,984` |
| 5 | `global_avg_pool` (`GlobalAveragePooling2D`) | Agregasi spasial fitur peta konvolusi | `(None, 1280)` | `0` |
| 6 | `head_batch_norm` (`BatchNormalization`) | Normalisasi aktivasi fitur sebelum *dense layer* | `(None, 1280)` | `5,120` |
| 7 | `head_dropout_1` (`Dropout`) | `rate = 0.3` (regularisasi *overfitting*) | `(None, 1280)` | `0` |
| 8 | `head_dense_128` (`Dense`) | `units = 128`, `activation = 'relu'` | `(None, 128)` | `163,968` |
| 9 | `head_dropout_2` (`Dropout`) | `rate = 0.2` (regularisasi lanjutan) | `(None, 128)` | `0` |
| 10 | `output_probability` (`Dense`) | `units = 1`, `activation = 'sigmoid'` | `(None, 1)` | `129` |

* **Total parameters:** `2,427,201` (9,26 MB)
* **Trainable parameters:** `166,657` (651,00 KB)
* **Non-trainable parameters:** `2,260,544` (8,62 MB)

---

#### 6.3.3 Input & Preprocessing Khusus **\[M\]**

**Input shape:** `(224, 224, 3)` — citra berwarna (RGB 3 kanal) dengan tinggi 224 piksel dan lebar 224 piksel, diproses dalam ukuran *mini-batch* 32 citra `(32, 224, 224, 3)`.

**Preprocessing khusus untuk DL:**
* **Decoding & Penyeragaman Dimensi Citra:** Setiap berkas citra dibaca dan di-*decode* secara eksplisit ke dalam 3 kanal warna RGB (`tf.io.decode_image(..., channels=3)`), kemudian diubah ukurannya (*resizing*) menjadi `224 × 224` piksel dengan tipe tensor `float32` pada rentang nilai awal `[0.00, 255.00]`.
* **Optimasi Pipeline Data (`tf.data`):** Dataset latih diacak menggunakan `shuffle(buffer_size=10000)`, dikelompokkan per 32 sampel (`batch(32)`), serta dimuat secara asinkron menggunakan `prefetch(tf.data.AUTOTUNE)` untuk meminimalkan latensi I/O antara CPU dan GPU.
* **Augmentasi Data Paralel pada GPU (`gpu_data_augmentation`):** Diterapkan secara *on-the-fly* di dalam arsitektur model saat fase pelatihan untuk memperkaya variasi visual dan mencegah *overfitting*, meliputi `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.2)`, `RandomZoom(0.15)`, dan `RandomContrast(0.15)`.
* **Normalisasi / Rescaling Piksel Khusus MobileNetV2:** Menggunakan layer `Rescaling(scale=1.0/127.5, offset=-1.0)` untuk mengonversi distribusi intensitas piksel dari `[0.0, 255.0]` menjadi rentang simetris `[-1.0, 1.0]` sesuai standar *pre-training* MobileNetV2.
* **Penyeimbangan Bobot Kelas (`class_weight`):** Menerapkan pembobotan kelas (`{0: 1.0788, 1: 0.9319}`) pada fungsi kerugian *Binary Cross-Entropy* selama proses pelatihan agar model memberikan perhatian proporsional terhadap kedua kelas target.

#### 6.3.4 Optimization: Konfigurasi Training

**Training Configuration:**

```text
- Optimizer: Adam
- Learning rate: 1e-4 (0.0001) pada tahap Partial Fine-Tuning (dibandingkan 1e-3 / 0.001 pada tahap Feature Extraction awal)
- Loss function: binary_crossentropy (BinaryCrossentropy)
- Metrics: ['accuracy', AUC(name='auc')] (dievaluasi pula dengan Precision, Recall, F1-Binary, dan F1-Macro pada Validation Set)
- Batch size: 32
- Epochs: 5 (tahap seleksi konfigurasi eksperimen) & 15 (pelatihan model final)
- Validation split: Menggunakan validation set terpisah hasil stratified split (Train: 20.825 sampel / 70%, Validation: 4.462 sampel / 15%, Test: 4.463 sampel / 15% dikunci)
- Callbacks: ModelCheckpoint (monitor='val_loss', save_best_only=True), ReduceLROnPlateau (monitor='val_loss', factor=0.5, patience=2), EarlyStopping (monitor='val_loss', patience=5, restore_best_weights=True)
- Regularisasi: Dropout (0.4 & 0.3), L2 weight decay (1e-4) pada lapisan Dense, serta Data Augmentation on-the-fly pada Training Set (RandomFlip, RandomRotation, RandomZoom, RandomTranslation, RandomContrast)
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Metric |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Exp-1A (MobileNetV2 — Feature Extraction)** | `0.0010` | `32` | `Dropout(0.3/0.2)`, `L2=0.0`, `Unfreeze=0` + Augmentasi | `0.1244` | `Acc: 0.9574` \| `F1-Macro: 0.9572` \| `AUC: 0.9895` |
| **Exp-1B (MobileNetV2 — Partial Fine-Tuning)** | `0.0001` | `32` | `Dropout(0.4/0.3)`, `L2=1e-4`, `Unfreeze=30` + Augmentasi | **`0.1215`** | **`Acc: 0.9592` \| `F1-Macro: 0.9589` \| `AUC: 0.9900`** |
| **Exp-2A (EfficientNetB0 — Feature Extraction)** | `0.0010` | `32` | `Dropout(0.3/0.2)`, `L2=0.0`, `Unfreeze=0` + Augmentasi | `0.1138` | `Acc: 0.9583` \| `F1-Macro: 0.9580` \| `AUC: 0.9913` |
| **Exp-2B (EfficientNetB0 — Partial Fine-Tuning)** | `0.0001` | `32` | `Dropout(0.4/0.3)`, `L2=1e-4`, `Unfreeze=30` + Augmentasi | **`0.1068`** | **`Acc: 0.9632` \| `F1-Macro: 0.9630` \| `AUC: 0.9925`** |

---

#### 6.3.5 Implementasi (Ringkas)

**Framework:** TensorFlow / Keras

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

def build_transfer_model(base_model_fn, preprocess_fn, unfreeze_layers=30, dropout_1=0.4, dropout_2=0.3, l2_reg=1e-4, lr=1e-4):
    inputs = keras.Input(shape=(224, 224, 3))
    x = preprocess_fn(inputs)

    base_model = base_model_fn(weights="imagenet", include_top=False, input_tensor=x)
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(dropout_1)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.Dropout(dropout_2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")]
    )
    return model

callbacks = [
    keras.callbacks.ModelCheckpoint("best_model.keras", monitor="val_loss", save_best_only=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
]

history = model_dl.fit(
    train_ds,               # 20.825 sampel dengan augmentasi on-the-fly (batch_size=32)
    validation_data=val_ds, # 4.462 sampel tanpa augmentasi
    epochs=15,
    callbacks=callbacks
)
```

---

#### 6.3.6 Training Process & Diagnosis Optimasi

**Training Time:**

* **Model 3 — MobileNetV2 (15 Epoch Final):** `953,69 detik` (~`15,89 menit`)
* **Model 4 — EfficientNetB0 (15 Epoch Final):** `1.198,43 detik` (~`19,97 menit`)

**Computational Resource:**

* GPU `NVIDIA Tesla T4` (presisi `float32`, `seed = 42`) pada platform **Google Colab**.

**Training History Visualization:**

Visualisasi riwayat pelatihan per epoch untuk kedua model mencakup:
1. **Training & Validation Loss per epoch**
2. **Training & Validation Accuracy & ROC-AUC per epoch**

![Kurva Pelatihan Model 3 — MobileNetV2](reports/figures/07_mnet_training_curves.png)

![Kurva Pelatihan Model 4 — EfficientNetB0](reports/figures/08_effnet_training_curves.png)

**Analisis Training:**

* **Apakah model mengalami overfitting?** **Tidak.** Pada *best epoch*, selisih akurasi antara *training* dan *validation* (`Train Acc - Val Acc`) berada di bawah `0,01`, yaitu `-0,0036` pada MobileNetV2 (`0,9552` vs `0,9588`) dan `-0,0033` pada EfficientNetB0 (`0,9666` vs `0,9700`). Meskipun *training loss* terus menurun hingga `~0,0645` pada epoch-epoch akhir, *validation loss* tetap stabil di kisaran `0,124–0,127` tanpa lonjakan divergen berkat kombinasi augmentasi data, `Dropout(0.4 / 0.3)`, `L2(1e-4)`, dan `ModelCheckpoint`.
* **Apakah model sudah converge?** **Ya.** Kedua arsitektur mencapai titik konvergensi optimal sebelum pertengahan pelatihan—**MobileNetV2** mencapai performa validasi terbaik pada **Epoch 6** (`Val Loss = 0,1380`, `Val Acc = 0,9588`, `Val ROC-AUC = 0,9903`) dan **EfficientNetB0** pada **Epoch 7** (`Val Loss = 0,1179`, `Val Acc = 0,9700`, `Val ROC-AUC = 0,9929`), dengan perubahan *validation loss* pada 3 epoch terakhir yang sudah melandai (`Δ Val Loss = 0,0050` pada MobileNetV2 dan `0,0028` pada EfficientNetB0).
* **Apakah perlu lebih banyak epoch?** **Tidak.** Jadwal `15` epoch sudah mencukupi karena bobot generalisasi terbaik dicapai pada **Epoch 6** (MobileNetV2) dan **Epoch 7** (EfficientNetB0), sementara penambahan epoch setelahnya hanya memperkecil *training loss* tanpa memberikan peningkatan signifikan pada *validation loss*.
* **Apakah learning rate sesuai (loss stabil/osilasi/lambat)?** **Ya, sangat sesuai.** *Initial learning rate* `1e-4` pada skema *partial fine-tuning* (`30` layer teratas *unfrozen*) menghasilkan penurunan *loss* yang stabil dan halus tanpa osilasi ekstrem yang dapat merusak representasi bobot *pretrained* ImageNet. Saat kurva `val_loss` mulai melandai, `ReduceLROnPlateau` menurunkan *learning rate* secara bertahap (`1,00e-4` → `3,12e-6` pada MobileNetV2 dan `1,00e-4` → `1,25e-5` pada EfficientNetB0) untuk memperhalus konvergensi akhir.

---

#### 6.3.7 Model Summary

```text
==========================================================================================
RINGKASAN ARSITEKTUR MODEL DEEP LEARNING (TRANSFER LEARNING - PARTIAL FINE-TUNING)
==========================================================================================
Input Shape            : (None, 224, 224, 3)

[Model 3: MobileNetV2]
- Backbone             : MobileNetV2 (weights='imagenet', include_top=False, top-30 unfrozen)
- Pooling & Head       : GlobalAveragePooling2D (1280) -> Dropout(0.4)
                         -> Dense(128, relu, L2=1e-4) -> Dropout(0.3) -> Dense(1, sigmoid)
- Total params         : 2,427,201
- Trainable params     : 1,677,377
- Non-trainable params : 749,824
- Ukuran File (.keras) : 22.66 MB (models/mobilenetv2_optimized_best.keras)

[Model 4: EfficientNetB0]
- Backbone             : EfficientNetB0 (weights='imagenet', include_top=False, top-30 unfrozen)
- Pooling & Head       : GlobalAveragePooling2D (1280) -> Dropout(0.4)
                         -> Dense(128, relu, L2=1e-4) -> Dropout(0.3) -> Dense(1, sigmoid)
- Total params         : 4,218,788
- Trainable params     : 1,650,017
- Non-trainable params : 2,568,771
- Ukuran File (.keras) : 29.53 MB (models/efficientnetb0_optimized_best.keras)
==========================================================================================
```

**Ringkasan Performa Final pada Validation Set (vs Patokan Model 2 — Random Forest Tuned):**

| Model | Accuracy | Precision | Recall | F1-Binary | F1-Macro | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 2 — Random Forest (Tuned)** *(Patokan)* | 0.8319 | 0.8270 | 0.8684 | 0.8472 | 0.8302 | 0.9117 | 1.633 | 435 | 315 | 2.079 |
| **Model 3 — MobileNetV2 (Final)** | 0.9588 | 0.9566 | 0.9670 | 0.9618 | 0.9585 | 0.9908 | 1.963 | 105 | 79 | 2.315 |
| **Model 4 — EfficientNetB0 (Final)** | **0.9700** | **0.9708** | **0.9733** | **0.9720** | **0.9698** | **0.9940** | **1.998** | **70** | **64** | **2.330** |

![Confusion Matrix Model 3 vs Model 4 — Validation Set](reports/figures/09_dl_val_confusion_matrices.png)

![Kurva ROC Model 3 vs Model 4 vs Patokan RF Tuned — Validation Set](reports/figures/10_dl_val_roc_curves.png)

![Contoh Prediksi Benar & Error Analysis EfficientNetB0 — Validation Set](reports/figures/11_dl_sample_predictions.png)

## 7. Evaluasi Akhir pada Test Set

Evaluasi akhir dilakukan **satu kali saja** pada partisi **Test Set** (`n = 4.463` sampel atau `15%` dari total dataset) yang telah dikunci sejak tahap *Data Preparation* (`SEED = 42`). Seluruh tahap pengujian menerapkan prinsip *zero data leakage*: transformasi fitur tabular menggunakan `StandardScaler` yang hanya di-*fit* pada *Training Set*, tidak ada perubahan *hyperparameter* maupun arsitektur model, dan ambang batas keputusan (*decision threshold*) dipertahankan tetap pada nilai `0,5`.

---

### 7.1 Pemilihan dan Justifikasi Metrik Evaluasi

Pemilihan metrik evaluasi disesuaikan dengan karakteristik distribusi kelas dan tujuan operasional klasifikasi biner sampah (`0 = Non-Recyclable`, `1 = Recyclable`), di mana pada *Test Set* terdapat `2.068` sampel kelas *Non-Recyclable* (`46,34%`) dan `2.395` sampel kelas *Recyclable* (`53,66%`):

* **Metrik Utama:**
  * **F1-Score Macro (`F1-Macro`):** Dipilih sebagai metrik penentu utama karena menghitung rata-rata *F1-Score* kedua kelas dengan bobot yang setara tanpa bias terhadap kelas mayoritas (*Recyclable*). Pada sistem pemilahan sampah otomatis, kemampuan mengenali sampah non-daur ulang dan sampah daur ulang sama pentingnya.
  * **ROC-AUC:** Mengukur kemampuan diskriminasi probabilistik model dalam memisahkan kedua kelas di seluruh rentang *threshold* (`0,0` hingga `1,0`), sehingga memberikan gambaran stabilitas pemisahan kelas yang objektif.
* **Metrik Pendukung & Implikasi Kesalahan Operasional:**
  * **Accuracy:** Menggambarkan proporsi total prediksi yang tepat dari keseluruhan `4.463` citra uji.
  * **Precision & Recall (serta F1-Binary):** Digunakan untuk mengevaluasi keseimbangan kesalahan di lapangan. Kesalahan **False Positive (`FP`)**—sampah *Non-Recyclable* yang diprediksi sebagai *Recyclable*—berisiko mencemari jalur daur ulang dengan residu organik atau kotoran; sebaliknya, kesalahan **False Negative (`FN`)**—sampah *Recyclable* yang diprediksi sebagai *Non-Recyclable*—menyebabkan material bernilai ekonomi ikut terbuang ke tempat pembuangan akhir (TPA).

---

### 7.2 Hasil Evaluasi Test Set & Interpretabilitas Model

#### A. Analisis Confusion Matrix dan Kurva ROC

Pengujian dilakukan terhadap empat model final yang mewakili pendekatan *Machine Learning* klasik berbasis ekstraksi fitur manual (`RGB/HSV Histogram` dan `HOG`) serta pendekatan *Deep Learning* berbasis *Transfer Learning* citra mentah (`224 × 224 × 3`):

![Perbandingan Confusion Matrix pada Test Set](reports/figures/12_test_confusion_matrices.png)

* **Model 1 — Logistic Regression (Tuned):** Menghasilkan `TN = 1.467`, `FP = 601`, `FN = 324`, dan `TP = 2.071` (`total kesalahan = 925` sampel atau `20,73%`). Model linear ini memiliki tingkat *False Positive* yang tinggi (`29,06%` dari kelas aktual *Non-Recyclable*) karena hanya memanfaatkan `96` fitur distribusi warna dasar tanpa informasi struktur spasial.
* **Model 2 — Random Forest (Tuned):** Menurunkan total kesalahan menjadi `716` sampel (`16,04%`) dengan `TN = 1.648`, `FP = 420`, `FN = 296`, dan `TP = 2.099`. Penambahan fitur tekstur dan tepi (`HOG`) berhasil menekan kesalahan *False Positive* sebesar `30,12%` dibandingkan model *baseline*.
* **Model 3 — MobileNetV2 (Optimized):** Mengurangi total kesalahan secara drastis menjadi `179` sampel (`4,01%`) dengan `TN = 1.958`, `FP = 110`, `FN = 69`, dan `TP = 2.326`.
* **Model 4 — EfficientNetB0 (Optimized):** Mencapai performa terbaik dengan total kesalahan terendah, yakni `146` sampel (`3,27%`) yang terdiri atas `TN = 1.994`, `FP = 74`, `FN = 72`, dan `TP = 2.323`. Tingkat *False Positive* berhasil ditekan hingga `3,58%` dan *False Negative* hingga `3,01%`.

![Kurva ROC Perbandingan Keempat Model pada Test Set](reports/figures/13_test_roc_curves.png)

Kurva ROC memperlihatkan pemisahan performa yang tegas antara paradigma *Machine Learning* klasik (`ROC-AUC = 0,8596` pada Logistic Regression dan `0,9199` pada Random Forest) dengan arsitektur *Convolutional Neural Network* (`ROC-AUC = 0,9916` pada MobileNetV2 dan `0,9940` pada EfficientNetB0), di mana kurva kedua model *Deep Learning* berhimpit mendekati sudut kiri atas (`TPR > 0,96` pada `FPR < 0,04`).

#### B. Interpretabilitas Model Klasik: Feature Importance Random Forest

Untuk memahami fitur visual apa yang paling berperan pada pendekatan *Machine Learning* klasik, dilakukan ekstraksi nilai *Gini Importance* (`feature_importances_`) dari **Model 2 — Random Forest (Tuned)** pada seluruh `6.180` fitur hasil ekstraksi:

![Analisis Feature Importance Random Forest Tuned](reports/figures/14_rf_feature_importance.png)

**Kontribusi Kumulatif per Kelompok Fitur:**

| Kelompok Fitur | Jumlah Fitur | Kontribusi Kumulatif (%) | Rata-rata per Fitur |
| :--- | :---: | :---: | :---: |
| Color Histogram RGB `[0:96]` | 96 | 18,15 | 0,001891 |
| Color Histogram HSV `[96:192]` | 96 | 1,36 | 0,000142 |
| HOG Texture & Edge `[192:6180]` | 5.988 | 80,49 | 0,000134 |

**Top-15 Fitur Paling Berpengaruh:**

| Peringkat | Nama Fitur | Indeks Kolom | Nilai Importance | Kelompok Fitur |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `RGB-Hist[1]` | 1 | 0,01663 | Color Histogram RGB |
| 2 | `RGB-Hist[0]` | 0 | 0,01567 | Color Histogram RGB |
| 3 | `RGB-Hist[3]` | 3 | 0,01379 | Color Histogram RGB |
| 4 | `RGB-Hist[2]` | 2 | 0,01262 | Color Histogram RGB |
| 5 | `RGB-Hist[5]` | 5 | 0,01113 | Color Histogram RGB |
| 6 | `RGB-Hist[6]` | 6 | 0,01034 | Color Histogram RGB |
| 7 | `RGB-Hist[7]` | 7 | 0,00837 | Color Histogram RGB |
| 8 | `RGB-Hist[4]` | 4 | 0,00753 | Color Histogram RGB |
| 9 | `RGB-Hist[9]` | 9 | 0,00644 | Color Histogram RGB |
| 10 | `RGB-Hist[8]` | 8 | 0,00603 | Color Histogram RGB |
| 11 | `HOG[2803]` | 2.995 | 0,00531 | HOG Texture & Edge |
| 12 | `RGB-Hist[25]` | 25 | 0,00385 | Color Histogram RGB |
| 13 | `RGB-Hist[23]` | 23 | 0,00378 | Color Histogram RGB |
| 14 | `HOG[889]` | 1.081 | 0,00354 | HOG Texture & Edge |
| 15 | `RGB-Hist[26]` | 26 | 0,00345 | Color Histogram RGB |

Secara individual, sepuluh peringkat teratas didominasi oleh *bin* intensitas warna rendah pada **Color Histogram RGB** (`RGB-Hist[0]` hingga `RGB-Hist[9]`) dengan rata-rata kontribusi per fitur tertinggi (`0,001891`). Namun secara agregat, kelompok **HOG Texture & Edge** menyumbang **`80,49%`** dari total *Gini importance*, membuktikan bahwa informasi kontur, tepi objek, dan tekstur permukaan merupakan faktor penentu utama dalam membedakan material daur ulang (seperti botol, kaleng, dan kardus) dari limbah organik.

#### C. Analisis Kesalahan (Error Analysis) Model Terbaik — EfficientNetB0

Inspeksi visual terhadap sampel misklasifikasi berkeyakinan tinggi pada **Model 4 — EfficientNetB0 (Optimized)** dilakukan untuk mengidentifikasi batas kemampuan model:

![Analisis Error Test Set pada EfficientNetB0](reports/figures/16_test_error_analysis_best_model.png)

* **Pola False Positive (`74` kasus):** Kesalahan muncul pada wadah plastik cetakan non-daur ulang berwarna bening/putih yang memiliki pantulan cahaya dan siluet menyerupai botol PET atau wadah kemasan daur ulang (`P(Recyclable) = 1,000`), serta citra tumpukan sampah campuran multi-objek yang menggabungkan kardus/plastik dengan residu organik dalam satu bingkai.
* **Pola False Negative (`72` kasus):** Kesalahan terjadi pada material kertas atau bubur kardus yang telah hancur dan lembap sehingga teksturnya menyerupai tanah/kompos (`P(Recyclable) = 0,000`), produk kerajinan tangan berbahan cincin pembuka kaleng yang terlepas dari konteks bentuk kaleng utuh, serta wadah makanan sekali pakai yang permukaannya tertutup penuh oleh sisa makanan (`P(Recyclable) = 0,001–0,002`).

---

### 7.3 Perbandingan Komprehensif Antarmodel

#### A. Tabel Perbandingan Metrik Klasifikasi dan Efisiensi Komputasi

> **Catatan Lingkungan Uji:** Pengukuran waktu inferensi pada tabel di bawah dijalankan secara seragam menggunakan perangkat keras **CPU Google Colab** (tanpa akselerator GPU) pada seluruh `4.463` sampel *Test Set*, sedangkan waktu latih (*Training Time*) merujuk pada log pelatihan Bab 6 (GPU Tesla T4 untuk model CNN).

| Model | Accuracy | Precision | Recall | F1-Binary | F1-Macro | ROC-AUC | TN | FP | FN | TP | Waktu Latih (s) | Waktu Inferensi 4.463 Sampel (s) | Latensi (ms/gambar) | Ukuran Model (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Logistic Regression (Tuned)** | 0,7927 | 0,7751 | 0,8647 | 0,8174 | 0,7889 | 0,8596 | 1.467 | 601 | 324 | 2.071 | 1,65 | 0,0051 | 0,0012 | 0,0016 |
| **Model 2: Random Forest (Tuned)** | 0,8396 | 0,8333 | 0,8764 | 0,8543 | 0,8379 | 0,9199 | 1.648 | 420 | 296 | 2.099 | 849,37 | 0,4238 | 0,0950 | 12,12 |
| **Model 3: MobileNetV2 (Optimized)** | 0,9599 | 0,9548 | 0,9712 | 0,9629 | 0,9596 | 0,9916 | 1.958 | 110 | 69 | 2.326 | 953,69 | 189,99 | 42,5703 | 22,66 |
| **Model 4: EfficientNetB0 (Optimized)** | **0,9673** | **0,9691** | **0,9699** | **0,9695** | **0,9671** | **0,9940** | **1.994** | **74** | **72** | **2.323** | 1.198,43 | 381,92 | 85,5753 | 29,53 |

![Perbandingan Performa dan Kecepatan Inferensi Antarmodel](reports/figures/15_model_comparison_tradeoff.png)

#### B. Analisis Trade-Off dan Pemilihan Model Final

1. **Peningkatan Akurasi Lintas Arsitektur:** Transisi dari model linear sederhana (**Logistic Regression**) ke metode *ensemble* berbasis fitur tekstur (**Random Forest**) meningkatkan `F1-Macro` sebesar `+0,0490` (`0,7889` → `0,8379`). Selanjutnya, peralihan ke representasi fitur spasial otomatis melalui *Deep Learning* (**EfficientNetB0**) memberikan lonjakan `F1-Macro` sebesar `+0,1292` dibandingkan *Random Forest* (`0,8379` → `0,9671`) dan `+0,1782` dibandingkan *Baseline*.
2. **Trade-Off Kecepatan Inferensi vs Performa Prediksi:** Model tabular memiliki latensi prediksi di bawah `0,1 ms/gambar` pada vektor fitur yang sudah diekstrak, namun membutuhkan tahap prapemrosesan ekstraksi `HOG` dan masih menyisakan tingkat kesalahan `16,04%–20,73%`. Di sisi lain, meskipun diuji pada CPU tanpa akselerasi GPU, kedua model CNN tetap mampu beroperasi pada kecepatan *near real-time* (`~23,5 FPS` untuk **MobileNetV2** dengan latensi `42,57 ms/gambar`, dan `~11,7 FPS` untuk **EfficientNetB0** dengan latensi `85,58 ms/gambar`).
3. **Rekomendasi Model Terbaik:**
   * **Model Utama (Server / Sistem Sortir Presisi Tinggi):** **Model 4 — EfficientNetB0 (Optimized)** ditetapkan sebagai model terbaik proyek karena mencatat skor tertinggi di seluruh metrik utama (`Accuracy = 0,9673`, `F1-Macro = 0,9671`, `ROC-AUC = 0,9940`) dengan keseimbangan *Precision* (`0,9691`) dan *Recall* (`0,9699`) yang sangat simetris.
   * **Model Alternatif (Perangkat Edge / Mobile):** **Model 3 — MobileNetV2 (Optimized)** direkomendasikan apabila sistem di-deploy pada perangkat keras terbatas tanpa GPU, karena menawarkan kecepatan inferensi **2,01× lebih cepat** (`42,57 ms` vs `85,58 ms`) dan ukuran berkas `23,3%` lebih ringkas (`22,66 MB` vs `29,53 MB`) dengan selisih `F1-Macro` hanya `0,0075`.

---

### 7.4 Analisis Hasil Mendalam

#### A. Penetapan Model Terbaik

Berdasarkan evaluasi komprehensif pada *Test Set* (`n = 4.463`), **Model 4 — EfficientNetB0 (Optimized)** ditetapkan sebagai **model terbaik** karena menempati peringkat pertama pada seluruh metrik evaluasi utama:

* **Kinerja Klasifikasi Tertinggi:** Mencapai `Accuracy = 0,9673` (`4.317` prediksi benar dari `4.463` sampel; tingkat kesalahan hanya `3,27%`), `F1-Macro = 0,9671`, `F1-Binary = 0,9695`, dan `ROC-AUC = 0,9940`.
* **Keseimbangan Kesalahan Kelas yang Simetris:** Nilai `Precision = 0,9691` dan `Recall = 0,9699` menghasilkan tingkat kesalahan yang nyaris seimbang antara *False Positive Rate* (`FPR = 74 / 2.068 = 3,58%`) dan *False Negative Rate* (`FNR = 72 / 2.395 = 3,01%`), sehingga model tidak bias ke salah satu kelas.
* **Keunggulan terhadap Model Pembanding:** Mengungguli *Baseline* (**Logistic Regression**) sebesar `+0,1782` pada `F1-Macro` (`+22,59%` relatif), mengungguli metode *ensemble* tabular terbaik (**Random Forest**) sebesar `+0,1292` pada `F1-Macro`, serta melampaui **MobileNetV2** sebesar `+0,0075` pada `F1-Macro` dengan pengurangan `33` kasus kesalahan (`179` menjadi `146` kesalahan).

#### B. Analisis Trade-Off (Performa vs Efisiensi Komputasi & Deployment)

Perbandingan lintas arsitektur memperlihatkan tiga zona *trade-off* utama yang menentukan strategi penerapan (*deployment*) sistem:

1. **Zona Latensi Ultra-Rendah / Akurasi Terbatas (ML Klasik — Logistic Regression & Random Forest):**
   * *Logistic Regression* memiliki ukuran berkas paling ringkas (`0,0016 MB`), waktu latih `1,65 detik`, dan waktu inferensi `0,0012 ms/gambar` pada vektor fitur siap pakai, tetapi mengalami *underfitting* berat (`F1-Macro = 0,7889`; `925` kesalahan).
   * *Random Forest* meningkatkan `F1-Macro` menjadi `0,8379` dengan ukuran model `12,12 MB` dan inferensi tabular `0,0950 ms/gambar`, namun tetap memerlukan tahapan ekstraksi `6.180` fitur manual (`RGB/HSV + HOG`) sebelum prediksi serta menyisakan `16,04%` kesalahan.
2. **Zona Presisi Maksimal / Komputasi Server (Deep Learning — EfficientNetB0):**
   * Memberikan akurasi dan daya pisah terbaik (`ROC-AUC = 0,9940`), dengan konsekuensi waktu pelatihan terlama (`1.198,43 detik` di GPU Tesla T4), ukuran model terbesar (`29,53 MB`), dan latensi inferensi CPU `85,58 ms/gambar` (`~11,7 FPS`). Meskipun demikian, latensi tersebut masih berada di bawah ambang batas respons *near real-time* (`< 100 ms/citra`) untuk sistem pemilahan berbasis konveyor atau server lokal.
3. **Zona Keseimbangan Edge / Perangkat Terbatas (Deep Learning — MobileNetV2):**
   * Menawarkan kecepatan inferensi CPU **2,01× lebih cepat** dibanding *EfficientNetB0* (`42,57 ms/gambar` atau `~23,5 FPS`) dan ukuran model `23,3%` lebih kecil (`22,66 MB`) dengan penurunan `F1-Macro` yang sangat minimal (`0,9596` vs `0,9671`, selisih hanya `0,0075`), sehingga paling ideal untuk perangkat *edge* tanpa GPU.

#### C. Sintesis Error Analysis pada Model Terbaik (EfficientNetB0)

Dari total `146` misklasifikasi yang terjadi pada **EfficientNetB0** di *Test Set* (`16_test_error_analysis_best_model.png`), ditemukan tiga akar penyebab utama:

* **Ambiguitas Visual & Transparansi Material (`False Positive = 74` kasus):** Wadah atau cetakan plastik keras non-daur ulang berwarna putih/bening dengan pantulan cahaya spekular memiliki karakteristik tepi dan kilau yang menyerupai botol PET atau kemasan plastik daur ulang (`P(Recyclable) = 1,000`).
* **Citra Multi-Objek / Tumpukan Sampah Campuran (`False Positive`):** Citra yang memuat tumpukan sampah organik dan anorganik secara bersamaan dalam satu bingkai memicu respons kuat dari filter objek daur ulang (kardus/plastik) yang mendominasi area gambar, meskipun label dasar citra tercatat sebagai sampah campuran non-daur ulang.
* **Degradasi Bentuk & Kontaminasi Residu Organik (`False Negative = 72` kasus):** Kertas atau bubur kardus yang basah dan hancur kehilangan struktur geometris aslinya sehingga menyerupai tekstur tanah/kompos (`P(Recyclable) = 0,000`). Pola serupa terjadi pada wadah makanan sekali pakai yang tertutup penuh oleh sisa makanan (`P(Recyclable) = 0,001–0,002`) serta objek fragmentasi kecil seperti kerajinan cincin pembuka kaleng yang terlepas dari bentuk silinder kaleng utuh.

#### D. Analisis Generalization Gap (Train → Validation → Test Set)

Evaluasi konsistensi performa lintas partisi data (`70% Train`, `15% Validation`, `15% Test`) dilakukan untuk memastikan model tidak menghafal data latih (*overfitting*) maupun mengalami kebocoran evaluasi (*data leakage*):

| Model | Train Accuracy | Val Accuracy | Test Accuracy | Val F1-Macro | Test F1-Macro | Gap Train → Val (Acc) | Gap Val → Test (F1-Macro) | Diagnosis Generalisasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model 2: Random Forest (Tuned)** | 0,9992 | 0,8319 | 0,8396 | 0,8302 | 0,8379 | +0,1673 | -0,0077 | *Overfitting* pada data latih; stabil pada *Val–Test* |
| **Model 3: MobileNetV2 (Optimized)** | 0,9552 | 0,9588 | 0,9599 | 0,9585 | 0,9596 | -0,0036 | -0,0011 | Generalisasi sangat baik (*gap* < 0,4%) |
| **Model 4: EfficientNetB0 (Optimized)** | 0,9666 | 0,9700 | 0,9673 | 0,9698 | 0,9671 | -0,0033 | +0,0027 | Generalisasi sangat baik (*gap* < 0,4%) |

> **Catatan Model 1:** Pada *Logistic Regression (Tuned)*, performa *Test Set* (`F1-Macro = 0,7889`; `Accuracy = 0,7927`) menunjukkan pola *high-bias / underfitting* akibat kapasitas pemisah linear yang terbatas pada `96` fitur warna.

* **Kontras Overfitting ML Klasik vs CNN:** **Random Forest (Tuned)** mencatat akurasi hampir sempurna pada data latih (`0,9992`), namun turun sebesar `16,73%` pada *Validation Set* (`0,8319`) karena pohon keputusan menghafal kombinasi spesifik dari `6.180` fitur tabular. Sebaliknya, kedua model CNN menunjukkan kesenjangan *Train–Validation* negatif yang sangat kecil (`-0,36%` pada MobileNetV2 dan `-0,33%` pada EfficientNetB0) berkat penerapan *data augmentation*, *Dropout* (`0,4` dan `0,3`), *L2 regularization* (`1e-4`), dan *Early Stopping*.
* **Stabilitas Validation ke Test Set:** Selisih `F1-Macro` antara *Validation Set* dan *Test Set* pada **EfficientNetB0** hanya sebesar **`+0,0027` (`0,27%`)** dan pada **MobileNetV2** sebesar **`-0,0011` (`0,11%`)**. Angka selisih di bawah `0,5%` ini mengonfirmasi bahwa proses pemilihan model pada Bab 6 bebas dari kebocoran data dan performa *Test Set* valid sebagai estimasi kinerja dunia nyata.

#### E. Kesesuaian Inductive Bias Arsitektur terhadap Domain Masalah

Perbedaan performa yang tajam antara *Machine Learning* klasik (`F1-Macro = 0,7889–0,8379`) dan *Convolutional Neural Network* (`F1-Macro = 0,9596–0,9671`) dijelaskan oleh kesesuaian *inductive bias* masing-masing keluarga model terhadap karakteristik citra sampah:

1. **Logistic Regression (*Linear Hyperplane Bias*):** Mengasumsikan batas keputusan linear tunggal pada ruang vektor global `96` fitur warna. Karena distribusi warna sampah daur ulang dan non-daur ulang saling tumpang tindih (misalnya plastik bening/putih vs tisu/sisa nasi, atau kardus cokelat vs tanah/daun kering), pemisahan linear gagal menangkap hubungan non-linear antar-piksel.
2. **Random Forest (*Axis-Aligned Partitioning Bias*):** Mempartisi ruang fitur `6.180` dimensi menggunakan pemotongan ortogonal sejajar sumbu pada vektor 1D hasil perataan (*flattening*). Meskipun fitur `HOG` menyumbang `80,49%` *importance*, proses perataan ke vektor 1D menghilangkan **struktur topologi spasial 2D** dan **invariansi translasi/rotasi**—perubahan posisi atau orientasi botol dalam bingkai menggeser indeks elemen vektor `HOG`, sehingga pohon keputusan terpaksa menghafal banyak kombinasi aturan (*overfitting*).
3. **CNN — MobileNetV2 & EfficientNetB0 (*Spatial Locality, Translation Equivariance, & Hierarchical Composition Bias*):**
   * *Spatial Locality & Weight Sharing:* Kernel konvolusi lokal (`3×3` dan `5×5`) secara langsung memodelkan korelasi antar-piksel bertetangga (kontur tepi botol, lipatan kardus, tekstur serat organik) di posisi mana pun objek berada dalam citra (*translation equivariance*).
   * *Hierarchical Feature Composition:* Lapisan awal mempelajari detektor tepi dan gradien warna dasar, lapisan menengah menyusun motif tekstur dan lekukan kemasan, sementara lapisan atas (`30` layer teratas yang di-*fine-tune*) mengagregasi fitur semantik objek secara utuh.
   * *Compound Scaling & Squeeze-and-Excitation (EfficientNetB0):* Penyeimbangan kedalaman jaringan (*depth*), lebar kanal (*width*), dan resolusi input (*resolution*) yang dipadukan dengan mekanisme atensi kanal *Squeeze-and-Excitation (SE)* pada blok *MBConv* memungkinkan **EfficientNetB0** menekankan fitur kilau permukaan logam/plastik sekaligus meredam latar belakang yang mengganggu, menjadikannya arsitektur dengan *inductive bias* paling selaras untuk klasifikasi citra sampah.

---

### 7.5 Umpan Balik Lifecycle (Iterasi Perbaikan L/M/O)

Sesuai protokol **Strict One-Time Test Set Evaluation**, bobot model maupun ambang batas keputusan (`threshold = 0,5`) **tidak dimodifikasi ulang setelah pengujian akhir pada Test Set** agar integritas evaluasi tetap objektif tanpa bias pasca-uji. Siklus umpan balik *Lifecycle* (**L**: *Data & Pipeline Lifecycle*, **M**: *Modeling*, **O**: *Optimization & Operational Deployment*) didokumentasikan secara transparan dalam dua tahap berikut:

1. **Iterasi Perbaikan Tereksekusi (Siklus 1: Baseline → Optimized Model):** Dilaksanakan berdasarkan diagnosis evaluasi *Baseline* dan *Validation Set* (Bab 6.1–6.3), di mana seluruh perubahan arsitektur dan *hyperparameter* telah dievaluasi ulang secara transparan sebelum *Test Set* dibuka.
2. **Rekomendasi Iterasi Lanjutan (Siklus 2: Rencana Pengembangan v2.0):** Dirumuskan langsung dari temuan *Error Analysis* pada *Test Set* (`FP = 74`, `FN = 72`) sebagai masukan bagi siklus pemeliharaan model berikutnya tanpa mengubah laporan evaluasi versi saat ini.

| Siklus Iterasi | Dimensi Lifecycle (L/M/O) | Temuan Evaluasi Pemicu | Tindakan Perbaikan / Perubahan yang Dilakukan | Dampak & Hasil Evaluasi Transparan |
| :--- | :--- | :--- | :--- | :--- |
| **Siklus 1 (Tereksekusi)** | **L — Data & Pipeline Representation** | Ekstraksi fitur manual 1D (`96` fitur histogram warna pada *LogReg* dan `6.180` fitur `RGB/HSV + HOG` pada *RF*) kehilangan relasi spasial 2D dan gagal mengatasi variasi orientasi serta pencahayaan objek. | Mengalihkan representasi input ke citra spasial 2D terstandarisasi (`224 × 224 × 3`) dengan pipeline augmentasi (*random horizontal flip, rotation, zoom, contrast*) dan penyeimbangan bobot kelas (*class weighting*). | Menghilangkan ketergantungan pada rekayasa fitur manual yang rentan terhadap pergeseran posisi objek. |
| **Siklus 1 (Tereksekusi)** | **M — Modeling Architecture** | Model linear (*LogReg*) mengalami *underfitting* (`Val/Test F1-Macro = 0,7889`; `FP = 601`), sedangkan *Random Forest* mengalami *overfitting* (`Train Acc = 0,9992` vs `Val Acc = 0,8319`). | Mengganti paradigma model menjadi *Transfer Learning* berbasis arsitektur CNN modern (**MobileNetV2** dan **EfficientNetB0**) dengan bobot pra-latih *ImageNet*. | Meningkatkan kapasitas representasi semantik hierarkis untuk membedakan tekstur material organik dan anorganik. |
| **Siklus 1 (Tereksekusi)** | **O — Optimization & Regularization** | Pelatihan CNN tanpa *fine-tuning* dan regularisasi berisiko mengalami adaptasi domain yang kurang optimal pada citra sampah lintas sumber (*Kaggle, TrashNet, MJU-Waste*). | Menerapkan *Partial Fine-Tuning* (`30` layer teratas), *Dropout* (`0,4` dan `0,3`), *L2 regularization* (`1e-4`), penjadwalan `ReduceLROnPlateau`, serta `EarlyStopping` pada *Validation Set*. | **Evaluasi Ulang Terverifikasi:** `F1-Macro` meningkat dari `0,8302` (*RF Tuned*) menjadi `0,9698` (*Val*) dan **`0,9671` (*Test*)**, menekan kesalahan *False Positive* sebesar **`82,4%`** (`420 → 74` kasus) dengan *generalization gap* hanya `0,0027`. |
| **Siklus 2 (Tindak Lanjut v2.0)** | **L — Data Curation & Multi-Labeling** | *Error Analysis* *Test Set* menemukan `FP = 74` pada wadah plastik keras non-daur ulang bening dan tumpukan multi-objek, serta `FN = 72` pada kardus basah/hancur dan wadah tertutup sisa makanan. | Menambahkan kurasi *hard-negative samples* (plastik cetakan non-daur ulang, kardus lembap/terdeformasi, kemasan terkontaminasi makanan) serta memperluas skema pelabelan menjadi deteksi multi-objek (*bounding box*). | *Target Siklus Berikutnya:* Menurunkan tingkat misklasifikasi pada kondisi limbah basah/terkontaminasi dan citra tumpukan sampah campuran. |
| **Siklus 2 (Tindak Lanjut v2.0)** | **M & O — Detection Pipeline & Confidence Routing** | Klasifikasi citra tunggal (*single-label*) memaksa satu keputusan global pada bingkai yang memuat objek daur ulang dan organik secara bersamaan, sementara prediksi dekat ambang `0,5` rawan salah klasifikasi. | Mengintegrasikan tahap deteksi objek ringan (*YOLOv8/RT-DETR*) sebelum klasifikasi material, serta menerapkan kalibrasi probabilitas (*temperature scaling*) dengan zona inspeksi sekunder (`0,35 ≤ P ≤ 0,65`) pada sistem operasional. | *Target Siklus Berikutnya:* Mengisolasi tiap item sampah secara individual dan meminimalkan risiko kontaminasi jalur daur ulang di fasilitas pemilahan. |

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**

**Model 4 — EfficientNetB0 (Optimized)** ditetapkan sebagai model terbaik proyek klasifikasi citra sampah (*Recyclable* vs *Non-Recyclable*) berdasarkan evaluasi akhir pada *Test Set* (`n = 4.463` sampel).

**Alasan:**

* **Performa Klasifikasi Tertinggi:** Mencapai `Accuracy = 0,9673`, `Precision = 0,9691`, `Recall = 0,9699`, `F1-Binary = 0,9695`, `F1-Macro = 0,9671`, dan `ROC-AUC = 0,9940`, dengan total kesalahan hanya `146` dari `4.463` sampel (`3,27%`).
* **Keseimbangan Prediksi Antar-Kelas:** Selisih antara *False Positive Rate* (`3,58%` atau `74` kasus) dan *False Negative Rate* (`3,01%` atau `72` kasus) sangat kecil, sehingga model tidak bias ke salah satu kelas.
* **Keunggulan terhadap Pembanding:** Mengungguli *Baseline* (**Logistic Regression**) sebesar `+0,1782` pada `F1-Macro`, mengungguli metode *ensemble* tabular terbaik (**Random Forest**) sebesar `+0,1292` pada `F1-Macro`, serta melampaui **MobileNetV2** sebesar `+0,0075` pada `F1-Macro`.
* **Stabilitas Generalisasi:** Memiliki *generalization gap* yang sangat kecil antara *Validation Set* (`F1-Macro = 0,9698`) dan *Test Set* (`F1-Macro = 0,9671`), yakni hanya `0,0027` (`0,27%`), membuktikan bahwa model tidak mengalami *overfitting*.

**Pencapaian Goals:**

Seluruh tujuan (*goals*) yang dirumuskan pada **Section 3.3** telah **tercapai sepenuhnya**:

1. **Integrasi & Kualitas Pipeline Data:** Berhasil menggabungkan tiga sumber dataset publik (*Kaggle Waste Classification*, *TrashNet*, dan *MJU-Waste*) menjadi `29.749` citra bersih dengan partisi *stratified* `70:15:15` dan penerapan ketat prinsip *zero data leakage*.
2. **Komparasi Lintas Paradigma Pemodelan:** Berhasil merancang, melatih, mengoptimasi, dan mengevaluasi empat model dari dua paradigma berbeda (*Machine Learning* klasik berbasis ekstraksi fitur manual melawan *Deep Learning* berbasis *Transfer Learning* CNN) menggunakan protokol evaluasi yang seragam.
3. **Target Kinerja & Efisiensi Operasional:** Model terbaik (**EfficientNetB0**) melampaui ambang kelayakan kinerja (`F1-Macro = 0,9671 > 0,90` dan `ROC-AUC = 0,9940 > 0,95`), sekaligus tetap mampu beroperasi pada kecepatan *near real-time* (`85,58 ms/citra` atau `~11,7 FPS` pada CPU tanpa GPU; sementara **MobileNetV2** mencapai `42,57 ms/citra` atau `~23,5 FPS` untuk skenario perangkat *edge*).

---

### 8.2 Key Insights

**Insight dari Data:**

* **Keragaman Domain Latar Belakang Meningkatkan Ketahanan Model:** Penggabungan *Waste Classification* (latar putih bersih), *TrashNet* (pencahayaan studio seragam), dan *MJU-Waste* (objek dipegang tangan dengan latar ruangan kompleks) mencegah model bergantung pada artefak latar belakang tertentu sehingga mampu mengenali objek di lingkungan nyata.
* **Fitur Bentuk dan Tepi Jauh Lebih Diskriminatif daripada Warna Global:** Pada analisis `6.180` fitur tabular, kelompok **HOG Texture & Edge (`5.988` fitur) menyumbang `80,49%`** dari total *Gini importance* Random Forest (dibanding `18,15%` *Color Histogram RGB* dan `1,36%` *HSV*), menegaskan bahwa struktur kontur dan tekstur permukaan merupakan pembeda utama material daur ulang.
* **Sensitivitas terhadap Deformasi Fisik & Kontaminasi:** Sampah daur ulang yang mengalami perubahan bentuk ekstrem (kardus basah/hancur menyerupai kompos) atau wadah yang tertutup penuh sisa makanan menjadi sumber ambiguitas visual terbesar pada data uji.

**Insight dari Modeling:**

* **Kesesuaian Inductive Bias Menentukan Lonjakan Akurasi:** Konvolusi lokal 2D dan pembagian bobot spasial pada CNN (*MobileNetV2* dan *EfficientNetB0*) secara alami mempertahankan topologi objek serta invariansi posisi, sehingga mengungguli *Random Forest* (`+0,1292` *F1-Macro*) yang kehilangan relasi spasial akibat perataan fitur ke vektor 1D.
* **Kombinasi Augmentasi & Regularisasi Efektif Menekan Overfitting:** Penerapan *data augmentation*, *class weighting*, *partial fine-tuning* (`30` layer teratas), *Dropout*, *L2 regularization*, dan *Early Stopping* berhasil menghilangkan gejala *overfitting* yang terjadi pada *Random Forest* (`Train Acc = 0,9992` vs `Val Acc = 0,8319`), menghasilkan *gap* latih-validasi di bawah `0,4%` pada kedua arsitektur CNN.
* **Terdapat Trade-Off Jelas antara Presisi Maksimal dan Kecepatan Edge:** **EfficientNetB0** memberikan akurasi dan *ROC-AUC* tertinggi untuk sistem pemilahan terpusat, sedangkan **MobileNetV2** menawarkan kecepatan inferensi CPU **2,01× lebih cepat** (`42,57 ms` vs `85,58 ms`) dan ukuran model `23,3%` lebih ringkas (`22,66 MB` vs `29,53 MB`) dengan selisih `F1-Macro` hanya `0,0075`.

---

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
| :--- | :--- | :--- |
| **L** – Learning Problem | Merumuskan klasifikasi biner sampah selaras dengan **SDG 12.5**, menggabungkan tiga dataset publik (`29.749` citra), melakukan standardisasi RGB (`224 × 224`), dan mengunci partisi *stratified* `70:15:15` (`SEED = 42`). | Kualitas integrasi data lintas domain, standardisasi kanal warna sejak awal, dan penguncian *Test Set* mencegah kebocoran data (*data leakage*) serta memastikan evaluasi akhir bersifat objektif. |
| **M** – Model Design | Membangun empat model pembanding dari dua paradigma: **Logistic Regression** (`96` fitur warna) dan **Random Forest** (`6.180` fitur `RGB/HSV + HOG`) melawan **MobileNetV2** dan **EfficientNetB0** (*Transfer Learning ImageNet*). | Pemahaman *inductive bias* arsitektur sangat krusial: model berbasis vektor 1D mudah mengalami *underfitting* atau *overfitting* pada citra, sedangkan CNN mampu mengekstrak hierarki fitur spasial 2D secara otomatis. |
| **O** – Optimization | Melakukan *hyperparameter tuning* pada model klasik serta menerapkan *partial fine-tuning* (`30` layer teratas), *data augmentation*, *Dropout* (`0,4` & `0,3`), *L2 regularization* (`1e-4`), `ReduceLROnPlateau`, dan `EarlyStopping` pada CNN. | Optimasi yang terukur pada *Validation Set* meningkatkan `F1-Macro` dari `0,7889` (*Baseline*) menjadi `0,9698` (*EfficientNetB0 Val*), sekaligus menjaga stabilitas konvergensi pelatihan tanpa *overfitting*. |
| **P** – Predict & Evaluate | Mengeksekusi evaluasi satu kali pada *Test Set* (`4.463` sampel) dengan `threshold = 0,5` tetap, menganalisis *Confusion Matrix*, kurva ROC, *Feature Importance*, *Error Analysis*, dan umpan balik *lifecycle*. | Evaluasi tidak berhenti pada angka akurasi agregat: *error analysis* mengungkap batas kemampuan model pada sampah basah/terkontaminasi dan menjadi dasar terarah untuk iterasi pengembangan berikutnya. |

---

### 8.4 Kontribusi Proyek

**Manfaat Praktis:**

Model yang dihasilkan dapat diintegrasikan ke dalam prototipe **tempat sampah pintar (*smart bin*)** berbasis kamera maupun sistem pemilahan awal pada bank sampah dan fasilitas pengelolaan limbah terpadu (TPST). Dengan latensi inferensi `42,57–85,58 ms/citra` pada CPU standar, sistem mampu memberikan umpan balik pemilahan secara otomatis tanpa memerlukan perangkat keras GPU berbiaya tinggi.

**Kontribusi terhadap SDGs:**

Proyek ini mendukung **SDG 12 (Konsumsi dan Produksi yang Bertanggung Jawab)**, khususnya **Target 12.5** (*mengurangi timbulan limbah secara substansial melalui pencegahan, pengurangan, daur ulang, dan penggunaan kembali*):

* **Kontribusi Terukur:** Dengan tingkat akurasi `96,73%` dan kemampuan mendeteksi `96,99%` sampah daur ulang (*Recall = 2.323 / 2.395*) sekaligus menekan kontaminasi sampah non-daur ulang hingga `3,58%` (*FP = 74 / 2.068*), sistem ini berpotensi meningkatkan kemurnian bahan baku daur ulang dan mengurangi volume material bernilai guna yang berakhir di tempat pembuangan akhir (TPA).
* **Keterbatasan Kontribusi:** Model saat ini masih beroperasi pada tingkat klasifikasi biner (*Recyclable* vs *Non-Recyclable*) untuk satu objek dominan per bingkai citra, sehingga belum memisahkan kategori material spesifik (plastik PET, logam, kertas, kaca) secara multi-kelas maupun mendeteksi banyak objek sekaligus dalam tumpukan sampah padat tanpa tahap deteksi objek (*object detection*) tambahan.

**Pembelajaran yang Didapat:**

* Menerapkan siklus hidup *Machine Learning* ujung-ke-ujung (**L → M → O → P**) secara disiplin, mulai dari perumusan masalah berbasis dampak keberlanjutan hingga dokumentasi yang *reproducible*.
* Memahami secara empiris perbedaan kapasitas representasi fitur rekayasa manual (`RGB/HSV + HOG`) dibandingkan pembelajaran fitur hierarkis pada *Convolutional Neural Network*.
* Mengasah keterampilan diagnosis model secara kuantitatif dan kualitatif melalui analisis *generalization gap*, *feature importance*, *confusion matrix*, serta inspeksi visual *error analysis*.

---

## 9. FUTURE WORK

Saran pengembangan lanjutan berdasarkan temuan *Error Analysis* (`FP = 74`, `FN = 72`) dan evaluasi operasional:

**Data:**

* [x] Mengumpulkan lebih banyak data (*hard-negative samples* berupa wadah plastik keras non-daur ulang bening dan kardus basah/terdeformasi)
* [x] Menambah variasi data (pelabelan multi-objek dengan *bounding box* untuk kondisi tumpukan sampah campuran serta perluasan ke klasifikasi multi-kelas jenis material)
* [ ] Feature engineering lebih lanjut

**Model:**

* [ ] Mencoba arsitektur DL yang lebih kompleks
* [ ] Hyperparameter tuning lebih ekstensif
* [x] Ensemble methods (combining models — menggabungkan prediksi *EfficientNetB0* dan *MobileNetV2* beserta kalibrasi probabilitas *temperature scaling*)
* [x] Transfer learning dengan model yang lebih besar (integrasi arsitektur *object detection* seperti *YOLOv8* / *RT-DETR* untuk lokalisasi banyak objek sampah dalam satu bingkai)

**Deployment:**

* [x] Membuat API (Flask/FastAPI)
* [x] Membuat web application (Streamlit/Gradio)
* [x] Containerization dengan Docker
* [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**

* [x] Model compression (pruning, quantization — konversi ke format *TensorFlow Lite / ONNX INT8* untuk perangkat *edge* seperti Raspberry Pi atau Jetson Nano)
* [x] Improving inference speed
* [x] Reducing model size

---

### Menjalankan Dashboard Streamlit

Gunakan Python 3.12 agar kompatibel dengan `scikit-learn==1.6.1` yang dipakai artefak model. Jalankan perintah berikut dari root repositori di PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Aplikasi hanya menampilkan alur prediksi gambar dan otomatis memilih model dengan F1-Macro validasi tertinggi dari laporan evaluasi serta artefak yang tersedia. Threshold klasifikasi mengikuti nilai yang digunakan pada evaluasi final, tanpa kontrol threshold di antarmuka. Model CNN memakai preprocessing yang tertanam di model; model klasik memerlukan fitur histogram warna + HOG, dan Logistic Regression juga memerlukan `standard_scaler.joblib` di `models/`.

---

## 10. REPRODUCIBILITY

### 10.1 GitHub Repository

* **Link Repository:** `[(https://github.com/ArDS1401/smart-trash-cv.git)]`
* **Link Video Pembahasan:** `[Masukkan URL Video Pembahasan Proyek Anda di sini]`

**Kelengkapan Artefak Repositori:**

* ✅ Notebook Jupyter/Colab lengkap beserta output eksekusi
* ✅ `requirements.txt` untuk reproduksi pustaka Python
* ✅ `README.md` terstruktur sesuai tahapan *lifecycle* (**L → M → O → P**)
* ✅ Struktur direktori terorganisir (`notebooks/`, `models/`, `reports/figures/`, `reports/metrics/`)
* ✅ `.gitignore` untuk mengecualikan berkas dataset mentah dan berkas model biner berukuran besar (`*.npz`, `*.zip`, `*.joblib`, `*.keras`)

**Struktur Folder Proyek (`smart-trash-cv`):**

```text
smart-trash-cv/
├── data/                                        # [L] Metadata split & folder data lokal (diabaikan di .gitignore)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb            # [L] Rumusan masalah, SDG 12.5, & eksplorasi data awal
│   ├── 02_data_preparation.ipynb                # [L] Pembersihan, standardisasi RGB, fitur HOG, & split 70:15:15
│   ├── 03_model_design_baseline_ml.ipynb        # [M] Desain & evaluasi Baseline (LogReg) & Advanced ML (RF)
│   ├── 04_tuning_advanced_ml.ipynb              # [O] Hyperparameter tuning model Machine Learning klasik
│   ├── 04_deep_learning_design.ipynb            # [M] Desain arsitektur Transfer Learning (MobileNetV2 & EfficientNetB0)
│   ├── 05_deep_learning_optimization.ipynb      # [O] Fine-tuning, regularisasi, & eksperimen optimasi CNN
│   └── 06_final_evaluation.ipynb                # [P] Evaluasi akhir satu kali pada Test Set & error analysis
├── models/                                      # Artefak model terlatih (.joblib & .keras;gu
