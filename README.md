# Proyek Akhir Data Science: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

**Identitas Peserta:**
- **Nama:** Mohamad Zaky Bahtiar Arifianto
- **ID Dicoding:** `zaxkyy`

---

## Business Understanding

**Jaya Jaya Institut** adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan menyelenggarakan beragam program studi sarjana di bidang keperawatan, manajemen, teknik informatika, layanan sosial, komunikasi, desain, hingga agrikultur. Meskipun memiliki reputasi pengajaran yang kuat, institusi ini menghadapi tantangan strategis berupa **tingginya angka mahasiswa putus studi (*Dropout*)**.

Tingginya tingkat *dropout* berdampak langsung pada hilangnya potensi pendapatan biaya pendidikan (*tuition fee*) jangka panjang, menurunnya rasio kelulusan tepat waktu yang memengaruhi akreditasi institusi, serta terhambatnya pencapaian misi akademik kampus.

### Permasalahan Bisnis
1. **Tingginya Proporsi Mahasiswa Putus Studi:** Dari **4.424 mahasiswa** historis yang tercatat, sebanyak **1.421 mahasiswa (`32,12%`)** berakhir *Dropout*, **794 mahasiswa (`17,95%`)** masih berstatus *Enrolled*, dan **2.209 mahasiswa (`49,93%`)** berhasil *Graduate*. Hampir 1 dari 3 mahasiswa tidak menyelesaikan studi hingga lulus.
2. **Keterbatasan Pemetaan Faktor Pendorong Risiko:** Manajemen akademik membutuhkan bukti kuantitatif yang terukur mengenai faktor pendorong utama *dropout*—baik dari aspek performa akademik semester awal (jumlah mata kuliah lulus dan nilai semester 1–2), kondisi finansial (ketepatan pembayaran SPP, status penunggak, kepemilikan beasiswa), jalur masuk, jadwal kuliah, program studi, maupun usia saat masuk.
3. **Ketiadaan Sistem Peringatan Dini (*Early Warning System*):** Bagian kemahasiswaan dan dosen wali belum memiliki sistem prediksi interaktif untuk mendeteksi mahasiswa berisiko tinggi sejak dini sehingga tindakan pendampingan akademik maupun bantuan finansial sering terlambat diberikan.

### Cakupan Proyek
1. **Exploratory Data Analysis (`notebook.ipynb`):** Audit kualitas data, EDA *univariate* & *multivariate*, pengujian hipotesis statistik (*Chi-Square* & *Kruskal-Wallis*), serta analisis efek risiko gabungan (*compounding risk*).
2. **Pemodelan & Explainability (`notebook.ipynb`):** *Feature engineering* berbasis domain pendidikan (rasio kelulusan semester 1–2, tren nilai, flag risiko finansial), pembandingan 6 skema model (*Logistic Regression Balanced*, *Random Forest Balanced*, *Extra Trees Balanced*, *XGBoost Standard*, *XGBoost Balanced Weight*, dan *Soft Voting Ensemble*) menggunakan *5-Fold Stratified Cross-Validation*, evaluasi lengkap (*Classification Report*, *Confusion Matrix*, *Multi-Class OvR ROC Curve*), serta *Permutation Importance*.
3. **Business Dashboard (`metabase.db.mv.db` & `zaxkyy-dashboard.png`):** Pembersihan dataset khusus dashboard (`prepare_dashboard_data.py` -> `data/student_performance_dashboard.csv`), penyimpanan ke database MySQL `jaya_jaya_institut`, serta pembangunan dashboard interaktif di Metabase (`v0.65.8.3`).
4. **Prototype Sistem Peringatan Dini (`app.py`):** Aplikasi web interaktif berbasis Streamlit dengan 3 tab (*Prediksi Individu*, *Prediksi Batch CSV*, dan *Ringkasan Model & Faktor Penting*) yang siap di-deploy ke **Streamlit Community Cloud**.

---

## Persiapan

### Sumber Data
Dataset resmi proyek bersumber dari repositori Dicoding (`data/data.csv`, terdiri dari **4.424 baris dan 37 kolom**, pemisah titik koma `;`, 0 *missing values*, 0 duplikasi):
- URL: `https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/students_performance/data.csv`

Untuk keperluan Business Dashboard, script `prepare_dashboard_data.py` menghasilkan `data/student_performance_dashboard.csv` (**4.424 baris dan 41 kolom**, 0 *missing values*, 0 duplikasi) di mana **seluruh 17 kolom berkode numerik telah dikonversi menjadi label teks deskriptif** (seperti `Gender`, `Course`, `Tuition_fees_up_to_date`, `Debtor`, `Scholarship_holder`, `Daytime_evening_attendance`, `Marital_status`, `Application_mode`, `Previous_qualification`, `Nacionality`, kualifikasi & pekerjaan orang tua) beserta kolom segmentasi `Age_Group`, `Approval_Rate_Sem1`, `Approval_Rate_Sem2`, dan `Is_Dropout`.

### Setup Environment Python
Proyek dikembangkan menggunakan **Python 3.9.13** dan daftar paket terkunci pada `requirements.txt` yang kompatibel dengan lingkungan Linux **Streamlit Community Cloud** (disarankan menggunakan Python 3.9–3.12 saat deployment di Streamlit Cloud).

```bash
# 1. Masuk ke folder submission/
cd submission

# 2. Buat dan aktifkan virtual environment
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# 3. Instal dependensi dari requirements.txt
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Opsional)* Jika ingin menjalankan ulang pembersihan data & unggah tabel ke MySQL XAMPP lokal (`127.0.0.1:3306`, database `jaya_jaya_institut`):
```bash
pip install pymysql sqlalchemy
python prepare_dashboard_data.py
```

### Setup & Menjalankan Docker Metabase dengan `metabase.db.mv.db`
File database Metabase `metabase.db.mv.db` dibangun menggunakan image **`metabase/metabase:v0.65.8.3`** dengan `MB_DB_FILE=/metabase-data/metabase.db` dan terhubung ke database MySQL lokal `jaya_jaya_institut` (tabel `student_performance_dashboard`).

Pastikan **Docker Desktop** dan **MySQL XAMPP** (berisi database `jaya_jaya_institut`, tabel `student_performance_dashboard`) sudah aktif, lalu jalankan perintah berikut dari direktori `submission/`:

**Windows PowerShell:**
```powershell
docker pull metabase/metabase:v0.65.8.3

# 1. Buat container baru dengan direktori /metabase-data yang writable
docker create `
  --name metabase-edu `
  -p 3000:3000 `
  --add-host=host.docker.internal:host-gateway `
  -e MB_DB_FILE=/metabase-data/metabase.db `
  --entrypoint sh `
  metabase/metabase:v0.65.8.3 `
  -c "mkdir -p /metabase-data/metabase.db && (chown -R metabase:metabase /metabase-data 2>/dev/null || chmod -R 777 /metabase-data) && exec /app/run_metabase.sh"

# 2. Salin metabase.db.mv.db ke path H2 di dalam container, lalu jalankan
docker cp .\metabase.db.mv.db metabase-edu:/metabase-data/metabase.db/metabase.db.mv.db
docker start metabase-edu
```

**macOS / Linux:**
```bash
docker pull metabase/metabase:v0.65.8.3

docker create \
  --name metabase-edu \
  -p 3000:3000 \
  --add-host=host.docker.internal:host-gateway \
  -e MB_DB_FILE=/metabase-data/metabase.db \
  --entrypoint sh \
  metabase/metabase:v0.65.8.3 \
  -c "mkdir -p /metabase-data/metabase.db && (chown -R metabase:metabase /metabase-data 2>/dev/null || chmod -R 777 /metabase-data) && exec /app/run_metabase.sh"

docker cp ./metabase.db.mv.db metabase-edu:/metabase-data/metabase.db/metabase.db.mv.db
docker start metabase-edu
```

Untuk menghentikan container secara aman agar file database H2 tersimpan utuh:
```bash
docker stop metabase-edu
```

---

## Business Dashboard

Dashboard bisnis **`Student Dropout Monitoring - Jaya Jaya Institut`** dibangun di **Metabase (`v0.65.8.3`)** menggunakan data bersih dari tabel MySQL `jaya_jaya_institut.student_performance_dashboard` (**4.424 mahasiswa**, **0 *missing values***, **0 duplikasi**, dan **0 label angka mentah**).

### Kredensial Akses Metabase
- **URL Lokal:** `http://localhost:3000`
- **Site Name:** `Jaya Jaya Institut`
- **Nama Admin:** `Mohamad Zaky Bahtiar Arifianto`
- **Email:** `root@mail.com`
- **Password:** `root123`

### Ringkasan Isi Dashboard (14 Kartu & 4 Filter Interaktif)
Dashboard dilengkapi **4 filter dinamis** di bagian atas (**`Course`**, **`Gender`**, **`Scholarship_holder`**, **`Status`**) yang terhubung ke seluruh **14 kartu visualisasi**:
1. **5 KPI Cards Utama:**
   - **Total Mahasiswa:** `4.424`
   - **Total Dropout:** `1.421`
   - **Dropout Rate (%):** `32,1%`
   - **Total Graduate:** `2.209`
   - **Total Enrolled:** `794`
2. **Faktor Finansial & Beasiswa (3 Stacked Bar Charts):**
   - **Status vs Ketepatan Bayar SPP (`Tuition_fees_up_to_date`):** Mahasiswa yang tidak lancar membayar SPP (`No`) mengalami *Dropout* hingga **86,55%** (457/528).
   - **Status vs Penerima Beasiswa (`Scholarship_holder`):** Penerima beasiswa memiliki *Dropout Rate* hanya **12,19%** dibanding non-beasiswa **38,71%**.
   - **Status vs Penunggak (`Debtor`):** Mahasiswa penunggak (`Yes`) mencatat *Dropout Rate* **62,03%** dibanding non-penunggak **28,28%**.
3. **Faktor Demografi & Jadwal Kuliah (3 Stacked Bar Charts):**
   - **Status berdasarkan Gender:** Laki-laki (`Male`) memiliki *Dropout Rate* **45,05%** dibanding perempuan (`Female`) **25,10%**.
   - **Status berdasarkan Kelompok Usia (`Age_Group`):** Kelompok usia `26-35` (**57,58%**) dan `>35` (**53,06%**) jauh lebih rentan dibanding `<=20` (**21,25%**).
   - **Status berdasarkan Jadwal Kuliah (`Daytime_evening_attendance`):** Kelas malam (*Evening*) mencatat *Dropout Rate* **42,86%** dibanding kelas siang (*Daytime*) **30,80%**.
4. **Performa Akademik Semester 1 & 2 (2 Grouped Bar Charts):**
   - **Rata-rata Nilai (Grade) Semester 1 & 2 per Status:** Mahasiswa *Dropout* rata-rata bernilai `7,26` (Sem 1) dan turun menjadi `5,90` (Sem 2), sedangkan *Graduate* bertahan di `12,64` (Sem 1) dan `12,70` (Sem 2).
   - **Rata-rata Mata Kuliah Lulus Semester 1 & 2 per Status:** Mahasiswa *Dropout* rata-rata hanya lulus `2,55` MK (Sem 1) dan `1,94` MK (Sem 2), sedangkan *Graduate* konsisten di `6,23` MK dan `6,18` MK.
5. **Sebaran Status per Program Studi (Horizontal Stacked Bar Chart):**
   - Menampilkan seluruh **17 program studi** diurutkan dari rasio *Dropout* tertinggi (*Biofuel Production Technologies* `66,67%`, *Equinculture* `55,32%`, *Informatics Engineering* `54,12%`, *Management (Evening)* `50,75%`) hingga terendah (*Nursing* `15,40%`).

![Business Dashboard — Student Dropout Monitoring Jaya Jaya Institut](zaxkyy-dashboard.png)

---

## Menjalankan Sistem Machine Learning

Prototype aplikasi *Early Warning System* dibangun menggunakan **Streamlit** pada `app.py` dan memuat pipeline model terbaik dari `model/model.joblib` beserta metadata evaluasi di `model/model_metadata.json`.

### Link Deployment Streamlit Community Cloud
- **Aplikasi Live:** https://submission-akhir-zaxkyy-menyelesaikan-permasalahan-institusi-p.streamlit.app/

### Menjalankan Secara Lokal
Pastikan seluruh dependensi di `requirements.txt` telah terinstal, lalu jalankan perintah berikut di direktori `submission/`:
```bash
streamlit run app.py
```
Aplikasi dapat diakses melalui browser di `http://localhost:8501`.

### Fitur Utama Aplikasi (`app.py`)
1. **Tab 1 — Prediksi Individu (Early Warning):** Form input interaktif berbasis label teks deskriptif (dilengkapi tombol preset *"Profil Berisiko Tinggi Dropout"*, *"Profil Risiko Sedang"*, dan *"Profil Berisiko Rendah (Graduate)"* di sidebar), menampilkan prediksi status akhir, *Plotly Gauge Chart* probabilitas *Dropout*, distribusi probabilitas 3 kelas, kategori risiko (`Rendah` `<30%`, `Sedang` `30–59,9%`, `Tinggi` `>=60%`), serta rekomendasi tindakan bimbingan yang dipersonalisasi sesuai profil risiko input.
2. **Tab 2 — Prediksi Batch (Upload CSV):** Mendukung unggahan file CSV (pemisah `,` maupun `;`), dilengkapi template CSV contoh yang dapat diunduh, validasi kolom, pengisian otomatis fitur opsional via median/modus dataset latih, ringkasan KPI massal, grafik distribusi risiko, tabel hasil yang dapat difilter, serta tombol ekspor hasil ke CSV.
3. **Tab 3 — Ringkasan Model & Faktor Penting:** Menampilkan metrik performa model aktif, tabel perbandingan 6 algoritma, *Confusion Matrix*, dan grafik **Top 15 Permutation Importance**.

### Perbandingan Evaluasi 6 Model (`notebook.ipynb`)
*5-Fold Stratified Cross-Validation* (`N_train = 3.539`) & *Holdout Test Set* (`N_test = 885`):

| Model | CV Accuracy | CV Macro F1 | CV Macro ROC-AUC | Test Accuracy | Test Macro F1 | Test Dropout Recall | Test Dropout F1 | Test Macro ROC-AUC | Test Dropout ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Soft Voting Ensemble** *(Terpilih)* | **0.7827** | 0.7277 | **0.8976** | 0.7672 | 0.7121 | 0.7148 | 0.7632 | **0.8947** | **0.9174** |
| XGBoost (Balanced Weight) | 0.7700 | **0.7331** | 0.8975 | 0.7458 | 0.7129 | 0.6937 | 0.7621 | 0.8887 | 0.9129 |
| XGBoost (Standard) | 0.7838 | 0.7129 | 0.8969 | **0.7774** | 0.7108 | **0.7465** | **0.7737** | 0.8930 | 0.9170 |
| Extra Trees (Balanced) | 0.7635 | 0.7207 | 0.8927 | 0.7650 | **0.7245** | 0.7077 | 0.7672 | 0.8874 | 0.9108 |
| Random Forest (Balanced) | 0.7663 | 0.7106 | 0.8873 | 0.7616 | 0.7114 | 0.7289 | 0.7709 | 0.8896 | 0.9129 |
| Logistic Regression (Balanced) | 0.7525 | 0.7125 | 0.8861 | 0.7299 | 0.6907 | 0.6901 | 0.7438 | 0.8816 | 0.9125 |

---

## Conclusion

Berdasarkan hasil Exploratory Data Analysis (EDA), uji signifikansi statistik, dan pemodelan Machine Learning pada **4.424 mahasiswa** Jaya Jaya Institut, disimpulkan bahwa:

1. **Tingkat Dropout Kritis (`32,12%`):** Sebanyak **1.421 dari 4.424 mahasiswa** mengalami *Dropout*, **794 (`17,95%`)** berstatus *Enrolled*, dan hanya **2.209 (`49,93%`)** yang lulus (*Graduate*).
2. **Performa Akademik Semester 1 & 2 adalah Penentu Utama (`Overall_approval_rate` & `Approval_rate_2nd_sem`):** Mahasiswa *Dropout* rata-rata hanya lulus **2,55 MK** di Semester 1 (`Grade = 7,26`) dan turun menjadi **1,94 MK** di Semester 2 (`Grade = 5,90`, median `0,00`), jauh tertinggal dari *Graduate* (`6,23 MK` & `6,18 MK`, nilai `12,64` & `12,70`; $p < 10^{-300}$). Pada *Permutation Importance*, **`Overall_approval_rate` (`0,0234`)**, **`Tuition_fees_up_to_date` (`0,0145`)**, **`Approval_rate_2nd_sem` (`0,0121`)**, **`Course` (`0,0100`)**, dan **`Total_approved` (`0,0072`)** menempati peringkat 5 besar pendorong prediksi model.
3. **Masalah Pembayaran SPP & Tunggakan Memicu Risiko Ekstrem:** Mahasiswa dengan pembayaran SPP tidak lancar (`Tuition_fees_up_to_date = No`) memiliki *Dropout Rate* **86,55%** (vs **24,74%** jika lancar; $\chi^2 = 823,55, p = 1,47 \times 10^{-179}$). Status penunggak (`Debtor = Yes`) mencatat **62,03% *Dropout*** (vs **28,28%**). Sebaliknya, penerima beasiswa (`Scholarship_holder = Yes`) hanya memiliki *Dropout Rate* **12,19%** (vs **38,71%** non-beasiswa).
4. **Efek Risiko Gabungan (*Compounding Risk*) Akademik & Finansial:** Mahasiswa dengan SPP lancar dan kelulusan Semester 1 `>=50%` hanya memiliki *Dropout Rate* **12,73%**, namun melonjak menjadi **67,70%** bila gagal `>50%` MK Semester 1, dan mencapai puncak **93,48% *Dropout*** apabila mengalami tunggakan SPP sekaligus kelulusan Semester 1 `<50%`.
5. **Kesenjangan Prodi, Usia Dewasa, & Kelas Malam:** Rasio *Dropout* tertinggi berada pada prodi *Biofuel Production Technologies* (**66,67%**), *Equinculture* (**55,32%**), *Informatics Engineering* (**54,12%**, dengan kelulusan hanya **8,24%**), dan *Management (Evening)* (**50,75%**; volume *dropout* terbanyak yaitu **136 mahasiswa**). Mahasiswa usia `26–35` (**57,58%**) dan `>35` (**53,06%**), kelas malam (**42,86%**), serta laki-laki (**45,05%**) mencatat risiko signifikan lebih tinggi.
6. **Kinerja Sistem Early Warning (`Soft Voting Ensemble`):** Model terpilih meraih **CV Macro ROC-AUC `0,8976`**, **Test Macro ROC-AUC `0,8947`**, **Test Accuracy `76,72%`**, **Test Macro F1 `0,7121`**, serta **Dropout OvR ROC-AUC `0,9174`** (`Recall = 71,48%`, `Precision = 81,85%`, `F1 = 76,32%`), membuktikan keandalannya dalam memeringkat risiko putus studi secara dini.

---

## Rekomendasi Action Items

1. **Sistem Deteksi Dini Otomatis Pasca-Ujian Tengah/Akhir Semester 1:**
   - **Tindakan:** Integrasikan skoring batch `app.py` dengan sistem SIAKAD kampus di setiap akhir Semester 1 dan Semester 2 untuk menandai otomatis mahasiswa dengan `Prob_Dropout >= 60%` atau rasio kelulusan MK `< 50%`.
   - **Target Terukur:** Menjangkau **100% mahasiswa berisiko tinggi** untuk sesi konseling wajib bersama Dosen Wali dalam 14 hari pertama sebelum registrasi semester berikutnya.
2. **Skema Restrukturisasi Pembayaran SPP & Beasiswa Darurat Berbasis Risiko:**
   - **Tindakan:** Mengingat **86,55%** mahasiswa penunggak SPP berakhir *Dropout*, bagian keuangan perlu menawarkan skema cicilan UKT fleksibel atau penangguhan sementara sebelum pemblokiran KRS, disertai alokasi kuota beasiswa retensi bagi mahasiswa berkinerja akademik baik (`Grade >= 12`) yang mengalami kendala finansial.
   - **Target Terukur:** Menurunkan *Dropout Rate* pada kelompok penunggak/terlambat bayar dari **86,55%** menjadi **< 55%** dalam 2 tahun akademik.
3. **Program Remedial & Kurikulum Pendamping Khusus Prodi Rawan (`Informatics Engineering`, `Equinculture`, `Management Evening`):**
   - **Tindakan:** Melakukan audit beban kurikulum semester 1–2 pada *Informatics Engineering* (*Dropout* **54,12%**, kelulusan hanya **8,24%**) dan *Equinculture* (**55,32%**), serta menyediakan tutorial tambahan (*peer tutoring*) untuk mata kuliah dasar dengan tingkat ketidaklulusan tertinggi, mengadopsi praktik baik dari prodi *Nursing* (*Dropout* **15,40%**, *Graduate* **71,54%**).
   - **Target Terukur:** Meningkatkan rata-rata mata kuliah lulus Semester 1 pada 4 prodi berisiko tertinggi minimal **+1,5 MK** dan menurunkan *Dropout Rate* prodi sebesar **10–15 poin persentase**.
4. **Dukungan Fleksibel untuk Mahasiswa Dewasa (`>=26 tahun`) & Kelas Malam (*Evening*):**
   - **Tindakan:** Menyediakan rekaman kuliah asinkron, jadwal bimbingan akademik malam/akhir pekan secara daring, serta jalur penyesuaian beban SKS (studi paruh waktu terstruktur) bagi mahasiswa pekerja di *Management (Evening)* dan mahasiswa berusia `>=26 tahun`.
   - **Target Terukur:** Memangkas *Dropout Rate* kelas malam dari **42,86%** menjadi **< 30%** dalam 4 semester.
5. **Pemantauan Berkelanjutan via Business Dashboard Metabase:**
   - **Tindakan:** Mewajibkan tinjauan bulanan oleh Wakil Rektor Bidang Akademik dan Ketua Program Studi menggunakan dashboard Metabase `Student Dropout Monitoring - Jaya Jaya Institut` dengan filter per program studi dan status pembayaran untuk mengevaluasi efektivitas intervensi secara real-time.
