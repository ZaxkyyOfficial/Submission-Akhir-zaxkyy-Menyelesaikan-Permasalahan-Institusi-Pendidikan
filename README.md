# Proyek Akhir Data Science: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

**Identitas Peserta:**
- **Nama:** Mohamad Zaky Bahtiar Arifianto
- **ID Dicoding:** `zaxkyy`

---

## Business Understanding

**Jaya Jaya Institut** merupakan salah satu institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan telah menghasilkan banyak lulusan dengan reputasi yang sangat baik. Meskipun demikian, pihak manajemen masih menghadapi tantangan serius berupa tingginya jumlah mahasiswa yang tidak menyelesaikan pendidikannya (*dropout*).

Tingginya angka mahasiswa putus studi berdampak langsung pada keberlanjutan operasional institusi, capaian rasio kelulusan tepat waktu, serta hilangnya potensi pengembangan talenta akademik. Oleh karena itu, Jaya Jaya Institut ingin mendeteksi sedini mungkin mahasiswa yang berpotensi *dropout* agar pihak kampus dapat segera memberikan pendampingan dan bimbingan khusus.

### Permasalahan Bisnis
1. **Tingginya Jumlah Mahasiswa Putus Studi (*Dropout*):** Institusi menghadapi permasalahan tingginya mahasiswa yang berhenti di tengah masa perkuliahan sebelum menyelesaikan studi, sehingga diperlukan pemantauan terstruktur untuk menekan laju *dropout*.
2. **Belum Terpetakannya Faktor Pendorong Risiko Secara Kuantitatif:** Manajemen akademik memerlukan pemahaman berbasis data mengenai faktor-faktor yang paling berpengaruh terhadap *dropout* mahasiswa, baik dari sisi performa akademik semester awal, kondisi finansial, program studi, maupun latar belakang demografis.
3. **Ketiadaan Sistem Deteksi Dini (*Early Warning System*):** Bagian kemahasiswaan dan dosen wali belum memiliki sistem prediksi interaktif untuk mengidentifikasi mahasiswa aktif yang berisiko *dropout* sedini mungkin guna memberikan intervensi dan bimbingan khusus secara tepat waktu.

### Cakupan Proyek
1. **Exploratory Data Analysis (`notebook.ipynb`):** Audit kualitas data, EDA *univariate* & *multivariate*, pengujian hipotesis statistik (*Chi-Square* & *Kruskal-Wallis*), serta analisis efek risiko gabungan (*compounding risk*).
2. **Pemodelan Klasifikasi Biner (`notebook.ipynb`):** Memisahkan data mahasiswa berstatus aktif (`Enrolled`) sebagai target prediksi masa mendatang, lalu melatih model klasifikasi biner (`1 = Dropout`, `0 = Graduate`) pada data mahasiswa yang sudah memiliki status akhir. Membandingkan 6 skema model (*Logistic Regression Balanced*, *Random Forest Balanced*, *Extra Trees Balanced*, *XGBoost Standard*, *XGBoost Balanced Weight*, dan *Soft Voting Ensemble*) menggunakan *5-Fold Stratified Cross-Validation*, evaluasi lengkap (*Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC-AUC*, *Confusion Matrix*), *Permutation Importance*, serta simulasi prediksi risiko pada data `Enrolled`.
3. **Business Dashboard (`metabase.db.mv.db` & `zaxkyy-dashboard.png`):** Pembersihan dataset khusus dashboard (`prepare_dashboard_data.py` -> `data/student_performance_dashboard.csv`), penyimpanan ke database MySQL `jaya_jaya_institut`, serta pembangunan dashboard interaktif di Metabase (`v0.65.8.3`).
4. **Prototype Sistem Peringatan Dini (`app.py`):** Aplikasi web interaktif berbasis Streamlit untuk prediksi biner (`Berpotensi Dropout` vs `Berpotensi Graduate`) dengan 3 tab (*Prediksi Individu*, *Prediksi Batch CSV*, dan *Ringkasan Model & Faktor Penting*) yang telah di-deploy ke **Streamlit Community Cloud**.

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

Prototype aplikasi *Early Warning System* dibangun menggunakan **Streamlit** pada `app.py` dan memuat pipeline model klasifikasi biner terbaik (`1 = Dropout`, `0 = Graduate`) dari `model/model.joblib` beserta metadata evaluasi di `model/model_metadata.json`.

### Link Deployment Streamlit Community Cloud
- **Aplikasi Live:** https://submission-akhir-zaxkyy-menyelesaikan-permasalahan-institusi-p.streamlit.app/

### Menjalankan Secara Lokal
Pastikan seluruh dependensi di `requirements.txt` telah terinstal, lalu jalankan perintah berikut di direktori `submission/`:
```bash
streamlit run app.py
```
Aplikasi dapat diakses melalui browser di `http://localhost:8501`.

### Fitur Utama Aplikasi (`app.py`)
1. **Tab 1 — Prediksi Individu (Early Warning):** Form input interaktif berbasis label teks deskriptif (dilengkapi tombol preset *"Profil Berisiko Tinggi Dropout"*, *"Profil Risiko Sedang"*, dan *"Profil Berisiko Rendah (Graduate)"* di sidebar), menampilkan prediksi biner (`Berpotensi Dropout` vs `Berpotensi Graduate`), *Plotly Gauge Chart* probabilitas *Dropout*, perbandingan probabilitas *Dropout* vs *Graduate*, kategori risiko (`Rendah` `<30%`, `Sedang` `30–59,9%`, `Tinggi` `>=60%`), serta rekomendasi tindakan bimbingan khusus sesuai profil risiko input.
2. **Tab 2 — Prediksi Batch (Upload CSV):** Mendukung unggahan file CSV data mahasiswa (termasuk mahasiswa aktif / berstatus `Enrolled`, pemisah `,` maupun `;`), dilengkapi template CSV contoh yang dapat diunduh, validasi kolom, pengisian otomatis fitur opsional via median/modus dataset latih, ringkasan KPI massal, grafik distribusi risiko, tabel hasil yang dapat difilter, serta tombol ekspor hasil ke CSV.
3. **Tab 3 — Ringkasan Model & Faktor Penting:** Menampilkan metrik performa klasifikasi biner (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`), ringkasan simulasi prediksi pada 794 siswa aktif `Enrolled`, tabel perbandingan 6 algoritma, *Confusion Matrix* 2×2, dan grafik **Top 15 Permutation Importance**.

### Perbandingan Evaluasi 6 Model Biner (`notebook.ipynb`)
*5-Fold Stratified Cross-Validation* (`N_train = 2.904`) & *Holdout Test Set* (`N_test = 726`) dari `3.630` mahasiswa berlabel akhir (`Dropout = 1`, `Graduate = 0`), dengan `794` mahasiswa `Enrolled` dipisahkan untuk simulasi prediksi masa mendatang:

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Soft Voting Ensemble** *(Terpilih)* | **0.9074** | 0.9111 | 0.8461 | **0.8773** | **0.9541** | **0.9325** | 0.9094 | 0.9190 | **0.9142** | 0.9745 |
| Extra Trees (Balanced) | 0.9025 | 0.9001 | 0.8452 | 0.8717 | 0.9531 | 0.9270 | 0.8969 | 0.9190 | 0.9078 | 0.9743 |
| XGBoost (Standard) | 0.9053 | **0.9161** | 0.8347 | 0.8734 | 0.9526 | **0.9325** | **0.9123** | 0.9155 | 0.9139 | 0.9719 |
| XGBoost (Balanced Weight) | 0.9039 | 0.8952 | 0.8549 | 0.8745 | 0.9506 | 0.9242 | 0.8829 | 0.9296 | 0.9057 | 0.9730 |
| Random Forest (Balanced) | 0.9019 | 0.8967 | 0.8470 | 0.8711 | 0.9494 | 0.9229 | 0.8878 | 0.9190 | 0.9031 | 0.9714 |
| Logistic Regression (Balanced) | 0.9019 | 0.8832 | **0.8637** | 0.8732 | 0.9475 | 0.9215 | 0.8697 | **0.9401** | 0.9036 | **0.9754** |

---

## Conclusion

Berdasarkan hasil Exploratory Data Analysis (EDA), uji signifikansi statistik, dan pemodelan klasifikasi biner pada data historis Jaya Jaya Institut (**4.424 mahasiswa** total: **3.630** berlabel akhir `Dropout` vs `Graduate` untuk pemodelan, serta **794** siswa aktif `Enrolled` dipisahkan untuk simulasi prediksi), disimpulkan bahwa:

1. **Tingkat Dropout Tinggi:** Dari keseluruhan dataset historis, **1.421 mahasiswa (`32,12%`)** mengalami *Dropout*, **794 (`17,95%`)** berstatus aktif *Enrolled*, dan **2.209 (`49,93%`)** berhasil lulus (*Graduate*). Pada kelompok berlabel akhir saja (`3.630` siswa), rasio *Dropout* mencapai **`39,15%`**.
2. **Performa Akademik Semester 1 & 2 adalah Penentu Utama (`Overall_approval_rate` & `Approval_rate_2nd_sem`):** Mahasiswa *Dropout* rata-rata hanya lulus **2,55 MK** di Semester 1 (`Grade = 7,26`) dan turun menjadi **1,94 MK** di Semester 2 (`Grade = 5,90`, median `0,00`), jauh tertinggal dari *Graduate* (`6,23 MK` & `6,18 MK`, nilai `12,64` & `12,70`; $p < 10^{-300}$). Pada *Permutation Importance* model biner, **`Overall_approval_rate` (`0,0129`)**, **`Tuition_fees_up_to_date` (`0,0055`)**, **`Approval_rate_2nd_sem` (`0,0033`)**, **`Course` (`0,0029`)**, dan **`Financial_risk_flag` (`0,0027`)** menempati peringkat 5 besar pendorong prediksi.
3. **Masalah Pembayaran SPP & Tunggakan Memicu Risiko Ekstrem:** Mahasiswa dengan pembayaran SPP tidak lancar (`Tuition_fees_up_to_date = No`) memiliki *Dropout Rate* **86,55%** (vs **24,74%** jika lancar; $\chi^2 = 823,55, p = 1,47 \times 10^{-179}$). Status penunggak (`Debtor = Yes`) mencatat **62,03% *Dropout*** (vs **28,28%**). Sebaliknya, penerima beasiswa (`Scholarship_holder = Yes`) hanya memiliki *Dropout Rate* **12,19%** (vs **38,71%** non-beasiswa).
4. **Efek Risiko Gabungan (*Compounding Risk*) Akademik & Finansial:** Mahasiswa dengan SPP lancar dan kelulusan Semester 1 `>=50%` hanya memiliki *Dropout Rate* **12,73%**, namun melonjak menjadi **67,70%** bila gagal `>50%` MK Semester 1, dan mencapai puncak **93,48% *Dropout*** apabila mengalami tunggakan SPP sekaligus kelulusan Semester 1 `<50%`.
5. **Kesenjangan Prodi, Usia Dewasa, & Kelas Malam:** Rasio *Dropout* tertinggi berada pada prodi *Biofuel Production Technologies* (**66,67%**), *Equinculture* (**55,32%**), *Informatics Engineering* (**54,12%**, dengan kelulusan hanya **8,24%**), dan *Management (Evening)* (**50,75%**; volume *dropout* terbanyak yaitu **136 mahasiswa**). Mahasiswa usia `26–35` (**57,58%**) dan `>35` (**53,06%**), kelas malam (**42,86%**), serta laki-laki (**45,05%**) mencatat risiko signifikan lebih tinggi.
6. **Kinerja Tinggi Model Biner & Deteksi Siswa Aktif (`Enrolled`):** Dengan memfokuskan pemodelan pada label pasti (`Dropout = 1` vs `Graduate = 0`), **`Soft Voting Ensemble`** meraih **CV Accuracy `90,74%`**, **CV ROC-AUC `0,9541`**, **Test Accuracy `93,25%`**, **Precision `90,94%`**, **Recall `91,90%`**, **F1-Score `0,9142`**, dan **Test ROC-AUC `0,9745`** (`TN=416`, `FP=26`, `FN=23`, `TP=261`). Ketika diterapkan pada **794 siswa aktif `Enrolled`**, model mendeteksi **410 siswa (`51,64%`) berpotensi *Dropout***, dengan **350 siswa berada pada kategori Risiko Tinggi (`>= 60%`)** dan **189 siswa pada Risiko Sedang (`30–59,9%`)**.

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
