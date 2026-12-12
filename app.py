"""
Early Warning System — Prediksi Risiko Dropout Mahasiswa
Jaya Jaya Institut (Submission Akhir Dicoding — zaxkyy)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIG & DESIGN SYSTEM
# ==============================================================================
st.set_page_config(
    page_title="Early Warning System — Jaya Jaya Institut",
    page_icon="J",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F2942;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] * {
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background-color: #1E3A5F;
        color: #FFFFFF;
        border: 1px solid #3B82F6;
        border-radius: 6px;
        width: 100%;
        text-align: left;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #2563EB;
        border-color: #93C5FD;
    }
    .hero-banner {
        background-color: #0F2942;
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        border-radius: 10px;
        border-left: 6px solid #D97706;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.65rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-banner p {
        color: #CBD5E1;
        margin: 0;
        font-size: 0.95rem;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.55rem;
        color: #0F172A;
        font-weight: 700;
        margin-top: 0.2rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .risk-high { background-color: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .risk-medium { background-color: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
    .risk-low { background-color: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# DOMAIN MAPPINGS & FEATURE ENGINEERING (IDENTIK DENGAN notebook.ipynb)
# ==============================================================================
COURSE_CODE_TO_NAME = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}
COURSE_NAME_TO_CODE = {v: k for k, v in COURSE_CODE_TO_NAME.items()}

MARITAL_MAP = {
    "Single (Belum Menikah)": 1,
    "Married (Menikah)": 2,
    "Widower (Duda/Janda)": 3,
    "Divorced (Cerai)": 4,
    "Facto Union": 5,
    "Legally Separated": 6,
}

APPLICATION_MODE_MAP = {
    "1st Phase - General Contingent": 1,
    "2nd Phase - General Contingent": 17,
    "3rd Phase - General Contingent": 18,
    "Over 23 Years Old": 39,
    "Transfer": 42,
    "Change of Course": 43,
    "Change of Institution/Course": 51,
    "Technological Specialization Diploma": 44,
    "Short Cycle Diploma Holders": 53,
    "Holders of Other Higher Courses": 7,
    "International Student (Bachelor)": 15,
    "Ordinance No. 612/93": 2,
    "1st Phase - Special (Azores)": 5,
    "Ordinance No. 854-B/99": 10,
    "1st Phase - Special (Madeira)": 16,
    "Ordinance 533-A/99 (Diff. Plan)": 26,
    "Ordinance 533-A/99 (Other Inst.)": 27,
    "Change of Inst./Course (Intl.)": 57,
}

PREV_QUAL_MAP = {
    "Secondary Education (SMA/Sederajat)": 1,
    "Higher Ed. - Degree": 3,
    "Higher Ed. - Bachelor": 2,
    "Technological Specialization Course": 39,
    "Professional Higher Technical Course": 42,
    "Frequency of Higher Education": 6,
    "12th Year - Incomplete": 9,
    "Basic Ed. 3rd Cycle": 19,
    "Higher Ed. - Master": 4,
    "Higher Ed. - Degree (1st Cycle)": 40,
}

YES_NO_MAP = {"Ya": 1, "Tidak": 0}
GENDER_MAP = {"Perempuan (Female)": 0, "Laki-laki (Male)": 1}
ATTENDANCE_MAP = {"Reguler Siang (Daytime)": 1, "Kelas Malam (Evening)": 0}

PRESETS = {
    "high": {
        "course_name": "Management (Evening)",
        "attendance_label": "Kelas Malam (Evening)",
        "gender_label": "Laki-laki (Male)",
        "marital_label": "Single (Belum Menikah)",
        "app_mode_label": "Over 23 Years Old",
        "prev_qual_label": "Secondary Education (SMA/Sederajat)",
        "age": 29,
        "admission_grade": 112.0,
        "prev_grade": 115.0,
        "app_order": 3,
        "tuition_label": "Tidak",
        "debtor_label": "Ya",
        "scholarship_label": "Tidak",
        "displaced_label": "Tidak",
        "special_needs_label": "Tidak",
        "intl_label": "Tidak",
        "sem1_enrolled": 6,
        "sem1_eval": 4,
        "sem1_approved": 1,
        "sem1_grade": 7.5,
        "sem1_no_eval": 1,
        "sem2_enrolled": 6,
        "sem2_eval": 2,
        "sem2_approved": 0,
        "sem2_grade": 0.0,
        "sem2_no_eval": 2,
    },
    "medium": {
        "course_name": "Informatics Engineering",
        "attendance_label": "Reguler Siang (Daytime)",
        "gender_label": "Laki-laki (Male)",
        "marital_label": "Single (Belum Menikah)",
        "app_mode_label": "1st Phase - General Contingent",
        "prev_qual_label": "Secondary Education (SMA/Sederajat)",
        "age": 22,
        "admission_grade": 124.0,
        "prev_grade": 126.0,
        "app_order": 2,
        "tuition_label": "Ya",
        "debtor_label": "Tidak",
        "scholarship_label": "Tidak",
        "displaced_label": "Ya",
        "special_needs_label": "Tidak",
        "intl_label": "Tidak",
        "sem1_enrolled": 6,
        "sem1_eval": 6,
        "sem1_approved": 4,
        "sem1_grade": 11.4,
        "sem1_no_eval": 0,
        "sem2_enrolled": 6,
        "sem2_eval": 6,
        "sem2_approved": 3,
        "sem2_grade": 10.6,
        "sem2_no_eval": 0,
    },
    "low": {
        "course_name": "Nursing",
        "attendance_label": "Reguler Siang (Daytime)",
        "gender_label": "Perempuan (Female)",
        "marital_label": "Single (Belum Menikah)",
        "app_mode_label": "1st Phase - General Contingent",
        "prev_qual_label": "Secondary Education (SMA/Sederajat)",
        "age": 19,
        "admission_grade": 142.0,
        "prev_grade": 145.0,
        "app_order": 1,
        "tuition_label": "Ya",
        "debtor_label": "Tidak",
        "scholarship_label": "Ya",
        "displaced_label": "Ya",
        "special_needs_label": "Tidak",
        "intl_label": "Tidak",
        "sem1_enrolled": 6,
        "sem1_eval": 6,
        "sem1_approved": 6,
        "sem1_grade": 14.4,
        "sem1_no_eval": 0,
        "sem2_enrolled": 6,
        "sem2_eval": 6,
        "sem2_approved": 6,
        "sem2_grade": 14.8,
        "sem2_no_eval": 0,
    },
}


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    e1 = out["Curricular_units_1st_sem_enrolled"].astype(float)
    a1 = out["Curricular_units_1st_sem_approved"].astype(float)
    e2 = out["Curricular_units_2nd_sem_enrolled"].astype(float)
    a2 = out["Curricular_units_2nd_sem_approved"].astype(float)
    g1 = out["Curricular_units_1st_sem_grade"].astype(float)
    g2 = out["Curricular_units_2nd_sem_grade"].astype(float)

    out["Approval_rate_1st_sem"] = np.where(e1 > 0, a1 / e1, 0.0)
    out["Approval_rate_2nd_sem"] = np.where(e2 > 0, a2 / e2, 0.0)
    out["Total_approved"] = a1 + a2
    out["Total_enrolled"] = e1 + e2
    out["Overall_approval_rate"] = np.where(
        out["Total_enrolled"] > 0, out["Total_approved"] / out["Total_enrolled"], 0.0
    )
    out["Avg_grade_sem1_2"] = (g1 + g2) / 2.0
    out["Grade_diff_sem2_1"] = g2 - g1
    out["Approved_diff_sem2_1"] = a2 - a1
    out["Financial_risk_flag"] = (
        (out["Tuition_fees_up_to_date"] == 0) | (out["Debtor"] == 1)
    ).astype(int)
    return out


@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "File model/model.joblib atau model/model_metadata.json tidak ditemukan. "
            "Jalankan notebook.ipynb hingga selesai terlebih dahulu."
        )
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def init_session_state(preset_key: str = "low"):
    for k, v in PRESETS[preset_key].items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset_key: str):
    for k, v in PRESETS[preset_key].items():
        st.session_state[k] = v


def classify_risk_tier(dropout_prob: float, thresholds: dict) -> tuple:
    if dropout_prob >= thresholds["high_min"]:
        return "Tinggi", "risk-high"
    if dropout_prob >= thresholds["low_max"]:
        return "Sedang", "risk-medium"
    return "Rendah", "risk-low"


def build_recommendations(row: dict, dropout_prob: float) -> list:
    recs = []
    if row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1:
        recs.append(
            "Prioritas Finansial: Status SPP belum lancar atau tercatat menunggak (Debtor). "
            "Segera hubungi bagian keuangan mahasiswa untuk penjadwalan cicilan UKT fleksibel atau evaluasi kelayakan beasiswa darurat."
        )
    if row["Scholarship_holder"] == 0 and dropout_prob >= 0.30:
        recs.append(
            "Dukungan Beasiswa: Mahasiswa belum menerima beasiswa. Pertimbangkan rekomendasi skema beasiswa prestasi/kebutuhan jika memenuhi syarat administratif."
        )
    e1 = max(row["Curricular_units_1st_sem_enrolled"], 1)
    e2 = max(row["Curricular_units_2nd_sem_enrolled"], 1)
    rate1 = row["Curricular_units_1st_sem_approved"] / e1
    rate2 = row["Curricular_units_2nd_sem_approved"] / e2

    if rate1 < 0.50 or rate2 < 0.50:
        recs.append(
            f"Intervensi Akademik Intensif: Rasio kelulusan mata kuliah rendah "
            f"(Sem 1: {rate1*100:.0f}%, Sem 2: {rate2*100:.0f}%). Jadwalkan konseling dengan Dosen Wali, "
            f"ikuti kelas remedial, dan kurangi beban SKS semester berikutnya agar fokus pemulihan IPK."
        )
    if row["Curricular_units_2nd_sem_grade"] < row["Curricular_units_1st_sem_grade"] - 1.5:
        recs.append(
            "Tren Nilai Menurun: Nilai rata-rata Semester 2 turun signifikan dibanding Semester 1. "
            "Lakukan evaluasi kendala mata kuliah inti bersama koordinator program studi."
        )
    if row["Age_at_enrollment"] >= 26 or row["Daytime_evening_attendance"] == 0:
        recs.append(
            "Fleksibilitas Jadwal & Mentoring: Mahasiswa kelas malam atau usia dewasa (>=26 tahun) rentan terkendala komitmen kerja/keluarga. "
            "Sediakan opsi bimbingan akademik asinkron/daring di luar jam kerja reguler."
        )
    if not recs:
        recs.append(
            "Kondisi Stabil (Pertahankan Performa): Profil akademik dan finansial mahasiswa berada pada jalur sehat. "
            "Lanjutkan pemantauan rutin setiap akhir semester serta dorong keterlibatan dalam program mentoring sebaya atau riset."
        )
    return recs


# ==============================================================================
# LOAD ASSETS & RENDER HEADER + SIDEBAR
# ==============================================================================
try:
    model, metadata = load_assets()
except Exception as exc:
    st.error(f"Gagal memuat model prediksi: {exc}")
    st.stop()

init_session_state("low")
defaults = metadata["feature_defaults"]
classes = metadata["classes"]
thresholds = metadata["risk_thresholds"]
metrics = metadata["metrics"]

with st.sidebar:
    st.markdown("## Jaya Jaya Institut")
    st.caption("Early Warning System Retensi Mahasiswa")
    st.markdown("---")
    st.markdown("**Simulasi Profil Cepat (Preset)**")
    st.button("Profil Berisiko Tinggi Dropout", on_click=apply_preset, args=("high",))
    st.button("Profil Risiko Sedang", on_click=apply_preset, args=("medium",))
    st.button("Profil Berisiko Rendah (Graduate)", on_click=apply_preset, args=("low",))

    st.markdown("---")
    st.markdown("**Ringkasan Model Aktif (Binary)**")
    st.write(f"Algoritma: **{metadata['model_name']}**")
    st.write(f"Test Accuracy: **{metrics['Test_Accuracy']*100:.2f}%**")
    st.write(f"F1-Score (Dropout): **{metrics['Test_F1']:.4f}**")
    st.write(f"Test ROC-AUC: **{metrics['Test_ROC_AUC']:.4f}**")
    st.caption("Identitas: Mohamad Zaky Bahtiar Arifianto (zaxkyy)")

st.markdown(
    """
    <div class="hero-banner">
        <h1>Sistem Peringatan Dini Risiko Putus Studi (Dropout) — Jaya Jaya Institut</h1>
        <p>Klasifikasi biner potensi Dropout vs Graduate untuk mendeteksi mahasiswa aktif (Enrolled) yang memerlukan bimbingan khusus sedini mungkin.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "Prediksi Individu (Early Warning)",
    "Prediksi Batch (Upload CSV)",
    "Ringkasan Model & Faktor Penting",
])

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDU
# ==============================================================================
with tab1:
    st.subheader("Profil Mahasiswa & Data Akademik")
    st.caption("Gunakan tombol preset di sidebar kiri untuk menguji skenario cepat, atau sesuaikan profil di bawah ini.")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("**1. Akademik Masuk & Demografi**")
        course_name = st.selectbox(
            "Program Studi (Course)",
            options=sorted(COURSE_NAME_TO_CODE.keys()),
            key="course_name",
        )
        attendance_label = st.selectbox(
            "Jadwal Kuliah",
            options=list(ATTENDANCE_MAP.keys()),
            key="attendance_label",
        )
        gender_label = st.selectbox(
            "Jenis Kelamin",
            options=list(GENDER_MAP.keys()),
            key="gender_label",
        )
        marital_label = st.selectbox(
            "Status Pernikahan",
            options=list(MARITAL_MAP.keys()),
            key="marital_label",
        )
        age = st.slider("Usia saat Masuk (Tahun)", min_value=17, max_value=70, key="age")
        admission_grade = st.number_input(
            "Nilai Masuk (Admission Grade, 0-200)",
            min_value=0.0, max_value=200.0, step=0.5, key="admission_grade",
        )
        prev_grade = st.number_input(
            "Nilai Kualifikasi Sebelumnya (0-200)",
            min_value=0.0, max_value=200.0, step=0.5, key="prev_grade",
        )

    with col_b:
        st.markdown("**2. Status Finansial & Jalur Masuk**")
        tuition_label = st.radio(
            "Pembayaran SPP Tepat Waktu (Tuition Fees Up to Date)",
            options=["Ya", "Tidak"],
            horizontal=True,
            key="tuition_label",
        )
        debtor_label = st.radio(
            "Memiliki Tunggakan (Debtor)",
            options=["Tidak", "Ya"],
            horizontal=True,
            key="debtor_label",
        )
        scholarship_label = st.radio(
            "Penerima Beasiswa (Scholarship Holder)",
            options=["Ya", "Tidak"],
            horizontal=True,
            key="scholarship_label",
        )
        app_mode_label = st.selectbox(
            "Jalur Pendaftaran (Application Mode)",
            options=list(APPLICATION_MODE_MAP.keys()),
            key="app_mode_label",
        )
        prev_qual_label = st.selectbox(
            "Pendidikan Sebelumnya",
            options=list(PREV_QUAL_MAP.keys()),
            key="prev_qual_label",
        )
        displaced_label = st.radio(
            "Mahasiswa Perantau (Displaced)",
            options=["Ya", "Tidak"],
            horizontal=True,
            key="displaced_label",
        )
        app_order = st.slider("Urutan Pilihan Prodi (0 = Utama, 9 = Terakhir)", 0, 9, key="app_order")

    with col_c:
        st.markdown("**3. Performa Semester 1 & Semester 2**")
        c_s1a, c_s1b = st.columns(2)
        with c_s1a:
            sem1_enrolled = st.number_input("MK Diambil Sem 1", 0, 26, key="sem1_enrolled")
            sem1_approved = st.number_input("MK Lulus Sem 1", 0, 26, key="sem1_approved")
        with c_s1b:
            sem1_eval = st.number_input("Evaluasi Sem 1", 0, 45, key="sem1_eval")
            sem1_grade = st.number_input("Rata-rata Nilai Sem 1 (0-20)", 0.0, 20.0, step=0.1, key="sem1_grade")

        c_s2a, c_s2b = st.columns(2)
        with c_s2a:
            sem2_enrolled = st.number_input("MK Diambil Sem 2", 0, 23, key="sem2_enrolled")
            sem2_approved = st.number_input("MK Lulus Sem 2", 0, 20, key="sem2_approved")
        with c_s2b:
            sem2_eval = st.number_input("Evaluasi Sem 2", 0, 33, key="sem2_eval")
            sem2_grade = st.number_input("Rata-rata Nilai Sem 2 (0-20)", 0.0, 20.0, step=0.1, key="sem2_grade")

        sem1_no_eval = st.number_input("MK Tanpa Evaluasi Sem 1", 0, 12, key="sem1_no_eval")
        sem2_no_eval = st.number_input("MK Tanpa Evaluasi Sem 2", 0, 12, key="sem2_no_eval")

    with st.expander("Pengaturan Fitur Tambahan (Opsional — Default Median/Modus Dataset)"):
        ex1, ex2, ex3 = st.columns(3)
        with ex1:
            special_needs_label = st.radio("Kebutuhan Khusus", ["Tidak", "Ya"], horizontal=True, key="special_needs_label")
            intl_label = st.radio("Mahasiswa Internasional", ["Tidak", "Ya"], horizontal=True, key="intl_label")
        with ex2:
            unemp_rate = st.number_input("Unemployment Rate (%)", 0.0, 30.0, value=float(defaults["Unemployment_rate"]), step=0.1)
            infl_rate = st.number_input("Inflation Rate (%)", -5.0, 10.0, value=float(defaults["Inflation_rate"]), step=0.1)
        with ex3:
            gdp_val = st.number_input("GDP", -10.0, 10.0, value=float(defaults["GDP"]), step=0.1)

    input_row = defaults.copy()
    input_row.update({
        "Marital_status": MARITAL_MAP[marital_label],
        "Application_mode": APPLICATION_MODE_MAP[app_mode_label],
        "Application_order": int(app_order),
        "Course": COURSE_NAME_TO_CODE[course_name],
        "Daytime_evening_attendance": ATTENDANCE_MAP[attendance_label],
        "Previous_qualification": PREV_QUAL_MAP[prev_qual_label],
        "Previous_qualification_grade": float(prev_grade),
        "Admission_grade": float(admission_grade),
        "Displaced": YES_NO_MAP[displaced_label],
        "Educational_special_needs": YES_NO_MAP[special_needs_label],
        "Debtor": YES_NO_MAP[debtor_label],
        "Tuition_fees_up_to_date": YES_NO_MAP[tuition_label],
        "Gender": GENDER_MAP[gender_label],
        "Scholarship_holder": YES_NO_MAP[scholarship_label],
        "Age_at_enrollment": int(age),
        "International": YES_NO_MAP[intl_label],
        "Curricular_units_1st_sem_enrolled": int(sem1_enrolled),
        "Curricular_units_1st_sem_evaluations": int(sem1_eval),
        "Curricular_units_1st_sem_approved": int(min(sem1_approved, sem1_enrolled) if sem1_enrolled > 0 else sem1_approved),
        "Curricular_units_1st_sem_grade": float(sem1_grade),
        "Curricular_units_1st_sem_without_evaluations": int(sem1_no_eval),
        "Curricular_units_2nd_sem_enrolled": int(sem2_enrolled),
        "Curricular_units_2nd_sem_evaluations": int(sem2_eval),
        "Curricular_units_2nd_sem_approved": int(min(sem2_approved, sem2_enrolled) if sem2_enrolled > 0 else sem2_approved),
        "Curricular_units_2nd_sem_grade": float(sem2_grade),
        "Curricular_units_2nd_sem_without_evaluations": int(sem2_no_eval),
        "Unemployment_rate": float(unemp_rate),
        "Inflation_rate": float(infl_rate),
        "GDP": float(gdp_val),
    })

    X_single = add_engineered_features(pd.DataFrame([input_row]))
    probs = model.predict_proba(X_single)[0]
    graduate_prob = float(probs[0])
    dropout_prob = float(probs[1])
    pred_idx = int(np.argmax(probs))
    pred_status = "Berpotensi Dropout" if pred_idx == 1 else "Berpotensi Graduate"
    risk_tier, risk_css = classify_risk_tier(dropout_prob, thresholds)

    st.markdown("---")
    st.subheader("Hasil Analisis & Skor Risiko")

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Prediksi Status Akhir</div>'
        f'<div class="kpi-value" style="font-size:1.3rem;">{pred_status}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Probabilitas Dropout</div>'
        f'<div class="kpi-value">{dropout_prob*100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Probabilitas Graduate</div>'
        f'<div class="kpi-value">{graduate_prob*100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Kategori Risiko</div>'
        f'<div style="margin-top:0.35rem;"><span class="risk-badge {risk_css}">Risiko {risk_tier}</span></div></div>',
        unsafe_allow_html=True,
    )

    ch1, ch2 = st.columns([1.05, 1])
    with ch1:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(dropout_prob * 100, 1),
                number={"suffix": "%", "font": {"size": 34, "color": "#0F172A"}},
                title={"text": "Indeks Risiko Dropout (%)", "font": {"size": 15, "color": "#0F172A"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#0F2942"},
                    "steps": [
                        {"range": [0, thresholds["low_max"] * 100], "color": "#D1FAE5"},
                        {"range": [thresholds["low_max"] * 100, thresholds["high_min"] * 100], "color": "#FEF3C7"},
                        {"range": [thresholds["high_min"] * 100, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#DC2626", "width": 3},
                        "thickness": 0.75,
                        "value": thresholds["high_min"] * 100,
                    },
                },
            )
        )
        gauge.update_layout(height=290, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(gauge, use_container_width=True)

    with ch2:
        prob_df = pd.DataFrame({
            "Status": ["Berpotensi Dropout", "Berpotensi Graduate"],
            "Probabilitas (%)": [round(dropout_prob * 100, 2), round(graduate_prob * 100, 2)],
        })
        fig_prob = px.bar(
            prob_df,
            x="Status",
            y="Probabilitas (%)",
            color="Status",
            color_discrete_map={"Berpotensi Dropout": "#DC2626", "Berpotensi Graduate": "#059669"},
            text="Probabilitas (%)",
            title="Perbandingan Probabilitas Dropout vs Graduate",
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_layout(
            height=290,
            showlegend=False,
            yaxis_range=[0, 112],
            margin=dict(l=15, r=15, t=45, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_prob, use_container_width=True)

    st.markdown("**Rekomendasi Tindakan Bimbingan Spesifik**")
    for rec in build_recommendations(input_row, dropout_prob):
        if risk_tier == "Tinggi":
            st.error(rec)
        elif risk_tier == "Sedang":
            st.warning(rec)
        else:
            st.success(rec)

# ==============================================================================
# TAB 2: PREDIKSI BATCH (UPLOAD CSV)
# ==============================================================================
with tab2:
    st.subheader("Prediksi Massal Mahasiswa via File CSV")
    st.write(
        "Unggah file CSV data mahasiswa (termasuk mahasiswa aktif / berstatus Enrolled, mendukung pemisah `;` atau `,`) "
        "untuk memprediksi potensi Dropout vs Graduate beserta skor risikonya. "
        "Kolom opsional yang tidak tersedia akan diisi otomatis menggunakan nilai median/modus dataset latih."
    )

    # Buat template CSV contoh berisi 5 profil representatif
    sample_profiles = []
    for pkey in ["high", "medium", "low"]:
        p = PRESETS[pkey]
        row_t = defaults.copy()
        row_t.update({
            "Course": COURSE_NAME_TO_CODE[p["course_name"]],
            "Daytime_evening_attendance": ATTENDANCE_MAP[p["attendance_label"]],
            "Gender": GENDER_MAP[p["gender_label"]],
            "Marital_status": MARITAL_MAP[p["marital_label"]],
            "Age_at_enrollment": p["age"],
            "Admission_grade": p["admission_grade"],
            "Tuition_fees_up_to_date": YES_NO_MAP[p["tuition_label"]],
            "Debtor": YES_NO_MAP[p["debtor_label"]],
            "Scholarship_holder": YES_NO_MAP[p["scholarship_label"]],
            "Curricular_units_1st_sem_enrolled": p["sem1_enrolled"],
            "Curricular_units_1st_sem_approved": p["sem1_approved"],
            "Curricular_units_1st_sem_grade": p["sem1_grade"],
            "Curricular_units_2nd_sem_enrolled": p["sem2_enrolled"],
            "Curricular_units_2nd_sem_approved": p["sem2_approved"],
            "Curricular_units_2nd_sem_grade": p["sem2_grade"],
        })
        sample_profiles.append(row_t)
    sample_df = pd.DataFrame(sample_profiles)

    st.download_button(
        label="Unduh Template CSV Contoh (3 Profil Mahasiswa)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_mahasiswa.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Pilih file CSV data mahasiswa", type=["csv"])
    if uploaded is None:
        st.info("Belum ada file diunggah. Unduh template CSV di atas atau unggah dataset berformat sama dengan data.csv.")
    else:
        try:
            raw_bytes = uploaded.getvalue()
            sample_text = raw_bytes[:2048].decode("utf-8-sig", errors="replace")
            sep = ";" if sample_text.count(";") > sample_text.count(",") else ","
            batch_raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), sep=sep, encoding="utf-8-sig")

            if batch_raw.empty:
                st.error("File CSV kosong (0 baris). Mohon periksa isi file Anda.")
            else:
                essential_cols = [
                    "Course",
                    "Tuition_fees_up_to_date",
                    "Curricular_units_1st_sem_enrolled",
                    "Curricular_units_1st_sem_approved",
                    "Curricular_units_2nd_sem_enrolled",
                    "Curricular_units_2nd_sem_approved",
                ]
                missing_essential = [c for c in essential_cols if c not in batch_raw.columns]
                if missing_essential:
                    st.error(f"Kolom wajib berikut tidak ditemukan pada CSV: {', '.join(missing_essential)}")
                else:
                    work_df = batch_raw.copy()
                    filled_cols = []
                    for col in metadata["raw_feature_columns"]:
                        if col not in work_df.columns:
                            work_df[col] = defaults[col]
                            filled_cols.append(col)

                    if filled_cols:
                        st.warning(
                            f"{len(filled_cols)} kolom sekunder tidak ada di file dan diisi otomatis dengan nilai default: "
                            f"{', '.join(filled_cols[:6])}{'...' if len(filled_cols) > 6 else ''}"
                        )

                    X_batch = add_engineered_features(work_df[metadata["raw_feature_columns"]])
                    batch_probs = model.predict_proba(X_batch)
                    batch_preds = np.argmax(batch_probs, axis=1)

                    res_df = batch_raw.copy()
                    if "Course" in res_df.columns and pd.api.types.is_numeric_dtype(res_df["Course"]):
                        res_df["Program_Studi"] = res_df["Course"].map(COURSE_CODE_TO_NAME).fillna(res_df["Course"].astype(str))
                    res_df["Prediksi_Status"] = [
                        "Berpotensi Dropout" if int(i) == 1 else "Berpotensi Graduate" for i in batch_preds
                    ]
                    res_df["Prob_Dropout_%"] = np.round(batch_probs[:, 1] * 100, 2)
                    res_df["Prob_Graduate_%"] = np.round(batch_probs[:, 0] * 100, 2)
                    res_df["Kategori_Risiko"] = [
                        classify_risk_tier(float(p), thresholds)[0] for p in batch_probs[:, 1]
                    ]
                    res_df = res_df.sort_values("Prob_Dropout_%", ascending=False).reset_index(drop=True)

                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Total Mahasiswa Diproses", f"{len(res_df):,}")
                    b2.metric("Berpotensi Dropout", f"{int((res_df['Prediksi_Status'] == 'Berpotensi Dropout').sum()):,}")
                    b3.metric("Risiko Tinggi (>=60%)", f"{int((res_df['Kategori_Risiko'] == 'Tinggi').sum()):,}")
                    b4.metric("Risiko Sedang (30-59%)", f"{int((res_df['Kategori_Risiko'] == 'Sedang').sum()):,}")

                    tier_counts = (
                        res_df["Kategori_Risiko"]
                        .value_counts()
                        .reindex(["Tinggi", "Sedang", "Rendah"], fill_value=0)
                        .reset_index()
                    )
                    tier_counts.columns = ["Kategori Risiko", "Jumlah Mahasiswa"]
                    fig_batch = px.bar(
                        tier_counts,
                        x="Kategori Risiko",
                        y="Jumlah Mahasiswa",
                        color="Kategori Risiko",
                        color_discrete_map={"Tinggi": "#DC2626", "Sedang": "#D97706", "Rendah": "#059669"},
                        text="Jumlah Mahasiswa",
                        title="Distribusi Kategori Risiko Dropout pada Data Unggahan",
                    )
                    fig_batch.update_traces(textposition="outside")
                    fig_batch.update_layout(height=300, showlegend=False, plot_bgcolor="#FFFFFF")
                    st.plotly_chart(fig_batch, use_container_width=True)

                    risk_filter = st.multiselect(
                        "Filter Kategori Risiko",
                        options=["Tinggi", "Sedang", "Rendah"],
                        default=["Tinggi", "Sedang", "Rendah"],
                    )
                    filtered_res = res_df[res_df["Kategori_Risiko"].isin(risk_filter)]
                    priority_cols = [
                        c for c in [
                            "Program_Studi", "Prediksi_Status", "Kategori_Risiko",
                            "Prob_Dropout_%", "Prob_Graduate_%",
                            "Tuition_fees_up_to_date", "Debtor", "Scholarship_holder",
                            "Age_at_enrollment", "Curricular_units_1st_sem_approved",
                            "Curricular_units_2nd_sem_approved",
                        ] if c in filtered_res.columns
                    ]
                    other_cols = [c for c in filtered_res.columns if c not in priority_cols]
                    st.dataframe(filtered_res[priority_cols + other_cols], use_container_width=True, height=380)

                    st.download_button(
                        label="Unduh Hasil Prediksi Lengkap (CSV)",
                        data=res_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_dropout_jaya_jaya_institut.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"Gagal memproses file CSV: {exc}")

# ==============================================================================
# TAB 3: RINGKASAN MODEL & FAKTOR PENTING
# ==============================================================================
with tab3:
    st.subheader(f"Performa Model Terpilih (Binary Classification): {metadata['model_name']}")
    ds_sum = metadata["dataset_summary"]
    enr_sum = metadata.get("enrolled_prediction_summary", {})

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Accuracy", f"{metrics['Test_Accuracy']*100:.2f}%")
    m2.metric("Precision (Dropout)", f"{metrics['Test_Precision']*100:.2f}%")
    m3.metric("Recall (Dropout)", f"{metrics['Test_Recall']*100:.2f}%")
    m4.metric("F1-Score (Dropout)", f"{metrics['Test_F1']:.4f}")
    m5.metric("Test ROC-AUC", f"{metrics['Test_ROC_AUC']:.4f}")

    st.caption(
        f"Dilatih pada {ds_sum['train_size']:,} data latih dan dievaluasi pada {ds_sum['test_size']:,} data uji "
        f"dari {ds_sum['modeling_students']:,} siswa berlabel akhir (Dropout vs Graduate). "
        f"Sebanyak {ds_sum['enrolled_separated']:,} siswa aktif (Enrolled) dipisahkan dari training untuk simulasi prediksi masa mendatang."
    )

    if enr_sum:
        st.info(
            f"Simulasi Prediksi Siswa Aktif (Enrolled = {enr_sum['total_enrolled']:,} siswa): "
            f"**{enr_sum['predicted_dropout']:,} siswa ({enr_sum['predicted_dropout_pct']}%)** terdeteksi Berpotensi Dropout "
            f"(dengan **{enr_sum['high_risk_count']:,} siswa Risiko Tinggi >=60%**, "
            f"**{enr_sum['medium_risk_count']:,} Risiko Sedang**, dan **{enr_sum['low_risk_count']:,} Risiko Rendah**)."
        )

    col_fi, col_cm = st.columns([1.35, 1])
    with col_fi:
        fi_df = pd.DataFrame(metadata["feature_importance"]).head(15).sort_values("importance_mean", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="importance_mean",
            y="feature",
            orientation="h",
            title="Top 15 Faktor Paling Berpengaruh (Permutation Importance)",
            labels={"importance_mean": "Penurunan Binary ROC-AUC", "feature": "Fitur"},
            color="importance_mean",
            color_continuous_scale=["#64748B", "#1D4ED8", "#0F2942"],
        )
        fig_fi.update_layout(height=470, coloraxis_showscale=False, plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_fi, use_container_width=True)

    with col_cm:
        cm_arr = np.array(metadata["confusion_matrix"])
        cm_labels = ["Graduate (0)", "Dropout (1)"]
        fig_cm = px.imshow(
            cm_arr,
            x=cm_labels,
            y=cm_labels,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion Matrix Biner (Test Set)",
            labels={"x": "Prediksi Model", "y": "Status Aktual"},
        )
        fig_cm.update_layout(height=470, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("**Perbandingan Seluruh Kandidat Algoritma Biner (5-Fold Stratified CV & Test Set)**")
    comp_tbl = pd.DataFrame(metadata["model_comparison"])
    st.dataframe(comp_tbl, use_container_width=True)
