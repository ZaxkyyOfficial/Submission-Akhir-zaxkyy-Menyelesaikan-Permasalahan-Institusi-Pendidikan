"""
Script Pembersihan Data Khusus Dashboard Metabase & Upload ke MySQL XAMPP
Proyek Akhir Dicoding: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pymysql
from sqlalchemy import create_engine, text

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV_PATH = BASE_DIR / "data" / "data.csv"
DASHBOARD_CSV_PATH = BASE_DIR / "data" / "student_performance_dashboard.csv"

MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DB = "jaya_jaya_institut"
MYSQL_TABLE = "student_performance_dashboard"

COURSE_MAP = {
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

MARITAL_MAP = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}

APPLICATION_MODE_MAP = {
    1: "1st Phase - General",
    2: "Ordinance No. 612/93",
    5: "1st Phase - Special (Azores)",
    7: "Holders of Other Higher Courses",
    10: "Ordinance No. 854-B/99",
    15: "International Student (Bachelor)",
    16: "1st Phase - Special (Madeira)",
    17: "2nd Phase - General",
    18: "3rd Phase - General",
    26: "Ordinance 533-A/99 (Diff. Plan)",
    27: "Ordinance 533-A/99 (Other Inst.)",
    39: "Over 23 Years Old",
    42: "Transfer",
    43: "Change of Course",
    44: "Tech. Specialization Diploma",
    51: "Change of Institution/Course",
    53: "Short Cycle Diploma Holders",
    57: "Change of Inst./Course (Intl.)",
}

PREVIOUS_QUAL_MAP = {
    1: "Secondary Education",
    2: "Higher Ed. - Bachelor",
    3: "Higher Ed. - Degree",
    4: "Higher Ed. - Master",
    5: "Higher Ed. - Doctorate",
    6: "Frequency of Higher Ed.",
    9: "12th Year - Incomplete",
    10: "11th Year - Incomplete",
    12: "Other - 11th Year",
    14: "10th Year of Schooling",
    15: "10th Year - Incomplete",
    19: "Basic Ed. 3rd Cycle (9th-11th)",
    38: "Basic Ed. 2nd Cycle (6th-8th)",
    39: "Tech. Specialization Course",
    40: "Higher Ed. - Degree (1st Cycle)",
    42: "Prof. Higher Technical Course",
    43: "Higher Ed. - Master (2nd Cycle)",
}

NATIONALITY_MAP = {
    1: "Portuguese",
    2: "German",
    6: "Spanish",
    11: "Italian",
    13: "Dutch",
    14: "English",
    17: "Lithuanian",
    21: "Angolan",
    22: "Cape Verdean",
    24: "Guinean",
    25: "Mozambican",
    26: "Santomean",
    32: "Turkish",
    41: "Brazilian",
    62: "Romanian",
    100: "Moldovan",
    101: "Mexican",
    103: "Ukrainian",
    105: "Russian",
    108: "Cuban",
    109: "Colombian",
}

def map_parent_qualification(code: int) -> str:
    if code in {2, 3, 4, 5, 40, 41, 43, 44}:
        return "Higher Education (Degree/Master/PhD)"
    if code in {6, 39, 42}:
        return "Post-Secondary / Technical"
    if code in {1, 13, 18, 20, 22, 27, 31, 33}:
        return "Secondary Education (Complete)"
    if code in {9, 10, 11, 12, 14, 19, 25, 26, 29, 30}:
        return "Basic / Incomplete Secondary"
    if code in {35, 36, 37, 38}:
        return "Primary / Basic Cycle"
    return "Unknown / Other"

def map_parent_occupation(code: int) -> str:
    if code == 0:
        return "Student"
    if code in {1, 112, 114}:
        return "Managers & Directors"
    if code in {2, 121, 122, 123, 124, 125}:
        return "Intellectual & Scientific Specialists"
    if code in {3, 131, 132, 134, 135}:
        return "Technicians & Associate Prof."
    if code in {4, 141, 143, 144}:
        return "Administrative & Clerical Staff"
    if code in {5, 151, 152, 153, 154}:
        return "Service, Security & Sales Workers"
    if code in {6, 161, 163}:
        return "Skilled Agriculture & Fishery"
    if code in {7, 171, 172, 173, 174, 175}:
        return "Craft, Construction & Trades"
    if code in {8, 181, 182, 183}:
        return "Machine Operators & Drivers"
    if code in {9, 191, 192, 193, 194, 195}:
        return "Unskilled / Elementary Workers"
    if code in {10, 101, 102, 103}:
        return "Armed Forces"
    return "Other / Unspecified"

def build_clean_dashboard_df() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV_PATH, sep=";", encoding="utf-8-sig")
    assert df.isna().sum().sum() == 0, "Raw dataset unexpectedly contains missing values!"
    assert df.duplicated().sum() == 0, "Raw dataset unexpectedly contains duplicates!"

    clean = df.copy()
    binary_yes_no = {1: "Yes", 0: "No"}

    clean["Gender"] = clean["Gender"].map({1: "Male", 0: "Female"})
    clean["Daytime_evening_attendance"] = clean["Daytime_evening_attendance"].map({1: "Daytime", 0: "Evening"})
    for bcol in [
        "Displaced",
        "Educational_special_needs",
        "Debtor",
        "Tuition_fees_up_to_date",
        "Scholarship_holder",
        "International",
    ]:
        clean[bcol] = clean[bcol].map(binary_yes_no)

    clean["Marital_status"] = clean["Marital_status"].map(MARITAL_MAP)
    clean["Course"] = clean["Course"].map(COURSE_MAP)
    clean["Application_mode"] = clean["Application_mode"].map(APPLICATION_MODE_MAP)
    clean["Previous_qualification"] = clean["Previous_qualification"].map(PREVIOUS_QUAL_MAP)
    clean["Nacionality"] = clean["Nacionality"].map(NATIONALITY_MAP)
    clean["Mothers_qualification"] = clean["Mothers_qualification"].apply(map_parent_qualification)
    clean["Fathers_qualification"] = clean["Fathers_qualification"].apply(map_parent_qualification)
    clean["Mothers_occupation"] = clean["Mothers_occupation"].apply(map_parent_occupation)
    clean["Fathers_occupation"] = clean["Fathers_occupation"].apply(map_parent_occupation)

    # Kolom segmentasi & KPI siap filter untuk Metabase
    clean["Age_Group"] = pd.cut(
        clean["Age_at_enrollment"],
        bins=[0, 20, 25, 35, 100],
        labels=["<=20", "21-25", "26-35", ">35"],
    ).astype(str)

    e1 = clean["Curricular_units_1st_sem_enrolled"].astype(float)
    a1 = clean["Curricular_units_1st_sem_approved"].astype(float)
    e2 = clean["Curricular_units_2nd_sem_enrolled"].astype(float)
    a2 = clean["Curricular_units_2nd_sem_approved"].astype(float)

    clean["Approval_Rate_Sem1"] = np.where(e1 > 0, np.round((a1 / e1) * 100.0, 1), 0.0)
    clean["Approval_Rate_Sem2"] = np.where(e2 > 0, np.round((a2 / e2) * 100.0, 1), 0.0)
    clean["Is_Dropout"] = (clean["Status"] == "Dropout").astype(int)

    # Validasi ketat: 0 missing values, 0 duplikasi, 0 kode tidak terpetakan
    null_counts = clean.isna().sum()
    if null_counts.sum() > 0:
        raise ValueError(f"Unmapped/null values detected:\n{null_counts[null_counts > 0]}")

    assert clean.duplicated().sum() == 0, "Cleaned dataset contains duplicate rows!"
    return clean

def push_to_mysql(df: pd.DataFrame) -> None:
    conn = pymysql.connect(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER, password=MYSQL_PASSWORD)
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DB}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
        conn.commit()
    finally:
        conn.close()

    engine = create_engine(
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}?charset=utf8mb4"
    )
    df.to_sql(MYSQL_TABLE, con=engine, if_exists="replace", index=False, chunksize=500)

    with engine.connect() as db_conn:
        row_cnt = db_conn.execute(text(f"SELECT COUNT(*) FROM `{MYSQL_TABLE}`")).scalar()
        col_cnt = db_conn.execute(
            text(
                "SELECT COUNT(*) FROM information_schema.columns "
                "WHERE table_schema = :db AND table_name = :tbl"
            ),
            {"db": MYSQL_DB, "tbl": MYSQL_TABLE},
        ).scalar()
        null_status = db_conn.execute(
            text(f"SELECT COUNT(*) FROM `{MYSQL_TABLE}` WHERE Status IS NULL OR Course IS NULL")
        ).scalar()

    print(f"MySQL verified -> `{MYSQL_DB}.{MYSQL_TABLE}`: {row_cnt:,} baris x {col_cnt} kolom (null check: {null_status})")
    assert row_cnt == len(df), f"Row count mismatch: MySQL={row_cnt}, CSV={len(df)}"

if __name__ == "__main__":
    cleaned_df = build_clean_dashboard_df()
    cleaned_df.to_csv(DASHBOARD_CSV_PATH, index=False, encoding="utf-8")
    print(
        f"Dashboard CSV tersimpan: {DASHBOARD_CSV_PATH} "
        f"({cleaned_df.shape[0]:,} baris x {cleaned_df.shape[1]} kolom, missing={cleaned_df.isna().sum().sum()})"
    )
    push_to_mysql(cleaned_df)
