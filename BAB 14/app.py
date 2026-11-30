# app.py - Prediksi Risiko Tidak Lulus Siswa (Student Performance, Matematika)
# Jalankan dengan: streamlit run app.py
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Prediksi Risiko Tidak Lulus", page_icon="🎓", layout="centered")


@st.cache_resource
def muat_model():
    model = joblib.load(BASE / "model_terbaik.pkl")
    with open(BASE / "model_info.json") as f:
        info = json.load(f)
    return model, info


model, info = muat_model()
FITUR = info["fitur"]
THRESHOLD = info.get("threshold", 0.5)

LABEL = {
    "school": "Sekolah", "sex": "Jenis kelamin", "age": "Usia (tahun)", "address": "Tempat tinggal",
    "famsize": "Ukuran keluarga", "Pstatus": "Status orang tua", "Medu": "Pendidikan ibu (0-4)",
    "Fedu": "Pendidikan ayah (0-4)", "Mjob": "Pekerjaan ibu", "Fjob": "Pekerjaan ayah",
    "reason": "Alasan memilih sekolah", "guardian": "Wali", "traveltime": "Waktu tempuh ke sekolah (1-4)",
    "studytime": "Waktu belajar mingguan (1-4)", "failures": "Jumlah kegagalan sebelumnya",
    "schoolsup": "Dukungan belajar tambahan dari sekolah", "famsup": "Dukungan belajar dari keluarga",
    "paid": "Les berbayar mata pelajaran ini", "activities": "Kegiatan ekstrakurikuler",
    "nursery": "Pernah ikut taman kanak-kanak", "higher": "Ingin melanjutkan ke pendidikan tinggi",
    "internet": "Akses internet di rumah", "romantic": "Sedang menjalin hubungan",
    "famrel": "Kualitas hubungan keluarga (1-5)", "freetime": "Waktu luang setelah sekolah (1-5)",
    "goout": "Frekuensi bermain dengan teman (1-5)", "Dalc": "Konsumsi alkohol hari kerja (1-5)",
    "Walc": "Konsumsi alkohol akhir pekan (1-5)", "health": "Kondisi kesehatan (1-5)",
    "absences": "Jumlah ketidakhadiran", "G1": "Nilai periode 1 (G1, 0-20)", "G2": "Nilai periode 2 (G2, 0-20)",
}
UTAMA = [f for f in ["G1", "G2", "failures", "absences", "studytime", "higher", "age", "schoolsup"] if f in FITUR]
LANJUTAN = [f for f in FITUR if f not in UTAMA]


def buat_input(fitur, wadah):
    """Membuat widget untuk satu fitur dan mengembalikan nilainya."""
    label = LABEL.get(fitur, fitur)
    if fitur in info["nilai_kategori"]:
        opsi = info["nilai_kategori"][fitur]
        awal = opsi.index(info["modus_kategori"][fitur])
        return wadah.selectbox(label, opsi, index=awal, key=fitur)
    lo, hi = info["rentang_numerik"][fitur]
    awal = int(round(info["median_numerik"][fitur]))
    return wadah.number_input(label, min_value=lo, max_value=hi, value=min(max(awal, lo), hi), step=1, key=fitur)


st.title("🎓 Prediksi Risiko Tidak Lulus Siswa")
st.caption("Mata pelajaran Matematika · dataset Student Performance (UCI) · "
           f"model: {info['model']} (skenario {info['skenario']})")
st.write("Isi data siswa, lalu klik **Prediksi**. Siswa dianggap *berisiko* bila diperkirakan nilai akhir (G3) di bawah 10.")

nilai = {}
kolom = st.columns(2)
for i, f in enumerate(UTAMA):
    nilai[f] = buat_input(f, kolom[i % 2])
with st.expander("Data lainnya (opsional, sudah terisi nilai tipikal)"):
    kolom2 = st.columns(2)
    for i, f in enumerate(LANJUTAN):
        nilai[f] = buat_input(f, kolom2[i % 2])

if st.button("Prediksi", type="primary"):
    data_baru = pd.DataFrame([nilai], columns=FITUR)
    probabilitas = float(model.predict_proba(data_baru)[0, 1])
    berisiko = probabilitas >= THRESHOLD
    st.metric("Probabilitas berisiko tidak lulus", f"{probabilitas:.1%}")
    st.progress(min(max(probabilitas, 0.0), 1.0))
    if berisiko:
        st.error(f"Risiko TINGGI tidak lulus (probabilitas: {probabilitas:.1%}). "
                 "Disarankan pendampingan belajar lebih awal.")
    else:
        st.success(f"Risiko RENDAH tidak lulus (probabilitas: {probabilitas:.1%}).")
    st.caption(f"Ambang keputusan: {THRESHOLD:.0%}. Hasil ini adalah perkiraan statistik, bukan keputusan akhir.")

with st.expander("Tentang model dan keterbatasan"):
    st.markdown(
        "- Data: 395 siswa dari dua sekolah di Portugal (mata pelajaran Matematika), sehingga belum tentu berlaku untuk sekolah lain.\n"
        "- Pada skenario yang memakai nilai G1 dan G2, prediksi sangat bergantung pada **G2**; fitur lain hampir tidak berpengaruh.\n"
        "- Gunakan sebagai alat bantu skrining kelas, **bukan** dasar keputusan terhadap siswa tertentu."
    )
    if info.get("sklearn") != sklearn.__version__:
        st.warning(f"Versi scikit-learn model ({info.get('sklearn')}) berbeda dengan yang terpasang ({sklearn.__version__}).")
