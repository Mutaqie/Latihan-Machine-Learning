from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Prediksi Prestasi Akademik Siswa', layout='centered')

@st.cache_resource
def load_model():
    return joblib.load(BASE / 'model_terbaik.pkl')

meta = json.loads((BASE / 'model_info.json').read_text(encoding='utf-8'))
model = load_model()

st.title('Prediksi Prestasi Akademik Siswa')
st.write('Masukkan lima informasi untuk memperkirakan kategori prestasi akademik.')
st.caption(f"Mini Project Machine Learning • Dataset 2024 • Model: {meta['best_model']}")

with st.form('form_prediksi'):
    hours = st.number_input('Jam belajar per minggu', min_value=1, max_value=44, value=20, step=1)
    attendance = st.number_input('Kehadiran (%)', min_value=60, max_value=100, value=80, step=1)
    sleep = st.number_input('Durasi tidur (jam)', min_value=4, max_value=10, value=7, step=1)
    previous = st.number_input('Nilai akademik sebelumnya', min_value=50, max_value=100, value=75, step=1)
    tutoring = st.number_input('Jumlah sesi bimbingan belajar', min_value=0, max_value=8, value=1, step=1)
    submitted = st.form_submit_button('Prediksi', type='primary', use_container_width=True)

if submitted:
    data = pd.DataFrame([[hours, attendance, sleep, previous, tutoring]], columns=meta['features'])
    prediction = int(model.predict(data)[0])
    st.subheader('Hasil Prediksi')
    if prediction == 1:
        st.success('Diprediksi PRESTASI TINGGI (nilai ujian ≥ 68)')
    else:
        st.warning('Diprediksi PRESTASI RENDAH (nilai ujian di bawah 68)')
    st.caption('Hasil adalah estimasi kategori, bukan nilai ujian pasti atau penilaian resmi sekolah.')

with st.expander('Lihat perbandingan tiga algoritma'):
    st.write(f"Dataset bersih: {meta['clean_rows']} observasi • Training: {meta['train_rows']} • Testing: {meta['test_rows']}")
    table = pd.DataFrame([{'Algoritma':r['model'],'F1 Macro CV':f"{r['cv_tuned']:.2%}",'Akurasi test':f"{r['accuracy']:.2%}",'F1 Macro test':f"{r['f1_macro']:.2%}"} for r in meta['metrics'] if r['cv_tuned'] is not None])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption('Model dipilih berdasarkan F1 Macro cross-validation tertinggi.')
st.caption('Sumber: Student Performance Factors (Kaggle, publikasi 2024). Data sintetis; prototipe akademik. Rentang input mengikuti data pelatihan.')
