# Prediksi Prestasi Akademik Siswa

Mini Project Machine Learning — CRISP-DM. Dataset Student Performance Factors (2024), https://www.kaggle.com/datasets/lainguyn123/student-performance-factors. Data bersifat sintetis, sehingga aplikasi hanya prototipe akademik.

Model SVM dipilih berdasarkan F1 Macro CV tertinggi dari Decision Tree, Random Forest, dan SVM. Lima fitur numerik; kelas tinggi jika Exam_Score ≥ 68, rendah jika di bawah 68. Batas operasional, bukan standar kelulusan. Satu baris dengan nilai 101 dikeluarkan dengan asumsi skala 0–100. Model dilatih pada 5.284 observasi; evaluasi pada 1.322 observasi. Akurasi uji 85,48%, F1 Macro 85,35%.

## Deploy
1. Ekstrak ZIP, upload kelima file ke root repo GitHub (misalnya `prediksi-prestasi-akademik-siswa`).
2. Buka https://share.streamlit.io/ dan buat aplikasi baru; repo yang baru, branch `main`, main file `app.py`.
3. Advanced settings: pilih Python **3.13**, Save, Deploy. Jangan gunakan Python 3.14 dengan pandas 2.2.3.
4. Setelah aplikasi online, jalankan dua skenario demo dan simpan screenshot.

Lokal (Python 3.13): `pip install -r requirements.txt` lalu `streamlit run app.py`.
