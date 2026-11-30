# Prediksi Risiko Tidak Lulus Siswa (Streamlit)

Aplikasi mini project: memprediksi siswa yang berisiko tidak lulus Matematika (G3 < 10) dari dataset Student Performance (UCI).

## Isi folder
- `app.py` : aplikasi Streamlit
- `model_terbaik.pkl` : model beserta pipeline preprocessing (hasil notebook)
- `model_info.json` : daftar fitur, rentang nilai, dan metadata model
- `requirements.txt` : daftar library (versi scikit-learn harus sama dengan yang tertulis di `model_info.json`)

## Menjalankan di komputer sendiri
    pip install -r requirements.txt
    streamlit run app.py

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub dan unggah keempat berkas di atas ke folder utama (root) repository.
2. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
3. Klik "Create app", pilih repository, branch (main), dan file utama `app.py`, lalu klik Deploy.
4. Tunggu proses instalasi selesai; tautan aplikasi akan muncul.

## Bila model dibuat ulang di Google Colab
Ganti `model_terbaik.pkl` dan `model_info.json` dengan hasil unduhan dari notebook, lalu ubah versi `scikit-learn`
di `requirements.txt` sesuai isi kolom `"sklearn"` pada `model_info.json`.
