# 🌧️ RainPredict — Deployment

Aplikasi Streamlit untuk memprediksi **apakah besok hujan (≥ 10 mm)** dari data cuaca harian 5 stasiun BMKG.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis (Streamlit Community Cloud)
1. Push folder ini ke repo GitHub (publik).
2. Buka https://share.streamlit.io → **New app** → pilih repo, branch `main`, file `app.py`.
3. Salin URL aplikasi ke PDF pengumpulan.

> `scikit-learn` harus **1.9.1** karena file `.pkl` disimpan dengan versi itu.

## Isi folder
| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi (Prediksi, Evaluasi, Monitoring, Tentang) |
| `model/` | `random_forest.pkl`, `logistic_regression.pkl`, `scaler.pkl`, `fitur.json`, `statistik_latih.json` |
| `data/` | `metrik_evaluasi.csv` (Haura), `demo_kasus.csv` (1 kasus berhasil, 1 gagal dari data uji) |
| `assets/` | Gambar evaluasi dari notebook Haura |
| `logs/prediksi_log.csv` | Dibuat otomatis: log monitoring |
| `bangun_artefak.py` | Membuat `scaler.pkl`, statistik latih, kasus demo |
| `uji_paritas.py` | Membuktikan pipeline aplikasi identik dengan `test.csv` (selisih ~1e-15) |
| `src_data/` | Data hasil preprocessing (hanya untuk dua skrip di atas) |

## Monitoring
Tiap prediksi dicatat (input, probabilitas RF & LR, ambang). Tab **Monitoring** menampilkan jumlah prediksi, proporsi prediksi hujan,
rata-rata probabilitas, dan persentase input di luar rentang data latih, dengan peringatan otomatis bila terindikasi drift.
Catatan: di Streamlit Cloud file log hilang saat aplikasi restart; untuk produksi gunakan database.
