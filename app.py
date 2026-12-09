"""RainPredict: prediksi hujan besok dari data cuaca harian (Streamlit)."""
import csv
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
LOG_PATH = BASE / "logs" / "prediksi_log.csv"
LOG_KOLOM = ["waktu", "stasiun", "bulan", "Tn", "Tx", "Tavg", "RR", "RR_kemarin",
             "proba_rf", "proba_lr", "ambang", "prediksi", "jumlah_peringatan"]

# Ambang dari evaluasi Haura: dipilih dari probabilitas out-of-fold DATA LATIH (maks. F1),
# bukan dari data uji.
AMBANG_STANDAR = 0.50
AMBANG_WASPADA = 0.21

st.set_page_config(page_title="RainPredict", page_icon="🌧️", layout="wide")


# ----------------------------------------------------------------------------- muat artefak
@st.cache_resource
def muat_artefak():
    fitur = json.load(open(BASE / "model" / "fitur.json", encoding="utf-8"))
    stat = json.load(open(BASE / "model" / "statistik_latih.json"))
    return (
        joblib.load(BASE / "model" / "random_forest.pkl"),
        joblib.load(BASE / "model" / "logistic_regression.pkl"),
        joblib.load(BASE / "model" / "scaler.pkl"),
        fitur,
        stat,
    )


rf, lr, scaler, FITUR, STAT = muat_artefak()


# ----------------------------------------------------------------------------- inti prediksi
def bangun_fitur(stasiun, bulan, tn, tx, tavg, rr, rr_kemarin):
    """Ulangi persis langkah preprocessing notebook: fitur turunan, log1p, scaling, one-hot."""
    num = np.array([[tn, tx, tavg, tx - tn, np.log1p(rr), np.log1p(rr_kemarin)]])
    num = scaler.transform(num)[0]
    baris = dict(zip(FITUR["kolom_num"], num))
    for b in FITUR["bulan"]:
        baris[f"Bulan_{b}"] = int(b == bulan)
    for s in FITUR["stasiun"]:
        baris[f"Stasiun_{s}"] = int(s == stasiun)
    return pd.DataFrame([baris])[FITUR["kolom"]]


def periksa_input(tn, tx, tavg, rr, rr_kemarin):
    """Kembalikan (galat, peringatan). Galat = input mustahil; peringatan = di luar rentang data latih."""
    galat, peringatan = [], []
    if not (tn <= tavg <= tx):
        galat.append("Suhu harus berurutan: Tn ≤ Tavg ≤ Tx.")
    nilai = {"Tn": tn, "Tx": tx, "Tavg": tavg, "RR": rr, "RR_kemarin": rr_kemarin}
    for k, v in nilai.items():
        s = STAT[k]
        if v < s["min"] or v > s["max"]:
            peringatan.append(f"{k} = {v:g} berada di luar rentang data latih ({s['min']:g} sampai {s['max']:g}).")
    return galat, peringatan


def catat_log(baris: dict):
    LOG_PATH.parent.mkdir(exist_ok=True)
    baru = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_KOLOM)
        if baru:
            w.writeheader()
        w.writerow(baris)


# ----------------------------------------------------------------------------- kasus demo
demo = pd.read_csv(BASE / "data" / "demo_kasus.csv")
DEFAULT = {"stasiun": FITUR["stasiun"][0], "bulan": 1, "tn": 23.0, "tx": 31.0, "tavg": 26.5, "rr": 0.0, "rr_kemarin": 0.0}


def isi_contoh(i):
    r = demo.iloc[i]
    st.session_state.update(
        stasiun=r["Stasiun"], bulan=int(r["Bulan"]), tn=float(r["Tn"]), tx=float(r["Tx"]),
        tavg=float(r["Tavg"]), rr=float(r["RR"]), rr_kemarin=float(r["RR_kemarin"]),
        kunci_contoh=int(i),
    )


for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)

# ----------------------------------------------------------------------------- tampilan
st.title("🌧️ RainPredict")
st.caption("Prediksi apakah **besok hujan** (curah hujan ≥ 10 mm) dari data cuaca harian di 5 stasiun BMKG.")

st.warning(
    "**Prototipe pembelajaran, bukan alat prakiraan resmi.** Pada data uji, kemampuan model memisahkan hari hujan "
    "dan tidak hujan hanya **lemah** (ROC-AUC 0,64; 0,5 = tebakan acak). Jangan dipakai untuk keputusan penting. "
    "Gunakan prakiraan resmi BMKG."
)

tab_prediksi, tab_evaluasi, tab_monitor, tab_tentang = st.tabs(
    ["🔮 Prediksi", "📊 Evaluasi model", "🛰️ Monitoring", "ℹ️ Tentang & batasan"]
)

# ============================================================================= TAB PREDIKSI
with tab_prediksi:
    kiri, kanan = st.columns([1, 1], gap="large")

    with kiri:
        st.subheader("Data cuaca hari ini")
        st.markdown("**Coba contoh dari data uji (2010):**")
        c1, c2 = st.columns(2)
        c1.button("✅ Kasus berhasil", on_click=isi_contoh, args=(0,), width="stretch")
        c2.button("❌ Kasus gagal", on_click=isi_contoh, args=(1,), width="stretch")
        if "kunci_contoh" in st.session_state:
            r = demo.iloc[st.session_state["kunci_contoh"]]
            st.info(f"{r['Kasus']} · {r['Stasiun']} · {r['Tanggal']}")

        stasiun = st.selectbox("Stasiun", FITUR["stasiun"], key="stasiun",
                               format_func=lambda s: s.replace("Stasiun ", "", 1))
        bulan = st.selectbox("Bulan", FITUR["bulan"], key="bulan",
                             format_func=lambda b: {1: "Januari", 2: "Februari", 3: "Maret"}[b],
                             help="Model hanya dilatih pada data Januari sampai Maret.")
        a, b, c = st.columns(3)
        tn = a.number_input("Tn (°C)", step=0.1, key="tn", help="Suhu minimum hari ini")
        tx = b.number_input("Tx (°C)", step=0.1, key="tx", help="Suhu maksimum hari ini")
        tavg = c.number_input("Tavg (°C)", step=0.1, key="tavg", help="Suhu rata-rata hari ini")
        d, e = st.columns(2)
        rr = d.number_input("Curah hujan hari ini (mm)", min_value=0.0, step=0.5, key="rr")
        rr_kemarin = e.number_input("Curah hujan kemarin (mm)", min_value=0.0, step=0.5, key="rr_kemarin")

        mode = st.radio(
            "Mode keputusan",
            ["Waspada (ambang 0,21)", "Standar (ambang 0,50)"],
            help="Ambang 0,50 membuat model sangat konservatif: hanya ±15% hari hujan tertangkap. "
                 "Ambang 0,21 (dipilih dari data latih) menangkap ±77% hari hujan, tetapi lebih banyak alarm palsu.",
        )
        ambang = AMBANG_WASPADA if mode.startswith("Waspada") else AMBANG_STANDAR
        jalan = st.button("Prediksi", type="primary", width="stretch")

    with kanan:
        st.subheader("Hasil")
        if jalan:
            galat, peringatan = periksa_input(tn, tx, tavg, rr, rr_kemarin)
            if galat:
                for g in galat:
                    st.error(g)
            else:
                X = bangun_fitur(stasiun, bulan, tn, tx, tavg, rr, rr_kemarin)
                p_rf = float(rf.predict_proba(X)[0, 1])
                p_lr = float(lr.predict_proba(X)[0, 1])
                pred = int(p_rf >= ambang)

                if pred:
                    st.error(f"### 🌧️ Diprediksi HUJAN besok\nProbabilitas Random Forest: **{p_rf:.0%}** (ambang {ambang:.2f})")
                else:
                    st.success(f"### ☀️ Diprediksi TIDAK hujan besok\nProbabilitas Random Forest: **{p_rf:.0%}** (ambang {ambang:.2f})")

                m1, m2 = st.columns(2)
                m1.metric("Random Forest (model utama)", f"{p_rf:.0%}")
                m2.metric("Logistic Regression (baseline)", f"{p_lr:.0%}")
                st.progress(min(max(p_rf, 0.0), 1.0))
                st.caption(f"Rata-rata hari hujan di data latih: {STAT['proporsi_hujan_latih']:.0%}. "
                           "Probabilitas mendekati angka ini berarti model hampir tidak punya informasi.")

                for w in peringatan:
                    st.warning("⚠️ " + w + " Prediksi kurang dapat diandalkan.")
                if st.session_state.get("kunci_contoh") is not None:
                    r = demo.iloc[st.session_state["kunci_contoh"]]
                    if (r["Tn"], r["Tx"], r["Tavg"], r["RR"], r["RR_kemarin"]) == (tn, tx, tavg, rr, rr_kemarin):
                        st.info("Kenyataan pada kasus ini: **besok hujan**. "
                                + ("Model berhasil menangkapnya." if pred else "Model **gagal** menangkapnya."))

                catat_log({
                    "waktu": datetime.now().isoformat(timespec="seconds"), "stasiun": stasiun, "bulan": bulan,
                    "Tn": tn, "Tx": tx, "Tavg": tavg, "RR": rr, "RR_kemarin": rr_kemarin,
                    "proba_rf": round(p_rf, 4), "proba_lr": round(p_lr, 4), "ambang": ambang,
                    "prediksi": pred, "jumlah_peringatan": len(peringatan),
                })
        else:
            st.write("Isi data di kiri lalu tekan **Prediksi**, atau pakai tombol contoh.")

# ============================================================================= TAB EVALUASI
with tab_evaluasi:
    st.subheader("Hasil pada data uji terpisah (tahun 2010, 423 baris)")
    met = pd.read_csv(BASE / "data" / "metrik_evaluasi.csv").set_index("Model")
    st.dataframe(met.style.format("{:.3f}", na_rep="-"), width="stretch")
    st.markdown(
        "- **Accuracy menyesatkan**: menebak 'tidak hujan' terus sudah 64,8%.\n"
        "- **Random Forest** punya ROC-AUC tertinggi (0,638 vs 0,575 baseline), tetapi **overfitting** (AUC latih = 1,0).\n"
        "- Pada ambang 0,5, RF hanya menangkap 23 dari 149 hari hujan (recall 15%). Ambang 0,21 menaikkan recall ke 77% "
        "dengan akurasi turun ke 52,7%."
    )
    x1, x2 = st.columns(2)
    x1.image(str(BASE / "assets" / "confusion_matrix.png"), caption="Confusion matrix")
    x2.image(str(BASE / "assets" / "roc_pr.png"), caption="Kurva ROC dan Precision-Recall")
    x3, x4 = st.columns(2)
    x3.image(str(BASE / "assets" / "feature_importance.png"), caption="Fitur yang berpengaruh")
    x4.image(str(BASE / "assets" / "sebaran_probabilitas.png"), caption="Sebaran probabilitas")

# ============================================================================= TAB MONITORING
with tab_monitor:
    st.subheader("Monitoring penggunaan")
    st.markdown(
        "Setiap prediksi dicatat ke `logs/prediksi_log.csv`. Yang dipantau: **jumlah prediksi**, "
        "**proporsi prediksi hujan** dibanding data latih, dan **input di luar rentang data latih** "
        "(tanda awal *data drift*, misalnya bulan atau suhu yang tidak pernah dilihat model)."
    )
    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        n = len(log)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total prediksi", n)
        k2.metric("Proporsi prediksi hujan", f"{log['prediksi'].mean():.0%}")
        k3.metric("Rata-rata P(hujan) RF", f"{log['proba_rf'].mean():.0%}")
        k4.metric("Input di luar rentang", f"{(log['jumlah_peringatan'] > 0).mean():.0%}")
        if n >= 20 and abs(log["proba_rf"].mean() - STAT["proporsi_hujan_latih"]) > 0.15:
            st.error("Rata-rata probabilitas menyimpang jauh dari data latih: periksa kemungkinan drift.")
        elif (log["jumlah_peringatan"] > 0).mean() > 0.2 and n >= 5:
            st.warning("Lebih dari 20% input berada di luar rentang data latih.")
        st.line_chart(log.set_index("waktu")["proba_rf"], height=200)
        st.dataframe(log.tail(20).iloc[::-1], width="stretch")
        st.download_button("Unduh log (CSV)", log.to_csv(index=False), "prediksi_log.csv", "text/csv")
    else:
        st.info("Belum ada prediksi. Coba di tab Prediksi.")
    st.markdown(
        "**Rencana lanjutan:** (1) bandingkan prediksi dengan kejadian hujan sebenarnya setelah 1 hari untuk memantau "
        "recall dan F1 berjalan; (2) latih ulang bila recall turun di bawah batas yang disepakati atau data drift terdeteksi; "
        "(3) simpan log ke database permanen (di Streamlit Cloud, file log hilang saat aplikasi restart)."
    )

# ============================================================================= TAB TENTANG
with tab_tentang:
    st.subheader("Tentang & batasan")
    st.markdown(
        """
**Model.** Logistic Regression (baseline) dan Random Forest (utama, 100 pohon), dilatih pada data 2009 dan diuji pada 2010.

**Label.** Dataset asli memiliki `Besok_hujan` yang identik 100% dengan `Hari_hujan` (kebocoran data), sehingga label dibuat ulang:
besok hujan jika curah hujan besok ≥ 10 mm. Hasil bergantung pada asumsi ini.

**Batasan penting**
- Hanya 5 stasiun (Bogor, Mempawah, Cilacap, Tanjung Mas, Nangapinoh), hanya **Januari sampai Maret**, hanya 2 tahun.
- Fitur hanya suhu dan curah hujan harian; tidak ada kelembapan, tekanan, angin, atau awan.
- Kemampuan prediksi di atas acak tetapi terbatas; recall pada ambang standar rendah (hujan sering terlewat).
- Data uji kecil (423 baris), sehingga angka metrik punya ketidakpastian yang cukup besar.

**Etika & privasi.** Data berasal dari dataset publik stasiun BMKG, tanpa data pribadi. Aplikasi hanya mencatat nilai cuaca
yang dimasukkan, tanpa identitas pengguna. Jangan dipakai untuk peringatan bencana atau keputusan keselamatan.
"""
    )
