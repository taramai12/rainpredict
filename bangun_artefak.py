"""Membangun artefak deployment dari data hasil preprocessing tim.

Dijalankan SEKALI (hasilnya sudah ada di folder model/ dan data/):
    python bangun_artefak.py

Menghasilkan:
  model/scaler.pkl          StandardScaler yang di-fit pada data latih (2009), identik dgn notebook Ihda
  model/fitur.json          urutan kolom fitur + daftar stasiun/bulan
  model/statistik_latih.json  rentang & rata-rata fitur latih (untuk deteksi input di luar jangkauan)
  data/demo_kasus.csv       satu kasus berhasil & satu kasus gagal dari data uji (untuk demo)
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

KOLOM_NUM = ["Tn", "Tx", "Tavg", "Rentang_suhu", "RR_log", "RR_kemarin"]

bersih = pd.read_csv("src_data/DataT3RR_bersih.csv", parse_dates=["Tanggal"])
data = bersih.dropna(subset=["Besok_hujan", "RR_kemarin"]).copy()
data["Besok_hujan"] = data["Besok_hujan"].astype(int)
data["RR_kemarin_log"] = np.log1p(data["RR_kemarin"])

# --- scaler (sama persis dgn preprocessing: fit hanya pada 2009) ---
latih = data[data["Tahun"] == 2009]
fit_df = latih[["Tn", "Tx", "Tavg", "Rentang_suhu", "RR_log", "RR_kemarin_log"]]
scaler = StandardScaler().fit(fit_df.values)

train = pd.read_csv("src_data/train.csv")
test = pd.read_csv("src_data/test.csv")
assert np.allclose(scaler.transform(fit_df.values), train[KOLOM_NUM].values, atol=1e-9), "scaler tidak cocok dgn train.csv"
joblib.dump(scaler, "model/scaler.pkl")

fitur = [c for c in train.columns if c != "Besok_hujan"]
json.dump({
    "kolom": fitur,
    "kolom_num": KOLOM_NUM,
    "stasiun": sorted(data["Stasiun"].unique().tolist()),
    "bulan": sorted(int(b) for b in data["Bulan"].unique()),
}, open("model/fitur.json", "w"), indent=2, ensure_ascii=False)

# --- statistik data latih untuk monitoring (nilai mentah, bukan hasil scaling) ---
stat = {}
for c in ["Tn", "Tx", "Tavg", "RR", "RR_kemarin"]:
    s = latih[c]
    stat[c] = {"min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()), "std": float(s.std())}
stat["proporsi_hujan_latih"] = float(latih["Besok_hujan"].mean())
json.dump(stat, open("model/statistik_latih.json", "w"), indent=2)

# --- kasus demo dari data uji (2010) ---
rf = joblib.load("model/random_forest.pkl")
meta = data[data["Tahun"] == 2010].reset_index(drop=True)
assert len(meta) == len(test)
meta["proba_rf"] = rf.predict_proba(test[fitur])[:, 1]
meta["pred_050"] = (meta["proba_rf"] >= 0.5).astype(int)

berhasil = meta[(meta["Besok_hujan"] == 1) & (meta["proba_rf"] >= 0.21)].nlargest(1, "proba_rf")
gagal = meta[(meta["Besok_hujan"] == 1) & (meta["proba_rf"] < 0.21)].nsmallest(1, "proba_rf")
berhasil = berhasil.assign(Kasus="Berhasil: hujan besok terdeteksi")
gagal = gagal.assign(Kasus="Gagal: hujan besok terlewat")
demo = pd.concat([berhasil, gagal])[["Kasus", "Stasiun", "Tanggal", "Tn", "Tx", "Tavg", "RR", "RR_kemarin", "Bulan", "Besok_hujan", "proba_rf"]]
demo["Tanggal"] = demo["Tanggal"].dt.strftime("%Y-%m-%d")
demo.round(3).to_csv("data/demo_kasus.csv", index=False)
print(demo.round(3).to_string())
