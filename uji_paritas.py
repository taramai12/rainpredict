"""Uji: pipeline aplikasi (input mentah -> fitur -> prediksi) harus identik dgn test.csv & model notebook.
    python uji_paritas.py
"""
import numpy as np, pandas as pd, joblib
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=30).run()
assert not at.exception, at.exception
import importlib.util, sys
# ambil fungsi dari modul app tanpa menjalankan UI: eksekusi ulang dgn stub minimal
src = open("app.py", encoding="utf-8").read().split("# ----------------------------------------------------------------------------- tampilan")[0]
ns = {"__file__": "app.py"}
exec(src, ns)

bersih = pd.read_csv("src_data/DataT3RR_bersih.csv", parse_dates=["Tanggal"])
meta = bersih.dropna(subset=["Besok_hujan", "RR_kemarin"]); meta = meta[meta.Tahun == 2010].reset_index(drop=True)
test = pd.read_csv("src_data/test.csv")
X = pd.concat([ns["bangun_fitur"](r.Stasiun, int(r.Bulan), r.Tn, r.Tx, r.Tavg, r.RR, r.RR_kemarin) for r in meta.itertuples()], ignore_index=True)
sel = np.abs(X.values - test.drop(columns="Besok_hujan").values).max()
print("selisih maks fitur app vs test.csv:", sel); assert sel < 1e-9
rf = joblib.load("model/random_forest.pkl")
assert np.allclose(rf.predict_proba(X)[:, 1], rf.predict_proba(test.drop(columns="Besok_hujan"))[:, 1])
print("PARITAS OK pada", len(X), "baris")

# alur UI: tombol contoh gagal -> prediksi
at = AppTest.from_file("app.py", default_timeout=30).run()
at.button[1].click().run()                      # kasus gagal
[b for b in at.button if b.label == "Prediksi"][0].click().run()
assert not at.exception, at.exception
print("UI kasus gagal ->", [e.value[:60] for e in at.error][:2], [m.value[:70] for m in at.info])
at.button[0].click().run()                      # kasus berhasil
[b for b in at.button if b.label == "Prediksi"][0].click().run()
print("UI kasus berhasil ->", [e.value[:60] for e in at.error][:2], [m.value[:70] for m in at.info])
