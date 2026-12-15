"""Benchmark modul deteksi anomali RELIA pada SKAB (Skoltech Anomaly Benchmark).

Persiapan:  git clone https://github.com/waico/SKAB.git   (data GPL-3.0)
Jalankan :  python benchmark_anomaly.py /path/ke/SKAB/data
Protokol :  per berkas, 400 baris pertama = data latih normal; sisanya = uji.
            Ambang = persentil ke-99 skor data latih. Metrik dihitung gabungan semua berkas.
"""
import sys, glob, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relia_anomaly as ra

root = sys.argv[1] if len(sys.argv) > 1 else "SKAB/data"
files = sorted(glob.glob(os.path.join(root, "*", "[0-9]*.csv")))
N_TRAIN, rows, pooled = 400, [], {}
for f in files:
    df = pd.read_csv(f, sep=";", parse_dates=["datetime"]).sort_values("datetime")
    X = df[ra.SIGNALS].values.astype(float); y = df["anomaly"].values.astype(int)
    sc = ra.Scaler().fit(X[:N_TRAIN]); Xtr, yte = sc(X[:N_TRAIN]), y[N_TRAIN:]
    for det in [ra.PCADetector().fit(Xtr), ra.IFDetector().fit(Xtr), ra.VAEDetector().fit(Xtr)]:
        s = det.score(sc(X))[N_TRAIN:] if det.name == "VAE" else det.score(sc(X[N_TRAIN:]))
        p = s > det.thr
        rows.append(dict(det=det.name, tp=(p & (yte == 1)).sum(), fp=(p & (yte == 0)).sum(),
                         fn=(~p & (yte == 1)).sum(), tn=(~p & (yte == 0)).sum()))
        pooled.setdefault(det.name, ([], []))[0].append(yte); pooled[det.name][1].append(s / det.thr)
R = pd.DataFrame(rows).groupby("det").sum()
out = pd.DataFrame({"Precision": R.tp / (R.tp + R.fp), "Recall": R.tp / (R.tp + R.fn),
                    "FAR_%": 100 * R.fp / (R.fp + R.tn), "MAR_%": 100 * R.fn / (R.fn + R.tp)})
out["F1"] = 2 * out.Precision * out.Recall / (out.Precision + out.Recall)
out["AUC_PR"] = [average_precision_score(np.concatenate(pooled[k][0]), np.concatenate(pooled[k][1])) for k in out.index]
print(out.sort_values("F1", ascending=False).round(3))
