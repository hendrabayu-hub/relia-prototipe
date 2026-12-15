"""Benchmark modul deteksi anomali RELIA pada SKAB (Skoltech Anomaly Benchmark).

Persiapan:  git clone https://github.com/waico/SKAB.git   (data GPL-3.0)
Jalankan :  python benchmark_anomaly.py /path/ke/SKAB/data [folder_keluaran]
Protokol :  per berkas, 400 baris pertama = data latih normal; sisanya = uji.
            Ambang = persentil ke-99 skor data latih. Metrik dihitung gabungan semua berkas.
Detektor :  PCA T²+Q, Isolation Forest, VAE, dan GAN bergaya TadGAN (seed 0).
Tambahan :  GAN dengan seed 1 dan 2, serta skor GAN per komponen (rekonstruksi saja, critic saja).
"""
import sys, glob, os, time
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relia_anomaly as ra

root = sys.argv[1] if len(sys.argv) > 1 else "SKAB/data"
out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil")
files = sorted(glob.glob(os.path.join(root, "*", "[0-9]*.csv")))
N_TRAIN, rows = 400, []


def record(f, name, s_te, thr, yte, sec):
    p = s_te > thr
    rows.append(dict(file=os.path.relpath(f, root), det=name, tp=int((p & (yte == 1)).sum()),
                     fp=int((p & (yte == 0)).sum()), fn=int((~p & (yte == 1)).sum()),
                     tn=int((~p & (yte == 0)).sum()), ap=average_precision_score(yte, s_te),
                     s=s_te / thr, y=yte, detik=sec))


for f in files:
    df = pd.read_csv(f, sep=";", parse_dates=["datetime"]).sort_values("datetime")
    X = df[ra.SIGNALS].values.astype(float); y = df["anomaly"].values.astype(int)
    sc = ra.Scaler().fit(X[:N_TRAIN]); Z = sc(X); Xtr, yte = Z[:N_TRAIN], y[N_TRAIN:]
    dets = [ra.PCADetector(), ra.IFDetector(), ra.VAEDetector(),
            ra.GANDetector(seed=0), ra.GANDetector(seed=1), ra.GANDetector(seed=2)]
    for det in dets:
        t0 = time.time(); det.fit(Xtr)
        windowed = isinstance(det, (ra.VAEDetector, ra.GANDetector))
        s = det.score(Z)[N_TRAIN:] if windowed else det.score(Z[N_TRAIN:])
        name = det.name + (f" seed {det.seed}" if isinstance(det, ra.GANDetector) and det.seed else "")
        record(f, name, s, det.thr, yte, time.time() - t0)
        if isinstance(det, ra.GANDetector) and det.seed == 0:   # ablasi komponen skor, model yang sama
            for part in ("rekonstruksi", "critic"):
                sp = det.score(Z, part)
                record(f, f"GAN: {part} saja", sp[N_TRAIN:], np.percentile(sp[:N_TRAIN], ra.Q_THR), yte, 0.0)
    print(os.path.relpath(f, root), "selesai", flush=True)

D = pd.DataFrame(rows)
R = D.groupby("det")[["tp", "fp", "fn", "tn", "detik"]].sum()
out = pd.DataFrame({"Precision": R.tp / (R.tp + R.fp), "Recall": R.tp / (R.tp + R.fn)})
out["F1"] = 2 * out.Precision * out.Recall / (out.Precision + out.Recall)
out["FAR_pct"] = 100 * R.fp / (R.fp + R.tn)
out["MAR_pct"] = 100 * R.fn / (R.fn + R.tp)
out["AUC_PR_gabungan"] = [average_precision_score(np.concatenate(D[D.det == k].y.values),
                                                  np.concatenate(D[D.det == k].s.values)) for k in out.index]
out["AUC_PR_median_berkas"] = D.groupby("det").ap.median()
out["waktu_latih_total_s"] = R.detik
out = out.sort_values("F1", ascending=False).round(3)
utama = ["VAE", "GAN (TadGAN-lite)", "PCA T²+Q", "Isolation Forest"]
out.loc[[k for k in out.index if k in utama]].rename_axis("Metode").to_csv(os.path.join(out_dir, "benchmark_skab.csv"))
out.loc[[k for k in out.index if k not in utama]].rename_axis("Varian").to_csv(os.path.join(out_dir, "benchmark_gan_tambahan.csv"))
D.drop(columns=["s", "y"]).to_csv(os.path.join(out_dir, "benchmark_skab_per_file.csv"), index=False)
print(out)
