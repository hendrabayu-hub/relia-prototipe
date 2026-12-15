"""Kalibrasi logika alarm RELIA agar laju alarm palsu memenuhi ISA-18.2 / EEMUA 191.

Standar manajemen alarm: rata-rata ~1 alarm per 10 menit per operator (6 per jam) masih dapat diterima.
Teknik yang dikalibrasi (semuanya teknik baku manajemen alarm, lihat relia_anomaly.AlarmLogic):
  faktor ambang k, penghalusan EWMA alpha, on-delay, dan off-delay (latch anti-chattering).

Protokol yang jujur (parameter tidak disetel pada data uji):
  * skor detektor dihitung seperti benchmark (400 titik awal tiap berkas = latih normal);
  * 34 berkas SKAB dibagi 5 fold berimbang per kelompok (valve1, valve2, other);
  * untuk tiap fold, konfigurasi dipilih pada 4 fold lain: deteksi episode terbanyak dengan syarat
    alarm palsu <= target per jam, lalu tunda deteksi terkecil; hasil dilaporkan pada fold yang ditahan;
  * definisi ketat: alarm palsu = peristiwa alarm baru yang mulai di titik berlabel normal;
    episode terdeteksi hanya jika ada peristiwa alarm BARU yang mulai di dalam episode.
Konfigurasi akhir untuk aplikasi dipilih pada seluruh 34 berkas (alarm_config.json).

Jalankan:  python kalibrasi_alarm.py /path/ke/SKAB/data
"""
import sys, os, glob, json, itertools, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relia_anomaly as ra

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else "SKAB/data"
N0, TARGETS = 400, [6.0, 3.0, 1.2]
GRID = list(itertools.product([1, 1.25, 1.5, 2, 3, 4, 6], [1, 0.3, 0.1, 0.03], [5, 10, 30, 60], [0, 30, 120, 300]))

# ---------------------------------------------------------------- skor detektor per berkas
S = {}
for f in sorted(glob.glob(os.path.join(root, "*", "[0-9]*.csv"))):
    df = pd.read_csv(f, sep=";", parse_dates=["datetime"]).sort_values("datetime")
    X = df[ra.SIGNALS].values.astype(float)
    sc = ra.Scaler().fit(X[:N0]); Z = sc(X)
    rec = {"y": df["anomaly"].values.astype(int)}
    for det in [ra.PCADetector(), ra.IFDetector(), ra.VAEDetector(), ra.GANDetector(seed=0)]:
        det.fit(Z[:N0]); rec[det.name] = det.score(Z) / det.thr
    rec["PCA+VAE (keduanya)"] = np.minimum(rec["PCA T²+Q"], rec["VAE"])   # alarm hanya bila keduanya sepakat
    rec["Voting 2 dari 3 (PCA, VAE, GAN)"] = np.median(np.vstack([rec["PCA T²+Q"], rec["VAE"], rec["GAN (TadGAN-lite)"]]), 0)
    S[os.path.relpath(f, root)] = rec
    print(os.path.relpath(f, root), "skor selesai", flush=True)
DETS = ["PCA T²+Q", "Isolation Forest", "VAE", "GAN (TadGAN-lite)", "PCA+VAE (keduanya)", "Voting 2 dari 3 (PCA, VAE, GAN)"]
files = sorted(S)
fold = {}
for g in ["valve1", "valve2", "other"]:
    for i, f in enumerate(sorted([f for f in files if f.startswith(g)], key=lambda x: int(x.split("/")[1][:-4]))):
        fold[f] = i % 5

SM = {}
def smoothed(f, d, a):
    if (f, d, a) not in SM:
        SM[(f, d, a)] = ra.AlarmLogic(alpha=a).smooth(S[f][d])
    return SM[(f, d, a)]


def per_file(f, d, cfg):
    k, a, on, off = cfg
    act = ra.AlarmLogic(k=k, alpha=1, on_delay=on, off_delay=off).active(smoothed(f, d, a))[N0:]
    y = S[f]["y"][N0:]
    ev = np.flatnonzero(act & ~np.r_[False, act[:-1]])
    ep = np.flatnonzero(y == 1)
    ev_in = ev[(ev >= ep[0]) & (ev <= ep[-1])]
    return (int((y[ev] == 0).sum()), int((y == 0).sum()), len(ev_in) > 0,
            (ev_in[0] - ep[0]) if len(ev_in) else np.nan,
            int((act & (y == 0)).sum()), int((act & (y == 1)).sum()), int((y == 1).sum()))


def summarize(rows):
    R = np.array(rows, float); fa_h = R[:, 0].sum() / (R[:, 1].sum() / 3600)
    return dict(alarm_palsu_per_jam=fa_h, per_10_menit=fa_h / 6, episode_terdeteksi=R[:, 2].mean(),
                median_delay_s=np.nanmedian(R[:, 3]), FAR_titik=R[:, 4].sum() / R[:, 1].sum(),
                recall_titik=R[:, 5].sum() / R[:, 6].sum())


def select(d, fl, target):
    best = None
    for cfg in GRID:
        m = summarize([per_file(f, d, cfg) for f in fl])
        if m["alarm_palsu_per_jam"] <= target:
            dl = m["median_delay_s"]
            key = (m["episode_terdeteksi"], -(dl if not np.isnan(dl) else 1e9), -m["alarm_palsu_per_jam"])
            if best is None or key > best[0]:
                best = (key, cfg, m)
    return best


rows = []
for d in DETS:
    rows.append(dict(target_per_jam=None, detektor=d, logika="awal (ambang x1, tunda 5 titik)",
                     **summarize([per_file(f, d, (1, 1, 5, 0)) for f in files])))
    for tgt in TARGETS:
        test = []
        for k in range(5):
            b = select(d, [f for f in files if fold[f] != k], tgt)
            cfg = b[1] if b else (6, 0.03, 60, 300)
            test += [per_file(f, d, cfg) for f in files if fold[f] == k]
        rows.append(dict(target_per_jam=tgt, detektor=d, logika="dikalibrasi (CV 5 fold)", **summarize(test)))
O = pd.DataFrame(rows)
O.round(4).to_csv(os.path.join(HERE, "hasil", "alarm_kalibrasi_cv.csv"), index=False)
final = {}
for d in DETS:
    b = select(d, files, TARGETS[0])
    final[d] = dict(k=b[1][0], alpha=b[1][1], on_delay=b[1][2], off_delay=b[1][3],
                    hasil_dalam_sampel={k: round(float(v), 3) for k, v in b[2].items()})
json.dump({"sumber": "kalibrasi pada 34 berkas SKAB, target <= 6 alarm palsu/jam (ISA-18.2: ~1 per 10 menit)",
           "konfigurasi": final}, open(os.path.join(HERE, "alarm_config.json"), "w"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 200)
print(O.round(3).to_string(index=False))
print(json.dumps({d: {k: v for k, v in c.items() if k != "hasil_dalam_sampel"} for d, c in final.items()}, ensure_ascii=False))
