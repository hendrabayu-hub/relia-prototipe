"""RELIA - modul deteksi anomali sensor (prototipe).

Tiga detektor dilatih HANYA pada data kondisi normal, lalu dibandingkan:
  * PCA dengan statistik Hotelling T^2 dan Q (SPE)
  * Isolation Forest
  * VAE (MLP pada jendela waktu), skor = error rekonstruksi
  * GAN bergaya TadGAN (encoder-generator + dua critic), skor = gabungan error rekonstruksi dan skor critic
Ambang tiap detektor = persentil ke-99 skor pada data latih normal (pilihan desain).
Keluaran: skor, ambang, dan sinyal kontributor terbesar (untuk dikirim ke RAG sebagai trigger).
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

SIGNALS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
           "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
Q_THR = 99  # persentil ambang


class Scaler:
    def fit(self, X):
        self.m, self.s = X.mean(0), X.std(0) + 1e-9
        return self

    def __call__(self, X):
        return (X - self.m) / self.s


class PCADetector:
    name = "PCA T²+Q"

    def fit(self, X, var=0.85):
        self.p = PCA(n_components=var, svd_solver="full").fit(X)
        t2, q = self._raw(X)
        self.ut, self.uq = np.percentile(t2, Q_THR), np.percentile(q, Q_THR)
        self.thr = 1.0
        return self

    def _raw(self, X):
        T = self.p.transform(X)
        t2 = (T ** 2 / self.p.explained_variance_).sum(1)
        R = X - self.p.inverse_transform(T)
        return t2, (R ** 2).sum(1)

    def score(self, X):
        t2, q = self._raw(X)
        return np.maximum(t2 / self.ut, q / self.uq)


class IFDetector:
    name = "Isolation Forest"

    def fit(self, X, seed=0):
        self.m = IsolationForest(n_estimators=200, random_state=seed).fit(X)
        self.thr = np.percentile(self.score(X), Q_THR)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


def windows(X, w):
    """Jendela geser; jendela ke-i berakhir di baris i (baris awal dipadding)."""
    Xp = np.vstack([np.repeat(X[:1], w - 1, 0), X])
    return np.stack([Xp[i:i + w].ravel() for i in range(len(X))])


class VAEDetector:
    name = "VAE"

    def __init__(self, w=5, latent=4, hidden=32, epochs=300, beta=1.0, seed=0):
        self.w, self.latent, self.hidden, self.epochs, self.beta, self.seed = w, latent, hidden, epochs, beta, seed

    def fit(self, X):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        W = torch.tensor(windows(X, self.w), dtype=torch.float32)
        d = W.shape[1]
        self.enc = nn.Sequential(nn.Linear(d, self.hidden), nn.ReLU())
        self.mu, self.lv = nn.Linear(self.hidden, self.latent), nn.Linear(self.hidden, self.latent)
        self.dec = nn.Sequential(nn.Linear(self.latent, self.hidden), nn.ReLU(), nn.Linear(self.hidden, d))
        params = [*self.enc.parameters(), *self.mu.parameters(), *self.lv.parameters(), *self.dec.parameters()]
        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(self.epochs):
            h = self.enc(W); mu, lv = self.mu(h), self.lv(h)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)          # reparameterization trick
            rec = ((self.dec(z) - W) ** 2).sum(1).mean()                   # term rekonstruksi
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()      # term KL
            loss = rec + self.beta * kl                                    # -ELBO
            opt.zero_grad(); loss.backward(); opt.step()
        self.thr = np.percentile(self.score(X), Q_THR)
        return self

    def _err(self, X):
        import torch
        with torch.no_grad():
            W = torch.tensor(windows(X, self.w), dtype=torch.float32)
            R = self.dec(self.mu(self.enc(W)))  # pakai mean laten saat inferensi
            return ((R - W) ** 2).numpy()

    def score(self, X):
        return self._err(X).sum(1)

    def contributions(self, X):
        """Error per sinyal (dijumlah sepanjang jendela) -> sinyal kontributor."""
        E = self._err(X).reshape(len(X), self.w, -1).sum(1)
        return E / E.sum(1, keepdims=True)


class GANDetector:
    """Detektor berbasis GAN, versi ringkas TadGAN (Geiger et al., 2020) dengan MLP pada jendela waktu.

    Encoder E: x -> z, Generator G: z -> x, critic Cx (x asli vs G(z)) dan Cz (z prior vs E(x)).
    G dan E dilatih untuk menipu kedua critic + konsistensi siklus ||G(E(x)) - x||^2.
    Skor anomali = rata-rata z-score error rekonstruksi dan z-score "ketidakwajaran" menurut Cx
    (keduanya distandardisasi dengan data latih normal), seperti kombinasi skor pada TadGAN.
    Perbedaan dari TadGAN asli: MLP (bukan LSTM), loss GAN biasa (bukan Wasserstein + gradient penalty).
    """
    name = "GAN (TadGAN-lite)"

    def __init__(self, w=5, latent=4, hidden=32, epochs=300, lam=10.0, alpha=0.5, seed=0):
        self.w, self.latent, self.hidden, self.epochs = w, latent, hidden, epochs
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, X):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        W = torch.tensor(windows(X, self.w), dtype=torch.float32)
        d, h, k = W.shape[1], self.hidden, self.latent
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, o))
        self.E, self.G, self.Cx, self.Cz = mlp(d, k), mlp(k, d), mlp(d, 1), mlp(k, 1)
        optD = torch.optim.Adam([*self.Cx.parameters(), *self.Cz.parameters()], lr=1e-3, betas=(0.5, 0.999))
        optG = torch.optim.Adam([*self.E.parameters(), *self.G.parameters()], lr=1e-3, betas=(0.5, 0.999))
        bce = nn.BCEWithLogitsLoss()
        one, zero = torch.full((len(W), 1), 0.9), torch.zeros(len(W), 1)   # one-sided label smoothing
        for _ in range(self.epochs):
            zp = torch.randn(len(W), k)
            # langkah critic
            lossD = (bce(self.Cx(W), one) + bce(self.Cx(self.G(zp).detach()), zero) +
                     bce(self.Cz(zp), one) + bce(self.Cz(self.E(W).detach()), zero))
            optD.zero_grad(); lossD.backward(); optD.step()
            # langkah encoder-generator
            ze = self.E(W)
            lossG = (bce(self.Cx(self.G(zp)), torch.ones(len(W), 1)) + bce(self.Cz(ze), torch.ones(len(W), 1)) +
                     self.lam * ((self.G(ze) - W) ** 2).sum(1).mean())
            optG.zero_grad(); lossG.backward(); optG.step()
        r, c = self._parts(X)
        self.mr, self.sr, self.mc, self.scc = r.mean(), r.std() + 1e-9, c.mean(), c.std() + 1e-9
        self.thr = np.percentile(self.score(X), Q_THR)
        return self

    def _err(self, X):
        import torch
        with torch.no_grad():
            W = torch.tensor(windows(X, self.w), dtype=torch.float32)
            return ((self.G(self.E(W)) - W) ** 2).numpy()

    def _parts(self, X):
        import torch
        with torch.no_grad():
            W = torch.tensor(windows(X, self.w), dtype=torch.float32)
            crit = -self.Cx(W).squeeze(1).numpy()          # makin tinggi = makin "tidak wajar" bagi critic
        return self._err(X).sum(1), crit

    def score(self, X, part="gabungan"):
        r, c = self._parts(X)
        zr, zc = (r - self.mr) / self.sr, (c - self.mc) / self.scc
        if part == "rekonstruksi":
            return zr
        if part == "critic":
            return zc
        return self.alpha * zr + (1 - self.alpha) * zc

    def contributions(self, X):
        E = self._err(X).reshape(len(X), self.w, -1).sum(1)
        return E / E.sum(1, keepdims=True)


# ---------------------------------------------------------------- logika alarm (ISA-18.2 / EEMUA 191)
class AlarmLogic:
    """Mengubah skor anomali (skor/ambang) menjadi peristiwa alarm, dengan teknik manajemen alarm baku:
      * k        : faktor ambang (alarm bila skor_halus > k x ambang detektor)
      * alpha    : penghalusan EWMA skor (1 = tanpa penghalusan)
      * on_delay : skor harus di atas ambang selama on_delay titik berturut-turut (on-delay timer)
      * off_delay: alarm tetap aktif off_delay titik setelah kondisi hilang (off-delay / latch),
                   sehingga satu gangguan dihitung satu alarm, bukan berkedip berulang (chattering)
    Satu peristiwa alarm = satu transisi tidak-aktif -> aktif."""

    def __init__(self, k=1.0, alpha=1.0, on_delay=5, off_delay=0):
        self.k, self.alpha, self.on_delay, self.off_delay = k, alpha, int(on_delay), int(off_delay)

    def smooth(self, s):
        if self.alpha >= 1:
            return np.asarray(s, float)
        out = np.empty(len(s)); m = s[0]
        for i, v in enumerate(s):
            m = self.alpha * v + (1 - self.alpha) * m; out[i] = m
        return out

    def active(self, s):
        above = (self.smooth(s) > self.k).astype(int)
        c = np.cumsum(np.r_[0, above])
        n = self.on_delay
        cond = np.zeros(len(above), bool)
        if len(above) >= n:
            cond[n - 1:] = (c[n:] - c[:-n]) == n            # n titik terakhir semuanya di atas ambang
        if self.off_delay > 0:                              # tahan aktif off_delay titik setelah kondisi hilang
            c2 = np.cumsum(np.r_[0, cond.astype(int)])
            idx = np.arange(len(cond)); lo = np.maximum(0, idx - self.off_delay)
            cond = (c2[idx + 1] - c2[lo]) > 0
        return cond

    def events(self, s):
        a = self.active(s)
        return np.flatnonzero(a & ~np.r_[False, a[:-1]])   # indeks awal tiap peristiwa alarm


def load_alarm_config(path=None):
    """Konfigurasi logika alarm hasil kalibrasi (kalibrasi_alarm.py)."""
    import json, os
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "alarm_config.json")
    return json.load(open(path, encoding="utf-8"))["konfigurasi"]


def alert(det, X, times, start=0, signals=SIGNALS, logic=None, window=5):
    """Peringatan pertama setelah indeks `start`, memakai logika alarm terkalibrasi (ISA-18.2).
    Sinyal kontributor dihitung dari `window` titik terakhir sebelum alarm."""
    if logic is None:
        c = load_alarm_config()[det.name]
        logic = AlarmLogic(c["k"], c["alpha"], c["on_delay"], c["off_delay"])
    s = det.score(X) / det.thr
    ev = [i for i in logic.events(s) if i >= start]
    if not ev:
        return None
    i = int(ev[0])
    out = {"detektor": det.name, "logika_alarm": "terkalibrasi (target laju alarm ISA-18.2)", "waktu": str(times[i]),
           "skor_per_ambang": round(float(logic.smooth(s)[i]), 2)}
    if hasattr(det, "contributions"):
        c = det.contributions(X[i - window + 1:i + 1]).mean(0)
        top = np.argsort(c)[::-1][:3]
        out["sinyal_kontributor"] = [(signals[k], round(float(c[k]) * 100, 1)) for k in top]
    return out
