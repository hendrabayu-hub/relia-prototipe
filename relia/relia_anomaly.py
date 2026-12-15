"""RELIA - modul deteksi anomali sensor (prototipe).

Tiga detektor dilatih HANYA pada data kondisi normal, lalu dibandingkan:
  * PCA dengan statistik Hotelling T^2 dan Q (SPE)
  * Isolation Forest
  * VAE (MLP pada jendela waktu), skor = error rekonstruksi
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


def alert(det, X, times, signals=SIGNALS, min_run=5):
    """Peringatan pertama: skor > ambang selama >= min_run titik berturut-turut."""
    s = det.score(X); above = s > det.thr; run = 0
    for i, a in enumerate(above):
        run = run + 1 if a else 0
        if run >= min_run:
            out = {"detektor": det.name, "waktu": str(times[i]), "skor_per_ambang": round(float(s[i] / det.thr), 2)}
            if hasattr(det, "contributions"):
                c = det.contributions(X[i - min_run + 1:i + 1]).mean(0)
                top = np.argsort(c)[::-1][:3]
                out["sinyal_kontributor"] = [(signals[k], round(float(c[k]) * 100, 1)) for k in top]
            return out
    return None
