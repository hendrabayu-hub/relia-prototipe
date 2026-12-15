"""Antarmuka Streamlit RELIA (prototipe).  Jalankan dari folder relia/:  streamlit run app.py
Berjalan tanpa API key/layanan eksternal. Generator bawaan: ekstraktif lokal.
Opsi: LLM lokal via Ollama (http://localhost:11434), tanpa API key.
Fitur unggah: dokumen (.md/.txt/.pdf) ke basis pengetahuan, dan CSV sensor untuk deteksi anomali."""
import json, os
import numpy as np
import pandas as pd
import streamlit as st
import relia_rag as rr
import relia_anomaly as ra

st.set_page_config(page_title="RELIA", page_icon="🔧", layout="wide")
st.title("RELIA – Reliability Intelligence Assistant")
st.caption("Prototipe akademik. Alat bantu, bukan pengganti SOP, izin kerja, atau keputusan engineer.")
ALARM_CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "alarm_config.json"), encoding="utf-8"))["konfigurasi"]
KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb")


@st.cache_data
def contoh_docs():
    return rr.load_docs(KB_DIR)


if "docs" not in st.session_state:
    st.session_state.docs = contoh_docs()


@st.cache_resource
def build_index(key):
    return rr.Index(docs=st.session_state.docs)


# ------------------------------------------------------------ sidebar
role = st.sidebar.selectbox("Peran", list(rr.ROLE_LEVEL), index=1)
cot = st.sidebar.checkbox("Diagnosis bertahap (CoT)")
mode = st.sidebar.radio("Generator", ["ekstraktif", "ollama"],
                        format_func=lambda m: "Ekstraktif lokal (offline)" if m == "ekstraktif" else "LLM lokal via Ollama")
if mode == "ollama":
    os.environ["RELIA_OLLAMA_MODEL"] = st.sidebar.text_input("Model Ollama", os.getenv("RELIA_OLLAMA_MODEL", "qwen2.5:3b"))
os.environ["RELIA_MODE"] = mode

tab_ask, tab_kb, tab_anom = st.tabs(["Tanya RELIA", "Basis pengetahuan & unggah", "Deteksi anomali (CSV)"])

# ------------------------------------------------------------ basis pengetahuan
with tab_kb:
    st.write("Unggah `.md`, `.txt`, atau `.pdf` berteks. Header metadata opsional di awal berkas "
             "(`id`, `judul`, `revisi`, `tanggal_efektif`, `status`, `akses`, `peralatan`). "
             "Tanpa header, nama berkas menjadi ID; tanpa heading `#`, teks dibagi per paragraf.")
    files = st.file_uploader("Dokumen", type=["md", "txt", "pdf"], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    akses = c1.selectbox("Akses minimal bawaan", list(rr.ROLE_LEVEL), index=1)
    ganti = c2.radio("Mode", ["tambahkan", "ganti semua"], horizontal=True) == "ganti semua"
    b1, b2 = st.columns(2)
    if b1.button("Unggah & indeks", disabled=not files):
        baru, gagal = [], []
        for f in files:
            try:
                data = f.getvalue()
                txt = rr.pdf_text(data) if f.name.lower().endswith(".pdf") else data.decode("utf-8", "replace")
                if not txt.strip():
                    raise ValueError("tidak ada teks (PDF hasil pindaian perlu OCR)")
                baru.append(rr.parse_doc(f.name, txt, akses))
            except Exception as e:  # mis. pypdf belum terpasang
                gagal.append(f"{f.name}: {e}")
        kunci = {(d["id"], d["revisi"]) for d in baru}
        lama = [] if ganti else [d for d in st.session_state.docs if (d["id"], d["revisi"]) not in kunci]
        st.session_state.docs = lama + baru
        st.success(f"{len(baru)} dokumen diindeks.") if baru else None
        for g in gagal:
            st.error(g)
    if b2.button("Kembalikan dokumen contoh"):
        st.session_state.docs = contoh_docs()
    st.info("Uji 12 soal (run_simulation.py) dan angka di laporan berlaku untuk dokumen contoh.")
    for d in st.session_state.docs:
        with st.expander(f"{d['id']} Rev.{d['revisi']} — {d['judul']} · {d['status']} · akses {d['akses']}"):
            st.text(d["body"])

idx = build_index(json.dumps([(d["id"], d["revisi"], len(d["body"])) for d in st.session_state.docs]))

# ------------------------------------------------------------ deteksi anomali
with tab_anom:
    st.write("CSV sensor: kolom angka dipakai sebagai sinyal; kolom waktu diabaikan; kolom `anomaly`/`label` "
             "(0/1), bila ada, dipakai untuk recall dan alarm palsu. Detektor dilatih pada baris awal yang dianggap normal.")
    f = st.file_uploader("Data sensor (CSV)", type=["csv"])
    if f is not None:
        raw = f.getvalue().decode("utf-8", "replace")
        sep = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
        df = pd.read_csv(pd.io.common.StringIO(raw), sep=sep)
        lab = next((c for c in df.columns if c.lower() in ("anomaly", "label")), None)
        skip = {"datetime", "date", "time", "timestamp", "waktu", "tanggal", "changepoint"}
        sig = [c for c in df.columns if c != lab and c.lower() not in skip and pd.api.types.is_numeric_dtype(df[c])]
        df = df.dropna(subset=sig)
        c1, c2 = st.columns(2)
        ntr = int(c1.number_input("Baris latih normal", 20, max(21, len(df) - 20), min(400, int(len(df) * .8))))
        det_name = c2.selectbox("Detektor", ["PCA T²+Q", "Isolation Forest", "VAE (perlu PyTorch)", "GAN TadGAN-lite (perlu PyTorch)"])
        if len(sig) < 2:
            st.error("Perlu minimal 2 kolom angka.")
        elif st.button("Hitung skor anomali"):
            X = df[sig].to_numpy(float)
            sc = ra.Scaler().fit(X[:ntr]); Z = sc(X)
            det = {"PCA T²+Q": ra.PCADetector, "Isolation Forest": ra.IFDetector,
                   "GAN TadGAN-lite (perlu PyTorch)": ra.GANDetector}.get(det_name, ra.VAEDetector)()
            try:
                with st.spinner("Melatih detektor…"):
                    det.fit(Z[:ntr])
            except ImportError:
                st.error("VAE dan GAN memerlukan PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu")
                st.stop()
            s = det.score(Z) / det.thr
            if det_name.startswith(("VAE", "GAN")):  # skor jendela: titik awal tanpa jendela diisi 0
                s = np.concatenate([np.zeros(len(Z) - len(s)), s])
            chart = pd.DataFrame({"skor/ambang": s, "ambang": 1.0})
            if lab:
                chart["label anomali"] = df[lab].to_numpy(float) * max(1.5, float(np.nanmax(s[ntr:])) * .9)
            st.line_chart(chart)
            cfg = ALARM_CFG[{"VAE (perlu PyTorch)": "VAE", "GAN TadGAN-lite (perlu PyTorch)": "GAN (TadGAN-lite)"}.get(det_name, det_name)]
            al = ra.AlarmLogic(cfg["k"], cfg["alpha"], cfg["on_delay"], cfg["off_delay"])
            act = al.active(s)
            ev = [int(i) for i in np.flatnonzero(act & ~np.r_[False, act[:-1]]) if i >= ntr]
            st.caption(f"Logika alarm ISA-18.2 terkalibrasi: ambang ×{cfg['k']}, EWMA α={cfg['alpha']}, on-delay {cfg['on_delay']} titik, "
                       f"off-delay {cfg['off_delay']} titik.")
            first = ev[0] if ev else None
            msg = f"Peristiwa alarm setelah data latih: **{len(ev)}**"
            if lab:
                y, p = df[lab].to_numpy()[ntr:] > 0, act[ntr:]
                yy = df[lab].to_numpy() > 0
                nfa = sum(not yy[i] for i in ev); jam = (~y).sum() / 3600
                msg += (f" · alarm palsu: **{nfa}** ({nfa / max(jam, 1e-9):.1f} per jam periode normal, asumsi 1 titik = 1 detik;"
                        f" batas ISA-18.2 ±6/jam) · titik anomali tertutup alarm: **{100 * (p & y).sum() / max(1, y.sum()):.0f}%**")
            st.write(msg)
            if first is None:
                st.info("Tidak ada alarm setelah data latih.")
            else:
                alarm = {"peralatan": f.name, "detektor": det_name, "titik_alarm": int(first),
                         "logika_alarm": "terkalibrasi (target laju alarm ISA-18.2)", "skor_per_ambang": round(float(al.smooth(s)[first]), 2)}
                if hasattr(det, "contributions"):
                    c = det.contributions(Z[first - 4:first + 1]).mean(0)
                    alarm["sinyal_kontributor"] = [(sig[k], round(float(c[k]) * 100, 1)) for k in np.argsort(c)[::-1][:3]]
                m0 = X[:ntr].mean(0); arah = (X[first - 4:first + 1].mean(0) - m0) / (np.abs(m0) + 1e-9) * 100
                alarm["perubahan_vs_normal_%"] = {sig[k]: round(float(arah[k]), 1) for k in np.argsort(-np.abs(arah))[:3]}
                st.session_state.alarm = json.dumps(alarm, ensure_ascii=False)
                st.write("Alarm pertama (dikirim ke tab Tanya RELIA):")
                st.json(alarm)

# ------------------------------------------------------------ tanya
with tab_ask:
    alarm_txt = st.text_area("Ringkasan alarm sensor (JSON, opsional)", st.session_state.get("alarm", ""))
    q = st.text_input("Pertanyaan", "VRM 6R1 trip karena vibrasi tinggi. Apa pemeriksaan awal dan langkah LOTO "
                                    "sebelum saya memeriksa nozzle water spray di dalam mill?")
    st.caption(f"Basis pengetahuan: {len(st.session_state.docs)} dokumen, {len(idx.chunks)} chunk")
    if st.button("Tanya RELIA") and q:
        sensor = json.loads(alarm_txt) if alarm_txt.strip() else None
        r = rr.ask(idx, q, role=role, sensor=sensor, cot=cot)
        if r["abstain_retrieval"]:
            st.warning(r["jawaban"])
        else:
            v = rr.validate_answer(r["jawaban"], r["bukti"])
            st.caption(f"Generator: {r['generator']} · relevansi maks {r['relevansi_maks']:.3f}")
            (st.success if v["lulus"] else st.error)("Guardrail: " + ("lulus" if v["lulus"] else "ditolak – perlu review engineer"))
            st.text(r["jawaban"])
            st.subheader("Bukti")
            for n, h in enumerate(r["bukti"], 1):
                with st.expander(f"[S{n}] {h['doc_id']} Rev.{h['revisi']} – {h['bagian']}"):
                    st.write(h["text"])
            with st.expander("Prompt (untuk mode LLM)"):
                st.code(r["prompt"])
        st.button("Eskalasi ke engineer / pemilik dokumen")
