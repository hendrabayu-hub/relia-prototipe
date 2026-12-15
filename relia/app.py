"""Antarmuka Streamlit RELIA (prototipe).  Jalankan dari folder relia/:  streamlit run app.py
Berjalan tanpa API key/layanan eksternal. Generator bawaan: ekstraktif lokal.
Opsi: LLM lokal via Ollama (http://localhost:11434), tanpa API key."""
import json, os
import streamlit as st
import relia_rag as rr

st.set_page_config(page_title="RELIA", page_icon="🔧")
st.title("RELIA – Reliability Intelligence Assistant")
st.caption("Prototipe akademik. Alat bantu, bukan pengganti SOP, izin kerja, atau keputusan engineer.")


@st.cache_resource
def get_index():
    return rr.Index(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb"))


idx = get_index()
role = st.sidebar.selectbox("Peran", list(rr.ROLE_LEVEL), index=1)
cot = st.sidebar.checkbox("Diagnosis bertahap (CoT)")
mode = st.sidebar.radio("Generator", ["ekstraktif", "ollama"],
                        format_func=lambda m: "Ekstraktif lokal (offline)" if m == "ekstraktif" else "LLM lokal via Ollama")
if mode == "ollama":
    os.environ["RELIA_OLLAMA_MODEL"] = st.sidebar.text_input("Model Ollama", os.getenv("RELIA_OLLAMA_MODEL", "qwen2.5:3b"))
os.environ["RELIA_MODE"] = mode
alarm_txt = st.sidebar.text_area("Ringkasan alarm sensor (JSON, opsional)")
q = st.text_input("Pertanyaan", "VRM 6R1 trip karena vibrasi tinggi. Apa pemeriksaan awal dan langkah LOTO sebelum saya memeriksa nozzle water spray di dalam mill?")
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
