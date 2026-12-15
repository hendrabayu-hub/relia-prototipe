"""RELIA - tahap generation TANPA API eksternal.

Mode bawaan: generator ekstraktif berbasis bukti (offline, deterministik).
  Menyusun jawaban dari kalimat-kalimat dokumen yang diambil, setiap kalimat
  membawa kutipan [S#]; prosedur SOP disalin utuh per langkah; mode CoT
  menyusun gejala -> bukti -> hipotesis -> pemeriksaan -> K3.
Mode opsional: LLM lokal via Ollama (http://localhost:11434), tanpa API key.
  Bila Ollama tidak berjalan, otomatis kembali ke generator ekstraktif.
"""
import json, os, re, urllib.request

ABSTAIN_MSG = "Informasi belum ditemukan di dokumen resmi."
SAFE = ["isolasi", "gembok", "loto", "tekanan", "confined", "ruang terbatas", "energi nol", "rack-out", "hentikan", "eskalasi"]
SIGNAL_WORDS = {  # nama sinyal sensor -> kata kunci di dokumen
    "Volume Flow RateRMS": ["debit", "aliran"], "Debit": ["debit", "aliran"],
    "Pressure": ["tekanan"], "Tekanan": ["tekanan"],
    "Accelerometer1RMS": ["vibrasi"], "Accelerometer2RMS": ["vibrasi"], "Vibrasi 1": ["vibrasi"], "Vibrasi 2": ["vibrasi"],
    "Current": ["arus"], "Arus motor": ["arus"],
    "Thermocouple": ["temperatur", "suhu"], "Suhu fluida": ["temperatur", "suhu"],
    "Temperature": ["temperatur", "suhu", "bearing", "motor"], "Suhu motor": ["temperatur", "suhu", "motor"],
}
STOP = set("yang dan di ke dari untuk dengan pada atau apa bagaimana sebelum saya ini itu adalah akan dalam bila jika sesuai serta".split())


def _tok(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 2]


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if len(s.strip()) > 3]


def _cite(s, n):
    """Beri kutipan pada SETIAP kalimat agar guardrail dapat memeriksa tiap klaim."""
    parts = [p.strip().rstrip(" ;.") for p in re.split(r"(?<=[.])\s+", s.strip()) if p.strip()]
    return " ".join(f"{p[0].upper() + p[1:]} [S{n}]." for p in parts)


K3_WORDS = ["isolasi", "gembok", "loto", "confined", "ruang terbatas", "energi nol", "rack-out", "hentikan", "eskalasi", "izin kerja"]


def _section_lines(group):
    out = []
    steps = [(n, h) for n, h in group if h["bagian"].lower().startswith("langkah")]
    if steps:
        out.append(f"Langkah sesuai {steps[0][1]['doc_id']} Rev.{steps[0][1]['revisi']}:")
        out += [f"{k}. {h['bagian'].split('.', 1)[-1].strip()}: " + _cite(h["text"], n) for k, (n, h) in enumerate(steps, 1)]
    for n, h in group:
        if not h["bagian"].lower().startswith("langkah") and h["bagian"].lower() != "tujuan":
            out.append(f"{h['bagian']}:")
            out += [f"- {_cite(x, n)}" for x in re.split(r";\s*", h["text"]) if x.strip()]
    return out


def extractive_answer(question, hits, sensor=None, cot=False):
    q = set(_tok(question))
    cands = []  # (skor, -nomor, nomor, kalimat, chunk)
    for n, h in enumerate(hits, 1):
        for s in _sentences(h["text"]):
            cands.append((len(q & set(_tok(s))), -n, n, s, h))
    if not cands or max(c[0] for c in cands) <= 0:
        return ABSTAIN_MSG + " Silakan eskalasi ke engineer."
    best = sorted(cands, key=lambda c: (c[0], c[1]), reverse=True)
    lines = []
    if not cot:
        lines.append("Ringkasan: " + _cite(best[0][3], best[0][2]))
        # dokumen utama = dokumen peringkat 1; dokumen peringkat 2 ikut bila berbeda (mis. SOP yang diperluas)
        docs = list(dict.fromkeys(h["doc_id"] for h in hits))
        order = docs[:1]
        if len(docs) > 1:  # dokumen ke-2 ikut hanya bila SOP berlangkah atau cukup relevan (>= 2 kata sama)
            d2 = docs[1]
            is_steps = any(h["doc_id"] == d2 and h["bagian"].lower().startswith("langkah") for h in hits)
            if is_steps or max((c[0] for c in cands if c[4]["doc_id"] == d2), default=0) >= 2:
                order.append(d2)
        main = [(n, h) for n, h in enumerate(hits, 1) if h["doc_id"] in order]
        for d in order:
            lines += _section_lines([(n, h) for n, h in main if h["doc_id"] == d])
        extra = [c for c in best if c[4]["doc_id"] not in order and c[0] >= 2][:3]
        if extra:
            lines.append("Informasi terkait:")
            lines += [f"- {_cite(c[3], c[2])}" for c in extra]
    else:
        lines.append("Diagnosis bertahap (disusun dari dokumen; peringkat hipotesis berdasarkan kecocokan kata dengan sinyal kontributor):")
        sig_list = (sensor or {}).get("sinyal_kontributor") or (sensor or {}).get("sinyal_kontributor_VAE") or []
        if sensor:
            sig = ", ".join(f"{s} {v}%" for s, v in sig_list)
            lines.append(f"1. Gejala: detektor {sensor.get('detektor', '-')} melewati ambang ({sensor.get('skor_per_ambang', '-')} kali ambang); sinyal kontributor: {sig} [ALARM].")
            keys = [w for s, _ in sig_list for w in SIGNAL_WORDS.get(s, [])]
        else:
            lines.append("1. Gejala: " + question.strip().rstrip("?") + " [ALARM].")
            keys = list(q)
        lines.append("2. Bukti:")
        lines += [f"   - {_cite(c[3], c[2])}" for c in [c for c in best if c[0] > 0][:3]]
        hyp = set()
        for c in cands:
            for part in re.split(r"(?<=[.])\s+", c[3]):
                if re.search(r"menandakan|penyebab|akar masalah|akibat", part, re.I):
                    hyp.add((sum(part.lower().count(k) for k in keys), c[2], part))
        hyp = sorted(hyp, key=lambda x: (-x[0], x[1], x[2]))[:3]
        lines.append("3. Hipotesis berperingkat:")
        lines += [f"   ({chr(97 + i)}) {_cite(p, n)}" for i, (s, n, p) in enumerate(hyp)] or ["   " + ABSTAIN_MSG]
        chk = [c for c in cands if re.search(r"periksa|konfirmasi|ukur|inspeksi", c[3], re.I)]
        lines.append("4. Pemeriksaan untuk membuktikan/menyangkal:")
        lines += [f"   - {_cite(c[3], c[2])}" for c in chk[:5]] or ["   - " + ABSTAIN_MSG]
        k3 = [c for c in cands if any(w in c[3].lower() for w in K3_WORDS)][:2]
        lines.append("5. Peringatan K3:")
        lines += [f"   - {_cite(c[3], c[2])}" for c in k3] or ["   - Tidak ada peringatan K3 di bukti; ikuti izin kerja dan SOP isolasi yang berlaku [ALARM]."]
    lines.append("Sumber: " + "; ".join(f"[S{n}] {h['doc_id']} Rev.{h['revisi']} ({h['bagian']})" for n, h in enumerate(hits, 1)))
    return "\n".join(lines)


def ollama_answer(prompt, model=None, url="http://localhost:11434/api/generate", timeout=120):
    """LLM lokal (tanpa API key). Mengembalikan None bila Ollama tidak tersedia."""
    model = model or os.getenv("RELIA_OLLAMA_MODEL", "qwen2.5:3b")
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}).encode()
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["response"]
    except Exception:
        return None


def generate(question, hits, prompt, sensor=None, cot=False, mode="ekstraktif"):
    """mode: 'ekstraktif' (bawaan, offline) atau 'ollama' (LLM lokal, fallback ke ekstraktif)."""
    if mode == "ollama":
        ans = ollama_answer(prompt)
        if ans:
            return ans, "ollama"
    return extractive_answer(question, hits, sensor, cot), "ekstraktif"
