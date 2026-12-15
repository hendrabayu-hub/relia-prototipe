# RELIA – Reliability Intelligence Assistant (prototipe)

Prototipe akademik Take Home Test UAS *Pembelajaran Mesin dan Paradigma Generatif*
(Magister Data Sains & Kecerdasan Buatan USU). RELIA menggabungkan **RAG** (retrieval dokumen
pemeliharaan + kutipan), **prompt RCTICO/Chain-of-Thought**, **guardrail kutipan & K3**, dan
**deteksi anomali sensor** (PCA T²+Q, Isolation Forest, **VAE**).

**Tidak membutuhkan API, key, atau layanan eksternal.**

* Repositori: https://github.com/hendrabayu-hub/relia-prototipe
* Website simulator (GitHub Pages): https://hendrabayu-hub.github.io/relia-prototipe/
Generator jawaban bawaan bersifat ekstraktif dan berjalan offline; opsi LLM lokal memakai
[Ollama](https://ollama.com) di komputer sendiri (tanpa key).

> Dokumen di `relia/kb/` adalah **contoh** untuk uji, bukan dokumen resmi PT Semen Padang.
> Data sensor memakai SKAB (testbed pompa air; Katser & Kozitsin, 2020, GPL-3.0), bukan data pabrik.

## Tiga cara menjalankan

### 1. Website (tanpa instalasi)
* Buka `docs/index.html` langsung di browser, atau
* **GitHub Pages**: Settings → Pages → *Build and deployment* → Source: **GitHub Actions**.
  Workflow `pages.yml` menerbitkan `docs/` ke https://hendrabayu-hub.github.io/relia-prototipe/.

### 2. GitHub Actions / Codespaces (di server GitHub)
* Tab **Actions → Simulasi RELIA → Run workflow**: memasang paket, mengunduh SKAB, menjalankan
  benchmark anomali dan evaluasi RAG, lalu menyimpan hasil sebagai artifact `hasil-simulasi-relia`.
* **Code → Codespaces → Create codespace**: lingkungan siap pakai; jalankan
  `cd relia && streamlit run app.py` lalu buka port 8501.

### 3. Komputer sendiri
```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone --depth 1 https://github.com/waico/SKAB.git
cd relia
python benchmark_anomaly.py ../SKAB/data     # benchmark PCA / Isolation Forest / VAE / GAN (±2 menit di CPU)
python kalibrasi_alarm.py ../SKAB/data       # kalibrasi alarm palsu ke batas ISA-18.2 (±2 menit)
python run_simulation.py                     # evaluasi retrieval + generator + guardrail
streamlit run app.py                         # antarmuka di http://localhost:8501
```

### Opsi LLM lokal (Ollama, tanpa API key)
```bash
ollama pull qwen2.5:3b
OLLAMA_ORIGINS="*" ollama serve              # agar website boleh memanggil localhost
export RELIA_MODE=ollama                      # untuk versi Python
```
Bila Ollama tidak berjalan, RELIA otomatis kembali ke generator ekstraktif.

## Unggah dokumen dan data sensor sendiri
* **Website**, tab *Basis pengetahuan*: unggah `.md`, `.txt` atau `.pdf` berteks (pembaca PDF memakai
  pdf.js di `docs/vendor/`). Header metadata opsional:
  ```
  ---
  id: SOP-PML-020
  judul: SOP Penggantian Liner Cement Mill
  revisi: 1
  tanggal_efektif: 2026-01-15
  status: berlaku
  akses: teknisi
  ---
  # Langkah 1. Persiapan
  ...
  ```
  Tanpa header, nama berkas menjadi ID; tanpa heading `#`, teks dibagi per paragraf. Contoh di `contoh_unggah/`.
* **Website**, tab *Deteksi anomali*: unggah CSV sensor (pemisah `,` atau `;`). Kolom angka menjadi sinyal,
  kolom `anomaly`/`label` (0/1) opsional untuk recall dan alarm palsu. Di browser dipakai PCA T²+Q
  (hasilnya sama dengan versi Python); Isolation Forest, VAE, dan GAN ada di `app.py`.
* **Streamlit** (`app.py`): fitur yang sama, dengan pilihan detektor PCA / Isolation Forest / VAE / GAN.
* Semua berkas diproses di perangkat sendiri; tidak ada yang dikirim ke server.
  Angka evaluasi di laporan (12 soal uji, benchmark SKAB) berlaku untuk dokumen contoh.

## Struktur
| Berkas | Fungsi |
|---|---|
| `relia/relia_rag.py` | Indexing, retrieval hibrida BM25 + TF-IDF (RRF), filter status/akses/aset (peralatan), parent-document SOP, abstain, prompt, guardrail, log |
| `relia/relia_generate.py` | Generator lokal: ekstraktif (offline) atau Ollama (lokal) |
| `relia/relia_anomaly.py` | Detektor PCA T²+Q, Isolation Forest, VAE, dan GAN bergaya TadGAN (PyTorch) |
| `relia/kalibrasi_alarm.py`, `relia/alarm_config.json` | Logika alarm (ambang, EWMA, on/off-delay) dikalibrasi dengan validasi silang agar alarm palsu ≤ ±1 per 10 menit (ISA-18.2/EEMUA 191) |
| `relia/benchmark_anomaly.py` | Benchmark pada 34 berkas SKAB |
| `relia/run_simulation.py` | 12 soal uji retrieval + guardrail |
| `relia/app.py` | Antarmuka Streamlit |
| `relia/kb/` | 9 dokumen contoh dengan metadata |
| `relia/hasil/` | Keluaran simulasi |
| `docs/index.html` | Website simulator (semua logika di browser); hasil 12 soal uji bisa diunduh (JSON/CSV) |
| `docs/vendor/` | pdf.js 3.11.174 (Apache-2.0) untuk membaca PDF unggahan |
| `contoh_unggah/` | Contoh dokumen untuk dicoba diunggah |

## Mengganti dengan dokumen nyata
Simpan SOP/manual/RCA resmi di `relia/kb/` sebagai Markdown dengan header metadata
(`id, judul, revisi, tanggal_efektif, status, area, peralatan, akses`) dan perbarui daftar `TEST`
di `run_simulation.py` dengan kunci jawaban yang disahkan engineer.
