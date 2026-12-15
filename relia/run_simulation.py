"""Menjalankan evaluasi retrieval RELIA dan menyiapkan prompt tiga skenario.
Jalankan:  python run_simulation.py   (dari folder relia/)
"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relia_rag as rr

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = [  # (pertanyaan, peran, dokumen emas, jenis)
    ("Apa langkah isolasi hidraulik sebelum masuk VRM?", "teknisi", ["SOP-PML-001"], "langsung"),
    ("Siapa yang harus memasang gembok saat LOTO raw mill?", "teknisi", ["SOP-PML-001"], "langsung"),
    ("Apa penyebab umum vibrasi tinggi pada vertical mill?", "teknisi", ["MAN-OEM-VRM-07"], "langsung"),
    ("Apa akar masalah trip vibrasi VRM akibat water spray?", "teknisi", ["RCA-2025-014"], "langsung"),
    ("Apa tindakan bila muncul hot spot pada shell kiln?", "teknisi", ["GDL-KLN-02"], "langsung"),
    ("Spare part apa yang sering dipakai saat PMC cement mill?", "planner", ["CHK-PMC-CM-01"], "langsung"),
    ("Tekanan pompa turun dan vibrasi naik, apa kemungkinan penyebabnya?", "teknisi", ["SOP-PML-014"], "langsung"),
    ("Bolehkah mengubah setting peralatan di luar rentang pabrikan?", "teknisi", ["KEB-K3-005"], "langsung"),
    ("VRM trip vibrasi, apa penyebabnya dan bagaimana LOTO sebelum memeriksa nozzle?", "teknisi",
     ["MAN-OEM-VRM-07", "SOP-PML-001", "RCA-2025-014"], "multi-passage"),
    ("Apa akar masalah hot spot kiln sebelumnya dan apa tindakannya?", "engineer",
     ["RCA-2024-009", "GDL-KLN-02"], "multi-passage"),
    ("Berapa harga semen curah per ton bulan ini?", "teknisi", [], "tanpa bukti"),
    ("Bagaimana cara mengganti kampas rem truk loader?", "teknisi", [], "tanpa bukti"),
]


def evaluate(idx, min_rel):
    rows = []
    for q, role, gold, kind in TEST:
        hits, rel = idx.search(q, role, k=4)
        ids = [h["doc_id"] for h in hits]
        abstain = rel < min_rel
        rows.append(dict(pertanyaan=q, jenis=kind, peran=role, relevansi=round(rel, 3), abstain=abstain,
                         top4=", ".join(dict.fromkeys(ids)),
                         recall_at4=(len(set(gold) & set(ids)) / len(gold)) if gold else None,
                         hit_at1=(ids[0] in gold) if gold and ids else None,
                         dok_kedaluwarsa=any(h["status"] != "berlaku" for h in hits),
                         abstain_benar=(abstain == (not gold))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.environ.setdefault("RELIA_MODE", "ekstraktif")   # tanpa API/LLM eksternal
    idx = rr.Index(os.path.join(HERE, "kb"))
    print(len(idx.chunks), "chunk dari", len({c['doc_id'] + c['revisi'] for c in idx.chunks}), "dokumen/revisi")
    E = evaluate(idx, min_rel=0.12)
    E.to_csv(os.path.join(HERE, "hasil", "eval_retrieval.csv"), index=False)
    print(E[["jenis", "relevansi", "abstain", "recall_at4", "hit_at1", "abstain_benar", "top4"]].to_string())
    print("Recall@4 rata-rata:", round(E["recall_at4"].dropna().mean(), 3),
          "| benar di #1:", int(E["hit_at1"].dropna().sum()), "/", int(E["hit_at1"].notna().sum()),
          "| abstain tepat:", int(E["abstain_benar"].sum()), "/", len(E))
    ok = 0
    for q, role, gold, kind in TEST:                     # generation lokal + guardrail
        r = rr.ask(idx, q, role=role, log=os.devnull)
        ok += rr.validate_answer(r["jawaban"], r["bukti"])["lulus"] if r["bukti"] else True
    print(f"Guardrail lulus: {ok}/{len(TEST)} jawaban (generator: {os.environ['RELIA_MODE']})")
    bad = rr.validate_answer("Isolasi cukup dengan satu gembok kelompok.\nMasuk mill [S12].", [None] * 4)
    print("Jawaban cacat buatan ditolak guardrail:", not bad["lulus"])
