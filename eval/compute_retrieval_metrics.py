"""
eval/compute_retrieval_metrics.py
=================================
Computes objective retrieval evaluation metrics (Recall@1, Recall@3, Recall@6, MRR,
and Full-Fact Coverage@6) on the frozen RAG pipeline across all 25 answerable questions
(15 Set A + 10 Set B Held-Out), plus reranker score distribution for the 5 unanswerable
refusal probes (Q24-Q28).

Saves JSON report to: results/revision_v3/retrieval_metrics.json
"""

import json
import re
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REV_DIR = (EVAL_DIR / "results" / "revision_v3") if (EVAL_DIR / "results" / "revision_v3").exists() else (EVAL_DIR.parent / "results" / "revision_v3")
CTX_PATH = REV_DIR / "contexts_30.json"
OUT_PATH = REV_DIR / "retrieval_metrics.json"

# Ground-truth evidence patterns for each answerable question (Q01-Q23, Q29-Q30).
# Each question lists 1 or more required fact regexes; a chunk is "relevant" if it matches
# at least one required fact (for MRR / Recall@k), and "full_coverage@6" checks whether ALL
# required facts are covered across the Top-6 retrieved context.
FACT_PATTERNS = {
    1: [r"Scientia Business Park", r"Menara Satu"],
    2: [r"DAFTAR LENGKAP PROGRAM STUDI|Arsitektur.*Informatika|13 program studi"],
    3: [r"PROSEDUR PENDAFTARAN|Formulir Pendaftaran"],
    4: [r"Information Technology & Business Information System", r"7\.500\.000"],
    5: [r"Student Facilities|Ruang Kelas|Perpustakaan|Lab"],
    6: [r"JALUR BEASISWA|Ujian Saringan Masuk|USM"],
    7: [r"Informatika \(kode: INF\)", r"Senin"],
    8: [r"VISI DAN MISI|berwawasan global"],
    9: [r"info@pradita\.ac\.id|021 5568 9999"],
    10: [r"Business Management|Accounting", r"6\.500\.000"],
    11: [r"Informatics|Informatika", r"Business Information System|Sistem Informasi"],
    12: [r"Conceptual Study|Action Learning", r"Enterprise University|Real Case"],
    13: [r"RINCIAN BIAYA|SKS"],  # arithmetic uses user-given numbers + general fee context
    14: [r"Theresia Herlina"],
    15: [r"Cluster Alloggio|Student Boarding House"],
    # Set B Held-Out (answerable: Q16-Q23, Q29-Q30)
    16: [r"USM|Grade B|50%", r"Information Technology & Business Information System.*25\.000\.000|25\.000\.000"],
    17: [r"Visual Communication Design", r"9\.500\.000"],
    18: [r"Hospitality & Tourism.*18\.250\.000|18\.250\.000", r"Retail Management.*14\.250\.000|14\.250\.000"],
    19: [r"Cluster Alloggio", r"1\.500\.000|2\.000\.000"],
    20: [r"Visual Communication Design", r"9\.500\.000|25\.000\.000"],
    21: [r"shuttle bus gratis", r"Alloggio"],
    22: [r"Richardus Eko Indrajit", r"Handri Santoso"],
    23: [r"Baik Sekali|031067", r"LPPM"],
    29: [r"Jurnal Inovasi Informatika|jurnal\.pradita\.ac\.id", r"Monash|MILA|MoU"],
    30: [r"Culinary Arts|Seni Kuliner", r"Hospitality & Tourism", r"38\.200\.000|54\.700\.000"],
}


def split_context_to_chunks(context_str: str) -> list:
    # contexts_30.json joins chunks with "[Sumber: ...]" or "---"
    parts = re.split(r"\n?---\n?|\n(?=\[Sumber:)", context_str)
    chunks = [p.strip() for p in parts if p.strip()]
    return chunks


def main():
    ctx_all = json.loads(CTX_PATH.read_text(encoding="utf-8"))

    per_q = []
    for qid in range(1, 31):
        rec = ctx_all[str(qid)]
        if rec["is_unanswerable"]:
            rr_scores = [c["rerank_score"] for c in rec["chunks_summary"] if c.get("rerank_score") is not None]
            per_q.append(
                {
                    "question_id": qid,
                    "split": rec["split"],
                    "is_unanswerable": True,
                    "retrieval_ms": rec["retrieval_ms"],
                    "num_chunks": rec["num_chunks_retrieved"],
                    "top1_rerank_score": rr_scores[0] if rr_scores else None,
                    "mean_rerank_score": round(sum(rr_scores) / len(rr_scores), 4) if rr_scores else None,
                }
            )
            continue

        # Extract exact ranked chunks [Dokumen #1 ...], [Dokumen #2 ...] from context string
        full_ctx = rec["context"]
        matches = re.findall(r"\[Dokumen #(\d+)[^\]]*\](.*?)(?=\[Dokumen #\d+|\Z)", full_ctx, re.S)
        doc_blocks = [(int(rk), body.strip()) for rk, body in matches]

        pats = FACT_PATTERNS[qid]
        first_hit_rank = None
        for r_idx, blk in doc_blocks:
            if any(re.search(pat, blk, re.I | re.S) for pat in pats):
                first_hit_rank = r_idx
                break

        # Check full fact coverage across retrieved document bodies (excluding header)
        docs_only_text = "\n\n".join(blk for _, blk in doc_blocks)
        matched_facts = sum(1 for pat in pats if re.search(pat, docs_only_text, re.I | re.S))
        fact_recall = matched_facts / len(pats)

        rr_scores = [c["rerank_score"] for c in rec["chunks_summary"] if c.get("rerank_score") is not None]
        per_q.append(
            {
                "question_id": qid,
                "split": rec["split"],
                "is_unanswerable": False,
                "retrieval_ms": rec["retrieval_ms"],
                "num_chunks": rec["num_chunks_retrieved"],
                "first_relevant_rank": first_hit_rank,
                "hit_at_1": 1 if first_hit_rank == 1 else 0,
                "hit_at_3": 1 if (first_hit_rank is not None and first_hit_rank <= 3) else 0,
                "hit_at_6": 1 if (first_hit_rank is not None and first_hit_rank <= 6) else 0,
                "mrr": round(1.0 / first_hit_rank, 4) if first_hit_rank else 0.0,
                "facts_matched": matched_facts,
                "facts_total": len(pats),
                "fact_recall_at_6": round(fact_recall, 4),
                "full_coverage_at_6": 1 if matched_facts == len(pats) else 0,
                "top1_rerank_score": rr_scores[0] if rr_scores else None,
            }
        )

    def summarize(subset, label):
        ans = [x for x in subset if not x["is_unanswerable"]]
        n = len(ans)
        return {
            "label": label,
            "n_answerable": n,
            "recall_at_1": round(sum(x["hit_at_1"] for x in ans) / n, 4),
            "recall_at_3": round(sum(x["hit_at_3"] for x in ans) / n, 4),
            "recall_at_6": round(sum(x["hit_at_6"] for x in ans) / n, 4),
            "mrr": round(sum(x["mrr"] for x in ans) / n, 4),
            "mean_fact_recall_at_6": round(sum(x["fact_recall_at_6"] for x in ans) / n, 4),
            "full_fact_coverage_at_6": round(sum(x["full_coverage_at_6"] for x in ans) / n, 4),
            "mean_retrieval_ms": round(sum(x["retrieval_ms"] for x in ans) / n, 2),
            "mean_top1_rerank_score": round(sum(x["top1_rerank_score"] for x in ans if x["top1_rerank_score"] is not None) / n, 4),
        }

    unans = [x for x in per_q if x["is_unanswerable"]]
    summary = {
        "overall_25_answerable": summarize(per_q, "Overall (25 Answerable)"),
        "set_a_dev_15": summarize([x for x in per_q if x["split"] == "Set_A_Dev"], "Set A Dev (15)"),
        "set_b_heldout_10": summarize([x for x in per_q if x["split"] == "Set_B_HeldOut"], "Set B Held-Out (10)"),
        "unanswerable_5": {
            "n_unanswerable": len(unans),
            "mean_retrieval_ms": round(sum(x["retrieval_ms"] for x in unans) / len(unans), 2),
            "mean_top1_rerank_score": round(sum(x["top1_rerank_score"] for x in unans) / len(unans), 4),
            "mean_all_rerank_score": round(sum(x["mean_rerank_score"] for x in unans) / len(unans), 4),
        },
        "all_30_mean_retrieval_ms": round(sum(x["retrieval_ms"] for x in per_q) / len(per_q), 2),
    }

    OUT_PATH.write_text(json.dumps({"summary": summary, "per_question": per_q}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== RETRIEVAL METRICS SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\n=== PARTIAL / MISSED RETRIEVAL QUESTIONS ===")
    for x in per_q:
        if not x["is_unanswerable"] and (x["full_coverage_at_6"] == 0 or x["hit_at_1"] == 0):
            print(f"  Q{x['question_id']:02d} [{x['split']}]: first_rank={x['first_relevant_rank']} facts={x['facts_matched']}/{x['facts_total']} rr1={x['top1_rerank_score']}")


if __name__ == "__main__":
    main()
