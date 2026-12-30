"""Reproduce archived initial-submission (15-question, 135-cell) tables, paired statistical tests,
and inter-rater correlations from results/initial_submission_15q/.
"""

import csv
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = (
    (ROOT / "results" / "initial_submission_15q")
    if (ROOT / "results" / "initial_submission_15q").exists()
    else (ROOT / "results")
)
MODELS = ["gemma2:2b", "qwen3:1.7b", "llama3.2:1b"]


def load_merged():
    outputs = {}
    with (RESULTS_DIR / "model_outputs_135.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["model"], int(row["question_id"]), int(row["run_idx"]))
            outputs[key] = row

    rows = []
    with (RESULTS_DIR / "evaluation_scores_135.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["model"], int(row["question_id"]), int(row["run_idx"]))
            out = outputs[key]
            rows.append(
                {
                    "model": row["model"],
                    "qid": int(row["question_id"]),
                    "run": int(row["run_idx"]),
                    "semsim": float(row["semantic_similarity"]),
                    "human": float(row["human_score"]),
                    "h_fa": float(row["human_factual_accuracy"]),
                    "sonnet": float(row["sonnet_score"]),
                    "neon": float(row["neon_score"]),
                    "latency": float(out["latency_s"]),
                    "tps": float(out["throughput_tps"]),
                    "tokens": float(out["completion_tokens"]),
                }
            )
    return rows


def q_means(rows, model, key):
    return [
        statistics.mean(r[key] for r in rows if r["model"] == model and r["qid"] == q)
        for q in range(1, 16)
    ]


def main():
    rows = load_merged()
    assert len(rows) == 135, f"Expected 135 rows, got {len(rows)}"

    print("=" * 80)
    print("TABLE 5: OVERALL PERFORMANCE (N = 15 run-averaged questions; 45 cells/model)")
    print("=" * 80)
    for m in MODELS:
        sub = [r for r in rows if r["model"] == m]
        ss = q_means(rows, m, "semsim")
        ne = q_means(rows, m, "neon")
        so = q_means(rows, m, "sonnet")
        hu = q_means(rows, m, "human")
        la = q_means(rows, m, "latency")
        tp = q_means(rows, m, "tps")
        tk = q_means(rows, m, "tokens")
        within_sds = [
            statistics.stdev([r["human"] for r in sub if r["qid"] == q])
            for q in range(1, 16)
        ]
        rms_sd = math.sqrt(sum(s * s for s in within_sds) / len(within_sds))
        print(
            f"{m:12s} | SemSim={statistics.mean(ss):.4f}±{statistics.stdev(ss):.4f} "
            f"| Neon={statistics.mean(ne):.2f}±{statistics.stdev(ne):.2f} "
            f"| Sonnet={statistics.mean(so):.2f}±{statistics.stdev(so):.2f} "
            f"| Human={statistics.mean(hu):.2f}±{statistics.stdev(hu):.2f} "
            f"| Lat={statistics.mean(la):.2f}s | TPS={statistics.mean(tp):.2f} "
            f"| Tok={statistics.mean(tk):.1f} | WithinQ_RMS_SD={rms_sd:.1f}"
        )

    print("\n" + "=" * 80)
    print("TABLE 6: PAIRED COMPARISONS (df = 14, two-sided paired t-test & Wilcoxon)")
    print("=" * 80)
    pairs = [
        ("gemma2:2b", "qwen3:1.7b", "gemma2 - qwen3"),
        ("gemma2:2b", "llama3.2:1b", "gemma2 - llama3.2"),
        ("qwen3:1.7b", "llama3.2:1b", "qwen3 - llama3.2"),
    ]
    for mkey, label in [
        ("semsim", "Semantic sim."),
        ("neon", "Gemini judge"),
        ("sonnet", "Claude judge"),
        ("human", "Human review"),
        ("latency", "Latency (s)"),
        ("tps", "Throughput"),
        ("tokens", "Tokens"),
    ]:
        print(f"\n[{label}]")
        for m1, m2, plabel in pairs:
            a = np.array(q_means(rows, m1, mkey))
            b = np.array(q_means(rows, m2, mkey))
            diff = a - b
            _, t_p = stats.ttest_rel(a, b)
            _, w_p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            dz = float(np.mean(diff) / np.std(diff, ddof=1))
            d_str = f"{np.mean(diff):+.4f}" if mkey == "semsim" else f"{np.mean(diff):+.2f}"
            print(f"  {plabel:18s}: delta={d_str:>8s} | t_p={t_p:.4g} | w_p={w_p:.4g} | d_z={dz:+.2f}")

    print("\n" + "=" * 80)
    print("INTER-RATER CORRELATIONS & SEMSIM AUDIT")
    print("=" * 80)
    for label, x, y in [
        ("Human vs Neon   (N=135)", [r["human"] for r in rows], [r["neon"] for r in rows]),
        ("Human vs Sonnet (N=135)", [r["human"] for r in rows], [r["sonnet"] for r in rows]),
        ("Neon vs Sonnet  (N=135)", [r["neon"] for r in rows], [r["sonnet"] for r in rows]),
        ("SemSim vs Human (N=135)", [r["semsim"] for r in rows], [r["human"] for r in rows]),
        ("SemSim vs FA    (N=135)", [r["semsim"] for r in rows], [r["h_fa"] for r in rows]),
    ]:
        pr, _ = stats.pearsonr(x, y)
        sr, _ = stats.spearmanr(x, y)
        print(f"  {label}: Pearson r={pr:.4f}, Spearman rho={sr:.4f}")

    fp = [r for r in rows if r["semsim"] >= 0.88 and r["human"] <= 35.0]
    print(f"  SemSim false-positive count (SemSim >= 0.88 & Human <= 35.0): {len(fp)}/135")


if __name__ == "__main__":
    main()
