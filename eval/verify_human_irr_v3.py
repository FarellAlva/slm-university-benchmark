"""
eval/verify_human_irr_v3.py
===========================
Standalone, zero-dependency-on-private-Excel verifier that recomputes all
3-rater blind human reliability metrics, bimodal subset ICC decomposition,
and internal-vs-external affiliation-bias tests (paired t, Wilcoxon, and
one-way ANOVA model-interaction check) directly from the public anonymized CSV:

  results/revision_v3/human_3raters_90_anonymized.csv
"""

import csv
from pathlib import Path
import numpy as np
from scipy.stats import f_oneway, pearsonr, spearmanr, ttest_rel, wilcoxon

EVAL_DIR = Path(__file__).resolve().parent
V3_DIR = (
    (EVAL_DIR / "results" / "revision_v3")
    if (EVAL_DIR / "results" / "revision_v3").exists()
    else (EVAL_DIR.parent / "results" / "revision_v3")
)
CSV_PATH = V3_DIR / "human_3raters_90_anonymized.csv"


def compute_icc_2_1_and_2_k(matrix: np.ndarray):
    n, k = matrix.shape
    grand = matrix.mean()
    row_means = matrix.mean(axis=1)
    col_means = matrix.mean(axis=0)
    ss_row = k * np.sum((row_means - grand) ** 2)
    ss_col = n * np.sum((col_means - grand) ** 2)
    ss_tot = np.sum((matrix - grand) ** 2)
    ss_err = ss_tot - ss_row - ss_col
    msr = ss_row / (n - 1)
    msc = ss_col / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    icc_2_1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc_2_k = (msr - mse) / (msr + (msc - mse) / n)
    return float(icc_2_1), float(icc_2_k)


def krippendorff_alpha_interval(matrix: np.ndarray) -> float:
    n, k = matrix.shape
    do_num = 0.0
    for i in range(n):
        row = matrix[i]
        for a in range(k):
            for b in range(a + 1, k):
                do_num += (row[a] - row[b]) ** 2
    do = do_num / (n * k * (k - 1) / 2.0)
    vals = matrix.flatten()
    m = len(vals)
    de = (2.0 * m / (m - 1.0)) * float(np.var(vals))
    return float(1.0 - do / de) if de > 0 else 1.0


def main():
    rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8", newline="")))
    assert len(rows) == 90, f"Expected 90 rows, got {len(rows)}"

    mat = np.array(
        [
            [
                float(r["rater1_internal_score"]),
                float(r["rater2_ext_binus_score"]),
                float(r["rater3_ext_gunadarma_score"]),
            ]
            for r in rows
        ],
        dtype=float,
    )
    means = mat.mean(axis=1)
    spreads = mat.max(axis=1) - mat.min(axis=1)

    icc1, icck = compute_icc_2_1_and_2_k(mat)
    alpha = krippendorff_alpha_interval(mat)

    mid_mask = (means >= 20.0) & (means <= 90.0)
    ext_mask = ~mid_mask
    mid_icc1, mid_icck = compute_icc_2_1_and_2_k(mat[mid_mask])
    ext_icc1, ext_icck = compute_icc_2_1_and_2_k(mat[ext_mask])

    ext_only_icc1, ext_only_icc2 = compute_icc_2_1_and_2_k(mat[:, 1:3])
    r_ext = pearsonr(mat[:, 1], mat[:, 2])[0]
    rho_ext = spearmanr(mat[:, 1], mat[:, 2])[0]
    mae_ext = float(np.mean(np.abs(mat[:, 1] - mat[:, 2])))

    r1 = mat[:, 0]
    ext_mean = mat[:, 1:3].mean(axis=1)
    diff = r1 - ext_mean
    t_stat, p_t = ttest_rel(r1, ext_mean)
    _, p_w = wilcoxon(r1, ext_mean)

    by_model = {}
    for m in ["gemma2:2b", "qwen3:1.7b", "llama3.2:1b"]:
        idx = [i for i, r in enumerate(rows) if r["model"] == m]
        by_model[m] = diff[idx]
    f_stat, p_anova = f_oneway(
        by_model["gemma2:2b"], by_model["qwen3:1.7b"], by_model["llama3.2:1b"]
    )

    print(f"=== Standalone 3-Rater Human IRR Verification ({CSV_PATH.name}, N={len(rows)}) ===")
    print(f"Overall (N=90):         ICC(2,1)={icc1:.4f} | ICC(2,k)={icck:.4f} | Krippendorff alpha={alpha:.4f} | mean spread={spreads.mean():.2f} ({int((spreads > 10).sum())}/90 >10)")
    print(f"Mid-Range 20-90 (n={int(mid_mask.sum())}): ICC(2,1)={mid_icc1:.4f} | ICC(2,k)={mid_icck:.4f} | mean spread={spreads[mid_mask].mean():.2f}")
    print(f"Extreme <20/>90 (n={int(ext_mask.sum())}): ICC(2,1)={ext_icc1:.4f} | ICC(2,k)={ext_icck:.4f} | mean spread={spreads[ext_mask].mean():.2f}")
    print(f"External Only (R2,R3):  ICC(2,1)={ext_only_icc1:.4f} | ICC(2,2)={ext_only_icc2:.4f} | r={r_ext:.4f} | rho={rho_ext:.4f} | MAE={mae_ext:.2f}")
    print(f"Affiliation Check:      Internal={r1.mean():.2f} vs External={ext_mean.mean():.2f} | diff={diff.mean():+.2f} | t={t_stat:.3f} (p={p_t:.2e}) | Wilcoxon p={p_w:.2e}")
    print(f"Model Interaction ANOVA: gemma={by_model['gemma2:2b'].mean():+.2f} | qwen={by_model['qwen3:1.7b'].mean():+.2f} | llama={by_model['llama3.2:1b'].mean():+.2f} | F={f_stat:.3f}, p={p_anova:.4f}")
    for m in ["gemma2:2b", "qwen3:1.7b", "llama3.2:1b"]:
        idx = [i for i, r in enumerate(rows) if r["model"] == m]
        print(f"  Model {m:<12s}: 3-Human Mean = {means[idx].mean():.2f}")


if __name__ == "__main__":
    main()
