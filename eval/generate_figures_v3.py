"""
eval/generate_figures_v3.py
===========================
Generates five publication-ready 300 DPI PNG figures for the JUTI revision_v3 manuscript
(100% Pure Dedicated CUDA RTX 3050 4 GB) strictly from deterministic JSON outputs in
eval/results/revision_v3/:
  1. fig1_exp1_quality_3raters_2judges.png  - Exp 1 quality across 3 Human Raters + 2 LLM Judges + Set A vs Set B
  2. fig2_five_experiments_ablation.png     - 5-Experiment Trajectory (No-RAG -> T=0.4 -> T=0.0 -> Q4_K_M -> Larger API)
  3. fig3_category_heatmap_30q.png          - Quality & Faithfulness across all 6 question categories
  4. fig4_e2e_latency_and_determinism.png   - (a) RTX 3050 CUDA E2E Latency & Multi-User Concurrency & (b) T=0.0 3-Run Byte-Determinism
  5. fig5_proxy_validity_and_borderline.png - (a) mE5 vs Independent MPNet proxy failure & (b) Within-Question Borderline Delta Agreement
"""

import json
import sys
sys.modules["numexpr"] = None
sys.modules["bottleneck"] = None

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL_DIR = Path(__file__).resolve().parent
V3_DIR = (EVAL_DIR / "results" / "revision_v3") if (EVAL_DIR / "results" / "revision_v3").exists() else (EVAL_DIR.parent / "results" / "revision_v3")
FIG_DIR = V3_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STATS = json.loads((V3_DIR / "final_statistics_v3.json").read_text(encoding="utf-8"))
HUM = json.loads((V3_DIR / "human_3raters_90.json").read_text(encoding="utf-8"))
IND = json.loads((V3_DIR / "independent_metrics_all.json").read_text(encoding="utf-8"))
MAPPING = json.loads((V3_DIR / "judge_master_blind_mapping_v3.json").read_text(encoding="utf-8"))["rows"]
CLAUDE = {r["judge_id"]: r for r in [json.loads(l) for l in (V3_DIR / "llm_as_a_judged" / "claude" / "scores_judge_claude_full_552.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
NEON = {r["judge_id"]: r for r in [json.loads(l) for l in (V3_DIR / "llm_as_a_judged" / "neon" / "scores_judge_neon_full_552.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_GEMMA = "#2563EB"   # blue
C_QWEN = "#0D9488"    # teal
C_LLAMA = "#DC2626"   # red
C_API = "#7C3AED"     # purple


def fig1_exp1_quality():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    models = ["gemma2:2b", "qwen3:1.7b", "llama3.2:1b"]
    labels = ["gemma2:2b\n(2.6B, Q4_0)", "qwen3:1.7b\n(2.0B tot., Q4_K_M)", "llama3.2:1b\n(1.2B, Q8_0)"]
    hm = HUM["model_summary"]
    ex = STATS["all_5_experiments_summary"]

    evals = [
        ("Rater 1 (Internal)", [hm[m]["rater1_30q"] for m in models], "#1D4ED8"),
        ("Rater 2 (BINUS)", [hm[m]["rater2_30q"] for m in models], "#3B82F6"),
        ("Rater 3 (Gunadarma)", [hm[m]["rater3_30q"] for m in models], "#93C5FD"),
        ("Judge 1 (Claude)", [ex[f"Exp1_Main_T04__{m}"]["claude_mean"] for m in models], "#0F766E"),
        ("Judge 2 (Neon)", [ex[f"Exp1_Main_T04__{m}"]["neon_mean"] for m in models], "#14B8A6"),
    ]
    x = np.arange(len(models))
    w = 0.155
    for idx, (ename, vals, col) in enumerate(evals):
        pos = x + (idx - 2) * w
        bars = ax1.bar(pos, vals, width=w, label=ename, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Weighted Quality Score (0–100)")
    ax1.set_title("(a) Exp 1 Quality by Evaluator (Full 30 Questions, T = 0.4)")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, ncol=2)

    sp = STATS["split_setA_vs_setB"]
    set_a = [sp["Set_A_Dev"][m]["human_3rater"] for m in models]
    set_b = [sp["Set_B_HeldOut"][m]["human_3rater"] for m in models]
    w2 = 0.32
    b1 = ax2.bar(x - w2 / 2, set_a, width=w2, label="Set A Dev (Q01–Q15)", color="#1E40AF", edgecolor="white")
    b2 = ax2.bar(x + w2 / 2, set_b, width=w2, label="Set B Held-Out (Q16–Q30)", color="#F59E0B", edgecolor="white")
    for b, v in zip(b1, set_a):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, set_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["gemma2:2b", "qwen3:1.7b", "llama3.2:1b"])
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("3-Human Consensus Score (0–100)")
    ax2.set_title("(b) Dev Set A vs. Frozen Held-Out Set B")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_exp1_quality_3raters_2judges.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_five_experiments():
    ex = STATS["all_5_experiments_summary"]
    ab = STATS["paired_ablation_tests"]
    stages = [
        "Exp 4:\nNo-RAG\n(T = 0.0)",
        "Exp 1:\nMain RAG\n(T = 0.4)",
        "Exp 2:\nGreedy RAG\n(T = 0.0)",
        "Exp 3:\nMatched Q4_K_M\n(T = 0.0)",
        "Exp 5:\nCloud API\n(T = 0.0)",
    ]
    gemma_vals = [
        ex["Exp4_NoRAG_T00__gemma2:2b"]["dual_mean"],
        ex["Exp1_Main_T04__gemma2:2b"]["dual_mean"],
        ex["Exp2_Temp_T00__gemma2:2b"]["dual_mean"],
        ex["Exp3_Matched_Q4KM__gemma2:2b-instruct-q4_K_M"]["dual_mean"],
        np.nan,
    ]
    qwen_vals = [
        ex["Exp4_NoRAG_T00__qwen3:1.7b"]["dual_mean"],
        ex["Exp1_Main_T04__qwen3:1.7b"]["dual_mean"],
        ex["Exp2_Temp_T00__qwen3:1.7b"]["dual_mean"],
        ex["Exp2_Temp_T00__qwen3:1.7b"]["dual_mean"],  # native Q4_K_M
        np.nan,
    ]
    llama_vals = [
        ex["Exp4_NoRAG_T00__llama3.2:1b"]["dual_mean"],
        ex["Exp1_Main_T04__llama3.2:1b"]["dual_mean"],
        ex["Exp2_Temp_T00__llama3.2:1b"]["dual_mean"],
        ex["Exp3_Matched_Q4KM__llama3.2:1b-instruct-q4_K_M"]["dual_mean"],
        np.nan,
    ]
    api_val = ex["Exp5_Larger_API_T00__gemini-3.5-flash-lite"]["dual_mean"]

    pct_qwen = 100.0 * qwen_vals[3] / api_val
    pct_gemma = 100.0 * gemma_vals[3] / api_val
    rg_g = ab["rag_gain_exp2_minus_norag"]["gemma2:2b"]["diff"]
    rg_q = ab["rag_gain_exp2_minus_norag"]["qwen3:1.7b"]["diff"]

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    x = np.arange(len(stages))
    w = 0.24

    b_g = ax.bar(x[:4] - w, gemma_vals[:4], width=w, color=C_GEMMA, label="gemma2:2b (2.6B)", edgecolor="white")
    b_q = ax.bar(x[:4], qwen_vals[:4], width=w, color=C_QWEN, label="qwen3:1.7b (2.0B tot., native Q4_K_M)", edgecolor="white")
    b_l = ax.bar(x[:4] + w, llama_vals[:4], width=w, color=C_LLAMA, label="llama3.2:1b (1.2B)", edgecolor="white")
    b_a = ax.bar([x[4]], [api_val], width=0.38, color=C_API, label="gemini-3.5-flash-lite (Cloud API)", edgecolor="white")

    for bars in (b_g, b_q, b_l, b_a):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.axhline(api_val, color=C_API, linestyle=":", linewidth=1.2, alpha=0.7)
    ax.annotate(
        f"Cloud API Baseline ({api_val:.1f})\nLocal Q4_K_M retains {min(pct_qwen, pct_gemma):.1f}%–{max(pct_qwen, pct_gemma):.1f}%",
        xy=(3 - w, gemma_vals[3] + 5.2), xytext=(1.85, 100.5),
        fontsize=8.5, color="#4C1D95", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.1),
    )
    ax.annotate(
        f"RAG Gain:\n+{min(rg_g, rg_q):.1f} to +{max(rg_g, rg_q):.1f} pts",
        xy=(0.0, max(gemma_vals[0], qwen_vals[0]) + 4.0), xytext=(-0.44, 71.0),
        fontsize=8.5, color="#0F766E", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.1),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Dual LLM-Judge Mean Score (0–100)")
    ax.set_title("Ablation & Control Trajectory Across All 5 Experiments (780 Total Responses)", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_five_experiments_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_category_heatmap():
    cat = STATS["category_breakdown_30q"]
    cats = list(cat.keys())
    ylabels = [f"{c} (n={cat[c]['n_questions']})" for c in cats]

    # Panel (a): Local SLMs only — 3-Human Consensus & RAG Faithfulness (Exp 1, T = 0.4)
    cols_a = [
        "gemma2:2b\n(3-Human)", "qwen3:1.7b\n(3-Human)", "llama3.2:1b\n(3-Human)",
        "gemma2:2b\n(Faith.)", "qwen3:1.7b\n(Faith.)", "llama3.2:1b\n(Faith.)",
    ]
    mat_a = np.zeros((len(cats), len(cols_a)))
    for i, c in enumerate(cats):
        mat_a[i, 0] = cat[c]["gemma2:2b"]["human_3rater"]
        mat_a[i, 1] = cat[c]["qwen3:1.7b"]["human_3rater"]
        mat_a[i, 2] = cat[c]["llama3.2:1b"]["human_3rater"]
        mat_a[i, 3] = cat[c]["gemma2:2b"]["faithfulness_t04"]
        mat_a[i, 4] = cat[c]["qwen3:1.7b"]["faithfulness_t04"]
        mat_a[i, 5] = cat[c]["llama3.2:1b"]["faithfulness_t04"]

    # Panel (b): Apples-to-Apples Dual-Judge (T = 0.0: Exp 2 Local SLMs vs. Exp 5 Cloud API)
    cols_b = [
        "gemma2:2b\n(Dual T=0.0)", "qwen3:1.7b\n(Dual T=0.0)",
        "llama3.2:1b\n(Dual T=0.0)", "Gemini 3.5\nFlash-Lite\n(Dual T=0.0)",
    ]
    mat_b = np.zeros((len(cats), len(cols_b)))
    for i, c in enumerate(cats):
        mat_b[i, 0] = cat[c]["gemma2:2b"]["dual_judge_t00"]
        mat_b[i, 1] = cat[c]["qwen3:1.7b"]["dual_judge_t00"]
        mat_b[i, 2] = cat[c]["llama3.2:1b"]["dual_judge_t00"]
        mat_b[i, 3] = cat[c]["gemini-3.5-flash-lite"]["dual_judge_t00"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]}, sharey=True)

    im1 = ax1.imshow(mat_a, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(len(cols_a)))
    ax1.set_xticklabels(cols_a, fontsize=8.5)
    ax1.set_yticks(np.arange(len(cats)))
    ax1.set_yticklabels(ylabels, fontsize=9.2)
    ax1.grid(False)
    for i in range(len(cats)):
        for j in range(len(cols_a)):
            val = mat_a[i, j]
            txt_col = "white" if (val < 35 or val > 85) else "black"
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=9.0, fontweight="bold")
    ax1.axvline(2.5, color="white", linewidth=2.5)
    ax1.set_title("(a) Local SLMs: 3-Human Consensus & Faithfulness (Exp 1, T=0.4)", fontsize=10.5, fontweight="bold")

    im2 = ax2.imshow(mat_b, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(np.arange(len(cols_b)))
    ax2.set_xticklabels(cols_b, fontsize=8.5)
    ax2.grid(False)
    for i in range(len(cats)):
        for j in range(len(cols_b)):
            val = mat_b[i, j]
            txt_col = "white" if (val < 35 or val > 85) else "black"
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=9.0, fontweight="bold")
    ax2.axvline(2.5, color="white", linewidth=2.5)
    ax2.set_title("(b) Local SLMs vs. Cloud API: Dual-Judge Only (T=0.0, Exp 2 vs. Exp 5)", fontsize=10.5, fontweight="bold")

    fig.subplots_adjust(left=0.17, right=0.89, wspace=0.07, top=0.89, bottom=0.16)
    cbar_ax = fig.add_axes([0.91, 0.16, 0.016, 0.73])
    cbar = fig.colorbar(im2, cax=cbar_ax)
    cbar.set_label("Score (0–100)")

    fig.savefig(FIG_DIR / "fig3_category_heatmap_30q.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_latency_and_determinism():
    conc_cuda = json.loads((V3_DIR / "uji_concurrency" / "cuda_rtx3050_summary.json").read_text(encoding="utf-8"))["summary"]
    ex = STATS["all_5_experiments_summary"]
    api_e2e = ex["Exp5_Larger_API_T00__gemini-3.5-flash-lite"]["e2e_mean_s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Pure Dedicated CUDA0 RTX 3050 4 GB Matched Multi-User Concurrency (C=1, C=2, C=4) + 30Q E2E Mean in labels vs Cloud API
    models = ["qwen3:1.7b", "gemma2:2b", "llama3.2:1b"]
    mlbls = [
        f"qwen3:1.7b\n(30Q: {ex['Exp1_Main_T04__qwen3:1.7b']['e2e_mean_s']:.2f}s | {int(ex['Exp1_Main_T04__qwen3:1.7b']['vram_mib_mean']):,} MiB)",
        f"gemma2:2b\n(30Q: {ex['Exp1_Main_T04__gemma2:2b']['e2e_mean_s']:.2f}s | {int(ex['Exp1_Main_T04__gemma2:2b']['vram_mib_mean']):,} MiB)",
        f"llama3.2:1b\n(30Q: {ex['Exp1_Main_T04__llama3.2:1b']['e2e_mean_s']:.2f}s | {int(ex['Exp1_Main_T04__llama3.2:1b']['vram_mib_mean']):,} MiB)",
    ]
    c1_vals = [next(r["e2e_mean_s"] for r in conc_cuda if r["model"] == m and r["concurrency"] == 1) for m in models]
    c2_vals = [next(r["e2e_mean_s"] for r in conc_cuda if r["model"] == m and r["concurrency"] == 2) for m in models]
    c4_vals = [next(r["e2e_mean_s"] for r in conc_cuda if r["model"] == m and r["concurrency"] == 4) for m in models]

    x = np.arange(len(models))
    w = 0.25
    b1 = ax1.bar(x - w, c1_vals, width=w, color="#0D9488", edgecolor="white", label="C = 1 Single User (4Q Workload)")
    b2 = ax1.bar(x, c2_vals, width=w, color="#2563EB", edgecolor="white", label="C = 2 Concurrent Users")
    b3 = ax1.bar(x + w, c4_vals, width=w, color="#1E3A8A", edgecolor="white", label="C = 4 Concurrent Users")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax1.axhline(api_e2e, color=C_API, linestyle="--", linewidth=1.4, label=f"Cloud API: gemini-3.5-flash-lite ({api_e2e:.2f}s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls, fontsize=9)
    ax1.set_ylim(0, 6.8)
    ax1.set_ylabel("End-to-End Latency (seconds, incl. 0.25s retrieval)")
    ax1.set_title("(a) RTX 3050 4 GB CUDA Pilot Concurrency (4Q) & 30Q Means")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel B: 3-Run Exact Byte-Identical Rate at T=0.0 (Pure CUDA Local GPU vs Hosted Cloud API)
    det_labels = ["qwen3:1.7b\n(CUDA GPU)", "llama3.2:1b\n(CUDA GPU)", "gemma2:2b\n(CUDA GPU)", "gemini-3.5-\nflash-lite (API)"]
    det_pcts = [
        ex["Exp2_Temp_T00__qwen3:1.7b"]["byte_determinism_pct"],
        ex["Exp2_Temp_T00__llama3.2:1b"]["byte_determinism_pct"],
        ex["Exp2_Temp_T00__gemma2:2b"]["byte_determinism_pct"],
        ex["Exp5_Larger_API_T00__gemini-3.5-flash-lite"]["byte_determinism_pct"],
    ]
    det_cols = [C_QWEN, C_LLAMA, C_GEMMA, C_API]
    x2 = np.arange(len(det_labels))
    bars2 = ax2.bar(x2, det_pcts, width=0.55, color=det_cols, edgecolor="white")
    for b, p in zip(bars2, det_pcts):
        ax2.text(b.get_x() + b.get_width() / 2, p + 1.5, f"{p:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(det_labels, fontsize=8.8)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("3-Run Exact Byte-Identical Rate (%)")
    ax2.set_title("(b) T = 0.0 Determinism: Local CUDA vs. Hosted API")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_e2e_latency_and_determinism.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_proxy_and_borderline():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    ind_e1 = {(r["model"], int(r["question_id"]), int(r["run_idx"])): r for r in IND["records"] if r["experiment"] == "Exp1_Main_T04"}
    hum_recs = HUM["records"]
    h90 = np.array([r["human_3rater_mean"] for r in hum_recs])
    me5_90 = np.array([ind_e1[(r["model"], int(r["question_id"]), int(r["run"]))]["sim_me5"] for r in hum_recs])
    mp_90 = np.array([ind_e1[(r["model"], int(r["question_id"]), int(r["run"]))]["sim_mpnet"] for r in hum_recs])

    ax1.scatter(h90, me5_90, alpha=0.72, s=30, color="#1D4ED8", label=f"mE5-base (retriever): r = {STATS['embedding_proxy_audit']['on_90_run1_vs_3human']['me5_pearson_r']:+.3f}")
    ax1.scatter(h90, mp_90, alpha=0.72, s=30, color="#DC2626", marker="^", label=f"MPNet (independent): r = {STATS['embedding_proxy_audit']['on_90_run1_vs_3human']['mpnet_pearson_r']:+.3f}")
    ax1.axvspan(0, 35, color="#FEE2E2", alpha=0.45, label="Low-Quality Zone (Human <= 35)")
    ax1.set_xlim(0, 105)
    ax1.set_ylim(0.15, 1.03)
    ax1.set_xlabel("3-Human Consensus Score (0–100)")
    ax1.set_ylabel("Cosine Semantic Similarity")
    ax1.set_title("(a) Embedding Proxy Audit: mE5 vs. Independent MPNet")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    exp1_r1_map = {(m["model"], int(m["question_id"]), int(m["run_idx"])): m["judge_id"] for m in MAPPING if m["experiment"] == "Exp1_Main_T04" and int(m["run_idx"]) == 1}
    hum_by_mq = {(r["model"], int(r["question_id"])): r["human_3rater_mean"] for r in hum_recs}
    dual_by_mq = {}
    for (m, q, _), jid in exp1_r1_map.items():
        cs = round(0.4 * CLAUDE[jid]["factual_accuracy"] + 0.3 * CLAUDE[jid]["completeness"] + 0.2 * CLAUDE[jid]["relevance"] + 0.1 * CLAUDE[jid]["clarity"], 1)
        ns = round(0.4 * NEON[jid]["factual_accuracy"] + 0.3 * NEON[jid]["completeness"] + 0.2 * NEON[jid]["relevance"] + 0.1 * NEON[jid]["clarity"], 1)
        dual_by_mq[(m, q)] = (cs + ns) / 2.0

    dh_qg, dd_qg, dh_other, dd_other = [], [], [], []
    for q in range(1, 31):
        dh_qg.append(hum_by_mq[("qwen3:1.7b", q)] - hum_by_mq[("gemma2:2b", q)])
        dd_qg.append(dual_by_mq[("qwen3:1.7b", q)] - dual_by_mq[("gemma2:2b", q)])
        for m1, m2 in [("qwen3:1.7b", "llama3.2:1b"), ("gemma2:2b", "llama3.2:1b")]:
            dh_other.append(hum_by_mq[(m1, q)] - hum_by_mq[(m2, q)])
            dd_other.append(dual_by_mq[(m1, q)] - dual_by_mq[(m2, q)])

    ax2.scatter(dh_other, dd_other, alpha=0.65, s=32, color="#64748B", label="Pairs vs. llama3.2:1b (n=60)")
    ax2.scatter(
        dh_qg, dd_qg, alpha=0.90, s=46, color="#0D9488", edgecolor="black", linewidth=0.5,
        label=f"Close pair qwen3 vs. gemma2 (n=30, r={STATS['borderline_within_q_agreement']['qwen3_vs_gemma2_30q']['dual']['pearson_r']:.3f})",
    )
    ax2.plot([-95, 100], [-95, 100], "k--", lw=1.0, alpha=0.6, label="Ideal Agreement (y = x)")
    ax2.axhline(0, color="gray", lw=0.6)
    ax2.axvline(0, color="gray", lw=0.6)
    ax2.set_xlim(-95, 105)
    ax2.set_ylim(-95, 105)
    ax2.set_xlabel("Within-Question Score Difference: 3-Human Consensus (Δ)")
    ax2.set_ylabel("Within-Question Score Difference: Dual LLM Judge (Δ)")
    ax2.set_title(f"(b) Within-Question Agreement (All 90 Pairs: r = {STATS['borderline_within_q_agreement']['all_90_within_q_pairs']['dual']['pearson_r']:.3f})")
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_proxy_validity_and_borderline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_exp1_quality()
    fig2_five_experiments()
    fig3_category_heatmap()
    fig4_latency_and_determinism()
    fig5_proxy_and_borderline()
    print("Generated all 5 300-DPI figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
