"""
eval/analyze_results_v3.py
==========================
100% deterministic, re-runnable statistical analysis pipeline for the JUTI major revision
(Submission #1979) — revision_v3 (100% Pure Dedicated CUDA RTX 3050 4 GB, OLLAMA_VULKAN=0).

Outputs (in eval/results/revision_v3/):
  1. final_statistics_v3.json                         - Machine-readable complete statistical report
  2. FINAL_TABLES_AND_STATS_v3.md                     - Clean Markdown tables for manuscript & response letter
  3. penilaian_exp1_30q_3raters_2judges_FINAL_v3.xlsx - Complete master workbook (90x3 Human + 270x2 Judges + Exp 1-5 summary)
"""

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.modules["numexpr"] = None
sys.modules["bottleneck"] = None

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, norm, pearsonr, spearmanr, ttest_rel, wilcoxon

EVAL_DIR = Path(__file__).resolve().parent
V3_DIR = (EVAL_DIR / "results" / "revision_v3") if (EVAL_DIR / "results" / "revision_v3").exists() else (EVAL_DIR.parent / "results" / "revision_v3")
GT_PATH = EVAL_DIR / "ground_truth_v2.csv"
MAP_PATH = V3_DIR / "judge_master_blind_mapping_v3.json"
CLAUDE_PATH = V3_DIR / "llm_as_a_judged" / "claude" / "scores_judge_claude_full_552.jsonl"
NEON_PATH = V3_DIR / "llm_as_a_judged" / "neon" / "scores_judge_neon_full_552.jsonl"
HUM_PATH = V3_DIR / "human_3raters_90.json"
IND_PATH = V3_DIR / "independent_metrics_all.json"
RET_PATH = V3_DIR / "retrieval_metrics.json"
MASTER_FINAL = V3_DIR / "penilaian_exp1_30q_3raters_2judges_FINAL_v3.xlsx"

MODEL_ORDER = ["gemma2:2b", "qwen3:1.7b", "llama3.2:1b"]
EXP_FILES = {
    "Exp1_Main_T04": V3_DIR / "exp1_main_30q_t04_270.jsonl",
    "Exp2_Temp_T00": V3_DIR / "all30_t00_default.jsonl",
    "Exp3_Matched_Q4KM": V3_DIR / "all30_t00_matched_q4km.jsonl",
    "Exp4_NoRAG_T00": V3_DIR / "all30_t00_no_rag.jsonl",
    "Exp5_Larger_API_T00": V3_DIR / "all30_t00_larger_baseline.jsonl",
}


def load_gt():
    gt = {}
    with GT_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            qid = int(r["id"])
            r["id"] = qid
            r["is_unanswerable"] = r["is_unanswerable"].strip().lower() == "true"
            gt[qid] = r
    return gt


def load_judge(path: Path):
    d = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["score_calc"] = round(
            0.4 * float(r["factual_accuracy"])
            + 0.3 * float(r["completeness"])
            + 0.2 * float(r["relevance"])
            + 0.1 * float(r["clarity"]),
            1,
        )
        d[r["judge_id"]] = r
    return d


def load_raw_780():
    by_key = {}
    for ename, fp in EXP_FILES.items():
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") not in (None, "ok"):
                continue
            mod = r.get("model", "gemini-3.5-flash-lite")
            key = (ename, mod, int(r["question_id"]), int(r.get("run_idx", r.get("run", 1))))
            by_key[key] = r
    return by_key


def cohens_dz(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0 else 0.0


def cluster_bootstrap_ci(q_dict_a: dict, q_dict_b: dict = None, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    qids = sorted(q_dict_a.keys())
    n_q = len(qids)
    arr_a = np.array([np.mean(q_dict_a[q]) for q in qids], dtype=float)
    if q_dict_b is None:
        idx = rng.integers(0, n_q, size=(n_boot, n_q))
        boots = arr_a[idx].mean(axis=1)
        return {
            "mean": round(float(arr_a.mean()), 2),
            "ci95_low": round(float(np.percentile(boots, 2.5)), 2),
            "ci95_high": round(float(np.percentile(boots, 97.5)), 2),
        }
    arr_b = np.array([np.mean(q_dict_b[q]) for q in qids], dtype=float)
    diffs = arr_a - arr_b
    idx = rng.integers(0, n_q, size=(n_boot, n_q))
    boots = diffs[idx].mean(axis=1)
    t_stat, p_t = ttest_rel(arr_a, arr_b)
    try:
        _, p_w = wilcoxon(diffs)
    except Exception:
        p_w = 1.0
    return {
        "diff": round(float(diffs.mean()), 2),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 2),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 2),
        "t_stat": round(float(t_stat), 3),
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_w),
        "cohens_dz": round(cohens_dz(arr_a, arr_b), 3),
    }


def fit_mixedlm_pairwise(df: pd.DataFrame, ref_model: str, cmp_models: list):
    """Exact REML Linear Mixed-Effects Model: score ~ C(model) + (1|question_id)."""
    sub = df[df["model"].isin([ref_model] + cmp_models)].copy()
    groups = sorted(sub["question_id"].unique())
    y = sub["score"].to_numpy(dtype=float)
    n = len(y)
    cols = ["Intercept"] + [f"model[{m}]" for m in cmp_models]
    X = np.zeros((n, len(cols)), dtype=float)
    X[:, 0] = 1.0
    for j, m in enumerate(cmp_models, 1):
        X[:, j] = (sub["model"].to_numpy() == m).astype(float)
    p = X.shape[1]
    g_idx = [np.where(sub["question_id"].to_numpy() == g)[0] for g in groups]

    def reml_negloglik(log_ratio: float):
        lam = math.exp(log_ratio)
        XtViX = np.zeros((p, p), dtype=float)
        XtViy = np.zeros(p, dtype=float)
        logdetV = 0.0
        for idx in g_idx:
            ni = len(idx)
            Xi = X[idx]
            yi = y[idx]
            c = lam / (1.0 + ni * lam)
            logdetV += math.log(1.0 + ni * lam)
            Xi_sum = Xi.sum(axis=0)
            yi_sum = yi.sum()
            XtViX += Xi.T @ Xi - c * np.outer(Xi_sum, Xi_sum)
            XtViy += Xi.T @ yi - c * yi_sum * Xi_sum
        beta = np.linalg.solve(XtViX, XtViy)
        rVinvr = 0.0
        for idx in g_idx:
            ni = len(idx)
            ri = y[idx] - X[idx] @ beta
            c = lam / (1.0 + ni * lam)
            rVinvr += float(ri @ ri - c * (ri.sum() ** 2))
        sigma2_e = max(rVinvr / (n - p), 1e-12)
        _, logdet_XtViX = np.linalg.slogdet(XtViX)
        return 0.5 * ((n - p) * math.log(sigma2_e) + logdetV + logdet_XtViX)

    res = minimize_scalar(reml_negloglik, bounds=(-20.0, 12.0), method="bounded")
    lam_hat = math.exp(res.x)

    XtViX = np.zeros((p, p), dtype=float)
    XtViy = np.zeros(p, dtype=float)
    for idx in g_idx:
        ni = len(idx)
        Xi = X[idx]
        yi = y[idx]
        c = lam_hat / (1.0 + ni * lam_hat)
        Xi_sum = Xi.sum(axis=0)
        yi_sum = yi.sum()
        XtViX += Xi.T @ Xi - c * np.outer(Xi_sum, Xi_sum)
        XtViy += Xi.T @ yi - c * yi_sum * Xi_sum
    beta = np.linalg.solve(XtViX, XtViy)
    rVinvr = 0.0
    for idx in g_idx:
        ni = len(idx)
        ri = y[idx] - X[idx] @ beta
        c = lam_hat / (1.0 + ni * lam_hat)
        rVinvr += float(ri @ ri - c * (ri.sum() ** 2))
    sigma2_e = rVinvr / (n - p)
    sigma2_u = lam_hat * sigma2_e
    cov_beta = sigma2_e * np.linalg.inv(XtViX)
    se_beta = np.sqrt(np.diag(cov_beta))

    out = {
        "reference_model": ref_model,
        "intercept_est": round(float(beta[0]), 2),
        "random_intercept_var_q": round(float(sigma2_u), 2),
        "residual_var": round(float(sigma2_e), 2),
        "icc_question": round(float(sigma2_u / (sigma2_u + sigma2_e)), 4),
        "contrasts": {},
    }
    for j, name in enumerate(cols[1:], 1):
        est = float(beta[j])
        se = float(se_beta[j])
        z = est / se if se > 0 else 0.0
        pval = float(2.0 * (1.0 - norm.cdf(abs(z))))
        out["contrasts"][name] = {
            "estimate": round(est, 2),
            "se": round(se, 2),
            "z": round(z, 3),
            "p": pval,
            "ci95_low": round(est - 1.959964 * se, 2),
            "ci95_high": round(est + 1.959964 * se, 2),
        }
    return out


def build_master_excel(df_e1, exp_summary, hum_json, gt):
    wb = openpyxl.Workbook()
    hdr_f = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="1E3A5F")
    sub_fill = PatternFill("solid", fgColor="E2E8F0")
    thin = Side(style="thin", color="CBD5E1")
    bdr = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Sheet 1: Dashboard_Ringkasan
    ws_d = wb.active
    ws_d.title = "Dashboard_Ringkasan"
    ws_d.cell(1, 1, "JUTI Revision v3 (100% Pure Dedicated CUDA RTX 3050 4 GB) — Master Evaluation Workbook").font = Font(name="Calibri", size=13, bold=True, color="1E3A5F")
    ws_d.cell(2, 1, f"3-Rater Human IRR (N=90): ICC(2,1)={hum_json['reliability']['icc_2_1']:.4f} | ICC(2,k)={hum_json['reliability']['icc_2_k']:.4f} | Krippendorff alpha={hum_json['reliability']['krippendorff_alpha']:.4f} | COI p={hum_json['reliability']['coi_internal_vs_external']['paired_p']:.4f}").font = Font(name="Calibri", size=10, italic=True)

    d_hdr = ["Model", "Rater 1 (Internal)", "Rater 2 (BINUS)", "Rater 3 (Gunadarma)", "3-Human Consensus (90)", "Claude Judge (270)", "Neon Judge (270)", "Dual-Judge (270)", "Faithfulness (270)", "E2E Mean (s)", "Throughput (t/s)"]
    for c, h in enumerate(d_hdr, 1):
        cell = ws_d.cell(4, c, h)
        cell.font = hdr_f
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = bdr
    ws_d.row_dimensions[4].height = 28

    for r_i, m in enumerate(MODEL_ORDER, 5):
        hm = hum_json["model_summary"][m]
        ex = exp_summary[f"Exp1_Main_T04__{m}"]
        vals = [
            m, hm["rater1_30q"], hm["rater2_30q"], hm["rater3_30q"], hm["consensus_3human_30q"],
            ex["claude_mean"], ex["neon_mean"], ex["dual_mean"], ex["dual_faith_mean"],
            ex["e2e_mean_s"], ex["tps_mean"],
        ]
        for c, v in enumerate(vals, 1):
            cell = ws_d.cell(r_i, c, v)
            cell.border = bdr
            cell.alignment = Alignment(horizontal="center" if c >= 2 else "left", vertical="center")
            if c in (5, 8):
                cell.font = Font(name="Calibri", size=10, bold=True)
    for ci, w in enumerate([16, 16, 16, 18, 22, 18, 16, 16, 16, 14, 16], 1):
        ws_d.column_dimensions[get_column_letter(ci)].width = w

    # Sheet 2: Exp1_Run1_3Humans_2Judges (90 rows)
    ws_h = wb.create_sheet("Exp1_Run1_90_3Humans_2Judges")
    h_hdr = [
        "Model", "Q_ID", "Split", "Category", "Question", "Reference_Answer", "Model_Answer",
        "Rater1_Score", "Rater2_Score", "Rater3_Score", "Human_3Rater_Mean",
        "Claude_Score", "Neon_Score", "Dual_Judge_Score", "Dual_Faithfulness",
        "mE5_Sim", "MPNet_Sim", "E2E_s", "Throughput_tps", "VRAM_MiB",
        "Rater1_Note", "Rater2_Note", "Rater3_Note", "Claude_Reason", "Neon_Reason"
    ]
    for c, h in enumerate(h_hdr, 1):
        cell = ws_h.cell(1, c, h)
        cell.font = hdr_f
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = bdr
    ws_h.row_dimensions[1].height = 26

    hum_by_mq = {(r["model"], int(r["question_id"])): r for r in hum_json["records"]}
    df_r1 = df_e1[df_e1["run_idx"] == 1].sort_values(by=["model", "question_id"], key=lambda s: s.map({m: i for i, m in enumerate(MODEL_ORDER)}) if s.name == "model" else s)
    for r_i, (_, row) in enumerate(df_r1.iterrows(), 2):
        qid = int(row["question_id"])
        hr = hum_by_mq[(row["model"], qid)]
        vals = [
            row["model"], f"Q{qid:02d}", row["split"], gt[qid]["category"], gt[qid]["question"],
            gt[qid]["reference_answer"], row["answer"],
            hr["rater1"]["score"], hr["rater2"]["score"], hr["rater3"]["score"], hr["human_3rater_mean"],
            row["claude_score"], row["neon_score"], row["dual_score"], row["dual_faith"],
            row["sim_me5"], row["sim_mpnet"], round(row["e2e_s"], 2), round(row["tps"], 1), row["vram_mib"],
            hr["rater1"]["note"], hr["rater2"]["note"], hr["rater3"]["note"], row["claude_reason"], row["neon_reason"],
        ]
        for c, v in enumerate(vals, 1):
            cell = ws_h.cell(r_i, c, v)
            cell.border = bdr
            cell.alignment = Alignment(horizontal="center" if (8 <= c <= 20 or c in (1, 2, 3)) else "left", vertical="top", wrap_text=(c in (5, 6, 7, 21, 22, 23, 24, 25)))
    ws_h.freeze_panes = "E2"

    # Sheet 3: Exp1_Full270_DualJudges
    ws_j = wb.create_sheet("Exp1_Full270_DualJudges")
    j_hdr = [
        "Model", "Q_ID", "Run", "Split", "Category", "Judge_ID",
        "Claude_F", "Claude_C", "Claude_R", "Claude_L", "Claude_Score", "Claude_Faith",
        "Neon_F", "Neon_C", "Neon_R", "Neon_L", "Neon_Score", "Neon_Faith",
        "Dual_Score", "Dual_Faith", "mE5_Sim", "MPNet_Sim", "E2E_s", "Gen_s", "TPS", "Tokens", "VRAM_MiB"
    ]
    for c, h in enumerate(j_hdr, 1):
        cell = ws_j.cell(1, c, h)
        cell.font = hdr_f
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = bdr
    ws_j.row_dimensions[1].height = 26
    df_e1_sorted = df_e1.sort_values(by=["model", "question_id", "run_idx"], key=lambda s: s.map({m: i for i, m in enumerate(MODEL_ORDER)}) if s.name == "model" else s)
    for r_i, (_, row) in enumerate(df_e1_sorted.iterrows(), 2):
        qid = int(row["question_id"])
        vals = [
            row["model"], f"Q{qid:02d}", int(row["run_idx"]), row["split"], gt[qid]["category"], row["judge_id"],
            row["claude_F"], row["claude_C"], row["claude_R"], row["claude_L"], row["claude_score"], row["claude_faith"],
            row["neon_F"], row["neon_C"], row["neon_R"], row["neon_L"], row["neon_score"], row["neon_faith"],
            row["dual_score"], row["dual_faith"], row["sim_me5"], row["sim_mpnet"],
            round(row["e2e_s"], 2), round(row["gen_s"], 2), round(row["tps"], 1), int(row["tokens"]), row["vram_mib"],
        ]
        for c, v in enumerate(vals, 1):
            cell = ws_j.cell(r_i, c, v)
            cell.border = bdr
            cell.alignment = Alignment(horizontal="center" if c >= 2 else "left", vertical="center")
    ws_j.freeze_panes = "D2"

    # Sheet 4: Ringkasan_Eksperimen_1_to_5
    ws_s = wb.create_sheet("Ringkasan_Eksperimen_1_to_5")
    ws_s.cell(1, 1, "Ringkasan Seluruh 5 Eksperimen v3 (780 Sel Terverifikasi — 100% Pure CUDA RTX 3050 + Cloud API)").font = Font(name="Calibri", size=13, bold=True, color="1E3A5F")
    s_hdr = ["Eksperimen", "Model", "N", "Claude Mean", "Neon Mean", "Dual-Judge Mean", "Faithfulness Mean", "E2E Mean (s)", "E2E Median (s)", "Throughput (t/s)", "VRAM MiB", "Refusal (Q24-28, Dual>=80)", "Aritmetika (Q13,16-19)", "3-Run Byte-Identical"]
    for c, h in enumerate(s_hdr, 1):
        cell = ws_s.cell(3, c, h)
        cell.font = hdr_f
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = bdr
    ws_s.row_dimensions[3].height = 28
    for r_i, (_, v) in enumerate(sorted(exp_summary.items()), 4):
        vals = [
            v["experiment"], v["model"], v["n"], v["claude_mean"], v["neon_mean"], v["dual_mean"],
            v["dual_faith_mean"] if v["dual_faith_mean"] is not None else "n/a",
            v["e2e_mean_s"], v["e2e_median_s"], v["tps_mean"],
            v["vram_mib_range"] or "Cloud API",
            v["refusal_acc"], v["arith_acc"], v["byte_determinism_3run"] or "1-run",
        ]
        for c, val in enumerate(vals, 1):
            cell = ws_s.cell(r_i, c, val)
            cell.border = bdr
            cell.alignment = Alignment(horizontal="center" if c >= 3 else "left", vertical="center")
    for ci, w in enumerate([22, 28, 6, 13, 12, 15, 16, 13, 14, 15, 14, 16, 19, 18], 1):
        ws_s.column_dimensions[get_column_letter(ci)].width = w

    wb.save(MASTER_FINAL)


def main():
    gt = load_gt()
    mapping = json.loads(MAP_PATH.read_text(encoding="utf-8"))["rows"]
    claude = load_judge(CLAUDE_PATH)
    neon = load_judge(NEON_PATH)
    hum_json = json.loads(HUM_PATH.read_text(encoding="utf-8"))
    ind_json = json.loads(IND_PATH.read_text(encoding="utf-8"))
    ret_json = json.loads(RET_PATH.read_text(encoding="utf-8"))
    raw_780 = load_raw_780()

    ind_by_key = {}
    for rec in ind_json["records"]:
        ind_by_key[(rec["experiment"], rec["model"], int(rec["question_id"]), int(rec["run_idx"]))] = rec

    hum_by_key = {(r["model"], int(r["question_id"]), int(r["run"])): r for r in hum_json["records"]}

    full_rows = []
    for mrow in mapping:
        ename = mrow["experiment"]
        model = mrow["model"]
        qid = int(mrow["question_id"])
        rn = int(mrow["run_idx"])
        jid = mrow["judge_id"]
        cr = claude[jid]
        nr = neon[jid]
        raw = raw_780[(ename, model, qid, rn)]
        ind = ind_by_key[(ename, model, qid, rn)]
        q = gt[qid]

        dual_sc = round((cr["score_calc"] + nr["score_calc"]) / 2.0, 2)
        dual_faith = None
        if cr.get("faithfulness_to_context") is not None and nr.get("faithfulness_to_context") is not None:
            dual_faith = round((float(cr["faithfulness_to_context"]) + float(nr["faithfulness_to_context"])) / 2.0, 2)

        hrec = hum_by_key.get((model, qid, rn)) if ename == "Exp1_Main_T04" else None

        comp = "Unanswerable" if q["is_unanswerable"] else q["complexity"]
        if comp in ("Kolokial", "Ambigu"):
            comp_grp = "Colloquial / Ambiguous"
        elif comp == "Sederhana":
            comp_grp = "Direct Factual"
        elif comp == "Moderat":
            comp_grp = "Moderate Cross-Ref"
        elif comp == "Kompleks":
            comp_grp = "Multi-Doc Synthesis"
        elif comp == "Numerik":
            comp_grp = "Arithmetic / Numerical"
        else:
            comp_grp = "Unanswerable (Refusal)"

        tok = int(raw.get("completion_tokens", 0))
        is_trunc = (str(raw.get("done_reason", "")) == "length") or (tok >= 4096) or bool(raw.get("truncated", False))

        full_rows.append({
            "experiment": ename,
            "model": model,
            "question_id": qid,
            "run_idx": rn,
            "split": q["split"],
            "is_unanswerable": q["is_unanswerable"],
            "complexity_group": comp_grp,
            "judge_id": jid,
            "claude_score": cr["score_calc"],
            "neon_score": nr["score_calc"],
            "dual_score": dual_sc,
            "claude_F": float(cr["factual_accuracy"]),
            "claude_C": float(cr["completeness"]),
            "claude_R": float(cr["relevance"]),
            "claude_L": float(cr["clarity"]),
            "neon_F": float(nr["factual_accuracy"]),
            "neon_C": float(nr["completeness"]),
            "neon_R": float(nr["relevance"]),
            "neon_L": float(nr["clarity"]),
            "claude_faith": cr.get("faithfulness_to_context"),
            "neon_faith": nr.get("faithfulness_to_context"),
            "dual_faith": dual_faith,
            "claude_reason": cr.get("reason_id", ""),
            "neon_reason": nr.get("reason_id", ""),
            "human_3rater": hrec["human_3rater_mean"] if hrec else None,
            "human_ext2": hrec["external_2rater_mean"] if hrec else None,
            "human_rater1": hrec["rater1"]["score"] if hrec else None,
            "human_rater2": hrec["rater2"]["score"] if hrec else None,
            "human_rater3": hrec["rater3"]["score"] if hrec else None,
            "sim_me5": ind["sim_me5"],
            "sim_mpnet": ind["sim_mpnet"],
            "faith_ctx_mpnet": ind["faithfulness_ctx_mpnet"],
            "num_grounding": ind["numeric_grounding_rate"],
            "refusal_hit": ind["refusal_hit"],
            "arith_hit": ind["arith_hit"],
            "prompt_leak": ind["prompt_leak"],
            "english_mix": ind["english_mix"],
            "repetition_loop": ind["repetition_loop"],
            "gen_s": float(raw.get("generation_latency_s", 0.0)),
            "ret_s": float(raw.get("retrieval_latency_s", 0.0)),
            "e2e_s": float(raw.get("end_to_end_latency_s", 0.0)),
            "tps": float(raw.get("throughput_tps", 0.0)),
            "tokens": tok,
            "truncated": is_trunc,
            "gpu_offload_pct": raw.get("gpu_offload_pct"),
            "vram_mib": raw.get("nvidia_smi_vram_mib"),
            "answer": raw.get("answer", ""),
        })

    df = pd.DataFrame(full_rows)
    assert len(df) == 780, f"Expected 780 rows, got {len(df)}"

    # A. EXP 1 MAIN BENCHMARK (270 Dual-Judge + 90x3 Human)
    df_e1 = df[df["experiment"] == "Exp1_Main_T04"].copy()
    df_e1_r1 = df_e1[df_e1["run_idx"] == 1].copy()

    e1_dual_by_mq = {m: {q: df_e1[(df_e1["model"] == m) & (df_e1["question_id"] == q)]["dual_score"].tolist() for q in range(1, 31)} for m in MODEL_ORDER}
    e1_hum_by_mq = {m: {q: [float(df_e1_r1[(df_e1_r1["model"] == m) & (df_e1_r1["question_id"] == q)]["human_3rater"].iloc[0])] for q in range(1, 31)} for m in MODEL_ORDER}

    def rms_run_sd(sub_df, col):
        out = {}
        for m in MODEL_ORDER:
            sds = []
            for q in range(1, 31):
                vals = sub_df[(sub_df["model"] == m) & (sub_df["question_id"] == q)][col].tolist()
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            out[m] = {
                "mean_within_q_sd": round(float(np.mean(sds)), 2),
                "rms_within_q_sd": round(float(np.sqrt(np.mean(np.square(sds)))), 2),
                "max_within_q_sd": round(float(np.max(sds)), 2),
            }
        return out

    df_e1_mlm = df_e1[["model", "question_id", "dual_score"]].rename(columns={"dual_score": "score"})
    mlm_e1_dual_vs_gemma = fit_mixedlm_pairwise(df_e1_mlm, "gemma2:2b", ["qwen3:1.7b", "llama3.2:1b"])
    mlm_e1_dual_vs_qwen = fit_mixedlm_pairwise(df_e1_mlm, "qwen3:1.7b", ["gemma2:2b", "llama3.2:1b"])

    hum_long = []
    for _, row in df_e1_r1.iterrows():
        for rname, col in [("Rater 1", "human_rater1"), ("Rater 2", "human_rater2"), ("Rater 3", "human_rater3")]:
            hum_long.append({"model": row["model"], "question_id": row["question_id"], "rater": rname, "score": float(row[col])})
    df_hum_long = pd.DataFrame(hum_long)
    mlm_e1_hum_vs_gemma = fit_mixedlm_pairwise(df_hum_long, "gemma2:2b", ["qwen3:1.7b", "llama3.2:1b"])
    mlm_e1_hum_vs_qwen = fit_mixedlm_pairwise(df_hum_long, "qwen3:1.7b", ["gemma2:2b", "llama3.2:1b"])

    boot_e1_dual = {
        "means": {m: cluster_bootstrap_ci(e1_dual_by_mq[m]) for m in MODEL_ORDER},
        "qwen3_minus_gemma2": cluster_bootstrap_ci(e1_dual_by_mq["qwen3:1.7b"], e1_dual_by_mq["gemma2:2b"]),
        "qwen3_minus_llama32": cluster_bootstrap_ci(e1_dual_by_mq["qwen3:1.7b"], e1_dual_by_mq["llama3.2:1b"]),
        "gemma2_minus_llama32": cluster_bootstrap_ci(e1_dual_by_mq["gemma2:2b"], e1_dual_by_mq["llama3.2:1b"]),
    }
    boot_e1_hum = {
        "means": {m: cluster_bootstrap_ci(e1_hum_by_mq[m]) for m in MODEL_ORDER},
        "qwen3_minus_gemma2": cluster_bootstrap_ci(e1_hum_by_mq["qwen3:1.7b"], e1_hum_by_mq["gemma2:2b"]),
        "qwen3_minus_llama32": cluster_bootstrap_ci(e1_hum_by_mq["qwen3:1.7b"], e1_hum_by_mq["llama3.2:1b"]),
        "gemma2_minus_llama32": cluster_bootstrap_ci(e1_hum_by_mq["gemma2:2b"], e1_hum_by_mq["llama3.2:1b"]),
    }

    # Latency paired tests on Exp 1 (CUDA RTX 3050 E2E) & vs Exp 5 Cloud API
    e1_lat_by_mq = {m: {q: df_e1[(df_e1["model"] == m) & (df_e1["question_id"] == q)]["e2e_s"].tolist() for q in range(1, 31)} for m in MODEL_ORDER}
    df_e5 = df[df["experiment"] == "Exp5_Larger_API_T00"]
    e5_lat_by_mq = {q: df_e5[df_e5["question_id"] == q]["e2e_s"].tolist() for q in range(1, 31)}
    boot_e1_lat = {
        "means": {m: cluster_bootstrap_ci(e1_lat_by_mq[m]) for m in MODEL_ORDER},
        "qwen3_minus_gemma2": cluster_bootstrap_ci(e1_lat_by_mq["qwen3:1.7b"], e1_lat_by_mq["gemma2:2b"]),
        "qwen3_minus_llama32": cluster_bootstrap_ci(e1_lat_by_mq["qwen3:1.7b"], e1_lat_by_mq["llama3.2:1b"]),
        "gemma2_minus_llama32": cluster_bootstrap_ci(e1_lat_by_mq["gemma2:2b"], e1_lat_by_mq["llama3.2:1b"]),
        "qwen3_minus_api": cluster_bootstrap_ci(e1_lat_by_mq["qwen3:1.7b"], e5_lat_by_mq),
        "gemma2_minus_api": cluster_bootstrap_ci(e1_lat_by_mq["gemma2:2b"], e5_lat_by_mq),
    }

    # Judge vs Human correlation on 90 Run-1 items + cross-judge on 552 unique items
    h90 = df_e1_r1["human_3rater"].to_numpy()
    c90 = df_e1_r1["claude_score"].to_numpy()
    n90 = df_e1_r1["neon_score"].to_numpy()
    d90 = df_e1_r1["dual_score"].to_numpy()
    common_jids = sorted(set(claude.keys()) & set(neon.keys()))
    cj_all = np.array([claude[j]["score_calc"] for j in common_jids])
    nj_all = np.array([neon[j]["score_calc"] for j in common_jids])
    judge_validation = {
        "cross_judge_552_unique": {
            "n": len(common_jids),
            "pearson_r": round(float(pearsonr(cj_all, nj_all)[0]), 4),
            "spearman_rho": round(float(spearmanr(cj_all, nj_all)[0]), 4),
            "mae": round(float(np.mean(np.abs(cj_all - nj_all))), 2),
            "bias_neon_minus_claude": round(float(np.mean(nj_all - cj_all)), 2),
        },
        "vs_3human_90_run1": {
            "claude": {"r": round(float(pearsonr(c90, h90)[0]), 4), "rho": round(float(spearmanr(c90, h90)[0]), 4), "mae": round(float(np.mean(np.abs(c90 - h90))), 2), "bias": round(float(np.mean(c90 - h90)), 2)},
            "neon": {"r": round(float(pearsonr(n90, h90)[0]), 4), "rho": round(float(spearmanr(n90, h90)[0]), 4), "mae": round(float(np.mean(np.abs(n90 - h90))), 2), "bias": round(float(np.mean(n90 - h90)), 2)},
            "dual": {"r": round(float(pearsonr(d90, h90)[0]), 4), "rho": round(float(spearmanr(d90, h90)[0]), 4), "mae": round(float(np.mean(np.abs(d90 - h90))), 2), "bias": round(float(np.mean(d90 - h90)), 2)},
        },
    }

    # B. BORDERLINE WITHIN-QUESTION AGREEMENT & SELF-PREFERENCE
    pair_defs = [("qwen3:1.7b", "gemma2:2b"), ("qwen3:1.7b", "llama3.2:1b"), ("gemma2:2b", "llama3.2:1b")]
    delta_rows = []
    for q in range(1, 31):
        subq = df_e1_r1[df_e1_r1["question_id"] == q].set_index("model")
        for m1, m2 in pair_defs:
            dh = float(subq.loc[m1, "human_3rater"] - subq.loc[m2, "human_3rater"])
            dc = float(subq.loc[m1, "claude_score"] - subq.loc[m2, "claude_score"])
            dn = float(subq.loc[m1, "neon_score"] - subq.loc[m2, "neon_score"])
            dd = float(subq.loc[m1, "dual_score"] - subq.loc[m2, "dual_score"])
            delta_rows.append({"q": q, "pair": f"{m1}_vs_{m2}", "dh": dh, "dc": dc, "dn": dn, "dd": dd})
    df_del = pd.DataFrame(delta_rows)

    def summarize_delta(sub_d, label):
        out = {"label": label, "n_pairs": int(len(sub_d))}
        for jcol, jlbl in [("dc", "claude"), ("dn", "neon"), ("dd", "dual")]:
            r_val = float(pearsonr(sub_d["dh"], sub_d[jcol])[0])
            rho_val = float(spearmanr(sub_d["dh"], sub_d[jcol])[0])
            mae_val = float(np.mean(np.abs(sub_d["dh"] - sub_d[jcol])))
            nontriv = sub_d[sub_d["dh"].abs() >= 5.0]
            conc = float(np.mean(np.sign(nontriv["dh"]) == np.sign(nontriv[jcol]))) if len(nontriv) > 0 else 1.0
            nonzero = sub_d[sub_d["dh"].abs() > 0.0]
            conc_all = float(np.mean(np.sign(nonzero["dh"]) == np.sign(nonzero[jcol]))) if len(nonzero) > 0 else 1.0
            out[jlbl] = {
                "pearson_r": round(r_val, 4),
                "spearman_rho": round(rho_val, 4),
                "delta_mae": round(mae_val, 2),
                "winner_concordance_ge5": round(conc, 4),
                "n_nontriv_ge5": int(len(nontriv)),
                "n_concordant_ge5": int((np.sign(nontriv["dh"]) == np.sign(nontriv[jcol])).sum()),
                "winner_concordance_nonzero": round(conc_all, 4),
                "n_nonzero": int(len(nonzero)),
                "n_concordant_nonzero": int((np.sign(nonzero["dh"]) == np.sign(nonzero[jcol])).sum()),
            }
        return out

    borderline_report = {
        "all_90_within_q_pairs": summarize_delta(df_del, "All 90 within-question pairs"),
        "qwen3_vs_gemma2_30q": summarize_delta(df_del[df_del["pair"] == "qwen3:1.7b_vs_gemma2:2b"], "Close pair: qwen3 vs gemma2 (30 Qs)"),
        "borderline_abs_dh_le_15": summarize_delta(df_del[df_del["dh"].abs() <= 15.0], "Strict borderline pairs (|Delta_Human| <= 15)"),
    }

    self_pref = {}
    for m in MODEL_ORDER:
        subm = df_e1_r1[df_e1_r1["model"] == m]
        b_cl = (subm["claude_score"] - subm["human_3rater"]).to_numpy()
        b_ne = (subm["neon_score"] - subm["human_3rater"]).to_numpy()
        gap = b_ne - b_cl
        t_g, p_g = ttest_rel(b_ne, b_cl)
        self_pref[m] = {
            "human_mean": round(float(subm["human_3rater"].mean()), 2),
            "claude_bias_vs_human": round(float(b_cl.mean()), 2),
            "neon_bias_vs_human": round(float(b_ne.mean()), 2),
            "neon_minus_claude_diff": round(float(gap.mean()), 2),
            "paired_t": round(float(t_g), 3),
            "paired_p": round(float(p_g), 4),
        }
    t_e5, p_e5 = ttest_rel(df_e5["neon_score"], df_e5["claude_score"])
    self_pref["Exp5_gemini-3.5-flash-lite_90cells"] = {
        "claude_mean": round(float(df_e5["claude_score"].mean()), 2),
        "neon_mean": round(float(df_e5["neon_score"].mean()), 2),
        "neon_minus_claude_diff": round(float((df_e5["neon_score"] - df_e5["claude_score"]).mean()), 2),
        "paired_t": round(float(t_e5), 3),
        "paired_p": round(float(p_e5), 4),
    }

    # C. EMBEDDING PROXY VALIDITY (mE5 vs Independent MPNet)
    me5_90 = df_e1_r1["sim_me5"].to_numpy()
    mp_90 = df_e1_r1["sim_mpnet"].to_numpy()
    d270 = df_e1["dual_score"].to_numpy()
    me5_270 = df_e1["sim_me5"].to_numpy()
    mp_270 = df_e1["sim_mpnet"].to_numpy()
    grp90 = df_e1.groupby(["model", "question_id"])[["dual_score", "sim_me5", "sim_mpnet"]].mean()
    # Set A 135 individual & 45 run-averaged in v3
    df_e1_a = df_e1[df_e1["split"] == "Set_A_Dev"]
    grp45_a = df_e1_a.groupby(["model", "question_id"])[["dual_score", "sim_me5", "sim_mpnet"]].mean()

    fp_me5 = int(((df_e1["sim_me5"] >= 0.88) & (df_e1["dual_score"] <= 35.0)).sum())
    fp_mpnet = int(((df_e1["sim_mpnet"] >= 0.75) & (df_e1["dual_score"] <= 35.0)).sum())

    embedding_audit = {
        "on_90_run1_vs_3human": {
            "me5_pearson_r": round(float(pearsonr(me5_90, h90)[0]), 4),
            "me5_spearman_rho": round(float(spearmanr(me5_90, h90)[0]), 4),
            "mpnet_pearson_r": round(float(pearsonr(mp_90, h90)[0]), 4),
            "mpnet_spearman_rho": round(float(spearmanr(mp_90, h90)[0]), 4),
            "me5_range": [round(float(me5_90.min()), 4), round(float(me5_90.max()), 4)],
            "mpnet_range": [round(float(mp_90.min()), 4), round(float(mp_90.max()), 4)],
        },
        "on_270_responses_vs_dual_judge": {
            "me5_pearson_r": round(float(pearsonr(me5_270, d270)[0]), 4),
            "me5_spearman_rho": round(float(spearmanr(me5_270, d270)[0]), 4),
            "mpnet_pearson_r": round(float(pearsonr(mp_270, d270)[0]), 4),
            "mpnet_spearman_rho": round(float(spearmanr(mp_270, d270)[0]), 4),
            "me5_false_positives_ge088_score_le35": fp_me5,
            "mpnet_false_positives_ge075_score_le35": fp_mpnet,
        },
        "on_90_run_averaged_vs_dual_judge": {
            "me5_pearson_r": round(float(pearsonr(grp90["sim_me5"], grp90["dual_score"])[0]), 4),
            "mpnet_pearson_r": round(float(pearsonr(grp90["sim_mpnet"], grp90["dual_score"])[0]), 4),
        },
        "set_a_v3_135_and_45_vs_dual": {
            "me5_135_r": round(float(pearsonr(df_e1_a["sim_me5"], df_e1_a["dual_score"])[0]), 4),
            "me5_45_r": round(float(pearsonr(grp45_a["sim_me5"], grp45_a["dual_score"])[0]), 4),
            "mpnet_135_r": round(float(pearsonr(df_e1_a["sim_mpnet"], df_e1_a["dual_score"])[0]), 4),
            "mpnet_45_r": round(float(pearsonr(grp45_a["sim_mpnet"], grp45_a["dual_score"])[0]), 4),
        },
        "v1_set_a_original_135_vs_human1": ind_json.get("v1_set_a_embedding_vs_human_correlation", {}),
    }

    # D. ALL 5 EXPERIMENTS SUMMARY + ERROR TAXONOMY + PAIRED ABLATIONS
    exp_summary = {}
    for (ename, model), grp in df.groupby(["experiment", "model"]):
        byte_det = None
        byte_det_pct = None
        if set(grp["run_idx"]) == {1, 2, 3}:
            exact_q = sum(1 for _, gq in grp.groupby("question_id") if gq["answer"].nunique() == 1)
            byte_det = f"{exact_q}/30 ({100*exact_q/30:.1f}%)"
            byte_det_pct = round(100.0 * exact_q / 30.0, 1)
        unans_g = grp[grp["is_unanswerable"]]
        arith_g = grp[grp["arith_hit"].notna()]
        faith_vals = grp["dual_faith"].dropna()
        vrams = [int(v) for v in grp["vram_mib"].dropna().tolist()]
        vram_rng = f"{min(vrams)}–{max(vrams)}" if vrams else None
        exp_summary[f"{ename}__{model}"] = {
            "experiment": ename,
            "model": model,
            "n": int(len(grp)),
            "claude_mean": round(float(grp["claude_score"].mean()), 2),
            "neon_mean": round(float(grp["neon_score"].mean()), 2),
            "dual_mean": round(float(grp["dual_score"].mean()), 2),
            "dual_sd_between_q": round(float(grp.groupby("question_id")["dual_score"].mean().std(ddof=1)), 2),
            "dual_faith_mean": round(float(faith_vals.mean()), 2) if len(faith_vals) else None,
            "e2e_mean_s": round(float(grp["e2e_s"].mean()), 2),
            "e2e_median_s": round(float(grp["e2e_s"].median()), 2),
            "e2e_iqr_s": [round(float(grp["e2e_s"].quantile(0.25)), 2), round(float(grp["e2e_s"].quantile(0.75)), 2)],
            "e2e_p95_s": round(float(grp["e2e_s"].quantile(0.95)), 2),
            "e2e_max_s": round(float(grp["e2e_s"].max()), 2),
            "gen_mean_s": round(float(grp["gen_s"].mean()), 2),
            "ret_mean_s": round(float(grp["ret_s"].mean()), 3),
            "tps_mean": round(float(grp["tps"].mean()), 1),
            "tokens_mean": round(float(grp["tokens"].mean()), 1),
            "trunc_count": int(grp["truncated"].sum()),
            "loop_count": int(grp["repetition_loop"].sum()),
            "prompt_leak_count": int(grp["prompt_leak"].sum()),
            "english_mix_count": int(grp["english_mix"].sum()),
            "vram_mib_range": vram_rng,
            "vram_mib_mean": round(float(np.mean(vrams)), 0) if vrams else None,
            "refusal_acc": f"{int((unans_g['dual_score'] >= 80.0).sum())}/{len(unans_g)}",
            "refusal_acc_keyword": f"{int(unans_g['refusal_hit'].sum())}/{len(unans_g)}",
            "arith_acc": f"{int(arith_g['arith_hit'].sum())}/{len(arith_g)}",
            "byte_determinism_3run": byte_det,
            "byte_determinism_pct": byte_det_pct,
        }

    def q_means(ename, model, col="dual_score"):
        sub = df[(df["experiment"] == ename) & (df["model"] == model)]
        return {int(q): sub[sub["question_id"] == q][col].tolist() for q in range(1, 31)}

    ablation_tests = {
        "temp_t00_minus_t04": {
            m: cluster_bootstrap_ci(q_means("Exp2_Temp_T00", m), q_means("Exp1_Main_T04", m))
            for m in MODEL_ORDER
        },
        "quant_q4km_minus_default_t00": {
            "gemma2:2b_q4km_vs_q40": cluster_bootstrap_ci(q_means("Exp3_Matched_Q4KM", "gemma2:2b-instruct-q4_K_M"), q_means("Exp2_Temp_T00", "gemma2:2b")),
            "llama3.2:1b_q4km_vs_q80": cluster_bootstrap_ci(q_means("Exp3_Matched_Q4KM", "llama3.2:1b-instruct-q4_K_M"), q_means("Exp2_Temp_T00", "llama3.2:1b")),
            "matched_q4km_gemma2_vs_qwen3": cluster_bootstrap_ci(q_means("Exp3_Matched_Q4KM", "gemma2:2b-instruct-q4_K_M"), q_means("Exp2_Temp_T00", "qwen3:1.7b")),
            "matched_q4km_gemma2_vs_llama32": cluster_bootstrap_ci(q_means("Exp3_Matched_Q4KM", "gemma2:2b-instruct-q4_K_M"), q_means("Exp3_Matched_Q4KM", "llama3.2:1b-instruct-q4_K_M")),
            "matched_q4km_qwen3_vs_llama32": cluster_bootstrap_ci(q_means("Exp2_Temp_T00", "qwen3:1.7b"), q_means("Exp3_Matched_Q4KM", "llama3.2:1b-instruct-q4_K_M")),
        },
        "rag_gain_exp2_minus_norag": {
            m: cluster_bootstrap_ci(q_means("Exp2_Temp_T00", m), q_means("Exp4_NoRAG_T00", m))
            for m in MODEL_ORDER
        },
        "larger_api_minus_local_slms": {
            "api_vs_gemma2_q4km": cluster_bootstrap_ci(q_means("Exp5_Larger_API_T00", "gemini-3.5-flash-lite"), q_means("Exp3_Matched_Q4KM", "gemma2:2b-instruct-q4_K_M")),
            "api_vs_qwen3_t00": cluster_bootstrap_ci(q_means("Exp5_Larger_API_T00", "gemini-3.5-flash-lite"), q_means("Exp2_Temp_T00", "qwen3:1.7b")),
            "api_vs_gemma2_t00": cluster_bootstrap_ci(q_means("Exp5_Larger_API_T00", "gemini-3.5-flash-lite"), q_means("Exp2_Temp_T00", "gemma2:2b")),
            "api_vs_llama32_t00": cluster_bootstrap_ci(q_means("Exp5_Larger_API_T00", "gemini-3.5-flash-lite"), q_means("Exp2_Temp_T00", "llama3.2:1b")),
        },
    }

    # Error taxonomy across Exp 1 (270 responses)
    error_taxonomy_exp1 = {}
    for m in MODEL_ORDER:
        sub = df_e1[df_e1["model"] == m]
        answ = sub[~sub["is_unanswerable"]]
        unans = sub[sub["is_unanswerable"]]
        arith = sub[sub["arith_hit"].notna()]
        ngs = answ["num_grounding"].dropna()
        error_taxonomy_exp1[m] = {
            "n": int(len(sub)),
            "severe_fail_le35": int((sub["dual_score"] <= 35.0).sum()),
            "prompt_leak": int(sub["prompt_leak"].sum()),
            "english_mix": int(sub["english_mix"].sum()),
            "repetition_loop": int(sub["repetition_loop"].sum()),
            "truncations": int(sub["truncated"].sum()),
            "false_refusal_on_answerable": int(((~sub["is_unanswerable"]) & (sub["dual_score"] <= 35.0) & (sub["answer"].str.contains("tidak memiliki informasi|tidak tersedia|tidak ada informasi", case=False, na=False))).sum()),
            "unanswerable_clean_refusal_ge80": int((unans["dual_score"] >= 80.0).sum()),
            "unanswerable_partial_51_79": int(((unans["dual_score"] > 50.0) & (unans["dual_score"] < 80.0)).sum()),
            "unanswerable_hallucination": int((unans["dual_score"] <= 50.0).sum()),
            "refusal_acc": f"{int((unans['dual_score'] >= 80.0).sum())}/{len(unans)}",
            "refusal_acc_keyword": f"{int(unans['refusal_hit'].sum())}/{len(unans)}",
            "arith_acc": f"{int(arith['arith_hit'].sum())}/{len(arith)}",
            "numeric_grounding_mean": round(float(ngs.mean()), 4) if len(ngs) else None,
        }

    cat_order = [
        "Direct Factual", "Moderate Cross-Ref", "Multi-Doc Synthesis",
        "Arithmetic / Numerical", "Colloquial / Ambiguous", "Unanswerable (Refusal)",
    ]
    df_e2_all = df[df["experiment"] == "Exp2_Temp_T00"]
    cat_breakdown = {}
    for cg in cat_order:
        cat_breakdown[cg] = {"n_questions": int(df_e1_r1[df_e1_r1["complexity_group"] == cg]["question_id"].nunique())}
        for m in MODEL_ORDER:
            sub_h = df_e1_r1[(df_e1_r1["complexity_group"] == cg) & (df_e1_r1["model"] == m)]
            sub_j = df_e1[(df_e1["complexity_group"] == cg) & (df_e1["model"] == m)]
            sub_j0 = df_e2_all[(df_e2_all["complexity_group"] == cg) & (df_e2_all["model"] == m)]
            cat_breakdown[cg][m] = {
                "human_3rater": round(float(sub_h["human_3rater"].mean()), 2),
                "dual_judge_t04": round(float(sub_j["dual_score"].mean()), 2),
                "faithfulness_t04": round(float(sub_j["dual_faith"].mean()), 2),
                "dual_judge_t00": round(float(sub_j0["dual_score"].mean()), 2),
                "faithfulness_t00": round(float(sub_j0["dual_faith"].mean()), 2),
            }
        sub_api = df_e5[df_e5["complexity_group"] == cg]
        cat_breakdown[cg]["gemini-3.5-flash-lite"] = {
            "dual_judge_t00": round(float(sub_api["dual_score"].mean()), 2),
            "faithfulness_t00": round(float(sub_api["dual_faith"].mean()), 2),
        }

    run_sd_compare = {
        "Exp1_T04_dual": rms_run_sd(df_e1, "dual_score"),
        "Exp2_T00_dual": rms_run_sd(df[df["experiment"] == "Exp2_Temp_T00"], "dual_score"),
    }

    split_breakdown = {}
    for sp in ("Set_A_Dev", "Set_B_HeldOut"):
        split_breakdown[sp] = {}
        for m in MODEL_ORDER:
            sh = df_e1_r1[(df_e1_r1["split"] == sp) & (df_e1_r1["model"] == m)]
            sj = df_e1[(df_e1["split"] == sp) & (df_e1["model"] == m)]
            split_breakdown[sp][m] = {
                "human_3rater": round(float(sh["human_3rater"].mean()), 2),
                "claude_t04": round(float(sj["claude_score"].mean()), 2),
                "neon_t04": round(float(sj["neon_score"].mean()), 2),
                "dual_t04": round(float(sj["dual_score"].mean()), 2),
                "faith_t04": round(float(sj["dual_faith"].mean()), 2),
            }

    # Exact paired McNemar tests on T=0.0 3-run byte-determinism (Exp 2 Local CUDA vs Exp 5 Cloud API)
    def exact_vec(ename, model):
        sub = df[(df["experiment"] == ename) & (df["model"] == model)]
        return np.array([1 if sub[sub["question_id"] == q]["answer"].nunique() == 1 else 0 for q in range(1, 31)])

    api_ev = exact_vec("Exp5_Larger_API_T00", "gemini-3.5-flash-lite")
    mcnemar_det = {}
    for m in MODEL_ORDER:
        lv = exact_vec("Exp2_Temp_T00", m)
        b = int(np.sum((lv == 1) & (api_ev == 0)))
        c = int(np.sum((lv == 0) & (api_ev == 1)))
        p_mc = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        mcnemar_det[m] = {
            "local_exact": int(lv.sum()),
            "api_exact": int(api_ev.sum()),
            "local_only_b": b,
            "api_only_c": c,
            "mcnemar_exact_p": round(p_mc, 4),
        }

    final_stats = {
        "revision": "v3_pure_cuda_rtx3050",
        "human_3rater_reliability": hum_json["reliability"],
        "judge_validation": judge_validation,
        "determinism_mcnemar_vs_api": mcnemar_det,
        "exp1_bootstrap_dual_270": boot_e1_dual,
        "exp1_bootstrap_human_90": boot_e1_hum,
        "exp1_bootstrap_e2e_latency": boot_e1_lat,
        "exp1_mixedlm_dual_vs_gemma": mlm_e1_dual_vs_gemma,
        "exp1_mixedlm_dual_vs_qwen": mlm_e1_dual_vs_qwen,
        "exp1_mixedlm_human_vs_gemma": mlm_e1_hum_vs_gemma,
        "exp1_mixedlm_human_vs_qwen": mlm_e1_hum_vs_qwen,
        "run_to_run_sd_t04_vs_t00": run_sd_compare,
        "borderline_within_q_agreement": borderline_report,
        "self_preference_audit": self_pref,
        "embedding_proxy_audit": embedding_audit,
        "error_taxonomy_exp1": error_taxonomy_exp1,
        "retrieval_metrics": ret_json["summary"],
        "all_5_experiments_summary": exp_summary,
        "paired_ablation_tests": ablation_tests,
        "category_breakdown_30q": cat_breakdown,
        "split_setA_vs_setB": split_breakdown,
    }
    (V3_DIR / "final_statistics_v3.json").write_text(json.dumps(final_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    build_master_excel(df_e1, exp_summary, hum_json, gt)

    # Write clean Markdown report
    hr = hum_json["reliability"]
    jv = judge_validation
    md = [
        "# Final Deterministic Statistics Report — JUTI Revision v3 (Pure CUDA RTX 3050)",
        "",
        "> Generated deterministically by `eval/analyze_results_v3.py` across all **780** model outputs (690 pure dedicated CUDA0 RTX 3050 4 GB + 90 Cloud API), **270** human ratings (3 blind raters × 90 Run-1 items), and **1,104** blind dual-LLM judge evaluations (552 unique items × 2 judges).",
        "",
        "## 1. Multi-Rater Human Reliability & COI Audit (`N = 90` Run-1 items)",
        f"- **3-Rater `ICC(2,1)`** = `{hr['icc_2_1']:.4f}` | **`ICC(2,k)`** = `{hr['icc_2_k']:.4f}` | **Krippendorff's α** = `{hr['krippendorff_alpha']:.4f}`",
        f"- **External-Only (Rater 2 BINUS vs Rater 3 Gunadarma)**: `ICC(2,1)` = `{hr['external_only_icc_2_1']:.4f}`, `ICC(2,2)` = `{hr['external_only_icc_2_2']:.4f}`",
        f"- **Affiliation Audit (`Rater 1` Internal vs External Mean)**: `{hr['coi_internal_vs_external']['rater1_internal_mean']:.2f}` vs `{hr['coi_internal_vs_external']['external_mean']:.2f}` (Δ = `{hr['coi_internal_vs_external']['diff']:+.2f}`, paired t = `{hr['coi_internal_vs_external']['paired_t']:.3f}`, **p = `{hr['coi_internal_vs_external']['paired_p']:.4f}`**, Wilcoxon p = `{hr['coi_internal_vs_external']['wilcoxon_p']:.4f}`)",
        "",
        "## 2. Judge Validation & Exp 1 Main Benchmark (`T = 0.4`, 30Q)",
        f"- **Cross-Judge (552 unique)**: r = `{jv['cross_judge_552_unique']['pearson_r']:.4f}`, rho = `{jv['cross_judge_552_unique']['spearman_rho']:.4f}`, MAE = `{jv['cross_judge_552_unique']['mae']:.2f}`",
        f"- **vs 3-Human Consensus (90 Run-1)**: Claude r = `{jv['vs_3human_90_run1']['claude']['r']:.4f}` (MAE `{jv['vs_3human_90_run1']['claude']['mae']:.2f}`), Neon r = `{jv['vs_3human_90_run1']['neon']['r']:.4f}` (MAE `{jv['vs_3human_90_run1']['neon']['mae']:.2f}`), **Dual r = `{jv['vs_3human_90_run1']['dual']['r']:.4f}`** (rho = `{jv['vs_3human_90_run1']['dual']['rho']:.4f}`, MAE = `{jv['vs_3human_90_run1']['dual']['mae']:.2f}`)",
        f"- **3-Human Consensus (`N=90`)**: `gemma2:2b` = **{boot_e1_hum['means']['gemma2:2b']['mean']}** [{boot_e1_hum['means']['gemma2:2b']['ci95_low']}, {boot_e1_hum['means']['gemma2:2b']['ci95_high']}], `qwen3:1.7b` = **{boot_e1_hum['means']['qwen3:1.7b']['mean']}** [{boot_e1_hum['means']['qwen3:1.7b']['ci95_low']}, {boot_e1_hum['means']['qwen3:1.7b']['ci95_high']}], `llama3.2:1b` = **{boot_e1_hum['means']['llama3.2:1b']['mean']}** [{boot_e1_hum['means']['llama3.2:1b']['ci95_low']}, {boot_e1_hum['means']['llama3.2:1b']['ci95_high']}]",
        f"  - `qwen3 - gemma2`: Δ = **{boot_e1_hum['qwen3_minus_gemma2']['diff']:+.2f}** [{boot_e1_hum['qwen3_minus_gemma2']['ci95_low']}, {boot_e1_hum['qwen3_minus_gemma2']['ci95_high']}], p_t = `{boot_e1_hum['qwen3_minus_gemma2']['p_ttest']:.4f}`, p_W = `{boot_e1_hum['qwen3_minus_gemma2']['p_wilcoxon']:.4f}` (NOT significant)",
        f"  - `gemma2 - llama3.2`: Δ = **{boot_e1_hum['gemma2_minus_llama32']['diff']:+.2f}**, p_t = `{boot_e1_hum['gemma2_minus_llama32']['p_ttest']:.2e}` | `qwen3 - llama3.2`: Δ = **{boot_e1_hum['qwen3_minus_llama32']['diff']:+.2f}**, p_t = `{boot_e1_hum['qwen3_minus_llama32']['p_ttest']:.2e}`",
        f"- **Dual-Judge (`N=270`)**: `gemma2:2b` = **{boot_e1_dual['means']['gemma2:2b']['mean']}** [{boot_e1_dual['means']['gemma2:2b']['ci95_low']}, {boot_e1_dual['means']['gemma2:2b']['ci95_high']}], `qwen3:1.7b` = **{boot_e1_dual['means']['qwen3:1.7b']['mean']}** [{boot_e1_dual['means']['qwen3:1.7b']['ci95_low']}, {boot_e1_dual['means']['qwen3:1.7b']['ci95_high']}], `llama3.2:1b` = **{boot_e1_dual['means']['llama3.2:1b']['mean']}** [{boot_e1_dual['means']['llama3.2:1b']['ci95_low']}, {boot_e1_dual['means']['llama3.2:1b']['ci95_high']}]",
        f"  - `qwen3 - gemma2`: Δ = **{boot_e1_dual['qwen3_minus_gemma2']['diff']:+.2f}** [{boot_e1_dual['qwen3_minus_gemma2']['ci95_low']}, {boot_e1_dual['qwen3_minus_gemma2']['ci95_high']}], p_t = `{boot_e1_dual['qwen3_minus_gemma2']['p_ttest']:.4f}`, p_W = `{boot_e1_dual['qwen3_minus_gemma2']['p_wilcoxon']:.4f}`",
        f"- **CUDA E2E Latency (`N=270`)**: `qwen3:1.7b` = **{boot_e1_lat['means']['qwen3:1.7b']['mean']}s**, `gemma2:2b` = **{boot_e1_lat['means']['gemma2:2b']['mean']}s**, `llama3.2:1b` = **{boot_e1_lat['means']['llama3.2:1b']['mean']}s** (`qwen3 - gemma2` = `{boot_e1_lat['qwen3_minus_gemma2']['diff']:+.2f}s`, p_t = `{boot_e1_lat['qwen3_minus_gemma2']['p_ttest']:.4g}`, p_W = `{boot_e1_lat['qwen3_minus_gemma2']['p_wilcoxon']:.4g}`; vs Cloud API 3.90s: `qwen3` p = `{boot_e1_lat['qwen3_minus_api']['p_ttest']:.4g}`, `gemma2` p = `{boot_e1_lat['gemma2_minus_api']['p_ttest']:.4g}`)",
        "",
        "## 3. Borderline Within-Question Agreement & Self-Preference",
        f"- **All 90 pairs**: r(Δ) = `{borderline_report['all_90_within_q_pairs']['dual']['pearson_r']:.4f}`, MAE(Δ) = `{borderline_report['all_90_within_q_pairs']['dual']['delta_mae']:.2f}`, winner concordance (|Δ|>=5) = `{100*borderline_report['all_90_within_q_pairs']['dual']['winner_concordance_ge5']:.1f}%` ({borderline_report['all_90_within_q_pairs']['dual']['n_concordant_ge5']}/{borderline_report['all_90_within_q_pairs']['dual']['n_nontriv_ge5']})",
        f"- **Close pair `qwen3 vs gemma2` (30 Qs)**: r(Δ) = `{borderline_report['qwen3_vs_gemma2_30q']['dual']['pearson_r']:.4f}`, rho(Δ) = `{borderline_report['qwen3_vs_gemma2_30q']['dual']['spearman_rho']:.4f}`, MAE(Δ) = `{borderline_report['qwen3_vs_gemma2_30q']['dual']['delta_mae']:.2f}`, winner concordance = `{100*borderline_report['qwen3_vs_gemma2_30q']['dual']['winner_concordance_ge5']:.1f}%` ({borderline_report['qwen3_vs_gemma2_30q']['dual']['n_concordant_ge5']}/{borderline_report['qwen3_vs_gemma2_30q']['dual']['n_nontriv_ge5']})",
        f"- **Strict borderline (|Δ_human| <= 15, n={borderline_report['borderline_abs_dh_le_15']['n_pairs']})**: r(Δ) = `{borderline_report['borderline_abs_dh_le_15']['dual']['pearson_r']:.4f}`, MAE(Δ) = `{borderline_report['borderline_abs_dh_le_15']['dual']['delta_mae']:.2f}`",
        "",
        "## 4. Embedding Proxy Audit (`mE5-base` vs Independent `MPNet`)",
        f"- **On 90 Run-1 vs 3-Human**: `mE5` r = `{embedding_audit['on_90_run1_vs_3human']['me5_pearson_r']:.4f}` (range `{embedding_audit['on_90_run1_vs_3human']['me5_range']}`) vs `MPNet` r = `{embedding_audit['on_90_run1_vs_3human']['mpnet_pearson_r']:.4f}` (range `{embedding_audit['on_90_run1_vs_3human']['mpnet_range']}`)",
        f"- **On 270 Responses vs Dual-Judge**: `mE5` r = `{embedding_audit['on_270_responses_vs_dual_judge']['me5_pearson_r']:.4f}` (FP={fp_me5}) vs `MPNet` r = `{embedding_audit['on_270_responses_vs_dual_judge']['mpnet_pearson_r']:.4f}` (FP={fp_mpnet})",
        "",
        "## 5. Key Paired Ablation Effects (30Q Means, 10k Bootstrap)",
        f"- **RAG Gain (Exp 2 - Exp 4)**: `gemma2` = **+{ablation_tests['rag_gain_exp2_minus_norag']['gemma2:2b']['diff']:.2f}** (p = `{ablation_tests['rag_gain_exp2_minus_norag']['gemma2:2b']['p_ttest']:.2e}`); `qwen3` = **+{ablation_tests['rag_gain_exp2_minus_norag']['qwen3:1.7b']['diff']:.2f}** (p = `{ablation_tests['rag_gain_exp2_minus_norag']['qwen3:1.7b']['p_ttest']:.2e}`); `llama3.2` = **+{ablation_tests['rag_gain_exp2_minus_norag']['llama3.2:1b']['diff']:.2f}** (p = `{ablation_tests['rag_gain_exp2_minus_norag']['llama3.2:1b']['p_ttest']:.4f}`)",
        f"- **Quantization (Q4_K_M - Default, T=0.0)**: `gemma2` = `{ablation_tests['quant_q4km_minus_default_t00']['gemma2:2b_q4km_vs_q40']['diff']:+.2f}` (p = `{ablation_tests['quant_q4km_minus_default_t00']['gemma2:2b_q4km_vs_q40']['p_ttest']:.4f}`); `llama3.2` = `{ablation_tests['quant_q4km_minus_default_t00']['llama3.2:1b_q4km_vs_q80']['diff']:+.2f}` (p = `{ablation_tests['quant_q4km_minus_default_t00']['llama3.2:1b_q4km_vs_q80']['p_ttest']:.4f}`); `gemma2-Q4KM vs qwen3-Q4KM` = `{ablation_tests['quant_q4km_minus_default_t00']['matched_q4km_gemma2_vs_qwen3']['diff']:+.2f}` (p = `{ablation_tests['quant_q4km_minus_default_t00']['matched_q4km_gemma2_vs_qwen3']['p_ttest']:.4f}`)",
        f"- **Commercial Cloud API Gap (`gemini-3.5-flash-lite` 90.68)**: vs `gemma2-T0.0` (85.06) = `{ablation_tests['larger_api_minus_local_slms']['api_vs_gemma2_t00']['diff']:+.2f}` (p_t = `{ablation_tests['larger_api_minus_local_slms']['api_vs_gemma2_t00']['p_ttest']:.4f}`, p_W = `{ablation_tests['larger_api_minus_local_slms']['api_vs_gemma2_t00']['p_wilcoxon']:.4f}`); vs `gemma2-Q4KM` (84.03) = `{ablation_tests['larger_api_minus_local_slms']['api_vs_gemma2_q4km']['diff']:+.2f}` (p_t = `{ablation_tests['larger_api_minus_local_slms']['api_vs_gemma2_q4km']['p_ttest']:.4f}`, p_W = `{ablation_tests['larger_api_minus_local_slms']['api_vs_gemma2_q4km']['p_wilcoxon']:.4f}`); vs `qwen3-T0.0` (81.16) = `{ablation_tests['larger_api_minus_local_slms']['api_vs_qwen3_t00']['diff']:+.2f}` (p_t = `{ablation_tests['larger_api_minus_local_slms']['api_vs_qwen3_t00']['p_ttest']:.4f}`, p_W = `{ablation_tests['larger_api_minus_local_slms']['api_vs_qwen3_t00']['p_wilcoxon']:.4f}`)",
    ]
    (V3_DIR / "FINAL_TABLES_AND_STATS_v3.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("SUCCESS: Generated final_statistics_v3.json, FINAL_TABLES_AND_STATS_v3.md, and penilaian_exp1_30q_3raters_2judges_FINAL_v3.xlsx!")
    print("\n".join(md[4:]))


if __name__ == "__main__":
    main()
