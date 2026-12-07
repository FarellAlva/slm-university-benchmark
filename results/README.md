# Evaluation Results (`results/`)

This directory contains all cleaned, publication-ready evaluation outputs, human & LLM-judge ratings, statistical test tables, and figures corresponding to the manuscript.

## Files

| File | Rows | Description | Maps to Paper |
| :--- | :---: | :--- | :--- |
| `model_outputs_135.csv` | 135 | Verbatim model responses (3 models × 15 questions × 3 runs) with `semantic_similarity`, `latency_s`, `throughput_tps`, `prompt_tokens`, `completion_tokens`, and diagnostic flags (`refusal_detected`, `truncated`, `ctx_overflow`, `context_has_answer`). | Sec. 4.1–4.4, Table 8 |
| `evaluation_scores_135.csv` | 135 | Complete rubric sub-scores (`factual_accuracy`, `completeness`, `relevance`, `clarity`), weighted totals (`0.40/0.30/0.20/0.10`, rounded to 1 decimal), and short rationales from the Human Reviewer, Claude Sonnet 5.5 (High), and Gemini 4 Neon (High). | Sec. 4.3–4.5 |
| `per_question_scores.csv` | 15 | Question-level scores (Q01–Q15) averaged across 3 runs for each model across Human, Claude Sonnet 5.5, Gemini 4 Neon, Semantic Similarity, Latency, and Completion Tokens. | Tables 7, 9, 10 |
| `overall_summary.csv` | 3 | Model-level summary across the 15 run-averaged questions: `mean`, `sd_questions`, `ci95`, `sd_runs`, `rms_within_q_sd`, and refusal/truncation counts. | Table 5, Sec. 4.1–4.2 |
| `paired_tests.csv` | 21 | Pairwise comparisons (`df = 14`) across 7 metrics and 3 model pairs: mean difference (`Δ`), two-sided paired *t*-test `t` & `p`, Wilcoxon signed-rank `W` & `p`, and Cohen's `d_z`. | Table 6, Sec. 4.1–4.2 |
| `figures/fig3_mean_scores_ci.png` | — | Grouped bar chart of mean quality scores with 95% confidence intervals (`N = 15`). | Fig. 3 |
| `figures/fig4_efficiency_quality_tradeoff.png` | — | 3-panel efficiency–quality trade-off: (a) Latency vs. Human Quality, (b) Generation Throughput, (c) Measured Completion Length (`eval_count`). | Fig. 4 |

## Verification

Run the reproducibility script from the repository root to recompute all summary statistics, paired tests, and inter-rater correlations directly from the 135-row CSVs:

```bash
python eval/analyze_results.py
```
