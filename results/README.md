# Evaluation Results (`results/`)

Evaluation outputs, human and LLM-judge scores, statistical test tables, and figures for the manuscript.

## Files

| File | Rows | Description | Paper Reference |
| :--- | :---: | :--- | :--- |
| `model_outputs_135.csv` | 135 | Model responses (3 models x 15 questions x 3 runs) with `semantic_similarity`, `latency_s`, `throughput_tps`, `prompt_tokens`, `completion_tokens`, and runtime flags (`truncated`, `ctx_overflow`, `context_has_answer`, plus an unused raw phrase-check flag `refusal_detected`). | Sec. 4.1-4.4, 4.6, Tables 8, 11 |
| `evaluation_scores_135.csv` | 135 | Sub-scores (`factual_accuracy`, `completeness`, `relevance`, `clarity`), weighted scores (0.40/0.30/0.20/0.10), and short notes from the human reviewer, Claude Sonnet 5.5 (High), and Gemini 4 Neon (High). | Sec. 4.3-4.6, Table 11 |
| `per_question_scores.csv` | 15 | Per-question scores (Q01-Q15) averaged over 3 runs for each model across human review, both LLM judges, semantic similarity, latency, and completion tokens. | Tables 7, 9, 10 |
| `overall_summary.csv` | 3 | Per-model summary over the 15 run-averaged questions (`mean`, `sd_questions`, `ci95`, `sd_runs`, `rms_within_q_sd`, `truncated`, `ctx_overflow`). | Table 5, Sec. 4.1-4.2 |
| `paired_tests.csv` | 21 | Pairwise tests (`df = 14`) across 7 metrics and 3 model pairs: mean difference, two-sided paired t-test, Wilcoxon signed-rank test, and Cohen's `d_z`. | Table 6, Sec. 4.1-4.2 |
| `figures/fig3_mean_scores_ci.png` | - | Mean quality scores with 95% confidence intervals (`N = 15`). | Fig. 3 |
| `figures/fig4_efficiency_quality_tradeoff.png` | - | Efficiency-quality trade-off: latency vs. human score, throughput, and completion tokens. | Fig. 4 |

## Verification

Run from the repository root to recompute all summary statistics, paired tests, and correlations directly from the 135-row CSVs:

```bash
python eval/analyze_results.py
```
