# Archived Initial Submission Results (`results/initial_submission_15q/`)

> **Archive Notice:** This folder preserves the original **15-question (135-cell)** benchmark artifacts from the initial manuscript submission for historical traceability and comparison against the Response to Reviewers.  
> For the **final revised manuscript (30 questions, 5 controlled experiments / 780 cells on pure 4 GiB RTX 3050 CUDA, 3 blind human raters)**, see **[`results/revision_v3/`](../revision_v3/README.md)**.

## Files

| File | Rows | Description |
| :--- | :---: | :--- |
| `model_outputs_135.csv` | 135 | Original 15-question model responses (`3 SLMs × 15 questions × 3 runs`, `T = 0.4`) with `semantic_similarity`, `latency_s`, `throughput_tps`, token counts, and runtime flags. |
| `evaluation_scores_135.csv` | 135 | Sub-scores (`factual_accuracy`, `completeness`, `relevance`, `clarity`) and weighted scores (`0.40/0.30/0.20/0.10`) from the original single human rater and two LLM judges. |
| `per_question_scores.csv` | 15 | Per-question (`Q01–Q15`) 3-run averages per model. |
| `overall_summary.csv` | 3 | Per-model summary across the 15 run-averaged questions (`mean`, `sd_questions`, `ci95`, `rms_within_q_sd`). |
| `paired_tests.csv` | 21 | Pairwise tests (`df = 14`) across 7 metrics and 3 model pairs (paired t-test, Wilcoxon signed-rank, Cohen's `d_z`). |
| `figures/fig3_mean_scores_ci.png` | — | Archived 15-question mean quality scores with 95% CIs. |
| `figures/fig4_efficiency_quality_tradeoff.png` | — | Archived 15-question efficiency–quality trade-off plot. |

## Verification

Run from the repository root to recompute the archived 15-question summary statistics:

```bash
python eval/analyze_results.py
```
