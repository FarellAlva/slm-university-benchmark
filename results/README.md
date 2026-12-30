# Evaluation Results (`results/`)

This directory is organized into **two clearly separated folders** so readers and reviewers can immediately distinguish the **finalized 30-question pure-CUDA benchmark** reported in the revised manuscript from the **archived 15-question initial submission**:

| Folder | Status | Scope | Hardware / Backend | Human Evaluation | Analysis Scripts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[`revision_v3/`](revision_v3/README.md)** | **Active Final Benchmark (Revised Manuscript)** | **30 questions** (15 Dev + 15 Held-Out), **5 controlled experiments (`780` scored responses)** + **36 pilot concurrency calls** | Pure dedicated **4 GiB NVIDIA RTX 3050 CUDA** (`OLLAMA_VULKAN=0`, 100% GPU offload verified via `/api/ps` & `nvidia-smi`) + Cloud API Exp 5 | **3 blind raters** (1 internal + 2 external; `N = 90` Run-1 items, `ICC(2,1) = 0.9816`, mid-range `0.8940`) | `eval/verify_human_irr_v3.py`, `eval/compute_retrieval_metrics.py`, `eval/analyze_results_v3.py`, `eval/generate_figures_v3.py` |
| **[`initial_submission_15q/`](initial_submission_15q/README.md)** | **Archived Initial Submission** | **15 questions** (Set A only), **1 experiment (`135` responses)** | Default Windows Ollama backend (initial submission prior to explicit CUDA binding & expansion) | 1 internal human rater (`N = 135`) | `eval/analyze_results.py` |

---

## Quick Verification (Active Final Benchmark)

Run from the repository root (no GPU required) to reproduce all tables, human IRR metrics, retrieval metrics, and 300-DPI figures from `results/revision_v3/`:

```bash
python eval/verify_human_irr_v3.py
python eval/compute_retrieval_metrics.py
python eval/analyze_results_v3.py
python eval/generate_figures_v3.py
```

To verify the archived 15-question initial submission statistics:

```bash
python eval/analyze_results.py
```
