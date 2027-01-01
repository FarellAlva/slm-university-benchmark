# slm-university-benchmark

Code, 30-question evaluation benchmark, Ollama GGUF digests and configuration, raw model outputs (**780** scored cells across five controlled experiments plus **36** pilot CUDA concurrency calls), anonymized three-rater blind human scores, blind dual-LLM judge packets and score logs, dedicated 4 GiB RTX 3050 CUDA VRAM/latency traces, and deterministic statistical and plotting scripts accompanying the paper:

> **Performance comparison of small language models as university information service assistants**  
> Farell Alvaro Theriono\*, Handri Santoso, Erick Dazki  
> Department of Informatics Program, Universitas Pradita, Tangerang, Indonesia

---

## Overview (Pure 4 GiB CUDA Benchmark — 5 Experiments, 780 Scored Responses)

This repository archives an on-premise Indonesian Retrieval-Augmented Generation (RAG) assistant and controlled five-experiment case study running locally via **Ollama `v0.30.9`** strictly on a dedicated consumer **4 GiB VRAM GPU (NVIDIA GeForce RTX 3050 Laptop GPU, driver `617.14`, `OLLAMA_VULKAN=0`, 100% GPU layer offload verified via `/api/ps` and `nvidia-smi`)**. Keeping inference entirely on-premise avoids transmitting student queries to third-party cloud LLM APIs, supporting institutional privacy goals under Indonesia's Personal Data Protection Law (UU No. 27 Tahun 2022; although the 30 benchmark test queries contain no real student personal data, privacy motivates an on-premise design).

### Key Components
- **Knowledge Base & 30 Indonesian University Queries (`data/web/`, `eval/ground_truth_v2.csv`)**: 27 institutional documents (`619` ChromaDB chunks; tuition tables in `biaya_pradita.txt` reflect a static Academic Year 2022/2023 institutional snapshot for reproducible benchmarking) and 30 queries authored by the research team from official university documentation, partitioned into **Set A (Development, `Q01–Q15`)** and **Set B (Held-Out, `Q16–Q30`, authored strictly after pipeline freeze)** across six helpdesk archetypes: Direct Factual (`n=10`), Moderate Cross-Reference (`n=2`), Multi-Document Synthesis (`n=4`), Multi-Step Arithmetic (`n=5`), Colloquial/Ambiguous Student Chat (`n=4`), and Out-of-Scope Unanswerable Refusal Tests (`n=5`).
- **Candidate Models (Official Documentation)**:
  - `gemma2:2b` (`2.6B` total, Google — [Gemma 2 model card](https://gemma.ai/models/gemma-2/))
  - `qwen3:1.7b` (`2.0B` total / `1.7B` non-embedding, `think=false`, Alibaba — [Qwen3 release blog](https://qwen.ai/blog?id=qwen3))
  - `llama3.2:1b` (`1.2B` total, Meta — [Llama 3.2 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md))
  - Commercial cloud baseline (Exp 5): `gemini-3.5-flash-lite` (Google AI Studio `v1beta`)
- **Five Controlled Experiments (`780` scored responses in `results/revision_v3/`)**:
  1. **Exp 1 (`exp1_main_30q_t04_270.jsonl`)**: Main RAG Benchmark (`T = 0.4`, 30Q × 3 SLMs × 3 runs = 270; `seed = 1, 2, 3`; `llama3.2:1b` `Q05 r3` initially hit a 4,096-token loop and was re-run with `seed = 103`, flagged as `1*` in Table IX)
  2. **Exp 2 (`all30_t00_default.jsonl`)**: Greedy Decoding Control (`T = 0.0`, 30Q × 3 SLMs × 3 runs = 270)
  3. **Exp 3 (`all30_t00_matched_q4km.jsonl`)**: Matched `Q4_K_M` Quantization Control (`T = 0.0`, 30Q × 2 extra `Q4_K_M` models = 60, paired with native `Q4_K_M` `qwen3:1.7b`)
  4. **Exp 4 (`all30_t00_no_rag.jsonl`)**: Closed-Book No-RAG Ablation (`T = 0.0`, 30Q × 3 SLMs = 90)
  5. **Exp 5 (`all30_t00_larger_baseline.jsonl`)**: Commercial Cloud API Baseline (`gemini-3.5-flash-lite`, `T = 0.0`, 30Q × 3 runs = 90)
- **Pilot 4-Query CUDA Concurrency Test (`results/revision_v3/uji_concurrency/`)**: `C = 1, 2, 4` simultaneous client requests over `Q01, Q07, Q13, Q20` (`36` CUDA calls, 100% completion, 0 OOM, `71–81 °C`, default `OLLAMA_NUM_PARALLEL = auto` / 1-slot serialized queuing with warm KV-prefix reuse across consecutive waves), scaling to `5.20 s` (`qwen3:1.7b`, `33.0 req/min`), `5.11 s` (`gemma2:2b`, `32.0 req/min`), and `3.45 s` (`llama3.2:1b`, `39.8 req/min`) at `C = 4` with full `nvidia-smi` VRAM traces (`1,039–2,201 MiB` [`1.01–2.15 GiB`], 100% offload; concurrent generator+encoder VRAM residency was not directly benchmarked).
- **Multi-Perspective Evaluation**:
  - **Standalone Retrieval (`retrieval_metrics.json`)**: Across 25 answerable queries: `Recall@1 = 0.88`, `Recall@3 = 1.00`, `Recall@6 = 1.00`, `MRR = 0.9333`, `Full Fact Coverage@6 = 0.92` (`243.4 ms` answerable mean; `248.4 ms` across all 30 queries). Reported E2E latencies are composite sums (`generation + separately measured retrieval/reranking time`).
  - **Three Blind Human Raters (`human_3raters_90_anonymized.csv`, `human_3raters_90.json`)**: 1 internal non-author faculty domain expert (Universitas Pradita) + 2 independent external raters (BINUS University & Gunadarma University) scoring all 90 Run-1 responses of Exp 1 with per-rater permuted model order. Overall `ICC(2,1) = 0.9816`, `ICC(2,k) = 0.9938`, Krippendorff's `α = 0.9815`, mean spread `6.30` pts; **mid-range partial items (`20–90`, `n = 34`): `ICC(2,1) = 0.8940`** (spread `11.85` pts); external-only `ICC(2,1) = 0.9879` (`κ_w = 0.9859`); affiliation-bias check confirms internal rater graded more stringently (`Δ = −3.65`, `p < 0.0001`) uniformly across all 3 models (ANOVA `F = 0.107, p = 0.8988`).
  - **Dual Blind LLM Judges (`llm_as_a_judged/`)**: **552** deduplicated blind items (`judge_master_blind_packet_v3.jsonl`) scored independently by **Claude Opus 5.5 High** (Anthropic; replacing Claude Sonnet 5.5 from the initial submission) and **Gemini Neon High** (Google) within dedicated IDE agent sessions (temperature/seed settings are not exposed by the IDE) using the shared scoring rubric in `PROMPT_LLM_JUDGE_MASTER.txt` (`119` items scored in an earlier session with the same judge models and scoring rubric were retained; `433` were scored in the later session), including `faithfulness_to_context` (`r = 0.9841`, `ρ = 0.9808` cross-judge; `r = 0.9875`, `ρ = 0.9791` vs. 3-human consensus; within-question borderline agreement `r(Δ) = 0.9164–0.9899`, `88.0%–95.3%` non-tied concordance, `100%` for `|Δ| ≥ 5`).
  - **Non-Circular Dual-Embedding Audit (`independent_metrics_all.json`)**: `intfloat/multilingual-e5-base` (`r = −0.017` across 30Q vs. human, depressed by refusal-instruction references on Q24–Q28; `r = 0.250` on the 25 answerable queries alone; `34` FP with `cos ≥ 0.88` & score `≤ 35`) vs. independent `paraphrase-multilingual-mpnet-base-v2` (`r = 0.180` across 30Q; `r = 0.327` on 25 answerable queries; `19` FP with `cos ≥ 0.75` & score `≤ 35`).

---

## Headline Results (Pure 4 GiB CUDA RTX 3050)

| Model (Total Params, Quant.) | Exp 1 3-Human (30Q) | Exp 1 Dual-Judge (270) | Exp 2 Greedy (`T=0.0`) | Exp 3 Matched `Q4_K_M` | Exp 4 No-RAG | Clean Refusal (`Exp1` / `Exp2`)* | Exp 1 CUDA E2E Mean / Med / P95 | Peak `nvidia-smi` VRAM (100%) | `T=0.0` 3-Run Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemma2:2b`** (`2.6B`, `Q4_0` / `Q4_K_M`) | **83.81** | **84.58** *(Faith 91.8)* | **85.06** | **84.03** | 46.76 *(RAG +38.30)* | `15/15` / `15/15` | 2.84 s / 2.58 s / 5.41 s | `2,125–2,201 MiB` (`2.08–2.15 GiB`) | 40.0% (`12/30`) |
| **`qwen3:1.7b`** (`2.0B tot.`, `Q4_K_M`, `think=false`) | 78.13 *(NS p=0.362)* | 79.26 *(Faith 81.1)* | 81.16 | 81.16 *(native)* | 42.55 *(RAG +38.61)* | `15/15` / `15/15` | **2.46 s** / **2.27 s** / **4.96 s** | `1,721 MiB` (`1.68 GiB`) | **50.0%** (`15/30`) |
| **`llama3.2:1b`** (`1.2B`, `Q8_0` / `Q4_K_M`) | 40.44 | 49.44 *(Faith 54.0)* | 56.58 | 54.93 *(1×4K loop)* | 39.59 *(RAG +16.99)* | `8/15` / `6/15` | 3.60 s / 3.08 s / 6.94 s | `1,529 / 1,041 MiB` (`1.49 / 1.02 GiB`) | **50.0%** (`15/30`) |
| **`gemini-3.5-flash-lite`** (Cloud API, Exp 5) | — | — | **90.68** *(p_W ≤ 0.024)* | — | — | — / `15/15` | 3.90 s / 2.33 s / 9.96 s | Hosted Cloud | 26.7% (`8/30`) |

*\*Clean Refusal (`refusal_acc` in `final_statistics_v3.json`) uniformly counts responses with a dual-judge score ≥ 80 on the five unanswerable queries (`Q24–Q28`); legacy keyword-based counts are preserved separately as `refusal_acc_keyword`.*

- **Pareto Trade-Off (`gemma2:2b` vs. `qwen3:1.7b`)**: Overall paired tests across 30 questions are non-significant (`p_t = 0.362` human, `p_t = 0.189` judge; Set B `+12.2`, `p_t = 0.174`, NS). `gemma2:2b` achieves significantly higher context faithfulness (`91.8` vs. `81.1`, `p_t = 0.024`, `p_W = 0.007`), whereas `qwen3:1.7b` delivers lower mean composite CUDA E2E latency (`2.46 s` vs. `2.84 s`, `p_t = 0.013`, `p_W = 0.002`), lower VRAM (`1.68` vs. `2.08 GiB`), and higher descriptive arithmetic scores (`69.9` vs. `50.7` human).
- **Cloud API Baseline (`gemini-3.5-flash-lite`)**: Scored significantly higher on paired Wilcoxon signed-rank tests even after Holm–Bonferroni correction (`Holm-adjusted p ≤ 0.024`). Removing arithmetic reduces the gap against `gemma2:2b` from `+5.62` to `+1.59` points (whereas against `qwen3:1.7b` it remains `+8.25` vs. `+9.52` overall), while local `2.0B–2.6B` SLMs retained `89.5%–93.8%` of its overall quality with lower mean/P95 composite latency and zero per-token cloud transmission. On Multi-Document Synthesis and Colloquial queries, Gemini refused incomplete-context `Q22` and `Q29`; excluding them, it outscored `gemma2:2b` in both categories (`92.5 vs. 86.8` and `97.0 vs. 89.2`).
- **RAG Gain (Answerable vs. Unanswerable)**: On the 25 answerable queries alone, RAG gained `+46.0` (`gemma2:2b`), `+43.0` (`qwen3:1.7b`), and `+29.6` (`llama3.2:1b`); on the 5 unanswerable refusal probes, RAG degraded `llama3.2:1b` by `−46.2` points (`96.9 → 50.6`), pulling its 30Q average down to `+16.99`.
- **Code Freeze Archive**: The unchanged retrieval code and system prompt are archived in public repository commit `039b26f` (December 7, 2026).
- **Exact Byte-Determinism at `T = 0.0`**: Local CUDA (`40.0%–50.0%`) did not differ significantly from the hosted API (`26.7%`) on exact paired McNemar tests (`p = 0.092–0.344`).

---

## Repository Layout

```text
slm-university-benchmark/
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example
├── config.py                                  # Frozen RAG & inference settings
├── ingest.py                                  # Adaptive chunking & ChromaDB indexing
├── app.py                                     # Local Streamlit UI
├── rag/                                       # Intent regex, dense retrieval, MiniLM reranking, sanitization
├── llm/                                       # Local Ollama client
├── data/
│   ├── web/                                   # 9 public Universitas Pradita website text files
│   └── jadwal/README.md                       # Institutional redistribution notice for 13 timetable PDFs
├── eval/
│   ├── ground_truth.csv                       # 15-question Set A subset (initial submission)
│   ├── ground_truth_v2.csv                    # Complete 30-question benchmark (15 Dev + 15 Held-Out)
│   ├── evaluate.py                            # Initial 15-question benchmark runner
│   ├── analyze_results.py                     # Initial 15-question statistical verifier
│   ├── judge_prompt.txt                       # Initial 15-question judge prompt
│   ├── run_revision_v3_cuda.py                # Reproducible pure-CUDA runner for Experiments 1–4 (with /api/ps + nvidia-smi guard)
│   ├── run_larger_api_baseline.py             # Reproducible runner for Experiment 5 (Cloud API baseline)
│   ├── run_concurrency_test.py                # Pilot 4-query CUDA concurrency test (C = 1, 2, 4)
│   ├── compute_retrieval_metrics.py           # Recall@k, MRR, Full Fact Coverage@6, reranker logits
│   ├── verify_human_irr_v3.py                 # Standalone verifier of 3-rater ICC, bimodal ICC, & ANOVA from CSV
│   ├── analyze_results_v3.py                  # Deterministic REML MixedLM, 10k cluster bootstrap, Wilcoxon, McNemar
│   └── generate_figures_v3.py                 # Reproduces all 5 publication-ready 300-DPI PNG figures
└── results/
    ├── README.md                              # Master index separating final benchmark vs. archived initial submission
    ├── initial_submission_15q/                # Archived initial 15-question (135-cell) submission & figures
    │   ├── README.md
    │   ├── model_outputs_135.csv
    │   ├── evaluation_scores_135.csv
    │   ├── overall_summary.csv
    │   ├── paired_tests.csv
    │   ├── per_question_scores.csv
    │   └── figures/
    └── revision_v3/                           # ACTIVE FINAL BENCHMARK (30Q, 5 experiments / 780 cells, 4 GiB CUDA)
        ├── README.md                          # Complete file inventory & reproduction guide
        ├── ollama_config.json                 # Exact Ollama v0.30.9 tags, GGUF digests & GPU metadata
        ├── contexts_30.json                   # Frozen Top-6 retrieved contexts for Q01–Q30
        ├── retrieval_metrics.json             # Recall@1/3/6, MRR, Full Coverage@6, retrieval timing
        ├── exp1_main_30q_t04_270.jsonl        # Exp 1 (270 cells, T = 0.4)
        ├── all30_t00_default.jsonl            # Exp 2 (270 cells, T = 0.0)
        ├── all30_t00_matched_q4km.jsonl       # Exp 3 (60 cells, matched Q4_K_M, T = 0.0)
        ├── all30_t00_no_rag.jsonl             # Exp 4 (90 cells, closed-book No-RAG, T = 0.0)
        ├── all30_t00_larger_baseline.jsonl    # Exp 5 (90 cells, gemini-3.5-flash-lite, T = 0.0)
        ├── human_3raters_90_anonymized.csv    # Clean anonymized per-rater 3-human scores (90 Run-1 items)
        ├── human_3raters_90.json              # Anonymized 3-rater human consensus, IRR, bimodal & ANOVA JSON
        ├── independent_metrics_all.json       # mE5 vs. independent MPNet, numeric grounding & error taxonomy
        ├── PROMPT_LLM_JUDGE_MASTER.txt        # Blind LLM-as-a-Judge prompt and scoring rubric
        ├── judge_master_blind_mapping_v3.json # Mapping for 552 deduplicated blind items
        ├── judge_master_blind_packet_v3.jsonl # Complete 552-item blind judge evaluation packet
        ├── llm_as_a_judged/                   # Blind Claude Opus 5.5 High & Gemini Neon High JSONL logs (552 each)
        ├── final_statistics_v3.json           # Deterministic complete statistical report
        ├── FINAL_TABLES_AND_STATS_v3.md       # Clean summary tables
        ├── uji_concurrency/                   # Pilot C=1,2,4 CUDA concurrency logs & nvidia-smi CSV traces
        └── figures/                           # 5 publication-ready 300-DPI Arial PNG figures
```

---

## Reproducing All Statistics, Human IRR, Retrieval Metrics, and Figures (No GPU Required)

```bash
pip install numpy scipy pandas openpyxl matplotlib statsmodels
python eval/verify_human_irr_v3.py
python eval/compute_retrieval_metrics.py
python eval/analyze_results_v3.py
python eval/generate_figures_v3.py
```

## Running Local Inference on Dedicated 4 GiB CUDA

```powershell
# Enforce dedicated discrete-GPU CUDA execution on Windows 11 under Ollama v0.30.9
$env:OLLAMA_VULKAN = "0"
ollama serve
```

```bash
ollama pull gemma2:2b
ollama pull qwen3:1.7b
ollama pull llama3.2:1b
ollama pull gemma2:2b-instruct-q4_K_M
ollama pull llama3.2:1b-instruct-q4_K_M

python ingest.py
python eval/run_revision_v3_cuda.py
python eval/run_concurrency_test.py --tag cuda_rtx3050
```

## License

Code is licensed under the [MIT License](LICENSE). Public institutional text excerpts in `data/web/` remain the property of Universitas Pradita. Raw institutional timetable PDFs (`data/jadwal/`) are not redistributed due to institutional restrictions and are available from the corresponding author upon reasonable request and institutional approval.
