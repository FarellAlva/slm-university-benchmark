# On-Premise Small Language Model (SLM) RAG Assistant for University Information Services

Official code, evaluation dataset, model outputs, and reproducibility scripts for the paper:

> **Performance Comparison of Small Language Models as University Information Service Assistants**  
> Farell Alvaro Theriono\*, Handri Santoso, Erick Dazki  
> *Department of Informatics Program, Universitas Pradita, Tangerang, Indonesia*

---

## Overview

This repository provides a fully **on-premise Retrieval-Augmented Generation (RAG)** academic information assistant designed to run on consumer laptop hardware (**NVIDIA RTX 3050 Mobile, 4 GB VRAM**) via **Ollama**, ensuring student queries never leave institutional infrastructure (supporting compliance with Indonesia's Personal Data Protection Law, UU No. 27 Tahun 2022).

We benchmark three open-weight **1–2B parameter Small Language Models (SLMs)** across **15 curated Indonesian university queries × 3 seeded runs (135 generations)** using four complementary evaluation layers:
1. **Embedding-Based Semantic Similarity** (`intfloat/multilingual-e5-base`, cosine similarity)
2. **Multi-Provider LLM-as-a-Judge** (`Gemini 4 Neon` and `Claude Sonnet 5.5`, both at high reasoning effort)
3. **Domain-Expert Human Review** (weighted rubric: Factual Accuracy 40%, Completeness 30%, Relevance 20%, Clarity 10%)
4. **Runtime Efficiency** (end-to-end latency, token throughput, and measured completion length from Ollama `eval_count`)

---

## Key Results Summary (`N = 15` Run-Averaged Questions, 3 Runs Each)

| Model | Quantization | Semantic Sim. | Gemini 4 Neon | Claude Sonnet 5.5 | Human Review | Latency (s) | Throughput (tok/s) | Output Tokens | Refusals (/45) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3:1.7b`** *(think=false)* | `Q4_K_M` | **0.937 ± 0.021** | **90.3 ± 8.3** | **90.7 ± 7.8** | **90.9 ± 7.7** | **16.7 ± 7.6** | 14.78 ± 0.68 | 187.3 | 1 |
| **`gemma2:2b`** | `Q4_0` | 0.929 ± 0.028 | 86.7 ± 18.6 | 87.3 ± 17.6 | 86.7 ± 19.7 | 17.9 ± 7.7 | 9.66 ± 0.38 | **124.2** | **0** |
| **`llama3.2:1b`** | `Q8_0` | 0.915 ± 0.027 | 61.0 ± 22.0 | 58.1 ± 22.5 | 57.2 ± 23.9 | 18.9 ± 10.6 | **17.32 ± 0.71** | 265.5 | 7 |

- Both **`qwen3:1.7b`** and **`gemma2:2b`** significantly outperform **`llama3.2:1b`** across human review and both LLM judges (paired *t*-test `p < 0.002`, Wilcoxon `p ≤ 0.0012`, Cohen's `d_z ≥ 1.04`).
- The two LLM judges track the human reviewer closely (`r = 0.994` for Gemini 4 Neon; `r = 0.987` for Claude Sonnet 5.5 across all 135 responses), whereas embedding cosine similarity correlates only moderately (`r = 0.563` overall; `r = 0.493` on factual accuracy) and exhibits 15 severe false-positive cases (`SemSim ≥ 0.88` with `Human ≤ 35.0`).
- **Multi-step numerical arithmetic (Q13)** remains the main bottleneck across all 1–2B models.

---

## Repository Structure

```text
SLM_Academic_Chatbot/
├── README.md                         # This documentation
├── LICENSE                           # MIT License (code)
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment configuration template
├── config.py                         # RAG & inference parameters (chunk size 1350, top-k 6, pool factor 5)
├── ingest.py                         # Adaptive chunking & ChromaDB indexing script
├── app.py                            # Local Streamlit chatbot UI
├── rag/                              # RAG pipeline (intent extraction, query expansion, retrieval, reranking, sanitization)
├── llm/                              # Local Ollama API wrapper
├── data/
│   ├── web/                          # 9 curated public text documents from the official Universitas Pradita website
│   └── jadwal/
│       └── README.md                 # Institutional restriction notice for the 13 timetable PDFs
├── eval/
│   ├── ground_truth.csv              # 15 curated Indonesian questions & reference answers
│   ├── evaluate.py                   # Automated benchmark runner (Ollama + E5 semantic similarity + runtime telemetry)
│   ├── judge_prompt.txt              # Verbatim LLM-as-a-Judge evaluation prompt (Appendix A)
│   └── analyze_results.py            # Reproduces all paper tables, paired t-test/Wilcoxon tests, and correlations
└── results/                          # Clean, publication-ready evaluation outputs & figures
    ├── README.md                     # Data dictionary for all result CSVs
    ├── model_outputs_135.csv         # All 135 verbatim model responses + runtime metrics
    ├── evaluation_scores_135.csv     # All 135 human & LLM judge sub-scores, totals, and rationales
    ├── per_question_scores.csv       # Run-averaged per-question scores (Tables 7, 9, 10)
    ├── overall_summary.csv           # Aggregated per-model performance (Table 5)
    ├── paired_tests.csv              # Paired t-test, Wilcoxon signed-rank, and Cohen's d_z (Table 6)
    └── figures/
        ├── fig3_mean_scores_ci.png
        └── fig4_efficiency_quality_tradeoff.png
```

---

## Reproducing Paper Statistics (No GPU Required)

All tables and statistical tests reported in the paper can be verified directly from `results/`:

```bash
pip install numpy scipy
python eval/analyze_results.py
```

---

## Running the Local RAG System & Benchmark

### Prerequisites
- **Hardware tested**: NVIDIA RTX 3050 Mobile (4 GB VRAM), Intel Core i5-12500H, 16 GB RAM
- **Python**: 3.10+
- **Ollama**: v0.30.9 (with GPU offloading enabled)

### 1. Install Dependencies & Pull Candidate Models
```bash
pip install -r requirements.txt
ollama pull gemma2:2b
ollama pull qwen3:1.7b
ollama pull llama3.2:1b
```

### 2. Build the Vector Index (ChromaDB)
```bash
python ingest.py
```
*(Indexes the 9 public web files in `data/web/`. If you have authorized access to timetable PDFs, place them in `data/jadwal/` before running `ingest.py`.)*

### 3. Run the Interactive Chatbot or Evaluation Benchmark
```bash
# Interactive Streamlit app
streamlit run app.py

# Automated benchmark (3 models × 15 questions × 3 seeded runs)
python eval/evaluate.py --models gemma2:2b qwen3:1.7b llama3.2:1b --runs 3
```

---

## Data Availability & Privacy Notice

- **Included publicly**: Ground-truth questions, reference answers (`eval/ground_truth.csv`), all 135 verbatim model outputs (`results/model_outputs_135.csv`), human and LLM-judge scores (`results/evaluation_scores_135.csv`), aggregated tables, and the 9 public university web documents (`data/web/`).
- **Restricted institutional data**: The 13 official semester timetable PDFs (`data/jadwal/`) were provided by Universitas Pradita for this study and are **not redistributed publicly** due to institutional restrictions. They are available from the corresponding author upon reasonable request and institutional approval.

---

## License

Source code in this repository is released under the [MIT License](LICENSE). Public institutional text excerpts in `data/web/` remain the property of Universitas Pradita.
