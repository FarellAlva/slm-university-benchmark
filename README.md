# slm-university-benchmark

Code, evaluation dataset, model outputs, and analysis scripts for the paper:

> Performance Comparison of Small Language Models as University Information Service Assistants  
> Farell Alvaro Theriono, Handri Santoso, Erick Dazki  
> Department of Informatics Program, Universitas Pradita, Tangerang, Indonesia

## About

This repository contains the on-premise Retrieval-Augmented Generation (RAG) assistant and evaluation benchmark used in the paper. The system runs locally via Ollama on a consumer laptop GPU (NVIDIA RTX 3050 Mobile, 4 GB VRAM) so student queries stay within institutional infrastructure under Indonesia's Personal Data Protection Law (Law No. 27 of 2022).

Three open-weight 1-2B parameter Small Language Models (`gemma2:2b`, `qwen3:1.7b` with `think=false`, and `llama3.2:1b`) were evaluated on 15 Indonesian university queries across 3 seeded runs each (135 generations) using:

1. Embedding cosine similarity (`intfloat/multilingual-e5-base`)
2. Two LLM judges (`Gemini 4 Neon` and `Claude Sonnet 5.5`, high reasoning effort)
3. Human review by a domain expert using the same weighted rubric (factual accuracy 40%, completeness 30%, relevance 20%, clarity 10%)
4. Runtime efficiency (latency, token throughput, and measured completion tokens from Ollama `eval_count`)

## Summary of Results (15 Run-Averaged Questions, 3 Runs Each)

| Model | Quantization | Semantic Sim. | Gemini 4 Neon | Claude Sonnet 5.5 | Human Review | Latency (s) | Throughput (tok/s) | Output Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3:1.7b` (think=false) | `Q4_K_M` | 0.937 ± 0.021 | 90.3 ± 8.3 | 90.7 ± 7.8 | 90.9 ± 7.7 | 16.7 ± 7.6 | 14.78 ± 0.68 | 187.3 |
| `gemma2:2b` | `Q4_0` | 0.929 ± 0.028 | 86.7 ± 18.6 | 87.3 ± 17.6 | 86.7 ± 19.7 | 17.9 ± 7.7 | 9.66 ± 0.38 | 124.2 |
| `llama3.2:1b` | `Q8_0` | 0.915 ± 0.027 | 61.0 ± 22.0 | 58.1 ± 22.5 | 57.2 ± 23.9 | 18.9 ± 10.6 | 17.32 ± 0.71 | 265.5 |

Key takeaways:
- `qwen3:1.7b` and `gemma2:2b` both outperformed `llama3.2:1b` on human review and both LLM judges (paired t-test `p < 0.002`, Wilcoxon `p <= 0.0012`).
- Both LLM judges correlated closely with human review (`r = 0.994` for Gemini 4 Neon, `r = 0.987` for Claude Sonnet 5.5 over 135 responses), while embedding similarity correlated weakly with factual accuracy (`r = 0.493`) and produced 15 false-positive cases (`SemSim >= 0.88` with `Human <= 35.0`).
- Multi-step arithmetic (Q13) and run-to-run factual drift in the 1B model were the main error sources.

## Repository Layout

```text
slm-university-benchmark/
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example
├── config.py                   # RAG & inference settings (chunk size 1350, top-k 6, pool factor 5)
├── ingest.py                   # Chunking and ChromaDB indexing
├── app.py                      # Local Streamlit UI
├── rag/                        # Query preprocessing, retrieval, reranking, sanitization
├── llm/                        # Local Ollama client
├── data/
│   ├── web/                    # 9 public text files from Universitas Pradita website
│   └── jadwal/
│       └── README.md           # Restriction notice for the 13 timetable PDFs
├── eval/
│   ├── ground_truth.csv        # 15 Indonesian questions and reference answers
│   ├── evaluate.py             # Benchmark runner (Ollama + E5 similarity + timing)
│   ├── judge_prompt.txt        # LLM-as-a-Judge prompt (Appendix A)
│   └── analyze_results.py      # Reproduces tables, paired tests, and correlations
└── results/
    ├── README.md               # Description of result CSVs
    ├── model_outputs_135.csv   # All 135 model responses and runtime metrics
    ├── evaluation_scores_135.csv # All 135 human and LLM-judge scores and notes
    ├── per_question_scores.csv # Run-averaged per-question scores (Tables 7, 9, 10)
    ├── overall_summary.csv     # Per-model summary (Table 5)
    ├── paired_tests.csv        # Paired t-test, Wilcoxon, and Cohen's d_z (Table 6)
    └── figures/
        ├── fig3_mean_scores_ci.png
        └── fig4_efficiency_quality_tradeoff.png
```

## Reproducing the Paper Numbers

No GPU is required to verify the tables and statistical tests from `results/`:

```bash
pip install numpy scipy
python eval/analyze_results.py
```

## Running the Local System

Tested on NVIDIA RTX 3050 Mobile (4 GB VRAM), Intel Core i5-12500H, 16 GB RAM, Python 3.10+, and Ollama v0.30.9.

```bash
# 1. Install dependencies and pull models
pip install -r requirements.txt
ollama pull gemma2:2b
ollama pull qwen3:1.7b
ollama pull llama3.2:1b

# 2. Build ChromaDB index from data/web/ (add timetable PDFs to data/jadwal/ if authorized)
python ingest.py

# 3. Run Streamlit UI or benchmark script
streamlit run app.py
python eval/evaluate.py --models gemma2:2b qwen3:1.7b llama3.2:1b --runs 3
```

## Data Availability

- Publicly included: 15 ground-truth questions and reference answers (`eval/ground_truth.csv`), all 135 model outputs (`results/model_outputs_135.csv`), human and judge scores (`results/evaluation_scores_135.csv`), aggregated result tables, and the 9 public university web text files (`data/web/`).
- Not publicly redistributed: the 13 semester timetable PDFs (`data/jadwal/`) provided by Universitas Pradita for this study due to institutional restrictions. They are available from the corresponding author upon reasonable request and institutional approval.

## License

Code is licensed under the [MIT License](LICENSE). Text excerpts in `data/web/` remain the property of Universitas Pradita.
