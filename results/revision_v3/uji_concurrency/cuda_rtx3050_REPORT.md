# Pilot Multi-User Concurrency & GPU Offload Benchmark (4 GiB RTX 3050 CUDA)

- **Timestamp:** `2026-12-24T16:50:33.350585`
- **Runtime:** Ollama `v0.30.9` (`OLLAMA_VULKAN=0`, `OLLAMA_NUM_PARALLEL=default (auto)` — serialized 1-slot queuing on 4 GiB VRAM)
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` total VRAM; idle baseline `0 MiB`)
- **Workload:** 4 representative real RAG queries (`Q01`, `Q07`, `Q13`, `Q20`) from `contexts_30.json` using the frozen `EVAL_SYSTEM_PROMPT` (`T = 0.0`, `top_p = 0.9`, `num_ctx = 4096`, `num_predict = 4096`; 36 requests total).

> **Interpretation Note:** Per-request completion timestamps at `C = 4` (e.g., `gemma2:2b`: `2.37 s → 4.14 s → 5.55 s → 7.50 s`, unchanged decode speed `63.3 tok/s`) confirm strictly serialized 1-slot GPU execution. Shorter batch wall time at `C = 4` (`7.50 s`) vs. `C = 1` (`10.55 s`) reflects warm KV prompt-prefix caching across consecutive waves (`prompt_eval` dropping from `1.79 s` cold at `C = 1` to `0.23 s` warm at `C = 4`), amortized `~0.48 s` load checks across queued threads, and `29` fewer output tokens on `Q07` (`101` vs. `130`), rather than parallel multi-slot GPU batching.

## Summary Results Table (All 3 Local SLMs × Concurrency `C = 1, 2, 4`)

| Model | Concurrency (C) | Success | E2E Mean (s) | E2E Median (s) | E2E p95 (s) | E2E Max (s) | Scaling vs C=1 | Queue Wait Mean (s) | Single-Req Speed (t/s) | Aggregate Throughput (t/s) | Req/Min | Ollama VRAM (MiB) | GPU Offload | Peak nvidia-smi VRAM (MiB) | Mean / Peak GPU Util (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3:1.7b` | 1 | 4/4 | 2.58 | 2.82 | 3.12 | 3.14 | 1.00x | 0.00 | 97.90 | 61.89 | 25.39 | 1623.7 | 100.0% | 1721 | 69.7% / 100% |
| `qwen3:1.7b` | 2 | 4/4 | 3.13 | 3.25 | 4.18 | 4.21 | 1.21x | 0.01 | 97.70 | 73.27 | 30.48 | 1623.7 | 100.0% | 1721 | 76.2% / 95% |
| `qwen3:1.7b` | 4 | 4/4 | 5.20 | 5.12 | 7.29 | 7.52 | 2.01x | 0.00 | 97.73 | 79.40 | 33.03 | 1623.7 | 100.0% | 1721 | 77.2% / 92% |
| `gemma2:2b` | 1 | 4/4 | 2.86 | 2.95 | 3.06 | 3.07 | 1.00x | 0.02 | 64.06 | 37.05 | 22.74 | 1831.3 | 100.0% | 2125 | 60.5% / 99% |
| `gemma2:2b` | 2 | 4/4 | 3.31 | 3.32 | 4.47 | 4.55 | 1.16x | 0.00 | 63.32 | 44.82 | 29.88 | 1831.3 | 100.0% | 2125 | 57.1% / 80% |
| `gemma2:2b` | 4 | 4/4 | 5.11 | 5.11 | 7.47 | 7.76 | 1.79x | 0.01 | 63.33 | 47.97 | 31.98 | 1831.3 | 100.0% | 2125 | 62.6% / 79% |
| `llama3.2:1b` | 1 | 4/4 | 1.87 | 2.05 | 2.33 | 2.35 | 1.00x | 0.01 | 113.23 | 82.48 | 36.32 | 1444.4 | 100.0% | 1529 | 77.1% / 96% |
| `llama3.2:1b` | 2 | 4/4 | 2.37 | 2.17 | 3.86 | 4.06 | 1.27x | 0.01 | 113.98 | 101.11 | 38.27 | 1444.4 | 100.0% | 1529 | 87.6% / 92% |
| `llama3.2:1b` | 4 | 4/4 | 3.45 | 3.25 | 5.90 | 6.27 | 1.84x | 0.01 | 114.02 | 105.12 | 39.79 | 1444.4 | 100.0% | 1529 | 79.7% / 92% |
