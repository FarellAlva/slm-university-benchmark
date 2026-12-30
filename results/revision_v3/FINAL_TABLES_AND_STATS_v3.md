# Final Deterministic Statistics Report — JUTI Revision v3 (Pure CUDA RTX 3050)

> Generated deterministically by `eval/analyze_results_v3.py` across all **780** model outputs (690 pure dedicated CUDA0 RTX 3050 4 GB + 90 Cloud API), **270** human ratings (3 blind raters × 90 Run-1 items), and **1,104** blind dual-LLM judge evaluations (552 unique items × 2 judges).

## 1. Multi-Rater Human Reliability & COI Audit (`N = 90` Run-1 items)
- **3-Rater `ICC(2,1)`** = `0.9816` | **`ICC(2,k)`** = `0.9938` | **Krippendorff's α** = `0.9815`
- **External-Only (Rater 2 BINUS vs Rater 3 Gunadarma)**: `ICC(2,1)` = `0.9879`, `ICC(2,2)` = `0.9939`
- **Affiliation Audit (`Rater 1` Internal vs External Mean)**: `65.03` vs `68.68` (Δ = `-3.65`, paired t = `-6.151`, **p = `0.0000`**, Wilcoxon p = `0.0000`)

## 2. Judge Validation & Exp 1 Main Benchmark (`T = 0.4`, 30Q)
- **Cross-Judge (552 unique)**: r = `0.9841`, rho = `0.9808`, MAE = `3.72`
- **vs 3-Human Consensus (90 Run-1)**: Claude r = `0.9842` (MAE `4.28`), Neon r = `0.9856` (MAE `4.87`), **Dual r = `0.9875`** (rho = `0.9791`, MAE = `4.27`)
- **3-Human Consensus (`N=90`)**: `gemma2:2b` = **83.81** [75.72, 90.65], `qwen3:1.7b` = **78.13** [65.83, 88.87], `llama3.2:1b` = **40.44** [29.64, 51.36]
  - `qwen3 - gemma2`: Δ = **-5.68** [-18.05, 5.87], p_t = `0.3624`, p_W = `0.3395` (NOT significant)
  - `gemma2 - llama3.2`: Δ = **+43.37**, p_t = `7.56e-08` | `qwen3 - llama3.2`: Δ = **+37.70**, p_t = `3.12e-05`
- **Dual-Judge (`N=270`)**: `gemma2:2b` = **84.58** [78.06, 90.33], `qwen3:1.7b` = **79.26** [70.52, 86.92], `llama3.2:1b` = **49.44** [41.27, 57.73]
  - `qwen3 - gemma2`: Δ = **-5.32** [-13.17, 2.2], p_t = `0.1887`, p_W = `0.2206`
- **CUDA E2E Latency (`N=270`)**: `qwen3:1.7b` = **2.46s**, `gemma2:2b` = **2.84s**, `llama3.2:1b` = **3.6s** (`qwen3 - gemma2` = `-0.38s`, p_t = `0.01264`, p_W = `0.00202`; vs Cloud API 3.90s: `qwen3` p = `0.0003627`, `gemma2` p = `0.00879`)

## 3. Borderline Within-Question Agreement & Self-Preference
- **All 90 pairs**: r(Δ) = `0.9837`, MAE(Δ) = `6.18`, winner concordance (|Δ|>=5) = `100.0%` (68/68)
- **Close pair `qwen3 vs gemma2` (30 Qs)**: r(Δ) = `0.9899`, rho(Δ) = `0.9469`, MAE(Δ) = `4.28`, winner concordance = `100.0%` (15/15)
- **Strict borderline (|Δ_human| <= 15, n=39)**: r(Δ) = `0.9164`, MAE(Δ) = `2.75`

## 4. Embedding Proxy Audit (`mE5-base` vs Independent `MPNet`)
- **On 90 Run-1 vs 3-Human**: `mE5` r = `-0.0170` (range `[0.7587, 0.9827]`) vs `MPNet` r = `0.1802` (range `[0.1016, 0.9633]`)
- **On 270 Responses vs Dual-Judge**: `mE5` r = `-0.0050` (FP=34) vs `MPNet` r = `0.1861` (FP=19)

## 5. Key Paired Ablation Effects (30Q Means, 10k Bootstrap)
- **RAG Gain (Exp 2 - Exp 4)**: `gemma2` = **+38.30** (p = `2.84e-08`); `qwen3` = **+38.61** (p = `3.68e-08`); `llama3.2` = **+16.99** (p = `0.0264`)
- **Quantization (Q4_K_M - Default, T=0.0)**: `gemma2` = `-1.03` (p = `0.7857`); `llama3.2` = `-1.65` (p = `0.7767`); `gemma2-Q4KM vs qwen3-Q4KM` = `+2.88` (p = `0.5112`)
- **Commercial Cloud API Gap (`gemini-3.5-flash-lite` 90.68)**: vs `gemma2-T0.0` (85.06) = `+5.62` (p_t = `0.2954`, p_W = `0.0240`); vs `gemma2-Q4KM` (84.03) = `+6.64` (p_t = `0.0752`, p_W = `0.0061`); vs `qwen3-T0.0` (81.16) = `+9.52` (p_t = `0.0901`, p_W = `0.0074`)
