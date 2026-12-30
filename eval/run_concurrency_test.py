"""
eval/run_concurrency_test.py
============================
Empirical multi-user concurrency & GPU offload benchmark on local Ollama
(NVIDIA GeForce RTX 3050 4 GB VRAM) addressing Reviewer 2 (R2-R2).

Tests all 3 default SLMs (qwen3:1.7b, gemma2:2b, llama3.2:1b) across
concurrency levels C = 1, 2, 4 using 4 representative real RAG queries
from contexts_30.json with the frozen EVAL_SYSTEM_PROMPT (T = 0.0, top_p = 0.9,
num_ctx = 4096, num_predict = 4096).

Outputs saved to: results/revision_v3/uji_concurrency/
  - concurrency_raw_requests.jsonl
  - concurrency_gpu_trace.csv
  - concurrency_summary.json
  - CONCURRENCY_REPORT.md
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REV_DIR = (EVAL_DIR / "results" / "revision_v3") if (EVAL_DIR / "results" / "revision_v3").exists() else (EVAL_DIR.parent / "results" / "revision_v3")
OUT_DIR = REV_DIR / "uji_concurrency"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_API = os.environ.get("OLLAMA_API", "http://127.0.0.1:11434")
CTX_PATH = REV_DIR / "contexts_30.json"

NUM_CTX = 4096
NUM_PREDICT = 4096
TOP_P = 0.9
TEMPERATURE = 0.0
KEEP_ALIVE = "10m"
REQUEST_TIMEOUT = 300

EVAL_SYSTEM_PROMPT = (
    "Kamu adalah asisten akademik AI Pradita University.\n"
    "Tugas: Jawab PERTANYAAN YANG DIAJUKAN berdasarkan KONTEKS yang diberikan.\n"
    "Jika konteks memuat jadwal perkuliahan, sebutkan SELURUH mata kuliah beserta jamnya secara lengkap.\n"
    "Jika konteks memuat rincian komponen (seperti biaya BPP, SKS, Student Service, atau jalur seleksi), sertakan rincian beserta totalnya secara ringkas.\n"
    "Untuk pertanyaan yang memuat skenario perhitungan matematis atau angka pada pertanyaan, hitung sesuai angka yang tertera di pertanyaan.\n"
    "Jika informasi tidak ada di konteks, jawab: 'Maaf sobat, saya tidak memiliki informasi tersebut.'\n"
    "Jawab langsung dan ringkas. Bahasa Indonesia. Gunakan tabel Markdown jika ada banyak data."
)

# 4 representative queries spanning Single-Fact (Q01, Q07), Arithmetic (Q13), and Held-Out Colloquial (Q20)
WORKLOAD_QIDS = [1, 7, 13, 20]

MODELS = [
    {"name": "qwen3:1.7b", "think": False},
    {"name": "gemma2:2b", "think": None},
    {"name": "llama3.2:1b", "think": None},
]

CONCURRENCY_LEVELS = [1, 2, 4]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def api_req(path: str, payload=None, timeout: int = REQUEST_TIMEOUT):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        OLLAMA_API + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def query_nvidia_smi():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
        ).decode("utf-8").strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "vram_used_mib": int(parts[0]),
            "vram_free_mib": int(parts[1]),
            "vram_total_mib": int(parts[2]),
            "gpu_util_pct": int(parts[3]),
            "gpu_temp_c": int(parts[4]),
        }
    except Exception:
        return None


class GpuMonitor:
    def __init__(self, model_name: str, concurrency: int, wave_idx: int, interval_s: float = 0.5):
        self.model_name = model_name
        self.concurrency = concurrency
        self.wave_idx = wave_idx
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            s = query_nvidia_smi()
            if s:
                s["timestamp"] = datetime.now().isoformat(timespec="milliseconds")
                s["model"] = self.model_name
                s["concurrency"] = self.concurrency
                s["wave_idx"] = self.wave_idx
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)
        return self.samples


def unload_all_models():
    try:
        ps = api_req("/api/ps", timeout=10).get("models", [])
        for m in ps:
            api_req("/api/generate", {"model": m["name"], "prompt": "", "keep_alive": 0}, timeout=30)
        if ps:
            time.sleep(1.5)
    except Exception as e:
        log(f"Warning unloading models: {e}")


def get_ps_snapshot(model_name: str):
    try:
        ps = api_req("/api/ps", timeout=10).get("models", [])
        for m in ps:
            if m.get("name", "").startswith(model_name):
                sz = int(m.get("size", 0))
                sv = int(m.get("size_vram", 0))
                return {
                    "name": m.get("name"),
                    "size_mib": round(sz / (1024**2), 1),
                    "size_vram_mib": round(sv / (1024**2), 1),
                    "gpu_offload_pct": round(100.0 * sv / sz, 1) if sz > 0 else 0.0,
                    "context_length": m.get("context_length"),
                }
    except Exception:
        pass
    return None


def send_chat(model_cfg: dict, q_ctx: dict, seed: int = 42):
    user_content = f"KONTEKS:\n{q_ctx['context']}\n\nPERTANYAAN:\n{q_ctx['question']}"
    payload = {
        "model": model_cfg["name"],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "messages": [
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "options": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
            "seed": seed,
        },
    }
    if model_cfg["think"] is not None:
        payload["think"] = model_cfg["think"]

    t0 = time.perf_counter()
    try:
        resp = api_req("/api/chat", payload, timeout=REQUEST_TIMEOUT)
        wall_s = time.perf_counter() - t0
        total_s = resp.get("total_duration", 0) / 1e9
        load_s = resp.get("load_duration", 0) / 1e9
        prompt_eval_s = resp.get("prompt_eval_duration", 0) / 1e9
        eval_s = resp.get("eval_duration", 0) / 1e9
        eval_count = int(resp.get("eval_count", 0))
        prompt_count = int(resp.get("prompt_eval_count", 0))
        ret_s = float(q_ctx.get("retrieval_ms", 248.37)) / 1000.0
        queue_wait_s = max(0.0, wall_s - total_s)
        tps = (eval_count / eval_s) if eval_s > 0 else 0.0
        ans = (resp.get("message") or {}).get("content", "")
        return {
            "status": "ok",
            "question_id": q_ctx["question_id"],
            "retrieval_s": round(ret_s, 4),
            "wall_client_s": round(wall_s, 3),
            "e2e_client_s": round(wall_s + ret_s, 3),
            "ollama_total_s": round(total_s, 3),
            "ollama_load_s": round(load_s, 3),
            "ollama_prompt_eval_s": round(prompt_eval_s, 3),
            "ollama_eval_s": round(eval_s, 3),
            "queue_wait_s": round(queue_wait_s, 3),
            "prompt_tokens": prompt_count,
            "output_tokens": eval_count,
            "gen_tps": round(tps, 2),
            "answer_chars": len(ans),
        }
    except Exception as e:
        wall_s = time.perf_counter() - t0
        return {
            "status": "error",
            "question_id": q_ctx["question_id"],
            "wall_client_s": round(wall_s, 3),
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="default", help="Output filename prefix tag (e.g. cuda_rtx3050)")
    args = parser.parse_args()
    tag = args.tag

    # Wait briefly if Ollama daemon is still binding
    ver = None
    for _ in range(10):
        try:
            ver = api_req("/api/version", timeout=3).get("version", "unknown")
            break
        except Exception:
            time.sleep(1.0)
    if ver is None:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA_API}")

    gpu_baseline = query_nvidia_smi()
    log(f"Ollama v{ver} ready | GPU baseline: {gpu_baseline}")

    gt_questions = {}
    with (EVAL_DIR / "ground_truth_v2.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gt_questions[int(row["id"])] = row["question"]

    contexts = json.loads(CTX_PATH.read_text(encoding="utf-8"))
    workload = []
    for qid in WORKLOAD_QIDS:
        entry = dict(contexts[str(qid)])
        entry["question"] = gt_questions[qid]
        workload.append(entry)
    log("Workload queries: " + ", ".join(f"Q{q['question_id']:02d} ({q['split']})" for q in workload))

    raw_path = OUT_DIR / f"{tag}_raw_requests.jsonl"
    trace_path = OUT_DIR / f"{tag}_gpu_trace.csv"
    summary_path = OUT_DIR / f"{tag}_summary.json"
    md_path = OUT_DIR / f"{tag}_REPORT.md"

    all_records = []
    all_gpu_samples = []
    summary_rows = []
    model_meta = {}

    for mcfg in MODELS:
        mname = mcfg["name"]
        log(f"\n================ TESTING MODEL: {mname} ================")
        unload_all_models()

        # 1 warm-up call (measures cold load and loads weights into VRAM)
        log(f"[{mname}] Warm-up call (Q01)...")
        wu = send_chat(mcfg, workload[0], seed=42)
        ps_snap = get_ps_snapshot(mname)
        log(f"[{mname}] Warm-up done in {wu.get('wall_client_s')}s (load={wu.get('ollama_load_s')}s) | /api/ps={ps_snap}")
        model_meta[mname] = {
            "warmup_wall_s": wu.get("wall_client_s"),
            "cold_load_s": wu.get("ollama_load_s"),
            "ps_snapshot": ps_snap,
        }

        c1_e2e_mean = None

        for conc in CONCURRENCY_LEVELS:
            # Partition 4 queries into waves of size `conc`
            waves = [workload[i:i + conc] for i in range(0, len(workload), conc)]
            conc_reqs = []
            conc_gpu = []
            total_wave_wall_s = 0.0

            for w_idx, wave_qs in enumerate(waves, 1):
                mon = GpuMonitor(mname, conc, w_idx, interval_s=0.5)
                mon.start()
                t_w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as ex:
                    futs = {ex.submit(send_chat, mcfg, q_ctx, 42): q_ctx["question_id"] for q_ctx in wave_qs}
                    for fut in as_completed(futs):
                        res = fut.result()
                        res["model"] = mname
                        res["concurrency"] = conc
                        res["wave_idx"] = w_idx
                        res["timestamp"] = datetime.now().isoformat(timespec="seconds")
                        conc_reqs.append(res)
                        all_records.append(res)
                wave_wall_s = time.perf_counter() - t_w0
                total_wave_wall_s += wave_wall_s
                samples = mon.stop()
                conc_gpu.extend(samples)
                all_gpu_samples.extend(samples)

            ok = [r for r in conc_reqs if r["status"] == "ok"]
            e2e = [r["e2e_client_s"] for r in ok]
            wall = [r["wall_client_s"] for r in ok]
            otot = [r["ollama_total_s"] for r in ok]
            qwait = [r["queue_wait_s"] for r in ok]
            tps_list = [r["gen_tps"] for r in ok]
            tot_tok = sum(r["output_tokens"] for r in ok)
            agg_tps = round(tot_tok / total_wave_wall_s, 2) if total_wave_wall_s > 0 else 0.0
            rpm = round(60.0 * len(ok) / total_wave_wall_s, 2) if total_wave_wall_s > 0 else 0.0

            e2e_mean = float(np.mean(e2e)) if e2e else 0.0
            if conc == 1:
                c1_e2e_mean = e2e_mean
            scale = round(e2e_mean / c1_e2e_mean, 2) if (c1_e2e_mean and c1_e2e_mean > 0) else 1.0

            vram_vals = [s["vram_used_mib"] for s in conc_gpu]
            util_vals = [s["gpu_util_pct"] for s in conc_gpu]
            temp_vals = [s["gpu_temp_c"] for s in conc_gpu]

            row_sum = {
                "model": mname,
                "concurrency": conc,
                "n_ok": len(ok),
                "n_total": len(conc_reqs),
                "e2e_mean_s": round(e2e_mean, 2),
                "e2e_median_s": round(float(np.median(e2e)), 2) if e2e else 0.0,
                "e2e_p95_s": round(float(np.percentile(e2e, 95)), 2) if e2e else 0.0,
                "e2e_max_s": round(float(np.max(e2e)), 2) if e2e else 0.0,
                "ollama_total_mean_s": round(float(np.mean(otot)), 2) if otot else 0.0,
                "queue_wait_mean_s": round(float(np.mean(qwait)), 2) if qwait else 0.0,
                "single_req_tps_mean": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
                "total_wave_wall_s": round(total_wave_wall_s, 2),
                "total_output_tokens": tot_tok,
                "aggregate_system_tps": agg_tps,
                "throughput_req_per_min": rpm,
                "e2e_scaling_vs_c1": scale,
                "ollama_vram_mib": ps_snap["size_vram_mib"] if ps_snap else None,
                "gpu_offload_pct": ps_snap["gpu_offload_pct"] if ps_snap else None,
                "peak_vram_mib": int(max(vram_vals)) if vram_vals else None,
                "mean_gpu_util_pct": round(float(np.mean(util_vals)), 1) if util_vals else None,
                "peak_gpu_util_pct": int(max(util_vals)) if util_vals else None,
                "peak_gpu_temp_c": int(max(temp_vals)) if temp_vals else None,
            }
            summary_rows.append(row_sum)
            log(
                f"  [{mname} | C={conc}] ok={len(ok)}/{len(conc_reqs)} | "
                f"E2E mean={row_sum['e2e_mean_s']}s (p50={row_sum['e2e_median_s']}s, max={row_sum['e2e_max_s']}s, x{scale}) | "
                f"queue={row_sum['queue_wait_mean_s']}s | agg_tps={agg_tps} t/s | "
                f"peakVRAM={row_sum['peak_vram_mib']} MiB | offload={row_sum['gpu_offload_pct']}%"
            )

    # Save raw JSONL
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n", encoding="utf-8")

    # Save GPU trace CSV
    if all_gpu_samples:
        cols = ["timestamp", "model", "concurrency", "wave_idx", "vram_used_mib", "vram_free_mib", "vram_total_mib", "gpu_util_pct", "gpu_temp_c"]
        with trace_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(all_gpu_samples)

    # Save summary JSON
    out_obj = {
        "captured_at": datetime.now().isoformat(),
        "ollama_version": ver,
        "ollama_num_parallel_env": os.environ.get("OLLAMA_NUM_PARALLEL", "default (auto)"),
        "gpu_baseline": gpu_baseline,
        "workload_qids": WORKLOAD_QIDS,
        "workload_descriptions": [
            {"question_id": q["question_id"], "split": q["split"], "retrieval_ms": q["retrieval_ms"], "question": q["question"]}
            for q in workload
        ],
        "inference_params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
        "model_meta": model_meta,
        "summary": summary_rows,
    }
    summary_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save Markdown report
    lines = [
        "# Multi-User Concurrency & GPU Offload Benchmark (`R2-R2`)",
        "",
        f"- **Timestamp:** `{out_obj['captured_at']}`",
        f"- **Runtime:** Ollama `v{ver}` (`OLLAMA_NUM_PARALLEL={out_obj['ollama_num_parallel_env']}`)",
        f"- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`{gpu_baseline['vram_total_mib']} MiB` total VRAM; idle baseline `{gpu_baseline['vram_used_mib']} MiB`)",
        f"- **Workload:** 4 representative real RAG queries (`Q01`, `Q07`, `Q13`, `Q20`) from `contexts_30.json` using the frozen `EVAL_SYSTEM_PROMPT` (`T = 0.0`, `top_p = 0.9`, `num_ctx = 4096`, `num_predict = 4096`).",
        "",
        "## Summary Results Table (All 3 Local SLMs × Concurrency `C = 1, 2, 4`)",
        "",
        "| Model | Concurrency (C) | Success | E2E Mean (s) | E2E Median (s) | E2E p95 (s) | E2E Max (s) | Scaling vs C=1 | Queue Wait Mean (s) | Single-Req Speed (t/s) | Aggregate Throughput (t/s) | Req/Min | Ollama VRAM (MiB) | GPU Offload | Peak nvidia-smi VRAM (MiB) | Mean / Peak GPU Util (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['model']}` | {r['concurrency']} | {r['n_ok']}/{r['n_total']} | {r['e2e_mean_s']:.2f} | {r['e2e_median_s']:.2f} | "
            f"{r['e2e_p95_s']:.2f} | {r['e2e_max_s']:.2f} | {r['e2e_scaling_vs_c1']:.2f}x | {r['queue_wait_mean_s']:.2f} | "
            f"{r['single_req_tps_mean']:.2f} | {r['aggregate_system_tps']:.2f} | {r['throughput_req_per_min']:.2f} | "
            f"{r['ollama_vram_mib']} | {r['gpu_offload_pct']}% | {r['peak_vram_mib']} | {r['mean_gpu_util_pct']}% / {r['peak_gpu_util_pct']}% |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nDONE! Saved all outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
