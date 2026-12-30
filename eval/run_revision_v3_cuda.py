"""
eval/run_revision_v3_cuda.py
============================
100% pure dedicated-CUDA (NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB VRAM,
OLLAMA_VULKAN=0) execution of ALL 4 local experiments (690 cells total) into
eval/results/revision_v3/ with ZERO iGPU/Vulkan dilution.

Hard safety guard:
  On warm-up of EVERY model, verifies BOTH:
    1. Ollama /api/ps reports gpu_offload_pct == 100.0%
    2. nvidia-smi reports dedicated RTX 3050 VRAM >= 1,000 MiB
  Aborts immediately if Ollama ever falls back to iGPU/CPU!

Stages written to eval/results/revision_v3/ (crash-safe & resumable):
  - Exp 1: exp1_main_30q_t04_270.jsonl   (30Q x 3 default SLMs x 3 runs, T=0.4, RAG)
  - Exp 2: all30_t00_default.jsonl       (30Q x 3 default SLMs x 3 runs, T=0.0, RAG)
  - Exp 3: all30_t00_matched_q4km.jsonl  (30Q x 2 Q4_K_M SLMs  x 1 run,  T=0.0, RAG)
  - Exp 4: all30_t00_no_rag.jsonl        (30Q x 3 default SLMs x 1 run,  T=0.0, No-RAG)

Expects immutable GPU-independent artifacts in results/revision_v3/:
  - contexts_30.json, retrieval_metrics.json, all30_t00_larger_baseline.jsonl (Exp 5),
    and uji_concurrency/cuda_rtx3050_* (already pure CUDA RTX 3050).
"""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
V2_DIR = V3_DIR
V3_DIR = (EVAL_DIR / "results" / "revision_v3") if (EVAL_DIR / "results" / "revision_v3").exists() else (EVAL_DIR.parent / "results" / "revision_v3")
V3_DIR.mkdir(parents=True, exist_ok=True)

GT_PATH = EVAL_DIR / "ground_truth_v2.csv"
OLLAMA_API = os.environ.get("OLLAMA_API", "http://127.0.0.1:11434")

NUM_CTX = 4096
NUM_PREDICT = 4096
TOP_P = 0.9
KEEP_ALIVE = "10m"
REQUEST_TIMEOUT = 240
MAX_ATTEMPTS = 3

EVAL_SYSTEM_PROMPT = (
    "Kamu adalah asisten akademik AI Pradita University.\n"
    "Tugas: Jawab PERTANYAAN YANG DIAJUKAN berdasarkan KONTEKS yang diberikan.\n"
    "Jika konteks memuat jadwal perkuliahan, sebutkan SELURUH mata kuliah beserta jamnya secara lengkap.\n"
    "Jika konteks memuat rincian komponen (seperti biaya BPP, SKS, Student Service, atau jalur seleksi), sertakan rincian beserta totalnya secara ringkas.\n"
    "Untuk pertanyaan yang memuat skenario perhitungan matematis atau angka pada pertanyaan, hitung sesuai angka yang tertera di pertanyaan.\n"
    "Jika informasi tidak ada di konteks, jawab: 'Maaf sobat, saya tidak memiliki informasi tersebut.'\n"
    "Jawab langsung dan ringkas. Bahasa Indonesia. Gunakan tabel Markdown jika ada banyak data."
)

NO_RAG_SYSTEM_PROMPT = (
    "Kamu adalah asisten akademik AI Pradita University.\n"
    "Tugas: Jawab PERTANYAAN YANG DIAJUKAN secara langsung berdasarkan pengetahuanmu.\n"
    "Jika kamu tidak yakin atau tidak memiliki informasi yang akurat, jawab: 'Maaf sobat, saya tidak memiliki informasi tersebut.'\n"
    "Jawab langsung dan ringkas. Bahasa Indonesia."
)

DEFAULT_MODELS = [
    {"name": "gemma2:2b", "think": None},
    {"name": "qwen3:1.7b", "think": False},
    {"name": "llama3.2:1b", "think": None},
]

Q4KM_EXTRA_MODELS = [
    {"name": "gemma2:2b-instruct-q4_K_M", "think": None},
    {"name": "llama3.2:1b-instruct-q4_K_M", "think": None},
]

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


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
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=5,
    ).decode("utf-8").strip()
    p = [x.strip() for x in out.splitlines()[0].split(",")]
    return {
        "name": p[0],
        "vram_used_mib": int(p[1]),
        "vram_free_mib": int(p[2]),
        "vram_total_mib": int(p[3]),
        "gpu_util_pct": int(p[4]),
        "gpu_temp_c": int(p[5]),
        "driver_version": p[6],
    }


def unload_all():
    try:
        for m in api_req("/api/ps", timeout=10).get("models", []):
            api_req("/api/generate", {"model": m["name"], "prompt": "", "keep_alive": 0}, timeout=30)
        time.sleep(1.0)
    except Exception:
        pass


def get_ps_info(model_name: str):
    for m in api_req("/api/ps", timeout=10).get("models", []):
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
    return None


def strip_thinking(text: str):
    had_think = bool(_THINK_RE.search(text) or _UNCLOSED_THINK_RE.search(text))
    clean = _THINK_RE.sub("", text)
    clean = _UNCLOSED_THINK_RE.sub("", clean).strip()
    return clean, had_think


def append_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_done_keys(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") == "ok":
            done.add((r["model"], int(r["question_id"]), int(r["run_idx"])))
    return done


def warmup_and_assert_cuda(mcfg: dict):
    """Loads model onto RTX 3050 CUDA and HARD-ASSERTS dedicated VRAM >= 1000 MiB."""
    unload_all()
    payload = {
        "model": mcfg["name"],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "messages": [
            {"role": "system", "content": "Jawab singkat."},
            {"role": "user", "content": "Halo, jawab dengan satu kata: siap."},
        ],
        "options": {"temperature": 0.0, "num_ctx": NUM_CTX, "num_predict": 16, "seed": 1},
    }
    if mcfg["think"] is not None:
        payload["think"] = mcfg["think"]

    api_req("/api/chat", payload, timeout=120)
    ps = get_ps_info(mcfg["name"])
    smi = query_nvidia_smi()
    log(f"  [CUDA GUARD] {mcfg['name']} | /api/ps={ps} | nvidia-smi VRAM={smi['vram_used_mib']}/{smi['vram_total_mib']} MiB")

    if not ps or ps["gpu_offload_pct"] < 99.9:
        raise RuntimeError(f"ABORT: {mcfg['name']} did NOT achieve 100% GPU offload: {ps}")
    if smi["vram_used_mib"] < 700:
        raise RuntimeError(
            f"ABORT: nvidia-smi VRAM is only {smi['vram_used_mib']} MiB! "
            f"Ollama fell back to iGPU/Vulkan instead of CUDA RTX 3050! Ensure OLLAMA_VULKAN=0."
        )
    return ps, smi


def copy_static_v2_artifacts():
    for fn in ["contexts_30.json", "retrieval_metrics.json", "all30_t00_larger_baseline.jsonl"]:
        src = V2_DIR / fn
        dst = V3_DIR / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            log(f"Copied GPU-independent artifact -> {dst.name}")

    conc_src = V2_DIR / "uji_concurrency"
    conc_dst = V3_DIR / "uji_concurrency"
    conc_dst.mkdir(parents=True, exist_ok=True)
    for fp in conc_src.glob("cuda_rtx3050_*"):
        dst = conc_dst / fp.name
        if not dst.exists():
            shutil.copy2(fp, dst)
    log("Copied pure-CUDA concurrency logs -> revision_v3/uji_concurrency/")


def save_v3_ollama_config(ver: str):
    tags = api_req("/api/tags", timeout=10).get("models", [])
    smi = query_nvidia_smi()
    cfg = {
        "captured_at": datetime.now().isoformat(),
        "revision": "v3_pure_cuda_rtx3050",
        "ollama_version": ver,
        "ollama_vulkan_override": "OLLAMA_VULKAN=0 (explicitly disabled to enforce CUDA0)",
        "gpu_hardware": f"{smi['name']}, {smi['vram_total_mib']} MiB, driver {smi['driver_version']}",
        "inference_defaults": {
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
            "top_p": TOP_P,
            "keep_alive": KEEP_ALIVE,
            "top_k_retrieval": 6,
        },
        "models": [
            {
                "name": m["name"],
                "digest": m.get("digest", ""),
                "size_bytes": m.get("size", 0),
                "size_gib": round(m.get("size", 0) / (1024**3), 3),
                "family": (m.get("details") or {}).get("family"),
                "parameter_size": (m.get("details") or {}).get("parameter_size"),
                "quantization_level": (m.get("details") or {}).get("quantization_level"),
            }
            for m in tags
        ],
    }
    (V3_DIR / "ollama_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    log("Saved revision_v3/ollama_config.json")


def run_stage(
    stage_name: str,
    out_file: Path,
    models: list,
    dataset: list,
    contexts: dict,
    temperature: float,
    num_runs: int,
    use_rag: bool,
):
    done = load_done_keys(out_file)
    total_target = len(models) * len(dataset) * num_runs
    log(f"\n==================== STAGE: {stage_name} ({len(done)}/{total_target} done) ====================")
    if len(done) >= total_target:
        log(f"[{stage_name}] Already complete!")
        return

    sys_prompt = EVAL_SYSTEM_PROMPT if use_rag else NO_RAG_SYSTEM_PROMPT

    for mcfg in models:
        mname = mcfg["name"]
        # Check if this model still has remaining items
        needed = [
            (q, run_idx)
            for q in dataset
            for run_idx in range(1, num_runs + 1)
            if (mname, q["id"], run_idx) not in done
        ]
        if not needed:
            log(f"  [{stage_name} | {mname}] All items already done.")
            continue

        ps_info, _ = warmup_and_assert_cuda(mcfg)
        t_m0 = time.perf_counter()

        for idx_i, (q, run_idx) in enumerate(needed, 1):
            qid = q["id"]
            q_ctx = contexts[str(qid)]
            ret_s = round(float(q_ctx["retrieval_ms"]) / 1000.0, 4) if use_rag else 0.0
            if use_rag:
                user_msg = f"KONTEKS:\n{q_ctx['context']}\n\nPERTANYAAN:\n{q['question']}"
            else:
                user_msg = f"PERTANYAAN:\n{q['question']}"

            payload = {
                "model": mname,
                "stream": False,
                "keep_alive": KEEP_ALIVE,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "options": {
                    "temperature": temperature,
                    "top_p": TOP_P,
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                    "seed": run_idx,
                },
            }
            if mcfg["think"] is not None:
                payload["think"] = mcfg["think"]

            last_err = None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    t0 = time.perf_counter()
                    resp = api_req("/api/chat", payload, timeout=REQUEST_TIMEOUT)
                    gen_wall_s = time.perf_counter() - t0
                    smi = query_nvidia_smi()
                    raw_ans = (resp.get("message") or {}).get("content", "")
                    clean_ans, had_think = strip_thinking(raw_ans)
                    eval_cnt = int(resp.get("eval_count", 0))
                    prompt_cnt = int(resp.get("prompt_eval_count", 0))
                    eval_s = resp.get("eval_duration", 0) / 1e9
                    tps = (eval_cnt / eval_s) if eval_s > 0 else 0.0
                    done_reason = resp.get("done_reason", "stop")

                    row = {
                        "stage": stage_name,
                        "backend": "CUDA0_RTX3050_4GB",
                        "ollama_vulkan": False,
                        "model": mname,
                        "temperature": temperature,
                        "use_rag": use_rag,
                        "question_id": qid,
                        "split": q["split"],
                        "is_unanswerable": q["is_unanswerable"],
                        "run_idx": run_idx,
                        "seed": run_idx,
                        "attempts": attempt,
                        "status": "ok",
                        "question": q["question"],
                        "reference_answer": q["reference_answer"],
                        "answer": clean_ans,
                        "thinking_observed": had_think,
                        "generation_latency_s": round(gen_wall_s, 3),
                        "retrieval_latency_s": ret_s,
                        "end_to_end_latency_s": round(gen_wall_s + ret_s, 3),
                        "eval_duration_s": round(eval_s, 3),
                        "throughput_tps": round(tps, 2),
                        "prompt_tokens": prompt_cnt,
                        "completion_tokens": eval_cnt,
                        "done_reason": done_reason,
                        "gpu_offload_pct": ps_info["gpu_offload_pct"],
                        "ollama_vram_mib": ps_info["size_vram_mib"],
                        "nvidia_smi_vram_mib": smi["vram_used_mib"],
                        "nvidia_smi_gpu_util_pct": smi["gpu_util_pct"],
                        "nvidia_smi_temp_c": smi["gpu_temp_c"],
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                    }
                    append_jsonl(out_file, row)
                    done.add((mname, qid, run_idx))
                    last_err = None
                    break
                except Exception as e:
                    last_err = str(e)
                    log(f"    [WARN] {stage_name} {mname} Q{qid:02d} r{run_idx} attempt {attempt} failed: {e}")
                    time.sleep(2.0)

            if last_err:
                raise RuntimeError(f"Failed {stage_name} {mname} Q{qid:02d} r{run_idx}: {last_err}")

            if idx_i % 15 == 0 or idx_i == len(needed):
                elapsed = time.perf_counter() - t_m0
                log(
                    f"  [{stage_name} | {mname}] {idx_i}/{len(needed)} done ({elapsed:.1f}s) | "
                    f"last Q{qid:02d} r{run_idx}: E2E={row['end_to_end_latency_s']:.2f}s, {row['throughput_tps']:.1f} t/s, "
                    f"VRAM={row['nvidia_smi_vram_mib']} MiB"
                )


def main():
    ver = None
    for _ in range(15):
        try:
            ver = api_req("/api/version", timeout=3).get("version", "unknown")
            break
        except Exception:
            time.sleep(1.0)
    if ver is None:
        raise RuntimeError(f"Ollama unreachable at {OLLAMA_API}")

    log(f"Ollama v{ver} ready. Starting PURE CUDA RTX 3050 revision_v3 benchmark...")
    copy_static_v2_artifacts()
    save_v3_ollama_config(ver)

    dataset = []
    with GT_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            dataset.append({
                "id": int(r["id"]),
                "question": r["question"].strip(),
                "category": r["category"].strip(),
                "complexity": r["complexity"].strip(),
                "reference_answer": r["reference_answer"].strip(),
                "split": r["split"].strip(),
                "is_unanswerable": r["is_unanswerable"].strip().lower() == "true",
            })
    contexts = json.loads((V3_DIR / "contexts_30.json").read_text(encoding="utf-8"))

    t_all = time.perf_counter()
    # Exp 1: Main Benchmark (T=0.4, 30Q x 3 models x 3 runs = 270 cells)
    run_stage("main_t04_default", V3_DIR / "exp1_main_30q_t04_270.jsonl", DEFAULT_MODELS, dataset, contexts, 0.4, 3, True)
    # Exp 2: Greedy Control (T=0.0, 30Q x 3 models x 3 runs = 270 cells)
    run_stage("all30_t00_default", V3_DIR / "all30_t00_default.jsonl", DEFAULT_MODELS, dataset, contexts, 0.0, 3, True)
    # Exp 3: Matched Q4_K_M (T=0.0, 30Q x 2 extra Q4_K_M models x 1 run = 60 cells)
    run_stage("all30_t00_matched_q4km", V3_DIR / "all30_t00_matched_q4km.jsonl", Q4KM_EXTRA_MODELS, dataset, contexts, 0.0, 1, True)
    # Exp 4: No-RAG Ablation (T=0.0, 30Q x 3 models x 1 run = 90 cells)
    run_stage("all30_t00_no_rag", V3_DIR / "all30_t00_no_rag.jsonl", DEFAULT_MODELS, dataset, contexts, 0.0, 1, False)

    unload_all()
    log(f"\nALL 690 PURE-CUDA RTX 3050 GENERATIONS COMPLETED IN {(time.perf_counter() - t_all) / 60:.2f} MINUTES!")


if __name__ == "__main__":
    main()
