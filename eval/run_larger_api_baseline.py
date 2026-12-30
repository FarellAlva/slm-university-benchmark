"""
eval/run_larger_api_baseline.py
===============================
Runs Experiment 5 (Larger-Model API Baseline) across all 30 questions (Q01-Q30, 1 run, T=0.0)
using the EXACT same frozen RAG contexts (contexts_30.json) and EVAL_SYSTEM_PROMPT.

Reads API key ONLY from environment variable GOOGLE_AI_API_KEY (or GEMINI_API_KEY).
Never stores or logs any API key.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

GT_V2_PATH = EVAL_DIR / "ground_truth_v2.csv"
OUT_ROOT = (EVAL_DIR / "results" / "revision_v3") if (EVAL_DIR / "results" / "revision_v3").exists() else (EVAL_DIR.parent / "results" / "revision_v3")
CTX_PATH = OUT_ROOT / "contexts_30.json"
OUT_JSONL = OUT_ROOT / "all30_t00_larger_baseline.jsonl"

EVAL_SYSTEM_PROMPT = (
    "Kamu adalah asisten akademik AI Pradita University.\n"
    "Tugas: Jawab PERTANYAAN YANG DIAJUKAN berdasarkan KONTEKS yang diberikan.\n"
    "Jika konteks memuat jadwal perkuliahan, sebutkan SELURUH mata kuliah beserta jamnya secara lengkap.\n"
    "Jika konteks memuat rincian komponen (seperti biaya BPP, SKS, Student Service, atau jalur seleksi), sertakan rincian beserta totalnya secara ringkas.\n"
    "Untuk pertanyaan yang memuat skenario perhitungan matematis atau angka pada pertanyaan, hitung sesuai angka yang tertera di pertanyaan.\n"
    "Jika informasi tidak ada di konteks, jawab: 'Maaf sobat, saya tidak memiliki informasi tersebut.'\n"
    "Jawab langsung dan ringkas. Bahasa Indonesia. Gunakan tabel Markdown jika ada banyak data."
)

_EMBED_MODEL = None
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        import config
        log(f"[SemSim] Loading {config.EMBEDDING_MODEL}...")
        _EMBED_MODEL = SentenceTransformer(config.EMBEDDING_MODEL)
    return _EMBED_MODEL


def compute_semsim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    m = get_embed_model()
    emb = m.encode([a, b], normalize_embeddings=True)
    return round(max(0.0, min(1.0, float(emb[0] @ emb[1]))), 4)


def load_dataset():
    with GT_V2_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        out = []
        for r in csv.DictReader(f):
            r["id"] = int(r["id"])
            r["is_unanswerable"] = r["is_unanswerable"].strip().lower() == "true"
            out.append(r)
        return out


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add((r["model"], int(r["question_id"]), int(r["run_idx"])))
    return done


def call_google_ai(api_key: str, model_id: str, system_prompt: str, user_prompt: str, temperature: float = 0.0, use_sys_inst: bool = True):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    if use_sys_inst:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "topP": 0.9,
                "maxOutputTokens": 4096,
            },
        }
    else:
        combined = f"{system_prompt}\n\n---\n\n{user_prompt}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": combined}]}],
            "generationConfig": {
                "temperature": temperature,
                "topP": 0.9,
                "maxOutputTokens": 4096,
            },
        }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_text_and_usage(data: dict):
    cands = data.get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    thought_chars = 0
    ans_parts = []
    for p in parts:
        txt = p.get("text") or ""
        if p.get("thought"):
            thought_chars += len(txt.strip())
        else:
            ans_parts.append(txt)
    text = _THINK_RE.sub("", "".join(ans_parts)).strip()
    finish = cands[0].get("finishReason", "") if cands else ""
    usage = data.get("usageMetadata") or {}
    ptok = int(usage.get("promptTokenCount") or 0)
    ctok = int(usage.get("candidatesTokenCount") or 0)
    return text, thought_chars, finish, ptok, ctok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-4-31b-it")
    ap.add_argument("--runs", default="1", help="Comma-separated run indices, e.g. 1,2,3")
    ap.add_argument("--delay", type=float, default=4.5, help="Seconds between calls to respect free-tier RPM")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()
    runs = [int(x.strip()) for x in args.runs.split(",") if x.strip()]

    api_key = os.environ.get("GOOGLE_AI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: Set GOOGLE_AI_API_KEY or GEMINI_API_KEY in environment.")

    # Auto-detect whether model supports systemInstruction (with retry on transient 503/429)
    use_sys = True
    smoke_ok = False
    for satt in range(1, 7):
        try:
            t0 = time.perf_counter()
            d = call_google_ai(api_key, args.model, "Jawab 1 kalimat singkat.", "Ibu kota Indonesia?", 0.0, use_sys_inst=use_sys)
            dt = time.perf_counter() - t0
            txt, th, fin, pt, ct = extract_text_and_usage(d)
            log(f"[SMOKE OK use_sys={use_sys}] {dt:.2f}s | fin={fin} | think_chars={th} | resp={txt[:100]}")
            smoke_ok = True
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if e.code == 400 and use_sys and ("systemInstruction" in body or "Developer instruction" in body):
                log("[INFO] Model does not accept systemInstruction; falling back to prepended system prompt.")
                use_sys = False
                continue
            elif e.code in (429, 500, 502, 503, 504):
                wait = 10 * satt
                log(f"[SMOKE RETRY {satt}/6] HTTP {e.code} (transient), waiting {wait}s...")
                time.sleep(wait)
            else:
                log(f"[SMOKE HTTP {e.code}] {body[:500]}")
                raise SystemExit(1)
    if not smoke_ok:
        raise SystemExit("ERROR: Smoke test failed after retries (transient server overload).")

    if args.smoke_only:
        return

    dataset = load_dataset()
    contexts = json.loads(CTX_PATH.read_text(encoding="utf-8"))
    done = load_done(OUT_JSONL)
    pending = [(rn, q) for rn in runs for q in dataset if (args.model, q["id"], rn) not in done]
    log(f"=== STAGE 'all30_t00_larger_baseline': {args.model} | {len(pending)}/{len(runs)*len(dataset)} pending (runs={runs}) | T=0.0 | RAG=True ===")

    for idx, (rn, q) in enumerate(pending, 1):
        qid = q["id"]
        ctx_rec = contexts[str(qid)]
        ret_s = ctx_rec["retrieval_ms"] / 1000.0
        user_prompt = (
            f"KONTEKS:\n{ctx_rec['context']}\n\n"
            f"PERTANYAAN: {q['question']}\n\n"
            f"Jawab pertanyaan di atas berdasarkan konteks yang diberikan."
        )

        data = None
        gen_s = 0.0
        err_msg = ""
        attempts = 0
        for att in range(1, 6):
            attempts = att
            try:
                t0 = time.perf_counter()
                data = call_google_ai(api_key, args.model, EVAL_SYSTEM_PROMPT, user_prompt, 0.0, use_sys_inst=use_sys)
                gen_s = time.perf_counter() - t0
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")
                err_msg = f"HTTP {e.code}: {body[:200]}"
                wait = 20 * att if e.code == 429 else 5 * att
                log(f"  [RETRY {att}/5] Q{qid:02d} r{rn} HTTP {e.code}, waiting {wait}s...")
                time.sleep(wait)
            except Exception as e:
                err_msg = str(e)
                log(f"  [RETRY {att}/5] Q{qid:02d} r{rn} error: {e}")
                time.sleep(5 * att)

        if data is None:
            row = {
                "stage": "all30_t00_larger_baseline",
                "model": args.model,
                "provider": "google_ai_studio_api",
                "question_id": qid,
                "run_idx": rn,
                "status": "failed",
                "error": err_msg,
                "timestamp": datetime.now().isoformat(),
            }
        else:
            ans, th_chars, fin, ptok, ctok = extract_text_and_usage(data)
            sim = compute_semsim(ans, q["reference_answer"]) if ans else 0.0
            tps = round(ctok / gen_s, 2) if gen_s > 0 and ctok > 0 else 0.0
            e2e_s = round(gen_s + ret_s, 3)
            row = {
                "stage": "all30_t00_larger_baseline",
                "model": args.model,
                "provider": "google_ai_studio_api",
                "system_instruction_mode": "native" if use_sys else "prepended",
                "temperature": 0.0,
                "use_rag": True,
                "split": q["split"],
                "is_unanswerable": q["is_unanswerable"],
                "question_id": qid,
                "run_idx": rn,
                "seed": rn,
                "attempts": attempts,
                "status": "ok",
                "question": q["question"],
                "category": q["category"],
                "complexity": q["complexity"],
                "reference_answer": q["reference_answer"],
                "answer": ans,
                "semantic_similarity_me5": sim,
                "generation_latency_s": round(gen_s, 3),
                "retrieval_latency_s": round(ret_s, 4),
                "end_to_end_latency_s": e2e_s,
                "throughput_tps": tps,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "thinking_observed": th_chars > 0,
                "truncated": fin == "MAX_TOKENS",
                "done_reason": fin,
                "timestamp": datetime.now().isoformat(),
            }
            log(f"  [{idx:2d}/{len(pending):2d}] {args.model} Q{qid:02d} r{rn} | gen={gen_s:5.2f}s e2e={e2e_s:5.2f}s | tok={ctok:4d} | sim={sim:.3f} | fin={fin}")

        with OUT_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        if idx < len(pending):
            time.sleep(args.delay)

    log("LARGER API BASELINE FINISHED.")


if __name__ == "__main__":
    main()
