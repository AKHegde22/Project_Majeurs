"""
Modal distributed evaluation harness for the Neuro-Symbolic SLM Research Framework.

Usage:
  1. Smoke test (prepares datasets, verifies downloads, runs 3 Qs on Llama-3-8B):
       modal run Project_Majeurs/modal_eval.py --mode smoke
  2. Full publication benchmark suite (100 HotpotQA + 50 2WikiMultiHopQA,
     6 models from 1.2B to 8B, 5 methods/ablations, grammar overhead, CPU profile):
       modal run Project_Majeurs/modal_eval.py --mode full
  3. Pull all results from Modal volume into local ./results/:
       modal run Project_Majeurs/modal_eval.py --mode sync
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "ns-deep-research-eval"
VOLUME_NAME = "ns-deep-research-vol"
VOL_MOUNT = "/vol"

LOCAL_FRAMEWORK_PATH = str(Path(__file__).resolve().parent / "framework.py")
LOCAL_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# GPU image with prebuilt CUDA 12.4 wheel for llama-cpp-python
gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("libgomp1", "git", "curl")
    .pip_install(
        "huggingface_hub>=0.25.0",
        "datasets>=2.20.0",
        "psutil>=5.9.0",
    )
    .run_commands(
        "pip install --no-cache-dir --only-binary=llama-cpp-python "
        "llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124"
    )
    .add_local_file(LOCAL_FRAMEWORK_PATH, remote_path="/root/framework.py")
)

# Lightweight CPU image for dataset preparation, model caching, and Edge CPU profiling
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1", "build-essential", "cmake")
    .pip_install(
        "huggingface_hub>=0.25.0",
        "datasets>=2.20.0",
        "psutil>=5.9.0",
    )
    .run_commands(
        "pip install --no-cache-dir llama-cpp-python "
        "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
    )
    .add_local_file(LOCAL_FRAMEWORK_PATH, remote_path="/root/framework.py")
)

# ---------------------------------------------------------------------------
# Model Registry (All Public, Ungated 4-bit Q4_K_M GGUF Models)
# ---------------------------------------------------------------------------

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "llama3_8b": {
        "display": "Llama-3-8B-Instruct",
        "params_b": 8.0,
        "repo_id": "bartowski/Meta-Llama-3-8B-Instruct-GGUF",
        "filename": "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
    },
    "mistral_7b": {
        "display": "Mistral-7B-Instruct-v0.2",
        "params_b": 7.2,
        "repo_id": "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
        "filename": "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    },
    "phi35_mini": {
        "display": "Phi-3.5-mini-instruct",
        "params_b": 3.8,
        "repo_id": "bartowski/Phi-3.5-mini-instruct-GGUF",
        "filename": "Phi-3.5-mini-instruct-Q4_K_M.gguf",
    },
    "gemma2_2b": {
        "display": "Gemma-2-2B-it",
        "params_b": 2.6,
        "repo_id": "bartowski/gemma-2-2b-it-GGUF",
        "filename": "gemma-2-2b-it-Q4_K_M.gguf",
    },
    "qwen25_1.5b": {
        "display": "Qwen2.5-1.5B-Instruct",
        "params_b": 1.5,
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
    "llama32_1b": {
        "display": "Llama-3.2-1B-Instruct",
        "params_b": 1.2,
        "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF",
        "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    },
}


# ---------------------------------------------------------------------------
# Helpers: Dataset Preparation & Model Download
# ---------------------------------------------------------------------------

def _extract_context_and_gold(sample: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Handles both HF dict-style and list-style HotpotQA/2Wiki schemas."""
    ctx = sample["context"]
    passages: List[Tuple[str, str]] = []
    if isinstance(ctx, dict):
        titles = ctx.get("title", [])
        sents_list = ctx.get("sentences", [])
        for title, sents in zip(titles, sents_list):
            text = " ".join(s.strip() for s in sents) if isinstance(sents, list) else str(sents)
            passages.append((str(title).strip(), text.strip()))
    elif isinstance(ctx, list):
        for item in ctx:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                title, sents = item
                text = " ".join(s.strip() for s in sents) if isinstance(sents, list) else str(sents)
                passages.append((str(title).strip(), text.strip()))

    sf = sample.get("supporting_facts", {})
    gold_titles: List[str] = []
    if isinstance(sf, dict):
        gold_titles = sorted(set(str(t).strip() for t in sf.get("title", [])))
    elif isinstance(sf, list):
        gold_titles = sorted(set(str(item[0]).strip() for item in sf if isinstance(item, (list, tuple)) and item))
    return passages, gold_titles


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol}, timeout=600)
def prepare_datasets(seed: int = 42) -> Dict[str, Any]:
    """Download and cache deterministic 100 HotpotQA + 50 2WikiMultiHopQA subsets."""
    from datasets import load_dataset

    ds_dir = Path(VOL_MOUNT) / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    # 1. HotpotQA (validation, distractor) - 100 questions
    hp_path = ds_dir / "hotpotqa_100.json"
    if not hp_path.exists():
        print("[DATA] Downloading hotpotqa/hotpot_qa (distractor, validation)...")
        hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        indices = list(range(len(hp)))
        random.Random(seed).shuffle(indices)
        chosen = indices[:100]

        questions = []
        corpus_map: Dict[str, str] = {}
        for idx in chosen:
            row = hp[idx]
            passages, gold_titles = _extract_context_and_gold(row)
            for title, text in passages:
                if title not in corpus_map or len(text) > len(corpus_map[title]):
                    corpus_map[title] = text
            questions.append({
                "id": str(row.get("id", f"hp_{idx}")),
                "question": str(row["question"]).strip(),
                "answer": str(row["answer"]).strip(),
                "type": str(row.get("type", "unknown")),
                "level": str(row.get("level", "unknown")),
                "gold_titles": gold_titles,
            })

        payload = {
            "name": "hotpotqa_100",
            "seed": seed,
            "num_questions": len(questions),
            "num_passages": len(corpus_map),
            "corpus": [[t, txt] for t, txt in sorted(corpus_map.items())],
            "questions": questions,
        }
        hp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[DATA] Saved {hp_path}: {len(questions)} Qs, {len(corpus_map)} unique Wikipedia passages.")
    else:
        payload = json.loads(hp_path.read_text(encoding="utf-8"))
        print(f"[DATA] Cached {hp_path}: {payload['num_questions']} Qs, {payload['num_passages']} passages.")
    summary["hotpotqa_100"] = {"questions": payload["num_questions"], "passages": payload["num_passages"]}

    # 2. 2WikiMultiHopQA (validation) - 50 questions
    tw_path = ds_dir / "2wiki_50.json"
    if not tw_path.exists():
        print("[DATA] Downloading framolfese/2WikiMultihopQA...")
        tw_all = load_dataset("framolfese/2WikiMultihopQA")
        split_name = "validation" if "validation" in tw_all else "train"
        tw = tw_all[split_name]
        indices = list(range(len(tw)))
        random.Random(seed + 1).shuffle(indices)
        chosen = indices[:50]

        questions = []
        corpus_map = {}
        for idx in chosen:
            row = tw[idx]
            passages, gold_titles = _extract_context_and_gold(row)
            for title, text in passages:
                if title not in corpus_map or len(text) > len(corpus_map[title]):
                    corpus_map[title] = text
            questions.append({
                "id": str(row.get("id", row.get("_id", f"2wiki_{idx}"))),
                "question": str(row["question"]).strip(),
                "answer": str(row["answer"]).strip(),
                "type": str(row.get("type", "unknown")),
                "gold_titles": gold_titles,
            })

        payload2 = {
            "name": "2wiki_50",
            "split": split_name,
            "seed": seed + 1,
            "num_questions": len(questions),
            "num_passages": len(corpus_map),
            "corpus": [[t, txt] for t, txt in sorted(corpus_map.items())],
            "questions": questions,
        }
        tw_path.write_text(json.dumps(payload2, indent=2), encoding="utf-8")
        print(f"[DATA] Saved {tw_path}: {len(questions)} Qs, {len(corpus_map)} unique Wikipedia passages.")
    else:
        payload2 = json.loads(tw_path.read_text(encoding="utf-8"))
        print(f"[DATA] Cached {tw_path}: {payload2['num_questions']} Qs, {payload2['num_passages']} passages.")
    summary["2wiki_50"] = {"questions": payload2["num_questions"], "passages": payload2["num_passages"]}

    vol.commit()
    return summary


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol}, timeout=900)
def download_model(model_key: str) -> Dict[str, Any]:
    """Download a GGUF model to persistent Modal volume if not already cached."""
    from huggingface_hub import hf_hub_download

    spec = MODEL_REGISTRY[model_key]
    models_dir = Path(VOL_MOUNT) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / f"{model_key}.gguf"

    if target.exists() and target.stat().st_size > 100_000_000:
        size_gb = target.stat().st_size / (1024 ** 3)
        print(f"[MODEL] Already cached: {model_key} ({size_gb:.2f} GB)")
        return {"model_key": model_key, "size_gb": round(size_gb, 3), "cached": True}

    print(f"[MODEL] Downloading {spec['repo_id']} / {spec['filename']}...")
    t0 = time.time()
    downloaded = hf_hub_download(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        local_dir=str(models_dir / "_hf_tmp" / model_key),
    )
    os.replace(downloaded, target)
    size_gb = target.stat().st_size / (1024 ** 3)
    vol.commit()
    print(f"[MODEL] Downloaded {model_key} ({size_gb:.2f} GB) in {time.time() - t0:.1f}s")
    return {"model_key": model_key, "size_gb": round(size_gb, 3), "cached": False}


# ---------------------------------------------------------------------------
# GPU Evaluation Job (Parallelizable across Model x Dataset x Method)
# ---------------------------------------------------------------------------

def _summarize_episodes(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {}
    tot_turns = sum(e["total_planner_turns"] for e in episodes)
    valid_turns = sum(e["syntax_valid_turns"] for e in episodes)
    tp = sum(e["critic_tp"] for e in episodes)
    fp = sum(e["critic_fp"] for e in episodes)
    tn = sum(e["critic_tn"] for e in episodes)
    fn = sum(e["critic_fn"] for e in episodes)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    critic_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    noise_rej = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    f_checked = sum(e["faithfulness_checked_steps"] for e in episodes)
    f_contra = sum(e["faithfulness_contradictions"] for e in episodes)

    return {
        "n": n,
        "syntax_valid_pct": round(100.0 * valid_turns / tot_turns, 2) if tot_turns else 0.0,
        "completion_pct": round(100.0 * sum(1 for e in episodes if e["completed"]) / n, 2),
        "em_pct": round(100.0 * sum(e["em"] for e in episodes) / n, 2),
        "f1_pct": round(100.0 * sum(e["f1"] for e in episodes) / n, 2),
        "cover_em_pct": round(100.0 * sum(e["cover_em"] for e in episodes) / n, 2),
        "mean_latency_s": round(statistics.mean(e["total_latency_s"] for e in episodes), 3),
        "std_latency_s": round(statistics.stdev(e["total_latency_s"] for e in episodes), 3) if n > 1 else 0.0,
        "mean_tokens": round(statistics.mean(e["total_tokens"] for e in episodes), 1),
        "mean_completion_tokens": round(statistics.mean(e["completion_tokens"] for e in episodes), 1),
        "mean_search_steps": round(statistics.mean(e["search_steps"] for e in episodes), 2),
        "mean_facts_added": round(statistics.mean(e["facts_added"] for e in episodes), 2),
        "total_duplicates": sum(e["duplicate_queries"] for e in episodes),
        "total_retries": sum(e["syntax_retries"] for e in episodes),
        "critic_tp": tp,
        "critic_fp": fp,
        "critic_tn": tn,
        "critic_fn": fn,
        "critic_precision_pct": round(100.0 * prec, 2),
        "critic_recall_pct": round(100.0 * rec, 2),
        "critic_f1_pct": round(100.0 * critic_f1, 2),
        "critic_noise_rej_pct": round(100.0 * noise_rej, 2),
        "critic_parse_errors": sum(e["critic_parse_errors"] for e in episodes),
        "faithfulness_checked": f_checked,
        "faithfulness_contradictions": f_contra,
        "faithfulness_gap_pct": round(100.0 * f_contra / f_checked, 2) if f_checked else 0.0,
    }


@app.function(
    image=gpu_image,
    gpu="L4",
    volumes={VOL_MOUNT: vol},
    timeout=3600,
    max_containers=8,
    retries=2,
)
def run_benchmark_job(
    model_key: str,
    dataset_name: str,
    method: str,
    limit: Optional[int] = None,
    tag: str = "full",
    force: bool = False,
) -> Dict[str, Any]:
    """Run one (model, dataset, method) evaluation job on an L4 GPU with checkpointing."""
    import sys
    sys.path.insert(0, "/root")
    from llama_cpp import Llama
    import framework as fw

    vol.reload()
    spec = MODEL_REGISTRY[model_key]
    model_path = Path(VOL_MOUNT) / "models" / f"{model_key}.gguf"
    ds_path = Path(VOL_MOUNT) / "datasets" / f"{dataset_name}.json"
    res_dir = Path(VOL_MOUNT) / "results" / tag
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / f"{model_key}__{dataset_name}__{method}.json"

    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    questions = ds["questions"][:limit] if limit else ds["questions"]

    # Resume from existing checkpoint if present
    episodes_by_id: Dict[str, Dict[str, Any]] = {}
    if out_path.exists() and not force:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        for ep in existing.get("episodes", []):
            episodes_by_id[ep["question_id"]] = ep
        if len(episodes_by_id) >= len(questions):
            print(f"[SKIP] Already completed {out_path.name} ({len(episodes_by_id)} Qs)")
            return {
                "model_key": model_key,
                "model": spec["display"],
                "dataset": dataset_name,
                "method": method,
                "summary": existing["summary"],
            }

    print(f"[RUN] {model_key} | {dataset_name} | {method} | total={len(questions)} (cached={len(episodes_by_id)})")
    retriever = fw.BM25Retriever([(t, txt) for t, txt in ds["corpus"]])

    llm = Llama(
        model_path=str(model_path),
        n_ctx=8192,
        n_gpu_layers=-1,
        verbose=False,
    )
    wrapper = fw.LocalLLMWrapper(llm, model_name=spec["display"])

    t_start = time.time()
    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        if qid in episodes_by_id:
            continue
        ep = fw.run_neuro_symbolic_episode(
            wrapper=wrapper,
            retriever=retriever,
            question_id=qid,
            dataset=dataset_name,
            question=q["question"],
            gold_answer=q["answer"],
            gold_titles=q["gold_titles"],
            method=method,
            max_iter=5,
            top_k=3,
            max_retries=3,
            seed=42,
        )
        episodes_by_id[qid] = ep.to_dict()

        if idx % 10 == 0 or idx == len(questions):
            ordered = [episodes_by_id[item["id"]] for item in questions if item["id"] in episodes_by_id]
            summary = _summarize_episodes(ordered)
            payload = {
                "model_key": model_key,
                "model": spec["display"],
                "params_b": spec["params_b"],
                "dataset": dataset_name,
                "method": method,
                "summary": summary,
                "episodes": ordered,
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            vol.commit()
            print(
                f"  [{model_key}/{dataset_name}/{method}] {len(ordered)}/{len(questions)} "
                f"EM={summary['em_pct']}% F1={summary['f1_pct']}% CoverEM={summary['cover_em_pct']}% "
                f"Syn={summary['syntax_valid_pct']}% Comp={summary['completion_pct']}% "
                f"({time.time() - t_start:.1f}s)"
            )

    ordered = [episodes_by_id[item["id"]] for item in questions if item["id"] in episodes_by_id]
    summary = _summarize_episodes(ordered)
    return {
        "model_key": model_key,
        "model": spec["display"],
        "dataset": dataset_name,
        "method": method,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Microbenchmark 1: Empirical GBNF Grammar Overhead on GPU (ms/token)
# ---------------------------------------------------------------------------

@app.function(image=gpu_image, gpu="L4", volumes={VOL_MOUNT: vol}, timeout=1200, retries=2)
def run_grammar_overhead_gpu(model_keys: List[str], tag: str = "full") -> Dict[str, Any]:
    """Measure exact per-token latency difference: unconstrained vs PLANNER_GBNF."""
    import sys
    sys.path.insert(0, "/root")
    from llama_cpp import Llama
    import framework as fw

    vol.reload()
    ds = json.loads((Path(VOL_MOUNT) / "datasets" / "hotpotqa_100.json").read_text(encoding="utf-8"))
    sample_qs = ds["questions"][:25]
    results: Dict[str, Any] = {}

    for mk in model_keys:
        spec = MODEL_REGISTRY[mk]
        model_path = Path(VOL_MOUNT) / "models" / f"{mk}.gguf"
        llm = Llama(model_path=str(model_path), n_ctx=4096, n_gpu_layers=-1, verbose=False)
        wrapper = fw.LocalLLMWrapper(llm, model_name=spec["display"])

        # Warmup
        _ = wrapper.chat(fw.PLANNER_SYSTEM_PROMPT, "QUESTION: Warmup?\nProduce JSON:", max_tokens=20, temperature=0.0)

        ms_unconstrained = []
        ms_constrained = []
        for idx, q in enumerate(sample_qs):
            up = f"QUESTION: {q['question']}\n\nVERIFIED FACTS:\nNone yet.\n\nPAST SEARCH QUERIES:\nNone.\n\nProduce your next JSON action:"
            r0 = wrapper.chat(fw.PLANNER_SYSTEM_PROMPT, up, max_tokens=80, temperature=0.0, gbnf_str=None, seed=42 + idx)
            r1 = wrapper.chat(fw.PLANNER_SYSTEM_PROMPT, up, max_tokens=80, temperature=0.0, gbnf_str=fw.PLANNER_GBNF, seed=42 + idx)
            if r0["completion_tokens"] > 0:
                ms_unconstrained.append(1000.0 * r0["latency_s"] / r0["completion_tokens"])
            if r1["completion_tokens"] > 0:
                ms_constrained.append(1000.0 * r1["latency_s"] / r1["completion_tokens"])

        u_mean = statistics.mean(ms_unconstrained)
        c_mean = statistics.mean(ms_constrained)
        overhead_ms = c_mean - u_mean
        overhead_pct = (100.0 * overhead_ms / u_mean) if u_mean > 0 else 0.0
        results[mk] = {
            "model": spec["display"],
            "params_b": spec["params_b"],
            "n_prompts": len(sample_qs),
            "unconstrained_ms_per_tok": round(u_mean, 3),
            "constrained_ms_per_tok": round(c_mean, 3),
            "overhead_ms_per_tok": round(overhead_ms, 3),
            "overhead_pct": round(overhead_pct, 2),
            "unconstrained_tok_s": round(1000.0 / u_mean, 2),
            "constrained_tok_s": round(1000.0 / c_mean, 2),
        }
        print(f"[OVERHEAD-GPU] {mk}: {u_mean:.2f} -> {c_mean:.2f} ms/tok (delta={overhead_ms:+.2f} ms/tok, {overhead_pct:+.1f}%)")
        del llm

    out_dir = Path(VOL_MOUNT) / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "grammar_overhead_gpu.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    vol.commit()
    return results


# ---------------------------------------------------------------------------
# Microbenchmark 2: Edge CPU Deployment Profile (8 vCPU / 16 GB RAM)
# ---------------------------------------------------------------------------

@app.function(image=cpu_image, cpu=8.0, memory=16384, volumes={VOL_MOUNT: vol}, timeout=2400)
def run_cpu_edge_profile(model_keys: List[str], n_questions: int = 5, tag: str = "full") -> Dict[str, Any]:
    """Profile real CPU-only edge inference: RAM (GB), tok/s, end-to-end latency, GBNF overhead."""
    import gc
    import sys
    import psutil

    sys.path.insert(0, "/root")
    from llama_cpp import Llama
    import framework as fw

    vol.reload()
    ds = json.loads((Path(VOL_MOUNT) / "datasets" / "hotpotqa_100.json").read_text(encoding="utf-8"))
    retriever = fw.BM25Retriever([(t, txt) for t, txt in ds["corpus"]])
    sample_qs = ds["questions"][:n_questions]
    proc = psutil.Process(os.getpid())
    results: Dict[str, Any] = {}

    for mk in model_keys:
        spec = MODEL_REGISTRY[mk]
        model_path = Path(VOL_MOUNT) / "models" / f"{mk}.gguf"
        size_gb = model_path.stat().st_size / (1024 ** 3)

        gc.collect()
        rss_before = proc.memory_info().rss / (1024 ** 3)
        t_load = time.perf_counter()
        llm = Llama(
            model_path=str(model_path),
            n_ctx=4096,
            n_gpu_layers=0,
            n_threads=8,
            verbose=False,
        )
        load_s = time.perf_counter() - t_load
        rss_after_load = proc.memory_info().rss / (1024 ** 3)
        wrapper = fw.LocalLLMWrapper(llm, model_name=spec["display"])

        # Measure CPU GBNF overhead on 5 prompts
        u_ms, c_ms = [], []
        for idx, q in enumerate(sample_qs):
            up = f"QUESTION: {q['question']}\n\nVERIFIED FACTS:\nNone yet.\n\nPAST SEARCH QUERIES:\nNone.\n\nProduce your next JSON action:"
            r0 = wrapper.chat(fw.PLANNER_SYSTEM_PROMPT, up, max_tokens=50, temperature=0.0, gbnf_str=None, seed=42 + idx)
            r1 = wrapper.chat(fw.PLANNER_SYSTEM_PROMPT, up, max_tokens=50, temperature=0.0, gbnf_str=fw.PLANNER_GBNF, seed=42 + idx)
            if r0["completion_tokens"] > 0:
                u_ms.append(1000.0 * r0["latency_s"] / r0["completion_tokens"])
            if r1["completion_tokens"] > 0:
                c_ms.append(1000.0 * r1["latency_s"] / r1["completion_tokens"])

        # Measure end-to-end full agent episode on CPU
        ep_latencies = []
        ep_tokens = []
        peak_rss = rss_after_load
        for q in sample_qs:
            ep = fw.run_neuro_symbolic_episode(
                wrapper=wrapper,
                retriever=retriever,
                question_id=q["id"],
                dataset="hotpotqa_100",
                question=q["question"],
                gold_answer=q["answer"],
                gold_titles=q["gold_titles"],
                method="full",
                max_iter=4,
                top_k=3,
                seed=42,
            )
            ep_latencies.append(ep.total_latency_s)
            ep_tokens.append(ep.total_tokens)
            peak_rss = max(peak_rss, proc.memory_info().rss / (1024 ** 3))

        u_mean = statistics.mean(u_ms)
        c_mean = statistics.mean(c_ms)
        results[mk] = {
            "model": spec["display"],
            "params_b": spec["params_b"],
            "gguf_size_gb": round(size_gb, 2),
            "load_time_s": round(load_s, 2),
            "ram_footprint_gb": round(max(peak_rss - rss_before, size_gb), 2),
            "peak_rss_gb": round(peak_rss, 2),
            "cpu_unconstrained_ms_per_tok": round(u_mean, 2),
            "cpu_constrained_ms_per_tok": round(c_mean, 2),
            "cpu_overhead_ms_per_tok": round(c_mean - u_mean, 2),
            "cpu_constrained_tok_s": round(1000.0 / c_mean, 2),
            "mean_episode_latency_s": round(statistics.mean(ep_latencies), 2),
            "mean_episode_tokens": round(statistics.mean(ep_tokens), 1),
        }
        print(
            f"[CPU-EDGE] {mk}: size={size_gb:.2f}GB peak_rss={peak_rss:.2f}GB "
            f"speed={1000.0/c_mean:.1f} tok/s ep_lat={statistics.mean(ep_latencies):.1f}s "
            f"gbnf_delta={c_mean - u_mean:+.2f}ms/tok"
        )
        del llm
        gc.collect()

    out_dir = Path(VOL_MOUNT) / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cpu_edge_profile.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    vol.commit()
    return results


@app.function(image=gpu_image, gpu="L4", volumes={VOL_MOUNT: vol}, timeout=1800, retries=2)
def run_llm_judge(tag: str = "full") -> Dict[str, Any]:
    """Independent semantic equivalence judge using Qwen2.5-14B-Instruct (not in evaluated SLM set)."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    from llama_cpp.llama_grammar import LlamaGrammar

    vol.reload()
    models_dir = Path(VOL_MOUNT) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    judge_path = models_dir / "judge_qwen25_14b.gguf"
    if not judge_path.exists():
        print("[JUDGE] Downloading bartowski/Qwen2.5-14B-Instruct-GGUF (Q4_K_M)...")
        dl = hf_hub_download(
            repo_id="bartowski/Qwen2.5-14B-Instruct-GGUF",
            filename="Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            local_dir=str(models_dir / "_hf_tmp" / "judge_qwen25_14b"),
        )
        os.replace(dl, judge_path)
        vol.commit()

    llm = Llama(model_path=str(judge_path), n_ctx=2048, n_gpu_layers=-1, verbose=False)
    judge_gbnf = 'root ::= "CORRECT" | "INCORRECT"'

    res_dir = Path(VOL_MOUNT) / "results" / tag
    judge_summary: Dict[str, Any] = {}
    cache: Dict[Tuple[str, str, str], bool] = {}

    for fpath in sorted(res_dir.glob("*__*__*.json")):
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        episodes = payload.get("episodes", [])
        if not episodes:
            continue
        correct_cnt = 0
        for ep in episodes:
            pred = (ep.get("predicted_answer") or "").strip()
            gold = (ep.get("gold_answer") or "").strip()
            if not pred:
                ep["judge_correct"] = 0.0
                continue
            # Fast exact / cover shortcut only for exact match
            if ep.get("em", 0.0) == 1.0:
                ep["judge_correct"] = 1.0
                correct_cnt += 1
                continue
            key = (ep["question"], gold.lower(), pred.lower())
            if key in cache:
                verdict = cache[key]
            else:
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict QA grading judge. Given a question, the gold reference answer, "
                            "and a candidate answer, decide whether the candidate answer is semantically "
                            "equivalent to or correctly answers the question in agreement with the gold answer "
                            "(ignoring minor phrasing, article, or morphological differences like Armenia vs Armenian). "
                            "Respond strictly CORRECT or INCORRECT."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {ep['question']}\n"
                            f"Gold Answer: {gold}\n"
                            f"Candidate Answer: {pred}\n"
                            "Verdict (CORRECT or INCORRECT):"
                        ),
                    },
                ]
                out = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=4,
                    temperature=0.0,
                    grammar=LlamaGrammar.from_string(judge_gbnf),
                    seed=42,
                )
                verdict = out["choices"][0]["message"]["content"].strip().upper().startswith("CORRECT")
                cache[key] = verdict
            ep["judge_correct"] = 1.0 if verdict else 0.0
            if verdict:
                correct_cnt += 1

        acc = round(100.0 * correct_cnt / len(episodes), 2)
        payload["summary"]["judge_acc_pct"] = acc
        fpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        judge_summary[fpath.stem] = acc
        print(f"[JUDGE] {fpath.stem:45s} -> JudgeAcc={acc:5.1f}% (cache={len(cache)})")

    (res_dir / "judge_summary.json").write_text(json.dumps(judge_summary, indent=2), encoding="utf-8")
    vol.commit()
    return judge_summary


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol}, timeout=300)
def fetch_all_results(tag: str = "full") -> Dict[str, str]:
    """Read all JSON result files from the Modal volume to sync locally."""
    vol.reload()
    res_dir = Path(VOL_MOUNT) / "results" / tag
    out: Dict[str, str] = {}
    if res_dir.exists():
        for p in sorted(res_dir.glob("*.json")):
            out[p.name] = p.read_text(encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(mode: str = "smoke", force: bool = False):
    print(f"=== Neuro-Symbolic Research Evaluation (mode={mode}) ===")
    ds_summary = prepare_datasets.remote()
    print("Datasets ready:", json.dumps(ds_summary))

    if mode == "smoke":
        # Cache all 6 models in parallel (CPU) to verify every HF link works
        all_keys = list(MODEL_REGISTRY.keys())
        dl_res = list(download_model.map(all_keys))
        print("Models verified/cached:", dl_res)

        # Quick 3-question smoke test across all 5 methods on llama3_8b
        methods = ["react", "json_retry", "ablation_no_grammar", "ablation_no_critic", "full"]
        jobs = [("llama3_8b", "hotpotqa_100", m, 3, "smoke", True) for m in methods]
        smoke_out = list(run_benchmark_job.starmap(jobs))
        print("\n--- SMOKE TEST SUMMARY (Llama-3-8B, 3 HotpotQA Qs) ---")
        for item in smoke_out:
            print(f"{item['method']:22s} -> {item['summary']}")
        return

    if mode == "full":
        all_keys = list(MODEL_REGISTRY.keys())
        print("Step 1: Ensuring all 6 GGUF models are cached on Modal Volume...")
        dl_res = list(download_model.map(all_keys))
        print("Models cached:", dl_res)

        # Build full job matrix:
        # A) Core 3 models x 5 methods x 2 datasets (100 HotpotQA + 50 2WikiMultiHopQA) = 30 jobs
        core_models = ["llama3_8b", "mistral_7b", "phi35_mini"]
        all_methods = ["react", "json_retry", "ablation_no_grammar", "ablation_no_critic", "full"]
        jobs: List[Tuple[str, str, str, Optional[int], str, bool]] = []
        for mk in core_models:
            for ds_name in ("hotpotqa_100", "2wiki_50"):
                for meth in all_methods:
                    jobs.append((mk, ds_name, meth, None, "full", force))

        # B) Ultra-small scaling curve: 3 models (<4B) x 3 methods x HotpotQA-100 = 9 jobs
        small_models = ["gemma2_2b", "qwen25_1.5b", "llama32_1b"]
        for mk in small_models:
            for meth in ("react", "json_retry", "full"):
                jobs.append((mk, "hotpotqa_100", meth, None, "full", force))

        print(f"Step 2: Launching {len(jobs)} GPU benchmark jobs + GPU overhead + CPU edge profile...")
        overhead_handle = run_grammar_overhead_gpu.spawn(core_models, "full")
        cpu_handle = run_cpu_edge_profile.spawn(all_keys, 5, "full")

        results = list(run_benchmark_job.starmap(jobs))
        overhead_res = overhead_handle.get()
        cpu_res = cpu_handle.get()

        print("\nStep 3: Running independent LLM-as-a-Judge (Qwen2.5-14B-Instruct)...")
        judge_res = run_llm_judge.remote("full")

        print("\n=== ALL MODAL JOBS COMPLETED ===")
        print(f"Benchmark jobs: {len(results)}")
        print("GPU Grammar Overhead:", json.dumps(overhead_res, indent=2))
        print("CPU Edge Profile:", json.dumps(cpu_res, indent=2))
        print("LLM Judge Summary:", json.dumps(judge_res, indent=2))

        # Sync all result files locally
        _sync_results("full")
        return

    if mode == "judge":
        judge_res = run_llm_judge.remote("full")
        print("LLM Judge Summary:", json.dumps(judge_res, indent=2))
        _sync_results("full")
        return

    if mode == "sync":
        _sync_results("full")
        return

    raise ValueError(f"Unknown mode: {mode}")


def _sync_results(tag: str) -> None:
    files = fetch_all_results.remote(tag)
    out_dir = LOCAL_RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        (out_dir / fname).write_text(content, encoding="utf-8")
    print(f"Synced {len(files)} result files to {out_dir}")
