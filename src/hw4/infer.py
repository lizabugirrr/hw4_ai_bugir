"""Batch inference with vLLM: one model x one prompting strategy on val and/or test.

python -m hw4.infer --model mamay --strategy cot --splits val test --name mamay_cot
python -m hw4.infer --model gemma --strategy pot --n 5 --temperature 0.7 --name gemma_pot_sc5
python -m hw4.infer --model mamay --lora runs/sft_mamay/adapter --strategy pot --name sft_pot
python -m hw4.infer --backend llamacpp --model mamay --strategy cot --name local_mamay_cot   # laptop, 4-bit GGUF

--n > 1 is self-consistency: majority vote over the normalized answers of n samples.
--fallback cot: for problems where no sample gives a number (e.g. code that crashes), ask again with cot.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from . import MODELS
from .answers import canonical, extract_answer
from .data import load_problems, load_split
from .evaluate import accuracy
from .prompts import STRATEGIES, build
from .runs import save_run
from .sandbox import run_many


def resolve_model(name: str) -> str:
    """Short name -> local Kaggle Models path (if attached) or HF id; anything else is used as is."""
    if name not in MODELS:
        return name
    hf, variation = MODELS[name]
    local = os.environ.get(f"HW4_MODEL_{name.upper()}")  # e.g. a kagglehub download on Colab
    if local:
        return local
    if variation:
        hits = sorted(glob.glob(f"/kaggle/input/**/{variation}/**/config.json", recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    return hf


def hardware_defaults(a):
    """dtype/tp 'auto': bf16 on one GPU where supported (L4, A100); else fp32 over all GPUs (T4 x2)."""
    import torch
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8  # is_bf16_supported() is True on T4 (emulated)
    if a.dtype == "auto":
        a.dtype = "bfloat16" if bf16 else "float32"
    if a.tp == 0:
        a.tp = 1 if a.dtype != "float32" else torch.cuda.device_count()


def make_llm(a):
    if a.backend == "llamacpp":
        return None
    from vllm import LLM
    hardware_defaults(a)
    kw = dict(model=resolve_model(a.model), dtype=a.dtype, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              gpu_memory_utilization=0.90, seed=a.seed, limit_mm_per_prompt={"image": 0})
    if a.lora:
        kw.update(enable_lora=True, max_lora_rank=a.max_lora_rank)
    return LLM(**kw)


def generate_llamacpp(convs: list[list[dict]], url: str, n: int, temperature: float, max_tokens: int, seed: int,
                      workers: int = 8, extra: dict | None = None, greedy_first: bool = False) -> list[list[str]]:
    """Same interface as vLLM generation, via a llama-server (OpenAI API) running a GGUF model on the laptop GPU.
    The server batches the concurrent requests (one slot per request)."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from tqdm import tqdm

    def one(job):
        conv, k = job
        t = 0.0 if (greedy_first and k == 0) else temperature
        body = {"messages": conv, "temperature": t, "top_p": 1.0 if t == 0 else 0.95,
                "max_tokens": max_tokens, "seed": seed + k, **(extra or {})}
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"] or ""
            except Exception as e:  # server busy / restarted
                if attempt == 2:
                    print("request failed:", e, flush=True)
                    return None
                time.sleep(5)

    jobs = [(c, k) for c in convs for k in range(n)]
    with ThreadPoolExecutor(workers) as ex:
        flat = list(tqdm(ex.map(one, jobs), total=len(jobs), mininterval=30))
    failed = sum(x is None for x in flat)
    if failed:  # server died: do not save a run with silently empty answers
        raise RuntimeError(f"{failed} of {len(flat)} requests failed; is llama-server running?")
    return [flat[i * n:(i + 1) * n] for i in range(len(convs))]


def generate(llm, convs: list[list[dict]], a, n: int, temperature: float, greedy_first: bool = False) -> list[list[str]]:
    if a.backend == "llamacpp":
        return generate_llamacpp(convs, a.server, n, temperature, a.max_tokens, a.seed, a.workers,
                                 greedy_first=greedy_first)
    from vllm import SamplingParams
    lora = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, a.lora)
    if greedy_first and n > 1 and temperature > 0:
        sp_g = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=a.max_tokens, seed=a.seed)
        sp_s = SamplingParams(n=n - 1, temperature=temperature, top_p=0.95, max_tokens=a.max_tokens, seed=a.seed)
        outs_g = llm.chat(convs, sp_g, use_tqdm=True, lora_request=lora)
        outs_s = llm.chat(convs, sp_s, use_tqdm=True, lora_request=lora)
        return [[g.outputs[0].text] + [c.text for c in s.outputs] for g, s in zip(outs_g, outs_s)]
    sp = SamplingParams(n=n, temperature=temperature, top_p=1.0 if temperature == 0 else 0.95,
                        max_tokens=a.max_tokens, seed=a.seed)
    outs = llm.chat(convs, sp, use_tqdm=True, lora_request=lora)
    return [[c.text for c in o.outputs] for o in outs]


def values_and_errors(texts: list[str], strategy: str) -> tuple[list, list[str]]:
    if strategy.startswith("pot"):
        res = run_many(texts)
        return [v for v, _ in res], [e for _, e in res]
    return [extract_answer(t) for t in texts], [""] * len(texts)


def values(texts: list[str], strategy: str) -> list:
    return values_and_errors(texts, strategy)[0]


def vote(cands: list[str | None]) -> str | None:
    c = Counter(x for x in cands if x is not None)
    return c.most_common(1)[0][0] if c else None


def run_split(llm, df: pd.DataFrame, pool: pd.DataFrame, a) -> pd.DataFrame:
    convs = [build(a.strategy, r, pool, k=a.k, seed=a.seed) for _, r in df.iterrows()]
    outs = generate(llm, convs, a, a.n, a.temperature, greedy_first=getattr(a, "greedy_first", False))
    flat = [t for o in outs for t in o]
    vals, errs = values_and_errors(flat, a.strategy)
    rows, first_errs, i = [], [], 0
    for (_, r), o in zip(df.iterrows(), outs):
        cands = [canonical(v, r["statement"]) for v in vals[i:i + len(o)]]
        row_errs = errs[i:i + len(o)]
        i += len(o)
        first_errs.append(row_errs[0] if row_errs else "")
        rows.append({"id": r["id"], "skill": r["skill"], "pred": vote(cands), "votes": json.dumps(cands),
                     "raw": o[0], "source": a.strategy})
        if a.save_all:
            rows[-1]["outputs"] = json.dumps(o, ensure_ascii=False)
    res = pd.DataFrame(rows)
    pot_retries = getattr(a, "pot_retries", 0)
    if a.strategy.startswith("pot") and pot_retries > 0:
        miss = res["pred"].isna()
        if miss.any():
            miss_idx = res.index[miss].tolist()
            repair_convs = [
                convs[idx] + [
                    {"role": "assistant", "content": res.loc[idx, "raw"]},
                    {"role": "user", "content": (
                        f"Код завершився з помилкою ({first_errs[idx] or 'не задано answer'}) "
                        "або не зберіг число у змінній answer. Виправ програму і дай лише один блок ```python ... ```."
                    )},
                ]
                for idx in miss_idx
            ]
            re_outs = generate(llm, repair_convs, a, pot_retries, 0.5, greedy_first=False)
            re_flat = [t for o in re_outs for t in o]
            re_vals, _ = values_and_errors(re_flat, a.strategy)
            k = 0
            for idx, o in zip(miss_idx, re_outs):
                st = df.iloc[idx]["statement"]
                cands = [canonical(v, st) for v in re_vals[k:k + len(o)]]
                k += len(o)
                voted = vote(cands)
                if voted is not None:
                    first_ok = next((t for t, c in zip(o, cands) if c is not None), o[0])
                    res.loc[idx, "pred"] = voted
                    res.loc[idx, "votes"] = json.dumps(cands)
                    res.loc[idx, "raw"] = first_ok
                    res.loc[idx, "source"] = f"{a.strategy}_retry"
    if a.fallback:
        miss = res["pred"].isna()
        if miss.any():
            sub = df[miss.values]
            fb = generate(llm, [build(a.fallback, r, pool, k=a.k, seed=a.seed) for _, r in sub.iterrows()], a, 1, 0.0)
            fv = values([o[0] for o in fb], a.fallback)
            res.loc[miss, "pred"] = [canonical(v, s) for v, s in zip(fv, sub["statement"])]
            res.loc[miss, "raw"] = [o[0] for o in fb]
            res.loc[miss, "source"] = a.fallback
    if "answer" in df:
        res["answer"] = df["answer"].values
        res["correct"] = res["pred"].astype(str) == res["answer"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="gemma | mamay | HF id | local path")
    ap.add_argument("--strategy", required=True, choices=STRATEGIES)
    ap.add_argument("--splits", nargs="+", default=["val"], help="val | test | train | path/to/problems.jsonl")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--greedy-first", action="store_true", help="when n > 1, run sample 0 at temperature=0.0")
    ap.add_argument("--pot-retries", type=int, default=3, help="PoT repair attempts on code failure before --fallback")
    ap.add_argument("--k", type=int, default=3, help="few-shot examples")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--dtype", default="auto", help="auto: bf16 if supported, else fp32 (vLLM refuses fp16 for Gemma 3)")
    ap.add_argument("--tp", type=int, default=0, help="tensor parallel size; 0 = auto (fp32 4B needs both T4s)")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--fallback", default=None, choices=[None, "cot", "plan"])
    ap.add_argument("--limit", type=int, default=None, help="debug: first N rows per split")
    ap.add_argument("--save-all", action="store_true", help="keep every sample (for DPO pairs)")
    ap.add_argument("--backend", choices=["vllm", "llamacpp"], default="vllm")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="llama-server URL (backend llamacpp)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests = server slots")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="runs dir (default runs/)")
    a = ap.parse_args()

    pool = load_split("train")
    llm = make_llm(a)
    preds, metrics = {}, {}
    for split in a.splits:
        df = load_problems(split)
        split = Path(split).stem if split.endswith(".jsonl") else split
        if a.limit:
            df = df.head(a.limit)
        t0 = time.time()
        res = run_split(llm, df, pool, a)
        metrics[f"{split}_min"] = round((time.time() - t0) / 60, 2)
        metrics[f"{split}_empty_raw"] = int((res["raw"].str.strip() == "").sum())  # fp16 overflow check
        preds[split] = res
        if split == "val":
            acc = accuracy(res)
            metrics.update(val_acc=acc["acc"], val_n=acc["n"], val_none=acc["n_none"], per_skill=acc["per_skill"])
            print(f"{a.name}: val acc {acc['acc']:.4f} ({acc['n']} rows, {acc['n_none']} without answer)", flush=True)
    kw = {"runs_dir": a.out} if a.out else {}
    d = save_run(a.name, vars(a), metrics, preds, **kw)
    print("saved", d, flush=True)


if __name__ == "__main__":
    main()
