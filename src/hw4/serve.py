"""Runs commands against a llama-server (CUDA build of llama.cpp) serving one GGUF model, then stops the server.

python -m hw4.serve --gguf runs/gguf/sft_gemma_pot-Q4_K_M.gguf -- \
    python -m hw4.infer --backend llamacpp --model sft_gemma_pot --strategy pot0 --splits val test --name q4_sft_gemma_pot

Why: on Colab (L4, vLLM 0.11, bf16) Gemma 3 models produced garbled text (repeated sub-words), even the untouched
base MamayLM (0.28 val accuracy vs 0.79 with llama.cpp). llama.cpp gives correct output and is the backend all
laptop runs use, so Colab results evaluated this way are directly comparable to them (same Q4_K_M quantization).
Several commands can be chained with ' ;; '.
"""
from __future__ import annotations

import argparse
import glob
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TAG = "b12774"
WORK = Path(os.environ.get("HW4_LLAMACPP", "/tmp/llamacpp")) / "cuda"
REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"


def binary() -> Path:
    found = glob.glob(f"{WORK}/**/llama-server", recursive=True)
    if not found:
        WORK.mkdir(parents=True, exist_ok=True)
        for f in (f"llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            subprocess.run(f"curl -sL {REL}/{f} | tar xz -C {WORK}", shell=True, check=True)
        found = glob.glob(f"{WORK}/**/llama-server", recursive=True)
    return Path(found[0])


def start(gguf: str, port: int, slots: int, ctx: int) -> subprocess.Popen:
    exe = binary()
    libs = sorted({str(Path(p).parent) for p in glob.glob(f"{WORK}/**/*.so*", recursive=True)})
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]))
    log = open(f"/tmp/llama_server_{port}.log", "w")
    cmd = [str(exe), "-m", gguf, "-ngl", "99", "-c", str(ctx), "-np", str(slots), "-fa", "on", "--port", str(port),
           "--no-webui", "--jinja", "--cache-ram", "0"]
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            print(f"llama-server ready: {gguf} ({slots} slots)", flush=True)
            return p
        except Exception:
            if p.poll() is not None:
                break
            time.sleep(1)
    p.kill()
    sys.exit("llama-server did not start:\n" + Path(log.name).read_text()[-3000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--port", type=int, default=8099, help="not 8080: Colab's own server uses it")
    ap.add_argument("--slots", type=int, default=32, help="parallel sequences (batched decoding)")
    ap.add_argument("--ctx-per-slot", type=int, default=2048)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command [;; command ...]")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    groups, cur = [], []
    for t in cmd:
        if t == ";;":
            groups.append(cur); cur = []
        else:
            cur.append(t)
    groups.append(cur)
    server = start(a.gguf, a.port, a.slots, a.slots * a.ctx_per_slot)
    code = 0
    try:
        for g in groups:
            g = [sys.executable if x == "python" else x for x in g]
            if "--workers" not in g and "hw4.infer" in g:
                g += ["--workers", str(a.slots), "--server", f"http://127.0.0.1:{a.port}"]
            print("+", shlex.join(g), flush=True)
            code = subprocess.run(g).returncode
            if code:
                break
    finally:
        server.terminate()
        server.wait(timeout=60)
    sys.exit(code)


if __name__ == "__main__":
    main()
