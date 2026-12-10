# HW4 code: how to run

## Setup and data
```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .
./download_data.sh            # needs a Kaggle token and accepted rules
python -m hw4.data            # once: fixed split -> src/hw4/configs/split.csv (val = 30% of train, stratified by skill, seed 42)
```

## GPU runs (Kaggle T4 x2, vLLM)
Gemma 3 cannot run in float16 under vLLM and T4 has no bfloat16, so models run in float32 split over both T4s
(`--dtype float32 --tp 2`, the defaults). Gemma-3-4B-it is attached from Kaggle Models (accept the Gemma licence on
Kaggle once); MamayLM is downloaded from Hugging Face.
```bash
export KAGGLE_USER=<kaggle username>
python kernels/launch.py --upload --slug hw4-<name> --queue "python -m hw4.infer --model mamay --strategy cot --splits val test --name mamay_cot --out {OUT}"
python kernels/fetch.py hw4-<name>        # -> runs/<name>/, prints results table
python -m hw4.submission --run mamay_cot --out submissions/mamay_cot.csv
```

## GPU runs on Colab (training part)
```bash
python tools/make_colab.py    # -> kernels/colab_00_all_a100.ipynb + hw4-code.zip (upload the zip to MyDrive/hw4/)
```
`kernels/colab_00_all_a100.ipynb` is a walkthrough of the GPU half: for every stage (teacher data → SFT MamayLM →
Hugging Face → SFT Gemma → ablations → self-consistency → DPO → GRPO) it explains the method, shows the key
implementation from the `hw4` package, runs it and displays the results. Secrets: `KAGGLE_API_TOKEN` (data + Gemma
from Kaggle Models), `HF_TOKEN` (publishing). A100 ≈ 4 h (L4 also works). Results land in `MyDrive/hw4/runs/`;
copy them into `runs/`, then `python -m hw4.runs` -> `results/experiments.csv`.

## Final submission (fine-tuned MamayLM v3)
Training is stage 2c of the Colab notebook (Gemma: stage 4). The same steps by hand, with the llama.cpp backend
(`R` = folder with the run data;
`data_qwen8b_*` are produced by stage 1 of the notebook and stay on Drive):
```bash
python -m hw4.sft --model mamay --data $R/data_qwen8b_pot_train/sft.jsonl $R/data_qwen8b_pot_synth/sft.jsonl \
  --override $R/data_qwen_freduce_train/sft.jsonl $R/data_qwen_freduce_synth/sft.jsonl \
             $R/data_qwen_fix4_train/sft.jsonl $R/data_qwen_fix4_synth/sft.jsonl \
  --bs 4 --grad-accum 4 --name sft_mamay_pot_v3
python -m hw4.merge --run sft_mamay_pot_v3
python -m hw4.export_gguf --merged weights/sft_mamay_pot_v3 --quant Q8_0 --out weights/gguf/sft_mamay_pot_v3-Q8_0.gguf
python -m hw4.serve --gguf weights/gguf/sft_mamay_pot_v3-Q8_0.gguf -- \
  python -m hw4.infer --backend llamacpp --model sft_mamay_pot_v3 --strategy pot0 --n 5 --temperature 0.4 \
  --greedy-first --pot-retries 3 --fallback cot --splits val test --name q8_sft_mamay_pot_v3_sc5
python -m hw4.submission --run q8_sft_mamay_pot_v3_sc5 --out submissions/q8_sft_mamay_pot_v3_sc5.csv
```
The published adapter (`lizabugir/mamaylm-4b-ukr-school-math-pot`) is the output of the `hw4.sft` step.
`weights/` stands for any local folder; on Colab it is `/content/weights`.

Backup submission and ensemble:
```bash
python tools/route_by_skill.py --synth runs/data_synth_eval/eval60.jsonl runs/data_synth_eval/close4.jsonl \
  --model v1 local_sft_mamay_pot synth60_sft_mamay_pot,close4_sft_mamay_pot \
  --model v2 q4_sft_mamay_pot_v2 synth60_sft_mamay_pot_v2,close4_sft_mamay_pot_v2 --name routed_sft_mamay
python -m hw4.ensemble --run mamay:q8_sft_mamay_pot_v3_sc5:1.0 --run gemma:q8_sft_gemma_pot_v3_sc5:1.0 \
  --splits val test --name ens_v3_sc5
python tools/make_figures.py     # images/lb_progression.png, images/synth_error_analysis.png
```
`notebooks/02_prompting.ipynb` builds the other result figures.

Note on teachers: the `data_qwen_freduce_*` and `data_qwen_fix4_*` runs used Qwen3-4B (Q4_K_M) in a local
llama.cpp server; the `teacher` field in their `config.json` is the unused command-line default.

## Laptop runs (prompting, teacher on a 4 GB GPU)
```bash
tools/local_queue.sh teacher      # Qwen3-4B (4-bit GGUF) teacher data for the train side
tools/local_queue.sh prompting    # both models x zero-shot / CoT / few-shot / plan / tool use / self-consistency
```
llama.cpp server with 4-bit GGUF models (`tools/llama_server.sh`, RAM-capped); clients via `safe_run.sh`.

| Path | What |
|---|---|
| `src/hw4/data.py` | loading, fixed train/val split |
| `src/hw4/answers.py` | number extraction from model output, canonical answer format |
| `src/hw4/prompts.py` | prompting strategies: zeroshot, cot, fewshot, plan, pot (tool use) |
| `src/hw4/sandbox.py` | isolated execution of model-written Python |
| `src/hw4/infer.py` | vLLM batch inference, self-consistency voting, fallback |
| `src/hw4/evaluate.py` | accuracy per skill, matching wrong answers to `typical_errors` |
| `src/hw4/synth.py` | my own generators of new problems for all 29 skills (training data only) |
| `src/hw4/teacher.py` | Qwen3 teacher solutions, verified against the answer |
| `src/hw4/sft.py`, `dpo.py`, `grpo.py` | LoRA SFT, DPO, GRPO (TRL + PEFT) |
| `src/hw4/train_utils.py`, `merge.py`, `hub.py` | student loading, LoRA merge for vLLM, HF publishing with model card |
| `src/hw4/runs.py`, `submission.py` | run storage, submission file with format checks |
| `src/hw4/export_gguf.py`, `serve.py`, `ensemble.py` | GGUF conversion, llama.cpp server wrapper, vote ensemble |
| `tools/route_by_skill.py`, `make_figures.py` | per-skill model routing on synthetic sets, report figures |
| `tools/make_colab.py` | generates the Colab notebook and the private code zip |
| `tools/llama_server.sh`, `local_queue.sh` | local 4-bit inference server and run queues |
| `kernels/` | Kaggle launch (private code dataset + code-hash check) and fetch scripts |
