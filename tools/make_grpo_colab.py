"""Writes kernels/colab_grpo.ipynb: the GRPO bonus run on top of SFT v1, using the setup cells of make_colab.

python tools/make_grpo_colab.py

SFT v1 is the start point on purpose: v3 makes no errors on val or on the synthetic sets, so a gain could not be
measured there. The first GRPO attempt (on v3, 16 completions per micro-batch) ran out of GPU memory, hence --bs 8.
The code package is the same hw4-code.zip as before (no code change).
"""
from __future__ import annotations

import json

import make_colab as mc

INTRO = """# HW4 bonus · GRPO with a verifiable reward, starting from SFT v1

The model writes 8 programs per problem; reward 1 if running the program gives the reference answer (+0.1 for a
well-formed code block). Training problems: the train side of the split and my synthetic problems, 5 weak skills of
v1. Never val or test.

**Run:** Runtime → L4 or A100 → Run all. Secrets: `KAGGLE_API_TOKEN`, `HF_TOKEN`. About 1 hour on L4 (estimate).
Needs `runs/sft_mamay_pot/` (adapter), `runs/data_synth/`, `runs/data_synth_eval/` already in `MyDrive/hw4/`."""

EVAL = ("python -m hw4.serve --gguf {R}/gguf/%s-Q4_K_M.gguf -- python -m hw4.infer --backend llamacpp --model %s "
        "--strategy pot0 --fallback cot --splits val {R}/data_synth_eval/eval60.jsonl "
        "{R}/data_synth_eval/close4.jsonl --name %s")

TRAIN = f"""env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
stage(
    '!python -m hw4.merge --run sft_mamay_pot',
    '!python -m hw4.grpo --model {{W}}/sft_mamay_pot --synth {{R}}/data_synth/problems.jsonl '
    '--skills F-REDUCE N-ROUND P-PCT U-LEN U-TIME --bs 8 --num-generations 8 --max-completion 256 '
    '--max-steps 150 --no-vllm --name grpo_mamay_pot_v1',
    '!python -m hw4.merge --run grpo_mamay_pot_v1 --unless-exists {{R}}/gguf/grpo_mamay_pot_v1-Q4_K_M.gguf',
    '!python -m hw4.export_gguf --merged {{W}}/grpo_mamay_pot_v1 --out {{R}}/gguf/grpo_mamay_pot_v1-Q4_K_M.gguf',
    '!{EVAL % ("grpo_mamay_pot_v1", "grpo_mamay_pot_v1", "q4_grpo_mamay_pot_v1")}',
    '!{EVAL % ("sft_mamay_pot", "sft_mamay_pot", "q4_v1_before_grpo")}',
)"""

RESULTS = """# before vs after; eval60 statements that also occur in the synthetic training file are not counted
seen = {json.loads(l)['statement'] for l in open(f'{RUNS}/data_synth/problems.jsonl')}
rows = []
for split in ['val', 'eval60', 'close4']:
    for label, name in [('SFT v1', 'q4_v1_before_grpo'), ('SFT v1 + GRPO', 'q4_grpo_mamay_pot_v1')]:
        d = pd.read_parquet(f'{RUNS}/{name}/{split}_preds.parquet')
        if split != 'val':
            gold = {str(r['id']): r for r in map(json.loads, open(f'{RUNS}/data_synth_eval/{split}.jsonl'))}
            d = d[[gold[str(i)]['statement'] not in seen for i in d.id]]
            wrong = sum(str(p) != str(gold[str(i)]['answer']) for i, p in zip(d.id, d.pred))
        else:
            wrong = int((~d.correct.astype(bool)).sum())
        rows.append({'split': split, 'model': label, 'problems': len(d), 'errors': wrong})
table = pd.DataFrame(rows); display(table)
table.to_csv(f'{RUNS}/grpo_mamay_pot_v1/before_after.csv', index=False)
m = metrics('grpo_mamay_pot_v1')
r = [(e['step'], e['reward']) for e in m['log'] if 'reward' in e]
if r:
    plt.figure(figsize=(6, 3)); plt.plot(*zip(*r)); plt.xlabel('step'); plt.ylabel('mean reward'); plt.show()"""


def main():
    cells = [(mc.M, INTRO), (mc.C, mc.SETUP), (mc.C, mc.INSTALL.replace("__PINS__", mc.PINS)), (mc.C, mc.DATA),
             (mc.C, mc.HELPERS), (mc.C, TRAIN), (mc.C, RESULTS),
             (mc.C, "if AUTO_STOP:\n    from google.colab import runtime\n    runtime.unassign()")]
    nb = {"cells": [mc.cell(k, s) for k, s in cells],
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = mc.ROOT / "kernels" / "colab_grpo.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
