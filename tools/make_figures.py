"""Rebuilds the two report figures that are not produced by the notebooks, from committed run predictions.

python tools/make_figures.py   # -> images/lb_progression.png, images/synth_error_analysis.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS, IMG = ROOT / "runs", ROOT / "images"
NAVY, RED = "#1b365d", "#8c1d40"

# label, run, Kaggle submission file (None = never submitted)
STEPS = [("Base CoT", "mamay_cot", None), ("Base PoT", "mamay_pot", "mamay_pot"),
         ("Base PoT-FS", "mamay_potfs", "mamay_potfs"), ("SFT v1\n(train only)", "q4_sft_mamay_pot_trainonly", None),
         ("SFT v1\n(+synth)", "local_sft_mamay_pot", "local_sft_mamay_pot"),
         ("SFT v1\n(+Frac tip)", "local_sft_mamay_pot0h", "local_sft_mamay_pot0h"),
         ("SFT v1/v2\nrouted", "routed_sft_mamay", "routed_sft_mamay"),
         ("SFT v3\n(Q8_0 SC5)", "q8_sft_mamay_pot_v3_sc5", "q8_sft_mamay_pot_v3_sc5")]
STRESS = [("MamayLM\nSFT v1 (Q4)", "synth60_sft_mamay_pot", "close4_sft_mamay_pot"),
          ("MamayLM\nSFT v2 (Q4)", "synth60_sft_mamay_pot_v2", "close4_sft_mamay_pot_v2"),
          ("Gemma-3-4B\nSFT v3 (Q8 SC5)", "q8_sft_gemma_pot_v3_sc5", "q8_sft_gemma_pot_v3_sc5"),
          ("MamayLM\nSFT v3 (Q8 SC5)", "q8_sft_mamay_pot_v3_sc5", "q8_sft_mamay_pot_v3_sc5")]


def progression() -> None:
    lb = pd.read_csv(ROOT / "results" / "leaderboard.csv").set_index("run").public_lb
    val = [json.loads((RUNS / run / "metrics.json").read_text())["val_acc"] for _, run, _ in STEPS]
    pub = [(i, float(lb[sub])) for i, (_, _, sub) in enumerate(STEPS) if sub]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(range(len(val)), val, "o-", color=NAVY, lw=2.2, label="Validation accuracy (458 problems)")
    ax.plot(*zip(*pub), "s--", color=RED, lw=2.2, label="Kaggle Public LB")
    for i, v in enumerate(val):
        ax.annotate(f"{v:.4f}", (i, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=NAVY)
    for i, v in pub:
        ax.annotate(f"{v:.5f}", (i, v), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8, color=RED)
    ax.set_xticks(range(len(STEPS)), [s[0] for s in STEPS], fontsize=8.5)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel("Exact-match accuracy")
    ax.set_title("MamayLM-4B progression")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(IMG / "lb_progression.png", dpi=130)


def stress_errors() -> None:
    counts = {}
    for name, runs in (("eval60", [s[1] for s in STRESS]), ("close4", [s[2] for s in STRESS])):
        gold = {str(r["id"]): str(r["answer"]) for r in
                map(json.loads, open(RUNS / "data_synth_eval" / f"{name}.jsonl"))}
        counts[name] = []
        for run in runs:
            d = pd.read_parquet(RUNS / run / f"{name}_preds.parquet")
            counts[name].append(sum(str(p) != gold[str(i)] for i, p in zip(d.id, d.pred)))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k, (name, label, color) in enumerate((("eval60", "eval60 (1,740 problems, 29 skills)", NAVY),
                                              ("close4", "close4 (1,029 problems, 4 hard skills)", RED))):
        bars = ax.bar([i + (k - 0.5) * 0.36 for i in range(len(STRESS))], counts[name], 0.36, label=label, color=color)
        ax.bar_label(bars, fontsize=9)
    ax.set_xticks(range(len(STRESS)), [s[0] for s in STRESS], fontsize=9)
    ax.set_ylabel("Number of errors")
    ax.set_title("Errors on my synthetic stress sets")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG / "synth_error_analysis.png", dpi=130)


if __name__ == "__main__":
    progression()
    stress_errors()
