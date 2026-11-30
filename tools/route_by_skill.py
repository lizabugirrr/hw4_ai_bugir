"""Per-skill choice between two models, decided on MY synthetic problems (never on val/test answers).

python tools/route_by_skill.py --synth runs/data_synth_eval/eval60.jsonl \
    --a synth60_sft_mamay_pot local_sft_mamay_pot0h --b synth60_sft_mamay_pot_v2 q4_sft_mamay_pot_v2 \
    --name routed_sft_mamay
For each skill, the model with the higher synthetic accuracy answers that skill's test rows (ties -> model b).
Val accuracy of the routed run is reported as a check; it is not used for the choice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hw4.runs import RUNS  # noqa: E402


def synth_acc(run: str, gold: dict) -> pd.Series:
    d = pd.read_parquet(next((Path(RUNS) / run).glob("*_preds.parquet")))
    d["ok"] = d["pred"].astype(str) == d["id"].map(gold)
    return d.groupby("skill")["ok"].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--a", nargs=2, required=True, metavar=("SYNTH_RUN", "RUN"))
    ap.add_argument("--b", nargs=2, required=True, metavar=("SYNTH_RUN", "RUN"))
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    gold = {r["id"]: r["answer"] for r in map(json.loads, open(a.synth))}
    acc = pd.DataFrame({"a": synth_acc(a.a[0], gold), "b": synth_acc(a.b[0], gold)})
    acc["use"] = (acc["a"] > acc["b"]).map({True: "a", False: "b"})
    print(acc.round(3).to_string())
    print("synthetic acc: a", round(acc["a"].mean(), 4), "b", round(acc["b"].mean(), 4),
          "routed", round(acc[["a", "b"]].max(axis=1).mean(), 4))
    out = Path(RUNS) / a.name
    out.mkdir(parents=True, exist_ok=True)
    runs = {"a": a.a[1], "b": a.b[1]}
    metrics = {"synthetic_per_skill": acc.round(4).to_dict(orient="index")}
    for split in ("val", "test"):
        p = {k: pd.read_parquet(Path(RUNS) / r / f"{split}_preds.parquet") for k, r in runs.items()}
        use = p["b"]["skill"].map(acc["use"]).fillna("b")
        cols = [c for c in p["b"].columns if c in p["a"].columns]
        rows = p["b"][cols].copy()
        alt = p["a"].set_index("id").loc[rows["id"], cols[1:]].reset_index(drop=True)
        rows.loc[use.values == "a", cols[1:]] = alt[use.values == "a"].values
        rows["model"] = use.map(runs).values
        rows.to_parquet(out / f"{split}_preds.parquet", index=False)
        if split == "val" and "correct" in rows:
            metrics["val_acc"] = float(rows["correct"].mean())
            print("val acc (check only):", round(metrics["val_acc"], 4))
    (out / "config.json").write_text(json.dumps({**vars(a), "strategy": "pot0 (per-skill model routing)"}, indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
