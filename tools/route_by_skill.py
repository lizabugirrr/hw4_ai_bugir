"""Per-skill choice between models, decided on MY synthetic problems (never on val/test answers).

python tools/route_by_skill.py --synth runs/data_synth_eval/eval60.jsonl runs/data_synth_eval/close4.jsonl \
    --model v1 local_sft_mamay_pot synth60_sft_mamay_pot,close4_sft_mamay_pot \
    --model v2 q4_sft_mamay_pot_v2 synth60_sft_mamay_pot_v2,close4_sft_mamay_pot_v2 \
    --name routed_sft_mamay
--model LABEL TEST_RUN SYNTH_RUNS: SYNTH_RUNS (comma-separated) hold <set>_preds.parquet for the synthetic sets.
For each skill the model with the most correct synthetic answers answers that skill's val/test rows; ties go to the
model listed LAST (the newest). Val accuracy of the routed run is printed as a check only, never used for the choice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hw4.runs import RUNS  # noqa: E402


def synth_correct(runs: list[str], gold: dict[str, dict]) -> pd.DataFrame:
    parts = []
    for run in runs:
        for p in (Path(RUNS) / run).glob("*_preds.parquet"):
            if p.name.removesuffix("_preds.parquet") not in gold:   # val/test files of the same run
                continue
            g = gold[p.name.removesuffix("_preds.parquet")]
            d = pd.read_parquet(p)
            d["ok"] = d["pred"].astype(str) == d["id"].map(g)
            parts.append(d[["skill", "ok"]])
    d = pd.concat(parts)
    return d.groupby("skill")["ok"].agg(["sum", "count"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", nargs="+", required=True)
    ap.add_argument("--model", nargs=3, action="append", required=True, metavar=("LABEL", "TEST_RUN", "SYNTH_RUNS"))
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    gold = {Path(f).stem: {r["id"]: r["answer"] for r in map(json.loads, open(f))} for f in a.synth}
    labels = [m[0] for m in a.model]
    runs = {m[0]: m[1] for m in a.model}
    stats = {m[0]: synth_correct(m[2].split(","), gold) for m in a.model}
    table = pd.DataFrame({lab: stats[lab]["sum"] / stats[lab]["count"] for lab in labels})
    correct = pd.DataFrame({lab: stats[lab]["sum"] for lab in labels})
    table["use"] = correct[labels[::-1]].idxmax(axis=1)   # ties -> the model listed last
    table["n"] = stats[labels[-1]]["count"]
    print(table.round(4).to_string())
    print("synthetic acc:", {lab: round(float(correct[lab].sum() / table["n"].sum()), 4) for lab in labels},
          "routed", round(float(correct.max(axis=1).sum() / table["n"].sum()), 4))

    out = Path(RUNS) / a.name
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"synthetic_per_skill": table.round(4).to_dict(orient="index")}
    for split in ("val", "test"):
        p = {lab: pd.read_parquet(Path(RUNS) / r / f"{split}_preds.parquet").set_index("id") for lab, r in runs.items()}
        base = p[labels[-1]]
        cols = [c for c in base.columns if all(c in q.columns for q in p.values())]
        use = base["skill"].map(table["use"]).fillna(labels[-1])
        rows = pd.concat([p[lab].loc[use.index[use == lab], cols] for lab in labels]).loc[base.index].reset_index()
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
