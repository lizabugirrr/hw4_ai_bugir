"""Weighted majority-vote ensemble over multiple model inference runs.

python -m hw4.ensemble \
    --run mamay:q8_sft_mamay_pot_v3_sc5:1.0 \
    --run gemma:q8_sft_gemma_pot_v3_sc5:1.0 \
    --splits val test --name ens_v3_sc5

Each --run has format LABEL:RUN_NAME or LABEL:RUN_NAME:WEIGHT (default weight 1.0).
Ties break in favor of the candidate appearing earliest in the first-listed run.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .evaluate import accuracy
from .runs import RUNS, load_preds, save_run


def parse_run_spec(spec: str) -> tuple[str, str, float]:
    """Parse LABEL:RUN_NAME[:WEIGHT] -> (label, run_name, weight)."""
    parts = spec.split(":")
    if len(parts) == 2:
        return parts[0], parts[1], 1.0
    if len(parts) == 3:
        return parts[0], parts[1], float(parts[2])
    raise ValueError(f"Expected LABEL:RUN_NAME[:WEIGHT], got: {spec!r}")


def _row_votes(row: pd.Series, mode: str) -> list[str]:
    if mode == "votes" and "votes" in row and pd.notna(row["votes"]):
        try:
            raw = json.loads(row["votes"])
            cands = [str(x) for x in raw if x is not None and pd.notna(x)]
            if cands:
                return cands
        except (TypeError, ValueError):
            pass
    pred = row.get("pred")
    if pred is not None and pd.notna(pred):
        return [str(pred)]
    return []


def ensemble_split(
    run_specs: list[tuple[str, str, float]],
    dfs: dict[str, pd.DataFrame],
    mode: str = "votes",
    normalize_votes: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Combine predictions across runs for one split, preserving base row order."""
    base_label = run_specs[0][0]
    base = dfs[base_label]
    indexed = {lab: df.set_index("id") for lab, df in dfs.items()}

    rows = []
    disagree_skills: Counter[str] = Counter()
    for id_val, base_row in indexed[base_label].iterrows():
        scores: dict[str, float] = {}
        preds_per_run: list[str | None] = []
        for lab, _, weight in run_specs:
            r = indexed[lab].loc[id_val]
            p = r.get("pred")
            preds_per_run.append(None if p is None or pd.isna(p) else str(p))
            cands = _row_votes(r, mode)
            if not cands:
                continue
            w = weight / len(cands) if normalize_votes else weight
            for c in cands:
                scores[c] = scores.get(c, 0.0) + w

        best = max(scores.items(), key=lambda kv: kv[1])[0] if scores else None
        agree = len(set(preds_per_run)) == 1 and preds_per_run[0] is not None
        if not agree:
            disagree_skills[str(base_row["skill"])] += 1
        row_out = {
            "id": id_val,
            "skill": base_row["skill"],
            "pred": best,
            "votes": json.dumps({k: round(v, 4) for k, v in scores.items()}, ensure_ascii=False),
            "agree": agree,
            "source": f"ensemble_{mode}",
        }
        if "answer" in base_row:
            row_out["answer"] = base_row["answer"]
            row_out["correct"] = (str(best) == str(base_row["answer"])) if best is not None else False
        rows.append(row_out)

    res = pd.DataFrame(rows)
    if "id" in base.columns:
        res = res.set_index("id").loc[base["id"]].reset_index()
    stats = {
        "n": len(res),
        "agree_rate": float(res["agree"].mean()) if len(res) else 1.0,
        "disagreements": int((~res["agree"]).sum()) if len(res) else 0,
        "disagree_by_skill": dict(disagree_skills.most_common()),
    }
    return res, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL:RUN_NAME[:WEIGHT]")
    ap.add_argument("--mode", choices=["votes", "pred"], default="votes")
    ap.add_argument("--normalize-votes", action="store_true", help="divide each run's weight across its non-null votes")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=None, help="output runs dir (default RUNS)")
    a = ap.parse_args()

    specs = [parse_run_spec(s) for s in a.run]
    preds: dict[str, pd.DataFrame] = {}
    metrics: dict = {"runs": [{"label": l, "run": r, "weight": w} for l, r, w in specs]}

    for split in a.splits:
        if not all((Path(RUNS) / r / f"{split}_preds.parquet").exists() for _, r, _ in specs):
            continue
        dfs = {lab: load_preds(run_name, split) for lab, run_name, _ in specs}
        res, stats = ensemble_split(specs, dfs, mode=a.mode, normalize_votes=a.normalize_votes)
        preds[split] = res
        metrics[f"{split}_agree"] = round(stats["agree_rate"], 4)
        metrics[f"{split}_disagreements"] = stats["disagreements"]
        metrics[f"{split}_disagree_by_skill"] = stats["disagree_by_skill"]
        print(
            f"{a.name} [{split}]: {stats['n']} rows, agree={stats['agree_rate']:.4f} "
            f"({stats['disagreements']} disagreements: {stats['disagree_by_skill']})",
            flush=True,
        )
        if split == "val":
            acc = accuracy(res)
            metrics.update(val_acc=acc["acc"], val_n=acc["n"], val_none=acc["n_none"], per_skill=acc["per_skill"])
            print(f"{a.name}: val acc {acc['acc']:.4f} ({acc['n']} rows, {acc['n_none']} without answer)", flush=True)

    if not preds:
        raise FileNotFoundError(f"No common splits {a.splits} found across runs {[r for _, r, _ in specs]} in {RUNS}")

    cfg = {
        "model": "+".join(lab for lab, _, _ in specs),
        "strategy": f"ensemble ({a.mode})",
        "runs": a.run,
        "mode": a.mode,
        "normalize_votes": a.normalize_votes,
        "splits": list(preds.keys()),
        "name": a.name,
    }
    d = save_run(a.name, cfg, metrics, preds, runs_dir=Path(a.out) if a.out else RUNS)
    print("saved", d, flush=True)


if __name__ == "__main__":
    main()
