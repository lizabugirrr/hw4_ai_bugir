---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Yelyzaveta Bugir
course: Artificial Intelligence · UCU
date: 2026-12-03
---

## 1. Summary

We solve Ukrainian grade-5 math word problems using only the permitted 4B open models (**MamayLM-Gemma-3-4B-IT** and **Gemma-3-4B-it**). Combining **Program-of-Thought (PoT)** execution in an isolated Python sandbox, **execution-verified synthetic teacher data**, **targeted iterative error fixing (`v1 → v2 → v3`)**, **`Q8_0` inference**, and **greedy-first self-consistency (`n=5`)** pushed performance from `0.7860` (base CoT) to **`1.0000` on validation (458/458)**, **`1.0000` on 2,769 held-out synthetic stress-test problems**, and **`1.00000` on the Kaggle Public Leaderboard**. An independently fine-tuned **Gemma-3-4B-it** agrees with **MamayLM-4B** on **99.94% (3,559/3,561)** of test problems, and their 10-vote ensemble reproduces the exact `1.00000` submission.

---

## 2. Data, Split & Canonical Formatting

The dataset contains **1,526 training** and **3,561 test** problems stratified across **29 math skills** (arithmetic, decimals, fractions, rounding, percentages, unit conversions, geometry, equations, motion, and 1–2 step word problems). We fix a single stratified **70/30 validation split** (`1,068` train / `458` val, seed 42); all few-shot pools, teacher solutions, and SFT runs use strictly the train side.

![Problems per skill](images/eda_skills.png)

Exact-match evaluation requires canonical formatting (`hw4.answers.canonical`): integers without spaces (`1220`), finite decimals with a dot and no trailing zeros (`17.7`) **if and only if** the problem statement itself contains a decimal number, and reduced fractions `a/b` otherwise (`207 : 10 → 207/10`, `1,012 : 1000 → 0.001012`). This deterministic formatting rule reproduces **1,526 / 1,526 (100%)** training answers with zero mismatches and never alters the numeric value produced by the model.

---

## 3. Prompting Baselines: Gemma-3-4B vs MamayLM-4B

We first evaluated both base 4B models (`Q4_K_M` via `llama.cpp`, greedy decoding) across eight prompting strategies on the fixed 458-problem validation split:

| Strategy | Description | Gemma-3-4B val | MamayLM-4B val | MamayLM Public LB |
|---|---|---:|---:|---:|
| `zeroshot` | Direct answer only | 0.6594 | 0.6834 | — |
| `cot` | Step-by-step Ukrainian CoT | 0.7511 | 0.7860 | — |
| `fewshot` | CoT + 3 same-skill train examples | 0.8100 | 0.6921 | — |
| `plan` | Plan-then-solve CoT | 0.9017 | 0.8559 | — |
| `pot0` | Zero-shot Python program (`Fraction`) | 0.7860 | 0.7969 | — |
| `pot` | PoT + 3 generic format demos | 0.8188 | 0.9039 | 0.87546 |
| `pot_sc5` | PoT + self-consistency (`n=5, T=0.7`) | 0.8166 | 0.9061 | — |
| **`potfs`** | **PoT + 3 retrieved verified same-skill demos** | **0.9607** | **0.9803** | **0.96722** |

![Prompting strategies comparison](images/prompting_strategies.png)

Offloading calculation to an isolated Python interpreter (`fractions.Fraction`, 5 s timeout, CoT fallback on crash) eliminates multi-digit arithmetic errors, which dominate CoT failures. Adding 3 verified same-skill program demonstrations (`potfs`) raises zero-training MamayLM accuracy to `0.9803` (`0.96722` LB), and shows a consistent ~2 pp advantage for Ukrainian-pretrained MamayLM over base Gemma-3-4B.

![Per-skill validation accuracy](images/per_skill.png)

---

## 4. Teacher Distillation, LoRA SFT & Iterative Error Diagnosis

To internalize program generation into the 4B students without long few-shot prompts, we built programmatic generators (`hw4.synth`) for all 29 skills (deduplicated against all train/test statements). Open **Qwen3-8B / Qwen3-4B** teachers (non-thinking mode, used offline only on train + synthetic problems) generated candidate Python programs, and **execution-verified rejection sampling** kept only programs reproducing the exact reference answer.

We fine-tuned **MamayLM-4B** with LoRA (`r=16, α=32`, dropout `0.05`, all language-model attention and MLP projections, `bf16`, cosine LR `1e-4`, 2 epochs, effective batch 16, completion-only loss) on the plain zero-shot `pot0` prompt.

Because `val` (458 problems) quickly saturated at `1.0000`, we created two fresh, held-out synthetic stress-test sets — **`eval60`** (1,740 problems, 60/skill) and **`close4`** (1,029 problems targeting the 4 hardest skills) — to diagnose subtle systematic bugs without touching test labels:

1. **SFT v1 (`0.9956` val, `0.98689` LB):** Made `18` errors on `eval60`, of which `16` were in `F-REDUCE` (*"by which largest number can $a/b$ be reduced?"*). The student copied a teacher habit of wrapping `Fraction(a, b)` first — which auto-reduces — and then calling `gcd(f.numerator, f.denominator)`, always returning `1`. Adding a one-sentence library note (`pot0h`) raised val to `1.0000` and Public LB to `0.99625`.
2. **SFT v2 (`1.0000` val, `0.99719` LB routed):** Replaced `F-REDUCE` training rows with clean teacher programs (rejecting `Fraction` inside gcd solutions), eliminating all `F-REDUCE` errors (`100%` on `eval60`). Per-skill routing between v1 and v2 based strictly on `eval60`/`close4` reached `0.99719` LB (~3 errors on public test). However, stress-testing on `close4` exposed 4 remaining systematic errors:
   - **`N-ROUND`:** All `140/140` test solutions used Python's `round()`, which applies banker's rounding (half-to-even, e.g. `387745 → 387740` instead of `387750`).
   - **`P-PCT`:** Occasional multiplication instead of division on inverse percentage word problems.
   - **`U-LEN` & `U-TIME`:** Rare unit conversion slips (e.g. `1 km = 100000 dm`, `1 day = 24 min`).
3. **SFT v3 + `Q8_0` + Greedy-First SC5 (`1.0000` val, `1.0000` eval60, `1.0000` close4, `1.00000` LB):** Regenerated teacher data for `N-ROUND`, `P-PCT`, `U-LEN`, `U-TIME` with teacher-only reference notes (`pot0t`) and rejected any `N-ROUND` solution calling `round(` (`5,769` total examples, final training loss `0.0945`). At inference we replaced `Q4_K_M` with **`Q8_0`** GGUF via `llama.cpp`, used **greedy-first self-consistency** (`n=5`: sample 0 at `T=0.0` for deterministic tie-breaking, samples 1–4 at `T=0.4`), and added **PoT-retry** with `stderr` feedback prior to CoT fallback. On `test`:
   - `round()` calls in `N-ROUND` dropped from **140/140 to 0/140**.
   - CoT fallbacks dropped to **0/3,561** (`100%` clean Python execution).
   - Relative to `routed_sft_mamay` (`0.99719` LB), exactly 6 test predictions changed (`P-PCT: 3`, `N-ROUND: 2`, `U-LEN: 1`), raising Public LB to **`1.00000`**.

![Validation and Public LB progression](images/lb_progression.png)

![Synthetic stress-test error reduction](images/synth_error_analysis.png)

---

## 5. Ablations & Cross-Family Verification

| Run | Model | Precision / Decoding | `val` (458) | `eval60` (1,740) | `close4` (1,029) | Public LB |
|---|---|---|---:|---:|---:|---:|
| `q4_sft_mamay_pot_trainonly` | MamayLM (no synth) | Q4_K_M, greedy | 0.9891 | — | — | — |
| `local_sft_mamay_pot` | MamayLM SFT v1 | Q4_K_M, greedy | 0.9956 | 0.9897 (18 err) | 0.9854 (15 err) | 0.98689 |
| `local_sft_mamay_pot0h` | MamayLM SFT v1 + tip | Q4_K_M, greedy | 1.0000 | — | — | 0.99625 |
| `routed_sft_mamay` | MamayLM v1/v2 routed | Q4_K_M, greedy | 1.0000 | 0.9989 (2 err) | 0.9854 (15 err) | 0.99719 |
| `q8_sft_gemma_pot_v3_sc5` | Gemma-3-4B SFT v3 | Q8_0, SC5 | 1.0000 | 0.9989 (2 err) | 0.9942 (6 err) | — |
| **`q8_sft_mamay_pot_v3_sc5`** | **MamayLM SFT v3** | **Q8_0, SC5** | **1.0000** | **1.0000 (0 err)** | **1.0000 (0 err)** | **1.00000** |
| **`ens_v3_sc5`** | **MamayLM + Gemma v3** | **Q8_0, 10-vote** | **1.0000** | — | — | **1.00000*** |

*\*`ens_v3_sc5` produces byte-identical predictions to `q8_sft_mamay_pot_v3_sc5` across all 3,561 test rows.*

- **Effect of synthetic data:** Training on the 1,068 real train problems alone (`q4_sft_mamay_pot_trainonly`) drops validation accuracy to **`0.9891`** (5 errors in `F-REDUCE`, `U-MASS`, `U-LEN`), confirming that execution-verified synthetic problems are essential for coverage across all 29 skills.
- **Effect of Ukrainian continued pre-training (MamayLM vs Gemma-3-4B):** Trained on the exact same `v3` data and evaluated with the exact same `Q8_0` SC5 pipeline, both models achieve `1.0000` on `val`, but **MamayLM makes 0/2,769 errors** on `eval60 + close4` whereas **Gemma-3-4B makes 8/2,769 errors** — all 8 in Ukrainian measurement-unit conversions (`U-LEN: 2`, `U-TIME: 6`).
- **Cross-family test agreement:** Across the entire 3,561-row test set, `MamayLM v3` and `Gemma v3` agree on **3,559 / 3,561 (99.94%)** problems (`100.00%` on `val`). On the only 2 disagreements (both in `P-PCT`), the 10-vote ensemble resolves both in favor of `MamayLM v3`, giving high confidence for Private LB generalization.

---

## 6. Rules Compliance & Reproducibility

- **Permitted models only:** Every validation and test prediction is generated exclusively by **MamayLM-Gemma-3-4B-IT** or **Gemma-3-4B-it**. `Qwen3` was used strictly offline as a teacher on train-side and synthetic problems; no proprietary models were used.
- **No leakage:** Validation (`458` rows) and test (`3,561` rows) were never used for teacher data, few-shot pools, synthetic generation, or model selection (routing and error diagnosis used only our own synthetic sets `eval60` and `close4`).
- **Code & artifacts:** Full modular pipeline in `src/hw4/`, reproducible Colab notebook in `kernels/colab_00_all_a100.ipynb`, experiment logs in `results/experiments.csv` and `results/leaderboard.csv`, and published LoRA adapter at [lizabugir/mamaylm-4b-ukr-school-math-pot](https://huggingface.co/lizabugir/mamaylm-4b-ukr-school-math-pot).
