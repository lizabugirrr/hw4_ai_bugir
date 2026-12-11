---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Yelyzaveta Bugir
course: Artificial Intelligence · UCU
date: 2026-12-11
---

## 1. Summary

The task is grade-5 math word problems in Ukrainian, answered only by **MamayLM-Gemma-3-4B-IT** or **Gemma-3-4B-it**. The final system is MamayLM fine-tuned (LoRA) to write a short Python program that we execute: **val 1.000 (458/458), Kaggle public LB 1.00000**, up from 0.786 for base chain-of-thought (CoT).

**Selected final submissions:** `q8_sft_mamay_pot_v3_sc5.csv` (main, LB 1.00000) and `routed_sft_mamay.csv` (backup, LB 0.99719). Model: [HF adapter](https://huggingface.co/lizabugir/mamaylm-4b-ukr-school-math-pot). Code: [GitHub](https://github.com/lizabugirrr/hw4_ai_bugir).

## 2. Method

**Data and format.** One fixed stratified split of `train.csv` (1,068 train / 458 val, seed 42) is used for every comparison; few-shot examples and teacher data come only from the train side. Answers are normalized to the competition format (a decimal only if the statement contains a decimal, otherwise a reduced fraction); this rule reproduces all 1,526 train answers.

**Prompting.** Eight strategies were run on both base models (4-bit GGUF, llama.cpp; Table A1): zero-shot, CoT, few-shot, plan-then-solve, three program-of-thought (PoT) variants and self-consistency. In PoT the model writes Python, which runs in an isolated interpreter with a 5 s timeout; if it fails, the same model answers with CoT.

**Training data.** My own generators for all 29 skills produce new problems with exact answers (statements equal to train/test ones are dropped). **Qwen3-8B**, used only as an offline teacher, wrote programs for train and synthetic problems; a program is kept only if it reproduces the reference answer (base data: 1,029 train and 4,166 synthetic solutions). For skills with diagnosed errors the rows were later replaced by **Qwen3-4B** programs with a teacher-only hint.

**Fine-tuning.** LoRA SFT (r=16, α=32, dropout 0.05, language model only, bf16, lr 1e-4 cosine, 2 epochs, effective batch 16, loss on the completion). The final run has 5,769 examples.

## 3. Results

| Step (MamayLM) | val | public LB |
|---|---:|---:|
| Base, CoT | 0.786 | -- |
| Base, best prompting (PoT + 3 retrieved same-skill programs) | 0.980 | 0.96722 |
| SFT v1, train problems only | 0.989 | -- |
| SFT v1, train + synthetic | 0.996 | 0.98689 |
| SFT v1 + one-line hint about `Fraction` | 1.000 | 0.99625 |
| SFT v1/v2 routed per skill | 1.000 | 0.99719 |
| **SFT v3, Q8_0, self-consistency n=5** | **1.000** | **1.00000** |

**Prompting.** Tool use matters most: it removes the multi-digit arithmetic slips that dominate CoT errors, and verified same-skill demonstrations take MamayLM to 0.980 (Gemma 0.961). Few-shot CoT *hurt* MamayLM (0.692 vs 0.786) but helped Gemma, and self-consistency on base PoT added almost nothing.

**Synthetic data** raised SFT val accuracy from 0.989 to 0.996.

**Error-driven iteration.** Val saturated at 1.000, so I built two synthetic stress sets: `eval60` (1,740 problems) and `close4` (1,029, four hardest skills). Routing between models was decided on these sets only; the fraction bug below first showed up on val (Figure A3).

1. **v1:** 16 of 18 `eval60` errors were "largest number by which a/b can be reduced": the student wrapped `Fraction(a, b)` (auto-reducing) before `gcd` and answered 1.
2. **v2:** cleaner data for that skill fixed it but was worse on `close4` (33 errors vs 15), so v1 and v2 were routed per skill.
3. **v3:** new data for four skills: rounding (Python's `round()` is half-to-even), percentages, length and time units. With Q8_0 weights, greedy-first sampling and up to 3 PoT retries on errors it makes 0 errors on both stress sets.

I also counted code patterns (e.g. `round(`) in the programs generated for test statements, as a descriptive check without labels.

**Gemma vs MamayLM.** Gemma fine-tuned with the same v3 recipe also gets val 1.000 but makes 8 errors on the stress sets (all in unit conversions) against 0 for MamayLM. The two agree on 3,559/3,561 test answers; their 10-vote ensemble gives a file identical to the MamayLM one.

**Did not work / limits.** vLLM on Colab L4 produced garbled Gemma 3 output (val 0.28 for the untouched base model), so evaluation moved to llama.cpp. Stronger hints and gcd demonstrations for the fraction skill did not beat the one-line hint. The first DPO and GRPO attempts on Colab crashed at the start of training (GRPO ran out of GPU memory); GRPO later ran with smaller batches (§4), DPO has no results. Val (458 problems) cannot separate the last steps, and the public LB covers only 30% of test.

## 4. Bonus items

- **Synthetic training data:** my own generators for all 29 skills, programs verified by execution. Measured effect (SFT v1, same prompt and quantization): val 0.989 with train problems only vs 0.996 with synthetic data added (5 vs 2 errors, a small difference on 458 problems).
- **Distillation from Qwen3:** the 4B students were fine-tuned on Qwen3 programs that reproduce the reference answer. I did not train a no-teacher control, so the teacher's separate effect is not measured.
- **Reasoning with verifiable rewards (GRPO):** continued SFT v1 for 150 steps (reward: executed code equals the answer, plus 0.1 for format; 497 train and synthetic problems of five weak skills; 8 samples per prompt). Same Q4 inference before → after, errors: val 2 → 1 (of 458), `eval60` 16 → 13 (of 1,632, without the 108 statements that also occur in the synthetic pool), `close4` 18 → 10 (of 1,029). A modest gain from one run; the mean reward was already near its maximum from the first steps. The final submissions use v3, not this model.

## 5. How to run

Full commands are in [RUNNING.md](https://github.com/lizabugirrr/hw4_ai_bugir/blob/main/RUNNING.md). Training: `kernels/colab_00_all_a100.ipynb`. Final prediction: merge the adapter, export to Q8_0 GGUF, then run `hw4.infer --strategy pot0 --n 5 --temperature 0.4 --greedy-first --pot-retries 3 --fallback cot`.

---

## Appendix

**Table A1. Validation accuracy of the base models by prompting strategy.**

| Strategy | Gemma-3-4B | MamayLM-4B |
|---|---:|---:|
| zero-shot | 0.659 | 0.683 |
| CoT | 0.751 | 0.786 |
| few-shot CoT (3 same-skill) | 0.810 | 0.692 |
| plan-then-solve | 0.902 | 0.856 |
| PoT, no demos | 0.786 | 0.797 |
| PoT, 3 generic demos | 0.819 | 0.904 |
| PoT + self-consistency (n=5) | 0.817 | 0.906 |
| PoT, 3 retrieved same-skill demos | **0.961** | **0.980** |

**Table A2. Weakest skills (val accuracy) and typical errors.** A "typical" error equals one of the problem's `typical_errors` values.

| Run | Weakest skills | Errors (typical) |
|---|---|---|
| Gemma CoT | multi-digit subtraction 0.28, division with remainder 0.29, decimal addition 0.31 | 114 (22) |
| MamayLM CoT | decimal subtraction 0.39, multi-digit division 0.41, multiplication 0.44 | 98 (10) |
| Gemma PoT | -- | 83 (11) |
| MamayLM PoT | -- | 44 (16) |
| Gemma retrieved PoT | mixed numbers 0.80; fraction reduction, units 0.88 | 18 (6) |
| MamayLM retrieved PoT | mixed numbers 0.60; mass units 0.88 | 9 (2) |

CoT errors are mostly arithmetic slips; with PoT the typical ones are wrong-operation misconceptions (divide instead of multiply, forgotten step). The final fine-tuned model is correct on every val problem of all 29 skills. Details: `notebooks/02_prompting.ipynb`.

![Figure A1. Prompting strategies](images/prompting_strategies.png)

![Figure A2. Per-skill validation accuracy](images/per_skill.png)

![Figure A3. Errors on the synthetic stress sets](images/synth_error_analysis.png)

![Figure A4. Validation and public LB progression](images/lb_progression.png)

![Figure A5. Problems per skill](images/eda_skills.png)
