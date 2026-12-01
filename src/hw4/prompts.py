"""Prompting strategies. Each builds chat messages for one problem.

zeroshot   - answer only, no reasoning
cot        - Ukrainian chain of thought ending with 'Відповідь: <число>' (the organisers' reference setup)
fewshot    - cot + k solved examples of the same skill from the TRAIN side of the split
plan       - plan-then-solve: write the plan first, then compute step by step
pot        - tool use: the model writes Python that stores the result in `answer`; we execute it
potfs      - tool use + k verified teacher programs (Qwen3, checked against the answer) for problems of the
             same skill from the TRAIN side; demos file: env HW4_POT_DEMOS (default runs/data_qwen_pot_train/sft.jsonl)
"""
from __future__ import annotations

import json
import os
import zlib
from functools import lru_cache

import pandas as pd

FORMAT = ("Формат відповіді: ціле число без пробілів (1220), десятковий дріб з крапкою (17.7) "
          "або звичайний дріб a/b (9/10). Без одиниць вимірювання.")

SYSTEM = "Ти уважний вчитель математики для 5 класу. Розв'язуй задачі точно, перевіряй обчислення."

TEMPLATES = {
    "zeroshot": "Тема: {skill_title}\nЗадача: {statement}\n\nДай лише відповідь у форматі «Відповідь: <число>». " + FORMAT,
    "cot": ("Тема: {skill_title}\nЗадача: {statement}\n\nРозв'яжи задачу покроково, записуючи кожне обчислення. "
            "Багатоцифрові числа додавай, віднімай і множ стовпчиком по розрядах. "
            "В останньому рядку напиши «Відповідь: <число>». " + FORMAT),
    "plan": ("Тема: {skill_title}\nЗадача: {statement}\n\nСпочатку коротко склади план розв'язання (що відомо, "
             "що треба знайти, які дії виконати). Потім виконай план крок за кроком, перевір результат "
             "і в останньому рядку напиши «Відповідь: <число>». " + FORMAT),
    "pot": ("Тема: {skill_title}\nЗадача: {statement}\n\nНапиши коротку програму на Python, яка розв'язує задачу. "
            "Не обчислюй нічого в голові: усі дії виконує програма. Для дробів і десяткових чисел використовуй "
            "fractions.Fraction (наприклад, Fraction('26.38')). Результат збережи у змінній answer. "
            "Відповідь дай одним блоком ```python ... ```."),
}

# tool-use tip (pot0h, F-REDUCE only): Fraction reduces itself, which made the fine-tuned model answer 1 for
# "by which largest number can a/b be reduced" on val; the tip names library behaviour, not a solution
FRACTION_TIP = ("Пам'ятай: Fraction(a, b) сам скорочує дріб. Якщо питають, на яке число можна скоротити "
                "дріб a/b, обчислюй math.gcd(a, b) з чисел умови.")

# stronger version (pot0h2): on fresh synthetic F-REDUCE problems the model still wrote Fraction('18/22') first
FRACTION_TIP2 = ("Не створюй Fraction для дробу з умови: Fraction('a/b') одразу скорочується, і НСД стане 1. "
                 "Якщо питають, на яке найбільше число можна скоротити дріб a/b, пиши answer = math.gcd(a, b) "
                 "з чисел a і b з умови.")

# pot0h3: hand-written demo of the code format for the gcd question (fraction 21/49 occurs in no data file)
GCD_DEMO = ("На яке найбільше число можна скоротити дріб 21/49?", "```python\nimport math\nanswer = math.gcd(21, 49)\n```")

# pot0t: facts shown ONLY to the teacher (Qwen3) when it writes training programs for skills where the fine-tuned
# student made systematic mistakes on my synthetic problems; the student is trained on the plain pot0 prompt
TEACHER_TIPS = {
    "F-REDUCE": FRACTION_TIP,
    "N-ROUND": ("Пам'ятай: round() у Python округлює x.5 до парного (round(2.5) == 2), а в школі 5 округлюють угору. "
                "Не використовуй round(): для округлення до 10**k пиши math.floor(Fraction(n, 10**k) + Fraction(1, 2)) * 10**k."),
    "P-PCT": "Пам'ятай: якщо p% числа дорівнює a, то все число дорівнює a * 100 / p.",
    "U-LEN": "Довідка: 1 км = 1000 м = 10000 дм = 100000 см = 1000000 мм; 1 м = 10 дм = 100 см = 1000 мм; 1 дм = 10 см; 1 см = 10 мм.",
    "U-TIME": "Довідка: 1 доба = 24 год = 1440 хв = 86400 с; 1 год = 60 хв = 3600 с; 1 хв = 60 с; 1 тиждень = 7 діб.",
}

# hand-written demonstrations of the *format* of a code answer (generic problems, not from the data)
POT_SHOTS = [
    ("Обчисли: 12,5 - 3,75", "```python\nfrom fractions import Fraction\nanswer = Fraction('12.5') - Fraction('3.75')\n```"),
    ("У магазині було 540 кг яблук. Продали 3/5 усіх яблук. Скільки кілограмів яблук лишилося?",
     "```python\nfrom fractions import Fraction\ntotal = 540\nsold = total * Fraction(3, 5)\nanswer = total - sold\n```"),
    ("Знайди найменше спільне кратне чисел 12 і 18.", "```python\nimport math\nanswer = math.lcm(12, 18)\n```"),
]


def _fewshot_turns(row, pool: pd.DataFrame, k: int, seed: int) -> list[dict]:
    same = pool[(pool["skill"] == row["skill"]) & (pool["id"] != row["id"])]
    if len(same) == 0:
        return []
    ex = same.sample(min(k, len(same)), random_state=seed + zlib.crc32(row["id"].encode()) % 1000)
    turns = []
    for e in ex.itertuples():
        steps = list(e.steps) if isinstance(e.steps, list) else []
        sol = ("Проміжні результати: " + ", ".join(steps) + ".\n") if steps else ""
        turns += [{"role": "user", "content": TEMPLATES["cot"].format(skill_title=e.skill_title, statement=e.statement)},
                  {"role": "assistant", "content": f"{sol}Відповідь: {e.answer}"}]
    return turns


@lru_cache(maxsize=1)
def _pot_demos() -> pd.DataFrame:
    path = os.environ.get("HW4_POT_DEMOS", "runs/data_qwen_pot_train/sft.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    df = pd.DataFrame({"id": [r["id"] for r in rows], "skill": [r["skill"] for r in rows],
                       "prompt": [r["prompt"][-1]["content"].split("\n\n", 1)[-1] for r in rows],
                       "code": [r["completion"][0]["content"] for r in rows]})
    return df.drop_duplicates("id")  # one verified program per problem


def _potfs_turns(row, pool: pd.DataFrame | None, k: int, seed: int) -> list[dict]:
    demos = _pot_demos()
    if pool is not None:  # only problems of the train side of the split (never val/test)
        demos = demos[demos["id"].isin(set(pool["id"]))]
    same = demos[(demos["skill"] == row["skill"]) & (demos["id"] != row["id"])]
    ex = same.sample(min(k, len(same)), random_state=seed + zlib.crc32(row["id"].encode()) % 1000)
    turns = []
    for e in ex.itertuples():
        turns += [{"role": "user", "content": e.prompt}, {"role": "assistant", "content": e.code}]
    return turns


def build(strategy: str, row, pool: pd.DataFrame | None = None, k: int = 3, seed: int = 0) -> list[dict]:
    """Chat messages for one problem. Gemma has no system role: the system text goes into the first user turn."""
    base = "plan" if strategy == "plan" else ("pot" if strategy.startswith("pot") else
                                              "zeroshot" if strategy == "zeroshot" else "cot")
    user = TEMPLATES[base].format(skill_title=row["skill_title"], statement=row["statement"])
    turns: list[dict] = []
    if strategy == "fewshot":
        assert pool is not None, "fewshot needs the train-side pool"
        turns = _fewshot_turns(row, pool, k, seed)
    elif strategy == "potfs":
        turns = _potfs_turns(row, pool, k, seed)
    elif strategy == "pot":
        for q, code in POT_SHOTS:
            turns += [{"role": "user", "content": TEMPLATES["pot"].format(skill_title="", statement=q)},
                      {"role": "assistant", "content": code}]
    if strategy == "pot0h3" and row["skill"] == "F-REDUCE":
        turns = [{"role": "user", "content": TEMPLATES["pot"].format(skill_title=row["skill_title"], statement=GCD_DEMO[0])},
                 {"role": "assistant", "content": GCD_DEMO[1]}]
        user += "\n" + FRACTION_TIP
    if strategy == "pot0t" and row["skill"] in TEACHER_TIPS:
        user += "\n" + TEACHER_TIPS[row["skill"]]
    if strategy in ("pot0h", "pot0h2") and row["skill"] == "F-REDUCE":  # the only skill asking for gcd of a/b
        user += "\n" + (FRACTION_TIP if strategy == "pot0h" else FRACTION_TIP2)
    msgs = turns + [{"role": "user", "content": user}]
    msgs[0] = {"role": "user", "content": SYSTEM + "\n\n" + msgs[0]["content"]}
    return msgs


STRATEGIES = ["zeroshot", "cot", "fewshot", "plan", "pot", "pot0", "pot0h", "pot0h2", "pot0h3", "pot0t", "potfs"]
