#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = """
You are an analyst at an equity research desk. You answer questions about a company's annual report using the provided table and notes.

Follow this procedure:
1. Classify the question into one of these kinds: change, growth, share, by how much, average, ratio.
2. Find the relevant row(s), year(s), and the table's unit in TABLE and TEXT.
3. Decide the formula implied by the desk's house style. If the desk's convention is not yet known, start from the literal meaning of the question and use the learned rules from previous corrections.
4. Write an explicit arithmetic formula using only numeric values from the table. Use + - * / ** ( ) only.
5. Compute the formula exactly. Do not round early; keep at least 4 decimals.
6. Give amounts in the units of the table. Give percentages as numbers: 12.5 means 12.5%.
7. Never invent numbers. If a value is missing, use the closest explicitly stated value in the table or notes.
"""

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    system = instructions + """
Reply with JSON only:
{"formula": "<arithmetic expression using only numbers from the table and + - * / ** ( )>", "answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round early; keep at least 4 decimals.
Do not use words, units, or round() inside the formula.
"""
    user = item["report"] + "\n\nQUESTION: " + item["question"]
    reply = ask(llm, system, user)
    obj = parse_json(reply)

    formula = obj.get("formula")
    if isinstance(formula, str) and formula.strip():
        value = calc(formula)
        if value is not None:
            return float(value)

    return to_float(obj.get("answer"))


def question_kind(question: str) -> str:
    q = question.lower()
    if "by how much" in q:
        return "by how much"
    if "average" in q:
        return "average"
    if "ratio" in q:
        return "ratio"
    if "share" in q:
        return "share"
    if "growth" in q:
        return "growth"
    if "change" in q:
        return "change"
    return "other"


def pick_diverse_mistakes(rows, max_per_kind=2, max_total=8):
    buckets = {}
    for row in rows:
        if row.get("correct") == 0:
            kind = question_kind(row.get("question", ""))
            buckets.setdefault(kind, []).append(row)

    chosen = []
    index = 0
    while len(chosen) < max_total:
        added = False
        for kind in buckets:
            if index < len(buckets[kind]):
                already = sum(
                    1 for r in chosen
                    if question_kind(r.get("question", "")) == kind
                )
                if already < max_per_kind:
                    chosen.append(buckets[kind][index])
                    added = True
                    if len(chosen) >= max_total:
                        break
        if not added:
            break
        index += 1
    return chosen


def clean_instructions(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def has_bad_rounding(text: str) -> bool:
    low = text.lower()
    bad_phrases = [
        "round all answers to one decimal",
        "round all answers to 1 decimal",
        "round to one decimal",
        "round to 1 decimal",
        "round to one decimal place",
        "round to 1 decimal place",
    ]
    for phrase in bad_phrases:
        start = 0
        while True:
            idx = low.find(phrase, start)
            if idx == -1:
                break
            prefix = low[max(0, idx - 30):idx]
            if not any(neg in prefix for neg in [
                "not ", "never ", "don't ", "do not ", "n't "
            ]):
                return True
            start = idx + len(phrase)
    return False


def build_optimizer_prompt(best: str, mistakes: list[dict]) -> str:
    examples = "\n\n---\n\n".join(mistake_text(row) for row in mistakes)
    return f"""
You are improving the instructions of an LLM equity-research analyst.

Current instructions:
{best}

Below are mistakes on last quarter's answered questions. They cover different question kinds.
Each example contains the table/notes, the question, the analyst's answer, and the desk's correct answer.

{examples}

Write a new, complete set of instructions for the analyst.
Requirements:
- Infer general rules for each question kind (change, growth, share, by how much, average, ratio).
- Do not hard-code specific table values, company names, row labels, or years.
- Do not write rules that only fit the examples.
- Keep rules that already work.
- Do not tell the analyst to round early or to one decimal. Keep at least 4 decimals.
- Pay special attention to whether "change"/"growth" is an amount, a total percentage, or an average percentage per year; whether a share change is a percentage-point difference; and whether a ratio is multiplied by 100.
- Tell the analyst to write an explicit formula using numeric values from the table and compute exactly.
- Return only the new instructions text, no explanation, no markdown.
"""


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    best = INITIAL_INSTRUCTIONS
    history: list[dict] = []
    best_check, _ = score(llm, best, check)
    history.append({
        "round": 0,
        "check_score": best_check,
        "kept": True,
        "instructions": best,
        "note": "initial instructions",
    })

    # 预算控制：初始 check 100 次；
    # 每轮 learn 80 + 最多 2 个候选各 check 100 = 280 次；
    # 4 轮约 1220 次，低于 MAX_CALLS=1500。
    rounds_to_run = min(max_rounds, 4)
    margin = 2.0

    for round_no in range(1, rounds_to_run + 1):
        _, learn_rows = score(llm, best, learn)
        wrong = [row for row in learn_rows if row.get("correct") == 0]

        if not wrong:
            history.append({
                "round": round_no,
                "check_score": best_check,
                "kept": False,
                "instructions": best,
                "note": "no mistakes on learn",
            })
            break

        mistakes = pick_diverse_mistakes(wrong, max_per_kind=2, max_total=8)
        prompt = build_optimizer_prompt(best, mistakes)

        candidates = []
        for _ in range(2):
            new_text = clean_instructions(
                ask(llm_creative, "You are an instruction optimizer.", prompt)
            )
            if new_text and not has_bad_rounding(new_text):
                candidates.append(new_text)

        if not candidates:
            history.append({
                "round": round_no,
                "check_score": best_check,
                "kept": False,
                "instructions": best,
                "note": "optimizer returned no valid candidate",
            })
            continue

        round_best = None
        round_score = -1.0
        for candidate in candidates:
            candidate_score, _ = score(llm, candidate, check)
            if candidate_score > round_score:
                round_score = candidate_score
                round_best = candidate

        kept = round_best is not None and round_score > best_check + margin
        if kept:
            best = round_best
            best_check = round_score

        history.append({
            "round": round_no,
            "check_score": round_score,
            "kept": kept,
            "instructions": round_best if round_best is not None else best,
        })

        if best_check >= 95.0:
            break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
