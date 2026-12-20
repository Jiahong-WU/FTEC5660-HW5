# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Loop figure

```mermaid
flowchart TD
    A[INITIAL_INSTRUCTIONS] --> B[Score on learn.json]
    B --> C[Collect wrong answers]
    C --> D[Group mistakes by question kind<br/>up to 2 per kind, max 8]
    D --> E[Optimizer llm_creative<br/>writes new general instructions]
    E --> F[Generate up to 2 candidates]
    F --> G{Bad early-rounding rule?}
    G -- Yes --> H[Reject candidate]
    G -- No --> I[Score candidate on check.json]
    I --> J{check_score > best + 2.0?}
    J -- Yes --> K[Keep candidate as best]
    J -- No --> L[Discard candidate]
    K --> M{best_check >= 95% or<br/>max 4 rounds?}
    L --> M
    M -- No --> B
    M -- Yes --> N[Return best instructions]
    N --> O[answer: ask LLM for formula,<br/>compute exactly with calc()]
```

**Loop description.** The loop starts from generic `INITIAL_INSTRUCTIONS` that contain no desk-specific house style. Each round scores the current best instructions on `learn.json`, collects wrong answers, and groups them by question kind (`change`, `growth`, `share`, `by how much`, `average`, `ratio`). It shows the optimizer up to 2 mistakes per kind (max 8 total), so the optimizer sees diverse failure modes rather than many examples of the same kind. The optimizer prompt asks `llm_creative` for a complete new set of general instructions, forbids hard-coded table values/company names, and forbids early rounding. Two candidates are generated per round; candidates that introduce bad early-rounding rules are rejected. Each valid candidate is scored on `check.json`. A candidate is kept only if its `check.json` score exceeds the current best by a margin of 2.0 percentage points. The loop stops early if `check_score >= 95%`, otherwise after at most 4 rounds (within the 5-round and 1,500-call limits). The analyst answers by asking the LLM for a JSON formula and answer, then computing the formula exactly with `calc()`; if the formula is invalid, it falls back to the JSON answer.

### Check score per round and test score

![Check score per round](check_score_chart.png)

| Round | Check score | Kept | Note |
|---:|---:|:---:|---|
| 0 | 56.0 | True | initial generic instructions |
| 1 | 90.0 | True | first learned rewrite |
| 2 | 100.0 | True | final best instructions |

Final `test.json` score: **100/100 (100.0%)**.
`improve()` used **664 model calls** (limit 1,500) and about **3.2 minutes** (limit 30 minutes).

### Analysis of learned `best_instructions.txt`

The loop learned the public desk's house style as general rules:

- `change`: total percentage change over the stated interval, `(ending - starting) / starting * 100`; not an amount and not an annualized rate unless explicitly asked.
- `growth`: for a one-period span, percentage growth; for a multi-year span, compound average annual growth rate `((ending / starting) ** (1 / n) - 1) * 100`, where `n` is the number of years spanned.
- `share`: `numerator / denominator * 100`; a change in share is a percentage-point difference, not a relative percentage change.
- `by how much`: absolute amount difference in table units, with wording-based sign handling for increase/decrease.
- `average`: arithmetic mean of the stated-year values, unless the question explicitly asks for average annual growth.
- `ratio`: `numerator / denominator` as a decimal multiple; multiply by 100 only when the question asks for a percentage/share/rate/margin/return.
- It also emphasizes using the exact row/year/denominator named in the question, no early rounding, and keeping at least 4 decimals.

Potential slightly fragile parts:

1. The `growth` CAGR rule defines `n` as the difference between the ending and starting year labels. This matches the public desk's convention, but another desk could interpret a multi-year span differently.
2. The `by how much` rule uses wording (increase vs decrease) to choose sign/magnitude. This is reasonable but desk-specific; a private desk might expect a signed difference even for "decrease".
3. The `ratio` rule says "decimal multiple by default, multiply by 100 only when asked for percentage/share/rate/margin/return". This matches the public desk, but is a house-style convention that must be relearned if another desk differs.

### Remaining mistake on `test.json`

On the public desk, `test.json` scored **100/100**, so there is no remaining wrong answer in `results.csv`.

The tightest numerical margin is `T010`:

- Question: *What was the ratio of Non-U.S. DB plans to DC plans in 2019?*
- Model answer: `0.23365384615384616`
- Desk answer: `0.2337`
- `gap / tolerance = 0.005`

This answer is correct, but it is the most fragile pattern: the ratio is expected as a **decimal multiple** (`0.2337`), not a percentage (`23.37%`), and the desk answer is stored rounded to 4 decimals while the analyst computes the exact quotient. If the analyst had rounded early or multiplied by 100, it would be wrong. This is why the loop rejects early-rounding rules and why `ratio` handling is a key house-style convention learned from `learn.json`/`check.json` rather than hard-coded.

## Reflection

An ideal human-AI partnership is not about delegating thinking completely, but about dividing roles according to strengths. AI is good at searching, summarizing, generating candidates, and doing repetitive pattern matching at scale. Humans are better at defining the goal, judging what matters, spotting when a plausible answer is actually wrong, and taking responsibility for the final decision. The key principles are clear goals, visible uncertainty, verifiable reasoning, and human ownership of consequences.

To balance reliance on AI with developing my own intelligence, creativity, and independence, I try to use AI as a thinking partner rather than an oracle. In this homework, the optimizer can rewrite instructions, but I had to design the loop, decide what counts as "better", choose a margin to avoid lucky improvements, and inspect the learned rules. That process forces me to understand why an answer is right, not just accept it. A useful habit is to ask the AI for alternatives and then test them against evidence, rather than accepting the first fluent response. I also keep a "no blind trust" rule: any important numerical or factual claim should be checked with an independent tool or calculation when possible.

Building AI agents has helped me become a better person in several ways. It trains me to be explicit about instructions and assumptions, because ambiguous goals produce unreliable behavior. It teaches patience and humility: when an agent fails, the mistake is often in my specification, feedback design, or evaluation, not only in the model. It also encourages a scientific mindset — form a hypothesis, test it, keep what works, and reject what does not. Finally, working with agents reminds me that efficiency is not the only goal; good judgment, honesty about uncertainty, and responsibility for how tools are used are still human responsibilities.