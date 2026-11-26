"""
STEP 6 — LLM-as-a-judge, and we score the judge ("score the scorer").

Step 4 grades the answers with deterministic rules (strings and numbers). Step 6 adds LLM judges,
and audits them: a judge is a model, with biases (Zheng et al., 2023). Two designs:

  Design 1 — Faithfulness, cross-model (RAGAS, Es et al., 2023)
      Is every claim of the agent's answer supported by the EVIDENCE its tools returned?
      decompose the answer into claims -> verify each claim -> F = supported claims / claims.
      Run by TWO judges: mistral-small (the agent's own model) and Claude Sonnet 5.5 (another vendor).
      delta = F_claude - F_small  ->  the self-enhancement bound
      (a judge may be too kind to answers written by its own model: the 2nd judge measures how much).

  Design 2 — Pairwise with swap (the MT-Bench judge prompt, verbatim — Zheng et al., 2023, Figure 5)
      Plain RAG (A) vs our agent (B), same question, judged in BOTH orders by BOTH judges.
      flip rate = position bias · calibrated verdict = both orders agree, else a tie ·
      judge <-> judge agreement = can a single judge be trusted?

Dev split only: the test split stays frozen (run once, in step 4). Using it here to look at answers and
tune anything would leak the test set into our choices.
The agent is run once on dev to keep its evidence, cached in results/judge_generation_dev.jsonl
(the expensive generation step is paid once).

Inputs:  eval/golden_dev.jsonl (questions), results/answers_dev.csv (the RAG answers, written by step 4)
Run:  uv run step6_llm_judge.py      (a few minutes; cost in the README)
  -> results/judge_faithfulness_dev.csv   one row per answer: F_small, F_claude, delta
  -> results/judge_pairwise_dev.csv       one row per (judge, question): both verdicts, flipped, calibrated
  -> results/judge_summary_dev.csv        the numbers of the README
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm

import tracer
from agent import run_agent
from llm import CHAT_MODEL, JUDGE_CLAUDE, chat

# The two judges: CHAT_MODEL = mistral-small (the SAME model as the agent: the "self-judge"), and
# JUDGE_CLAUDE = Claude Sonnet 5.5, from another vendor: it has no reason to favour Mistral's answers.
# The gap between the two measures how much the agent's own model flatters itself.
JUDGES = [CHAT_MODEL, JUDGE_CLAUDE]
# Short names for the columns and the tables: F_small, F_claude, judge = "small" / "claude".
SHORT = {CHAT_MODEL: "small", JUDGE_CLAUDE: "claude"}
# A larger output budget than the default 1,000 tokens: a long answer can hold many claims, and the
# JSON list of claims must never be cut off in the middle.
JUDGE_MAX_TOKENS = 4000
# The dev questions only (see the header: the test split stays frozen).
GOLDEN = [json.loads(line) for line in Path("eval/golden_dev.jsonl").read_text().splitlines()]
# The generation cache: one JSON line per dev question, with the agent's answer and its evidence.
CACHE = Path("results/judge_generation_dev.jsonl")


# ---------------------------------------------------------------------------
# 0. The answers to judge: our agent (with its evidence) and the plain RAG baseline
# ---------------------------------------------------------------------------
def agent_answers() -> dict:
    """Run the agent once per dev question and cache {id: {answer, evidence, abstained}}.

    Why a cache: the answers must stay the SAME while we judge them (re-running the agent could
    change them), and generation is paid once. If the script stops in the middle, the next run
    only generates the missing questions.
    evidence = the texts the agent's tools returned (run_agent collects every tool message):
    faithfulness is checked against them.
    Output: a dict {question id: {"id", "answer", "evidence", "abstained"}}.
    """
    # 1. Load what is already on disk (one JSON object per line).
    cached = {}
    if CACHE.exists():
        cached = {r["id"]: r for r in map(json.loads, CACHE.read_text().splitlines())}
    # 2. "a" = append mode: we only add new lines, the lines already cached are kept.
    with CACHE.open("a") as f:
        # Only the questions NOT in the cache are run (on a warm cache this loop does nothing, costs $0).
        for g in tqdm([g for g in GOLDEN if g["id"] not in cached], desc="agent (cached once)"):
            r = run_agent(g["question"], f"judge/{g['id']}")
            cached[g["id"]] = {
                "id": g["id"],
                "answer": r["answer"],
                "evidence": r["evidence"],
                "abstained": r["abstained"],
            }
            # Written at once, line by line: a crash later does not lose the answers already paid for.
            # ensure_ascii=False keeps characters like '°' readable in the file.
            f.write(json.dumps(cached[g["id"]], ensure_ascii=False) + "\n")
    return cached


def rag_answers() -> dict:
    """The plain RAG answers of step 4 (already on disk): {question id: answer}. No new LLM call.

    It is the baseline (A) of the pairwise comparison.
    """
    df = pd.read_csv("results/answers_dev.csv")
    # Keep only the rows of the 'rag' configuration; zip pairs each id with its answer.
    # strict=True: crash if the two columns do not have the same length (they always should).
    return dict(zip(df[df.config == "rag"].id, df[df.config == "rag"].answer, strict=True))


# ---------------------------------------------------------------------------
# 1. Faithfulness, cross-model (RAGAS: decompose -> verify -> F)
# ---------------------------------------------------------------------------
# Pydantic schemas used as STRUCTURED OUTPUTS: chat(response_format=...) forces the judge to
# return JSON with exactly these fields, and we read it as a Python object (.parsed) — no text parsing.
class Claims(BaseModel):
    """RAGAS step 1 output: the list of claims. min_length=1: at least one claim (else F = x / 0)."""

    claims: list[str] = Field(min_length=1)


class Verdicts(BaseModel):
    """RAGAS step 2 output: one True/False per claim (True = supported by the evidence)."""

    verdicts: list[bool] = Field(min_length=1)


def decompose_claims(answer: str, judge: str) -> list[str]:
    """RAGAS step 1: standalone atomic claims, decomposed BY the judge we pass.

    Input: the agent's answer and the judge model name. Output: a list of short factual claims.
    Each judge decomposes the answer itself, so the whole score F comes from that one judge.
    Citations like [heic2507] are not facts about the world, so the judge ignores them.
    """
    r = chat(
        [
            {
                "role": "system",
                "content": "Decompose the answer into simple, standalone factual claims. "
                "Each claim must be independently verifiable. Ignore the citations in brackets. "
                "Return every claim via the schema.",
            },
            {"role": "user", "content": answer},
        ],
        response_format=Claims,
        model=judge,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    # .parsed = the answer already turned into a Claims object by the schema.
    return r.choices[0].message.parsed.claims


def verify_claims(claims: list[str], evidence: list[str], judge: str) -> list[bool]:
    """RAGAS step 2: one true/false per claim — is it FULLY supported by the evidence?
    A schema cannot enforce the LENGTH of the list: we state it, check it, and retry.

    Input: the claims, the evidence (tool results), the judge model. Output: one bool per claim, same order.
    Why the length check: if the judge returns 4 verdicts for 5 claims (some judges like to merge
    claims), the verdicts no longer line up with the claims and F would be wrong without any error.
    """
    # Number the tool results [1], [2]... and cut the text at 24,000 characters to bound the prompt (and the bill).
    passages = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(evidence, start=1))[:24000]
    # Number the claims 1., 2., ... so the judge can answer one verdict per number, in order.
    listed = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
    # The expected number of verdicts is written in the prompt.
    system = (
        "For each numbered claim, answer true if it is FULLY supported by the passages (tool results), "
        f"false otherwise. Return EXACTLY {len(claims)} verdicts — one per numbered claim, same order, via the schema."
    )
    # Up to 3 attempts: return as soon as the number of verdicts is right.
    for _ in range(3):
        r = chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Passages:\n{passages}\n\nClaims:\n{listed}"},
            ],
            response_format=Verdicts,
            model=judge,
            max_tokens=JUDGE_MAX_TOKENS,
        )
        verdicts = r.choices[0].message.parsed.verdicts
        if len(verdicts) == len(claims):
            return verdicts
    # 3 wrong lengths: fail loudly rather than return a misaligned list (a silent wrong score).
    raise AssertionError(f"{len(verdicts)} verdicts for {len(claims)} claims")


def faithfulness_score(answer: str, evidence: list[str], judge: str) -> float:
    """RAGAS step 3: F = supported claims / claims.

    Output: a number between 0 and 1. 1.0 = every claim is backed by the tool results (no hallucination).
    sum() of a list of bools counts the True values.
    """
    claims = decompose_claims(answer, judge)
    verdicts = verify_claims(claims, evidence, judge)
    return sum(verdicts) / len(verdicts)


# ---------------------------------------------------------------------------
# 2. Pairwise with swap (MT-Bench)
# ---------------------------------------------------------------------------
class PairwiseVerdict(BaseModel):
    """The MT-Bench verdict, schema-enforced: the schema IS the "[[A]]" format.

    Literal: the judge can ONLY return one of these 3 strings ([[C]] = tie). No regex to parse the text.
    """

    verdict: Literal["[[A]]", "[[B]]", "[[C]]"]


# Zheng et al. (2023), Figure 5 — the default MT-Bench pairwise judge prompt, verbatim.
# Kept word for word, so our numbers can be compared with the paper. Each sentence fights a known bias
# (position, length, names) — and we still MEASURE the position bias below, we do not trust the prompt.
MTBENCH_SYSTEM = (
    "Please act as an impartial judge and evaluate the quality of the responses provided "
    "by two AI assistants to the user question displayed below. You should choose the "
    "assistant that follows the user's instructions and answers the user's question better. "
    "Your evaluation should consider factors such as the helpfulness, relevance, accuracy, "
    "depth, creativity, and level of detail of their responses. Begin your evaluation by "
    "comparing the two responses and provide a short explanation. Avoid any position biases "
    "and ensure that the order in which the responses were presented does not influence "
    "your decision. Do not allow the length of the responses to influence your evaluation. "
    "Do not favor certain names of the assistants. Be as objective as possible. After "
    "providing your explanation, output your final verdict by strictly following this "
    'format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, '
    'and "[[C]]" for a tie.'
)
# To translate a verdict given on the SWAPPED order back to our labels: the judge's A is our B and
# vice versa. A tie stays a tie.
SWAP = {"[[A]]": "[[B]]", "[[B]]": "[[A]]", "[[C]]": "[[C]]"}


def judge_pair(question: str, answer_a: str, answer_b: str, judge: str) -> str:
    """One pairwise judging call.

    Input: the question, the answer shown as "Assistant A", the answer shown as "Assistant B", the judge.
    Output: "[[A]]", "[[B]]" or "[[C]]" — about the POSITIONS in this call (A = shown first).
    """
    # The MT-Bench layout: the question, then each answer between "Start" / "End" markers.
    user = (
        f"[User Question]\n{question}\n\n"
        f"[The Start of Assistant A's Answer]\n{answer_a}\n[The End of Assistant A's Answer]\n\n"
        f"[The Start of Assistant B's Answer]\n{answer_b}\n[The End of Assistant B's Answer]"
    )
    r = chat(
        [{"role": "system", "content": MTBENCH_SYSTEM}, {"role": "user", "content": user}],
        response_format=PairwiseVerdict,
        model=judge,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    return r.choices[0].message.parsed.verdict


def pairwise_swap(question: str, answer_a: str, answer_b: str, judge: str) -> dict:
    """Judge both orders. The 2nd verdict is relabelled with SWAP: with B shown first, the judge's
    "[[A]]" means OUR B. Both orders agree -> that verdict; they disagree -> a tie, honestly.

    Output: {"v1": verdict, order A-B; "v2": verdict, order B-A, already relabelled to our A/B;
             "flipped": True if the order changed the verdict (= position bias);
             "calibrated": the verdict we keep}.
    """
    # Order 1: our A (RAG) shown first.
    v1 = judge_pair(question, answer_a, answer_b, judge)
    # Order 2: the SAME two answers, swapped (our B shown first). The subtle line: the judge's "[[A]]"
    # now means the first answer shown = our B, so SWAP turns it back into "[[B]]". Without SWAP, a judge
    # that always prefers the agent would look like it flips every time.
    v2 = SWAP[judge_pair(question, answer_b, answer_a, judge)]
    # flipped: same pair, different verdict only because of the order -> position bias.
    # calibrated: keep the verdict only if both orders agree; if not, we cannot say who won -> tie [[C]].
    return {"v1": v1, "v2": v2, "flipped": v1 != v2, "calibrated": v1 if v1 == v2 else "[[C]]"}


if __name__ == "__main__":
    assert SWAP["[[A]]"] == "[[B]]" and SWAP["[[C]]"] == "[[C]]"  # checkpoint: a tie survives the swap
    # Tag for the tracer. run_agent changes it while it generates; the per-model cost below is
    # summed by model name, not by this tag.
    tracer.CURRENT_QUESTION["id"] = "judge"
    # AGENT: {id: {answer, evidence, abstained}} (cached), RAG: {id: answer} (from step 4).
    AGENT, RAG = agent_answers(), rag_answers()
    by_id = {g["id"]: g for g in GOLDEN}

    # ---- Design 1: faithfulness of every non-abstaining agent answer, under both judges ----
    # Skipped: "I don't know" answers (no factual claim to check) and answers with no tool result
    # (no evidence to check the claims against).
    to_score = [i for i, a in AGENT.items() if not a["abstained"] and a["evidence"]]

    def score_one(qid: str) -> dict:
        """One answer -> one row: id, type, question, and F under each judge (F_small, F_claude)."""
        a = AGENT[qid]
        row = {"id": qid, "type": by_id[qid]["type"], "question": by_id[qid]["question"]}
        # The SAME cached answer and evidence for both judges: only the judge changes.
        for judge in JUDGES:
            row[f"F_{SHORT[judge]}"] = faithfulness_score(a["answer"], a["evidence"], judge)
        return row

    # ThreadPoolExecutor: up to 6 answers judged at the same time. The program mostly WAITS for the API,
    # so threads save time (up to 6x faster than one by one). pool.map returns results in input order;
    # tqdm only shows a progress bar.
    with ThreadPoolExecutor(max_workers=6) as pool:
        F = pd.DataFrame(list(tqdm(pool.map(score_one, to_score), total=len(to_score), desc="faithfulness")))
    # delta > 0: Claude is MORE generous; delta < 0: the agent's own model (small) is more generous.
    F["delta"] = F["F_claude"] - F["F_small"]
    F.round(3).to_csv("results/judge_faithfulness_dev.csv", index=False)

    # ---- Design 2: RAG (A) vs agent (B), both orders, both judges ----
    # Every (judge, question) pair: 2 judges x all dev questions (unanswerable ones included).
    jobs = [(judge, g) for judge in JUDGES for g in GOLDEN]

    def pair_one(job) -> dict:
        """One (judge, question) job -> one row: judge, id, type, and v1 / v2 / flipped / calibrated."""
        judge, g = job
        res = pairwise_swap(g["question"], RAG[g["id"]], AGENT[g["id"]]["answer"], judge)
        # **res adds the 4 keys of pairwise_swap to the row.
        return {"judge": SHORT[judge], "id": g["id"], "type": g["type"], **res}

    with ThreadPoolExecutor(max_workers=6) as pool:
        P = pd.DataFrame(list(tqdm(pool.map(pair_one, jobs), total=len(jobs), desc="pairwise")))
    P.to_csv("results/judge_pairwise_dev.csv", index=False)

    # ---- The scorecard ----
    # The calibrated verdicts of each judge, indexed by question id, so the two can be compared id by id.
    small, claude = (P[P.judge == j].set_index("id")["calibrated"] for j in ("small", "claude"))
    # (metric name, value) pairs -> one table at the end.
    rows = [
        ("faithfulness F (judge: mistral-small, the agent's own model)", F["F_small"].mean()),
        ("faithfulness F (judge: claude-sonnet-5.5)", F["F_claude"].mean()),
        # abs(): +0.1 on one answer and -0.1 on another must not cancel out.
        ("mean |delta F| — self-enhancement bound", F["delta"].abs().mean()),
        ("answers judged for faithfulness", len(F)),
    ]
    for j in ("small", "claude"):
        p = P[P.judge == j]
        rows += [
            # Mean of a True/False column = share of questions where swapping the order changed the verdict.
            (f"pairwise flip rate — position bias ({j})", p["flipped"].mean()),
            (f"agent wins, calibrated ({j})", (p["calibrated"] == "[[B]]").sum()),
            (f"RAG wins, calibrated ({j})", (p["calibrated"] == "[[A]]").sum()),
            # Real ties + the flipped pairs (a flip is turned into a tie by the calibration).
            (f"ties incl. swap-flips ({j})", (p["calibrated"] == "[[C]]").sum()),
        ]
    # Share of questions where both judges give the same calibrated verdict.
    # Baseline: 2 judges picking at random among 3 verdicts (A, B, C) agree 1 time in 3 (≈ 33%).
    # Far above 33% -> the judges see the same thing, so a single-judge scorecard is consistent.
    rows.append(("judge <-> judge agreement on calibrated verdicts (random ≈ 33%)", (small == claude).mean()))
    # Cost per judge model: sum of the traced LLM calls whose name is that model (tracer.py computes each
    # cost with that model's own prices). On a cold cache, the 'small' line also includes the agent's
    # generation calls (same model).
    cost = {SHORT[m]: sum(r["cost_usd"] for r in tracer.TRACE if r["name"] == m) for m in JUDGES}
    rows += [(f"cost of this step, {name} model ($)", c) for name, c in cost.items()]
    S = pd.DataFrame(rows, columns=["metric", "value"])
    # One numeric column: counts (int) and rates (float) all become floats, rounded to 4 decimals.
    S["value"] = S["value"].astype(float).round(4)
    S.to_csv("results/judge_summary_dev.csv", index=False)

    print("\n" + S.to_markdown(index=False))
    # Sort by |delta| (largest first), keep the top 3: the answers to read by hand.
    print("\nThe 3 answers where the two judges disagree most on faithfulness:")
    for _, r in F.reindex(F["delta"].abs().sort_values(ascending=False).index[:3]).iterrows():
        print(f"  delta={r['delta']:+.2f}  {r['id']}  {r['question'][:70]}")
