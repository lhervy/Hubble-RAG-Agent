"""
The TRACER — every LLM call and every tool call leaves one line in a log.

Principle: nothing is "working" until it is scored, with cost and latency tracked.
So each call records: what was called, how long it took, how many tokens, how many dollars, ok or error.

    with trace_call("tool", "simbad_lookup") as rec:
        result = simbad_lookup("M30")
        rec["status"] = "ok"

At the end of a question (or of a whole evaluation run) we sum the log: summary().
Everything is also appended to logs/trace.jsonl, so a run can be re-read later.
(Optional) LANGFUSE: if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are in .env, every question also becomes
one trace in the Langfuse dashboard: the question, the answer, and inside it a timeline of every model
call (tokens, cost), every tool and every embedding, with its duration. Without the keys nothing changes.

Who writes records: llm.py (kind "chat" and "embed") and tools.py dispatch() (kind "tool").
Who reads them: agent.py (cost/tokens of one question), step4_eval_agent.py (cost and latency per config),
step6_llm_judge.py (cost of each judge), demo_server.py (via agent.py).
Not run directly. Standard library only, plus langfuse when its keys are set.
"""

import atexit
import json
import os
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # the Langfuse keys (if any) live in .env, like the OpenRouter key

# ---- Langfuse (optional) ------------------------------------------------------------------
# LANGFUSE_ON is True only when both keys are in .env. Then:
#   - observe() marks a function as one step of the trace (run_agent = the whole question);
#   - trace_call() below also opens a Langfuse "tool" or "embedding" observation around each call;
#   - the model calls are traced by the langfuse.openai drop-in client (llm.py).
# When it is off, observe() does nothing, so the code is the same with or without Langfuse.
LANGFUSE_ON = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))
if LANGFUSE_ON:
    from langfuse import get_client, observe

    atexit.register(lambda: get_client().flush())  # send the last traces before a script exits
else:

    def observe(*args, **kwargs):
        """No Langfuse: a decorator that returns the function unchanged."""
        return lambda function: function


LOG_FILE = Path("logs/trace.jsonl")  # JSON Lines: one JSON record per line, easy to append and to re-read
TRACE = []  # the in-memory log of the current run (a list of dicts)
# A dict (not a plain variable) so other modules can change it: tracer.CURRENT_QUESTION["id"] = "q12".
# Every record created afterwards is tagged with that id, so we can sum the cost of ONE question.
CURRENT_QUESTION = {"id": None}  # which question we are answering (set by the agent)

# USD per 1M tokens (in, out) — OpenRouter prices of each model's own provider.
# The meter knows the models apart: each judge bills at its own prices.
# Output tokens cost 3-4x more than input tokens (generating is more work than reading).
CHAT_PRICES = {
    "mistralai/mistral-small-2603": (0.15, 0.60),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),  # the judge: ~13x Mistral Small on input
}
EMBED_PRICE = 0.10  # USD per 1M input tokens for mistral-embed (embeddings have no output tokens)


def usd(kind: str, tokens_in: int, tokens_out: int = 0, model: str = "mistralai/mistral-small-2603") -> float:
    """Convert token counts to dollars. kind = 'chat' or 'embed'.

    Prices are per MILLION tokens, so we divide by 1e6.
    Example (Mistral Small): 5,000 tokens in + 200 out = (5000 x 0.15 + 200 x 0.60) / 1e6 = $0.00087.
    A model missing from CHAT_PRICES raises KeyError: on purpose, we never want to log a wrong cost.
    """
    if kind == "embed":
        return tokens_in * EMBED_PRICE / 1e6
    price_in, price_out = CHAT_PRICES[model]  # the (input, output) prices of THIS model
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


@contextmanager
def trace_call(kind: str, name: str) -> Iterator[dict]:
    """Time one call and store its record. The caller fills rec['tokens_in'], rec['status']...

    Inputs: kind = "chat", "embed" or "tool"; name = the model name or the tool name.
    Gives (with `as rec`): a dict that the caller fills while the call runs.

    How it works: @contextmanager turns this generator into a `with` block.
      - the code BEFORE `yield` runs when the `with` block starts (create the record, start the clock);
      - `yield rec` hands the record to the caller, and the body of the `with` block runs;
      - the `finally` part runs when the block ends — normally OR because of an error.
    So a failed call is logged too, with status "error" (the default below), and the error is not
    swallowed: after `finally`, it continues to the caller.
    """
    rec = {
        "question": CURRENT_QUESTION["id"],  # which question this call belongs to
        "kind": kind,
        "name": name,
        "status": "error",  # pessimistic default: the caller sets "ok" only once the call succeeded
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
    }
    start = time.perf_counter()  # a precise clock made for measuring durations (not the time of day)
    # Langfuse (optional): one "tool" or "embedding" observation around the call, so its duration shows in the
    # trace's timeline. ExitStack = an empty `with` when Langfuse is off. Model calls are traced by llm.py.
    with ExitStack() as langfuse:
        span = None
        if LANGFUSE_ON and kind in ("tool", "embed"):
            as_type = "tool" if kind == "tool" else "embedding"
            span = langfuse.enter_context(get_client().start_as_current_observation(name=name, as_type=as_type))
        try:
            yield rec
        finally:  # runs even if the call raised: errors are logged too
            rec["latency_s"] = round(time.perf_counter() - start, 3)  # seconds, to the millisecond
            TRACE.append(rec)  # in memory, for summary() of this run
            LOG_FILE.parent.mkdir(exist_ok=True)  # create logs/ if needed (no error if it already exists)
            with LOG_FILE.open("a") as f:  # "a" = append: earlier runs are kept
                f.write(json.dumps(rec) + "\n")
            if span is not None:  # the status in Langfuse too; anything but ok/empty is shown as a warning
                ok = rec["status"] in ("ok", "empty")
                span.update(metadata={"status": rec["status"]}, level="DEFAULT" if ok else "WARNING")


def summary(records: list[dict] | None = None) -> dict:
    """Totals over a list of records (default: the whole current run).

    Input: a list of records (e.g. records_for("q12")), or None for every record of this run.
    Output: a dict of counts and sums: number of calls, errors, tokens, cost, latency.
    sum() over True/False counts the True values (True = 1, False = 0).
    Note: latency_s adds up the durations of the calls. An embed call made inside a tool call
    (vector_search) is counted in both, so for the real duration of a question agent.py uses its own clock.
    """
    records = TRACE if records is None else records
    return {
        "llm_calls": sum(r["kind"] in ("chat", "embed") for r in records),
        "tool_calls": sum(r["kind"] == "tool" for r in records),
        # a tool error = any status other than "ok" or "empty" (timeout, invalid_args, unknown_tool, ...)
        "tool_errors": sum(r["kind"] == "tool" and r["status"] not in ("ok", "empty") for r in records),
        # "empty" = the tool worked but found nothing (e.g. no search result): not an error
        "empty_results": sum(r["kind"] == "tool" and r["status"] == "empty" for r in records),
        "tokens_in": sum(r["tokens_in"] for r in records),
        "tokens_out": sum(r["tokens_out"] for r in records),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "latency_s": round(sum(r["latency_s"] for r in records), 2),
    }


def records_for(question_id: str) -> list[dict]:
    """All the records of one question (the ones tagged with this id by CURRENT_QUESTION)."""
    return [r for r in TRACE if r["question"] == question_id]
