"""
The TRACER — every LLM call and every tool call leaves one line in a log.

Course rule (sessions 4 to 6): "nothing is working until it is scored, with cost and latency tracked".
So each call records: what was called, how long it took, how many tokens, how many dollars, ok or error.

    with trace_call("tool", "simbad_lookup") as rec:
        result = simbad_lookup("M30")
        rec["status"] = "ok"

At the end of a question (or of a whole evaluation run) we sum the log: summary().
Everything is also appended to logs/trace.jsonl, so a run can be re-read later.
(Optional) If LANGFUSE keys are in .env, the same numbers are visible in Langfuse — see agent.py.
"""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOG_FILE = Path("logs/trace.jsonl")
TRACE = []  # the in-memory log of the current run (a list of dicts)
CURRENT_QUESTION = {"id": None}  # which question we are answering (set by the agent)

# USD per 1M tokens — same price table as labs 4-6 (Mistral provider on OpenRouter)
PRICES = {"chat_in": 0.15, "chat_out": 0.60, "embed_in": 0.10}


def usd(kind: str, tokens_in: int, tokens_out: int = 0) -> float:
    """Convert token counts to dollars. kind = 'chat' or 'embed'."""
    if kind == "embed":
        return tokens_in * PRICES["embed_in"] / 1e6
    return (tokens_in * PRICES["chat_in"] + tokens_out * PRICES["chat_out"]) / 1e6


@contextmanager
def trace_call(kind: str, name: str) -> Iterator[dict]:
    """Time one call and store its record. The caller fills rec['tokens_in'], rec['status']..."""
    rec = {
        "question": CURRENT_QUESTION["id"],
        "kind": kind,
        "name": name,
        "status": "error",
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
    }
    start = time.perf_counter()
    try:
        yield rec
    finally:  # runs even if the call raised: errors are logged too
        rec["latency_s"] = round(time.perf_counter() - start, 3)
        TRACE.append(rec)
        LOG_FILE.parent.mkdir(exist_ok=True)
        with LOG_FILE.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def summary(records: list[dict] | None = None) -> dict:
    """Totals over a list of records (default: the whole current run)."""
    records = TRACE if records is None else records
    return {
        "llm_calls": sum(r["kind"] in ("chat", "embed") for r in records),
        "tool_calls": sum(r["kind"] == "tool" for r in records),
        "tool_errors": sum(r["kind"] == "tool" and r["status"] not in ("ok", "empty") for r in records),
        "empty_results": sum(r["kind"] == "tool" and r["status"] == "empty" for r in records),
        "tokens_in": sum(r["tokens_in"] for r in records),
        "tokens_out": sum(r["tokens_out"] for r in records),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "latency_s": round(sum(r["latency_s"] for r in records), 2),
    }


def records_for(question_id: str) -> list[dict]:
    """All the records of one question."""
    return [r for r in TRACE if r["question"] == question_id]
