"""
The model client — copied from the labs (session 5 and 6 setup cells), plus the tracer.

  chat(messages, tools=None)   -> one chat completion (Mistral Small 4 via OpenRouter)
  embed(texts)                 -> a list of 1024-dim vectors (Mistral Embed)

Both retry with exponential backoff on transient errors (429, timeouts, 5xx) and fail fast on
permanent errors (bad key, no credits, bad model name). Both are traced (tokens, cost, latency).
"""

import os
import time

from dotenv import load_dotenv

from tracer import trace_call, usd

load_dotenv()  # reads OPENROUTER_API_KEY from the .env file (never in the code!)
assert os.environ.get("OPENROUTER_API_KEY"), "Put OPENROUTER_API_KEY=... in a .env file (see .env.example)"

# Optional Langfuse (recommended in session 4): if the keys are in .env, the drop-in client below
# sends every call (prompt, answer, tokens, cost, latency) to the Langfuse dashboard. Same API.
if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
    from langfuse.openai import OpenAI
else:
    from openai import OpenAI

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",  # OpenRouter speaks the OpenAI protocol
    max_retries=0,  # we write the retry policy ourselves, below
)

CHAT_MODEL = "mistralai/mistral-small-2603"  # Mistral Small 4 (same as the labs)
EMBED_MODEL = "mistralai/mistral-embed-2312"  # Mistral Embed, 1024 dims (same as lab 5)
EMBED_DIM = 1024
ROUTE = {"provider": {"order": ["Mistral"]}}  # pin the Mistral provider so our price table is exact
MAX_ATTEMPTS, BACKOFF_S = 5, 2.0  # 5 attempts, waits of 2, 4, 8, 16 s
FATAL = (400, 401, 402, 403, 404, 422)  # retrying these is useless


def chat(
    messages: list,
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    response_format: type | None = None,
):
    """One call to the chat model. temperature=0 so evaluations are reproducible.
    response_format = a Pydantic class -> structured output (session 4)."""
    kwargs = dict(
        model=CHAT_MODEL, messages=messages, temperature=temperature, extra_body=ROUTE, max_tokens=1000
    )  # a bounded answer = a bounded bill
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    with trace_call("chat", CHAT_MODEL) as rec:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                if response_format is None:
                    response = client.chat.completions.create(**kwargs)
                else:
                    response = client.beta.chat.completions.parse(response_format=response_format, **kwargs)
                break
            except Exception as e:
                if attempt == MAX_ATTEMPTS or getattr(e, "status_code", None) in FATAL:
                    raise
                wait = BACKOFF_S**attempt
                print(f"  {type(e).__name__} (attempt {attempt}/{MAX_ATTEMPTS}) — retrying in {wait:.0f}s")
                time.sleep(wait)
        rec["tokens_in"] = response.usage.prompt_tokens
        rec["tokens_out"] = response.usage.completion_tokens
        rec["cost_usd"] = usd("chat", rec["tokens_in"], rec["tokens_out"])
        rec["status"] = "ok"
    return response


def embed(texts: list[str]) -> list[list[float]]:
    """A batch of texts -> a list of vectors (one per text)."""
    with trace_call("embed", EMBED_MODEL) as rec:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = client.embeddings.create(model=EMBED_MODEL, input=texts)
                break
            except Exception as e:
                if attempt == MAX_ATTEMPTS or getattr(e, "status_code", None) in FATAL:
                    raise
                wait = BACKOFF_S**attempt
                print(f"  {type(e).__name__} (attempt {attempt}/{MAX_ATTEMPTS}) — retrying in {wait:.0f}s")
                time.sleep(wait)
        rec["tokens_in"] = response.usage.prompt_tokens
        rec["cost_usd"] = usd("embed", rec["tokens_in"])
        rec["status"] = "ok"
    return [d.embedding for d in response.data]
