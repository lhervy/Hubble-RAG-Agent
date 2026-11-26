"""
The model client, plus the tracer.
Every call to a language model in the project goes through this file (agent, RAG baseline, judges, embeddings).

  chat(messages, tools=None)   -> one chat completion (Mistral Small 4 via OpenRouter;
                                  model=JUDGE_CLAUDE for the independent judge of step 6)
  embed(texts)                 -> a list of 1024-dim vectors (Mistral Embed)

Both retry with exponential backoff on transient errors (429, timeouts, 5xx) and fail fast on
permanent errors (bad key, no credits, bad model name). Both are traced (tokens, cost, latency).

Used by: agent.py (the agent node), retrieval.py and step2_build_index.py (embed),
step4_eval_agent.py (closed-book and RAG baselines), step6_llm_judge.py (the judges).
Not run directly. Needs OPENROUTER_API_KEY in .env, otherwise the import stops at the assert below.
"""

import os
import time

from dotenv import load_dotenv

from tracer import trace_call, usd

load_dotenv()  # reads OPENROUTER_API_KEY from the .env file (never in the code!)
# fail at import time with a clear message, instead of a confusing 401 error at the first call
assert os.environ.get("OPENROUTER_API_KEY"), "Put OPENROUTER_API_KEY=... in a .env file (see .env.example)"

# Optional Langfuse (a tracing dashboard): if the keys are in .env, the drop-in client below
# sends every call (prompt, answer, tokens, cost, latency) to the Langfuse dashboard. Same API.
if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
    from langfuse.openai import OpenAI
else:
    from openai import OpenAI

# OpenRouter = one API key for many model providers. It copies the OpenAI API, so we use the official
# OpenAI Python client and only change base_url: the requests go to OpenRouter, not to OpenAI.
client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",  # OpenRouter speaks the OpenAI protocol
    # The OpenAI client retries 2 times by default. We turn that off: otherwise its retries and ours would
    # multiply (up to 5 x 3 = 15 requests), and our tracer would not see them.
    max_retries=0,  # we write the retry policy ourselves, below
)

# Model names on OpenRouter are "provider/model-version". A fixed version = reproducible results.
CHAT_MODEL = "mistralai/mistral-small-2603"  # Mistral Small 4: answers the questions (agent, RAG, closed book)
# The independent judge of step 6: another vendor (Anthropic), so it does not share Mistral's habits and
# cannot favour answers written by its own model family.
JUDGE_CLAUDE = "anthropic/claude-sonnet-5.5"  # Claude Sonnet 5.5
EMBED_MODEL = "mistralai/mistral-embed-2312"  # Mistral Embed, 1024 dims
EMBED_DIM = 1024  # length of one embedding vector; retrieval.py needs it to create the FAISS index
# Provider routing (OpenRouter-specific field, sent through extra_body): one model can be served by several
# companies at different prices. "order": ["Mistral"] asks OpenRouter to use Mistral's own servers first,
# so the prices in tracer.py (Mistral's prices) match the bill. Claude models go to Anthropic's own servers.
# (OpenRouter may still fall back to another provider if the first one is down: fallbacks are allowed.)
ROUTE = {"provider": {"order": ["Mistral"]}}  # pin the Mistral provider so our price table is exact
ROUTE_CLAUDE = {"provider": {"order": ["Anthropic"]}}  # same idea for the Claude judge
# Exponential backoff: after a failed attempt n we wait BACKOFF_S ** n seconds, so the wait doubles each time.
# This gives a busy server (429 "too many requests", 5xx, timeout) more and more time to recover.
MAX_ATTEMPTS, BACKOFF_S = 5, 2.0  # 5 attempts, waits of 2, 4, 8, 16 s
# HTTP errors that will NOT go away by waiting: 400 bad request, 401 bad API key, 402 no credits left,
# 403 forbidden, 404 unknown model, 422 invalid parameters. We raise them at once instead of waiting 30 s.
FATAL = (400, 401, 402, 403, 404, 422)  # retrying these is useless


def chat(
    messages: list,
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    response_format: type | None = None,
    model: str = CHAT_MODEL,
    max_tokens: int = 1000,
):
    """One call to the chat model. temperature=0 so evaluations are reproducible.
    response_format = a Pydantic class -> structured output.

    Inputs:
      messages        the conversation: [{"role": "system"/"user"/"assistant"/"tool", "content": ...}, ...]
      tools           the JSON schemas of the tools (agent.py), or None for a plain answer
      temperature     0 = always take the most likely token: (almost) the same answer every run
      response_format a Pydantic class (e.g. the judges' Claims, Verdicts in step 6): the model must answer
                      with JSON that fits this class, and the client checks it and parses it for us
      model           CHAT_MODEL by default; JUDGE_CLAUDE for the independent judge of step 6
      max_tokens      the maximum length of the answer
    Output: the OpenAI-style response object. The text is in response.choices[0].message.content,
            the tool calls in .message.tool_calls, the parsed Pydantic object in .message.parsed.
    """
    # max_tokens caps the length of the answer: a model that loops or rambles cannot cost more than
    # 1000 output tokens per call. extra_body = fields that OpenRouter knows but the OpenAI client does not.
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        extra_body=ROUTE_CLAUDE if model.startswith("anthropic/") else ROUTE,  # the right provider per model
        max_tokens=max_tokens,
    )  # a bounded answer = a bounded bill
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"  # the model decides: call a tool, or answer with text
    # trace_call (tracer.py) times the whole block, retries included, and logs one record even if we fail
    with trace_call("chat", model) as rec:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                if response_format is None:
                    response = client.chat.completions.create(**kwargs)
                else:
                    # structured output: .parse() turns the Pydantic class into a JSON schema, sends it as
                    # response_format, then parses the JSON answer into an instance of the class
                    response = client.beta.chat.completions.parse(response_format=response_format, **kwargs)
                break  # success: leave the retry loop
            except Exception as e:
                # HTTP errors have a .status_code; timeouts and connection errors do not (-> None -> retried).
                # Last attempt or permanent error: re-raise the error to the caller (and the tracer logs "error").
                if attempt == MAX_ATTEMPTS or getattr(e, "status_code", None) in FATAL:
                    raise
                wait = BACKOFF_S**attempt  # 2 ** 1 = 2 s, then 4, 8, 16 s
                print(f"  {type(e).__name__} (attempt {attempt}/{MAX_ATTEMPTS}) — retrying in {wait:.0f}s")
                time.sleep(wait)
        # the usage block of the answer gives the exact token counts that are billed
        rec["tokens_in"] = response.usage.prompt_tokens  # the prompt (all the messages + tool schemas)
        rec["tokens_out"] = response.usage.completion_tokens  # what the model wrote
        rec["cost_usd"] = usd("chat", rec["tokens_in"], rec["tokens_out"], model)  # price of THIS model
        rec["status"] = "ok"  # only reached on success; the record starts as "error"
    return response


def embed(texts: list[str]) -> list[list[float]]:
    """A batch of texts -> a list of vectors (one per text).

    Input: a list of strings (step 2 sends batches of chunks; retrieval.py sends [query]).
    Output: a list of vectors, in the same order, each a list of 1024 floats.
    Same retry policy and tracing as chat(). Embeddings only bill input tokens (there is no output text).
    """
    with trace_call("embed", EMBED_MODEL) as rec:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = client.embeddings.create(model=EMBED_MODEL, input=texts)
                break  # success: leave the retry loop
            except Exception as e:
                # same rule as in chat(): give up on the last attempt or on a permanent HTTP error
                if attempt == MAX_ATTEMPTS or getattr(e, "status_code", None) in FATAL:
                    raise
                wait = BACKOFF_S**attempt  # 2, 4, 8, 16 s
                print(f"  {type(e).__name__} (attempt {attempt}/{MAX_ATTEMPTS}) — retrying in {wait:.0f}s")
                time.sleep(wait)
        rec["tokens_in"] = response.usage.prompt_tokens
        rec["cost_usd"] = usd("embed", rec["tokens_in"])
        rec["status"] = "ok"
    # response.data = one object per input text; .embedding is its vector
    return [d.embedding for d in response.data]
