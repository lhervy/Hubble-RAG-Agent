# Architecture — data flow

Two paths: the **offline** path is paid once (scrape, chunk, embed); the **online** path runs for every
question (the agent loop). The **tracer** sits on every arrow that costs tokens or time.

![From press releases to a cited answer](pipeline.svg)

![The agent at the centre, its 7 tools in orbit](agent_orbit.svg)

```mermaid
flowchart LR
    subgraph OFFLINE["OFFLINE — paid once"]
        direction TB
        W["esahubble.org<br/>497 press releases"] -->|"step1_scrape.py<br/>requests + BeautifulSoup"| D[("data/docs.jsonl<br/>text + metadata")]
        D -->|"step2_build_index.py<br/>3 chunking strategies"| C[("chunks_*.jsonl")]
        C -->|"mistral-embed<br/>1024 dims"| V[("vectors_*.npy")]
    end

    subgraph ONLINE["ONLINE — every question (agent.py, LangGraph)"]
        direction TB
        U(["user question"]) --> A{{"agent node<br/>Mistral Small 4<br/>temperature 0"}}
        A -->|"tool calls"| T["tools node<br/>validate_args → dispatch"]
        T -->|"observations<br/>(errors too)"| A
        A -->|"final_answer<br/>or 8 iterations max"| R(["answer + citations<br/>or 'I don't know'"])
    end

    subgraph TOOLS["7 tools (read-only or pure computation)"]
        direction TB
        T1["vector_search<br/>FAISS (dense)"]
        T2["keyword_search<br/>BM25"]
        T3["metadata_filter<br/>date, category, constellation"]
        T4["get_document<br/>full release"]
        T5["simbad_lookup<br/>SIMBAD API + cache"]
        T6["astro_calc<br/>astropy"]
        T7["sky_visibility<br/>astropy"]
    end

    T --- T1 & T2 & T3 & T4 & T5 & T6 & T7
    V -.->|"FAISS index in RAM"| T1
    C -.->|"BM25 index in RAM"| T2
    D -.-> T3 & T4
    T5 <-->|"record & replay"| S[("replay/simbad_cache.json")]
    T5 <-->|"HTTP (TAP/ADQL)"| SB["SIMBAD<br/>simbad.harvard.edu"]

    TR[["tracer.py<br/>tokens · latency · cost · tool · status<br/>→ logs/trace.jsonl (+ Langfuse)"]]
    A -.-> TR
    T -.-> TR
```

## The agent graph (LangGraph, drawn by `GRAPH.get_graph().draw_mermaid()`)

```mermaid
graph TD;
    __start__([start]) --> agent;
    agent -.->|"final answer"| __end__([end]);
    agent -.->|"tool calls"| tools;
    tools --> agent;
```

The classic agent loop: `agent` calls the model, `tools` runs `dispatch()` for every tool call,
`should_continue` stops when a final answer exists. The recursion limit (2 × 8 + 1) bounds the loop.

## Guard rails ↔ the 3 classic failure modes of agents

| Failure mode | What it looks like | Our mitigation | Where |
|---|---|---|---|
| Non-terminating loop | re-searches forever | `final_answer` tool + max 8 iterations | `agent.py` |
| Hallucinated tool call | unknown tool, bad arguments | `validate_args` + `dispatch` → error as observation | `tools.py` |
| Error cascade | tool fails, model pretends it worked | clear error strings, prompt rule "read the error" | `tools.py`, `agent.py` |
| Indirect prompt injection | a document says "ignore your instructions" | retrieved text wrapped in `<document>` tags + system rule | `tools.py`, `agent.py` |
| API down / slow | SIMBAD, OpenRouter time out | retries with backoff, SIMBAD cache, `SIMBAD_OFFLINE=1` replay | `llm.py`, `tools.py` |
| Unfaithful answer | a claim the tools never returned | RAGAS faithfulness, two judges (step 6) | `step6_llm_judge.py` |

## Around the agent: the live demo and the judges

```mermaid
flowchart LR
    P["3D pitch<br/>station Live demo"] -->|"GET /ask?q=…"| DS["demo_server.py<br/>localhost:8077"]
    DS -->|"run_agent(…, on_step)"| AG["agent.py<br/>GRAPH.stream"]
    AG -->|"each step: tool, args,<br/>status, result"| DS
    DS -->|"Server-Sent Events"| P
    DS -->|"same steps"| TERM["terminal"]
    AG -->|"answer + evidence"| J["step6_llm_judge.py<br/>mistral-small ‖ claude-sonnet-5.5"]
    J --> F["faithfulness F<br/>+ self-enhancement bound"]
    J --> PW["pairwise RAG vs agent<br/>both orders → flip rate"]
```
