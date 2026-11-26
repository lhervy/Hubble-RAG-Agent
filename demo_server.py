"""
LIVE DEMO — a tiny local server, so the 3D pitch can talk to the REAL agent (nothing pre-recorded).

    uv run demo_server.py ../hubble-pitch      then open http://localhost:8077/#12 (the pitch, Live demo station)
    uv run demo_server.py                      the agent only (for a pitch served elsewhere)

Serving the pitch from this same local address is the reliable setup: a page loaded from the internet is not
always allowed by the browser to call a server on the laptop (Chrome asks, Safari may refuse).

  GET /health        -> is the agent ready? (model, number of documents, where the code is)
  GET /ask?q=...     -> the agent answers, and every step is streamed as it happens
                        (Server-Sent Events: one "data: {json}" line per event)
                        start -> call -> observation -> call -> ... -> final
  GET /anything else -> a file of the pitch folder (only if a folder was given)

Every step is ALSO printed in this terminal: the same tool calls, the same SIMBAD results, the same
answer as in the pitch. And `uv run agent.py "your question"` runs the same agent without the server.

Only the Python standard library (http.server): no web framework to learn. One question at a time.

How the browser side works (../hubble-pitch/js/live.js): it opens `new EventSource("/ask?q=...")`, which keeps
one HTTP response open and calls a function for every "data: ..." message. It closes the stream itself when it
receives the "final" or "error" event (otherwise EventSource would reconnect and ask the question again).
Not part of the course labs: it is only for the presentation. Needs the API key (the agent calls the model).
"""

import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import retrieval
from agent import print_step, run_agent
from llm import CHAT_MODEL

PORT = 8077
# ThreadingHTTPServer answers each request in its own thread (so /health and the pitch files still answer
# while a question runs). But the tracer (tracer.TRACE, tracer.CURRENT_QUESTION) is global: two questions
# at the same time would mix their records and costs. The lock lets only one /ask run; a second one waits.
ONE_AT_A_TIME = threading.Lock()  # the tracer is global: never two questions at once
AGENT_FILE = Path(__file__).with_name("agent.py").resolve()  # absolute path of agent.py (next to this file)
# the line of agent.py where the command-line entry point starts (the "Open in VS Code" button jumps there)
# .index() counts from 0, editors count lines from 1 -> + 1
AGENT_LINE = AGENT_FILE.read_text().splitlines().index('if __name__ == "__main__":') + 1
PITCH = sys.argv[1] if len(sys.argv) > 1 else None  # the pitch folder to serve, e.g. ../hubble-pitch


class Handler(SimpleHTTPRequestHandler):  # SimpleHTTPRequestHandler = serves the files of a folder
    """Answers ONE HTTP request (the server creates a new Handler for every request).

    We inherit from SimpleHTTPRequestHandler to get static file serving for free (the pitch:
    index.html, js/, assets/...), and we add our own routes /health and /ask in do_GET.
    """

    def headers_ok(self, status: int, content_type: str) -> None:
        """Send the status line and the headers of our own answers (/health, /ask, OPTIONS, 404)."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")  # the browser must never reuse an old answer
        # CORS: by default a page may only read answers from its own origin (scheme + host + port).
        # "*" allows any page — e.g. the pitch online on vercel.app — to read our answers.
        self.send_header("Access-Control-Allow-Origin", "*")  # the pitch is served from another origin
        # Private Network Access (Chrome): before a PUBLIC site calls a server on localhost, the browser
        # asks first, and needs this header in the answer to allow it.
        self.send_header("Access-Control-Allow-Private-Network", "true")  # a public page may call localhost
        self.end_headers()  # the empty line that ends the headers; the body comes after

    def do_OPTIONS(self):
        """The CORS "preflight": the browser sends OPTIONS before the real request, to check the headers.

        We answer 204 (No Content) with the CORS headers above: "yes, you may".
        """
        self.headers_ok(204, "text/plain")

    def do_GET(self):
        """Route a GET request: /health, /ask, or a file of the pitch folder."""
        url = urlparse(self.path)  # "/ask?q=hello" -> path="/ask", query="q=hello"
        if url.path == "/health":
            # the pitch calls this when it loads (and retries every 3 s if it fails): is the server up?
            # file + line build the "Open in VS Code" link (vscode://file/...agent.py:LINE)
            info = {
                "ok": True,
                "model": CHAT_MODEL,
                "documents": len(retrieval.DOCS),
                "file": str(AGENT_FILE),
                "line": AGENT_LINE,
            }
            self.headers_ok(200, "application/json")
            self.wfile.write(json.dumps(info).encode())  # wfile = the socket towards the browser; it wants bytes
        elif url.path == "/ask":
            # parse_qs decodes the URL ("%20" -> " ") and gives lists: {"q": ["the question"]}.
            # [0] = first value; "" if q is missing; [:500] caps the length (a huge prompt = a huge bill).
            question = parse_qs(url.query).get("q", [""])[0].strip()[:500]
            # text/event-stream = the content type of Server-Sent Events: the browser keeps reading
            self.headers_ok(200, "text/event-stream")
            self.answer(question)
        elif PITCH:
            super().do_GET()  # a file of the pitch (index.html, js/, assets/…), without the CORS headers
        else:
            self.headers_ok(404, "text/plain")  # no pitch folder given: nothing else to serve

    def send_event(self, event: dict) -> None:
        """One Server-Sent Event: the browser receives it immediately.

        SSE format: the line "data: <text>" followed by an EMPTY line ("\\n\\n") = the end of one event.
        Example of what is sent: data: {"type": "call", "tool": "simbad_lookup", "args": {...}}
        ensure_ascii=False keeps characters like "é" or "—" as they are (UTF-8) instead of "\\u00e9".
        """
        self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())
        # flush = push the bytes out now, do not wait for more data (with this server the socket writer is
        # already unbuffered, so it is a safety net): without it a step could appear late in the pitch
        self.wfile.flush()

    def answer(self, question: str) -> None:
        """Run the agent on the question and stream every step (start, call, observation, final or error)."""

        def on_step(event: dict) -> None:
            """Called by run_agent (agent.py) each time a step is done: a tool call or a tool result."""
            print_step(event)  # in the terminal...
            self.send_event(event)  # ...and in the pitch

        with ONE_AT_A_TIME:  # wait here if another question is running; released at the end, even on error
            print(f"\nQ: {question}")
            self.send_event({"type": "start", "question": question})
            try:
                result = run_agent(question, "live-demo", on_step=on_step)
                # "evidence" = the full tool outputs (long); the pitch does not need them, it already got each step
                result.pop("evidence")
                print(f"A: {result['answer']}  (${result['cost_usd']:.4f}, {result['latency_s']} s)")
                # {"type": "final", **result} = a new dict with "type" plus all the keys of result
                # (answer, cost_usd, latency_s, tokens, iterations...): the pitch shows them as metrics
                self.send_event({"type": "final", **result})
            except Exception as e:  # never a silent failure: the error is shown in the pitch too
                print(f"Error: {e}")
                self.send_event({"type": "error", "message": f"{type(e).__name__}: {e}"})

    def log_message(self, *args):  # keep the terminal for the agent's steps only
        """Overrides the default, which prints one line per HTTP request (every pitch file)."""
        pass


if __name__ == "__main__":
    # When the output goes to a file or a pipe, Python prints by blocks of several KB; line buffering = each line
    sys.stdout.reconfigure(line_buffering=True)  # print each step at once, even in a log file
    retrieval.ensure_index()  # load FAISS + BM25 now, so the first question is fast
    print(f"Hubble agent ready — {len(retrieval.DOCS)} documents, model {CHAT_MODEL}")
    if PITCH:
        # stop at once with a clear message if the folder is wrong, instead of serving 404s during the pitch
        assert (Path(PITCH) / "index.html").exists(), f"{PITCH} is not the pitch folder (no index.html)"
        print(f"Pitch + live demo on http://localhost:{PORT}/#12  (Ctrl+C to stop)")
    else:
        print(f"Live demo server on http://localhost:{PORT}  (Ctrl+C to stop)")
    # The server creates one Handler(request, address, server) per request. partial() pre-fills the extra
    # argument directory=..., which tells SimpleHTTPRequestHandler which folder to serve files from.
    handler = partial(Handler, directory=PITCH or ".")  # the folder is only used when PITCH is given
    # "127.0.0.1" = this laptop only: nobody else on the Wi-Fi can reach the server (and spend our API credits)
    ThreadingHTTPServer(("127.0.0.1", PORT), handler).serve_forever()  # runs until Ctrl+C
