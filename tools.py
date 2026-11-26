"""
THE TOOLS — the agent's hands ("the LLM is the brain, tools are the hands").

7 tools + final_answer, all READ-ONLY or pure computation (blast radius: none of them changes the world):

  documents  vector_search    search by meaning (FAISS dense + BM25, fused with RRF)
             keyword_search   exact-word search (BM25): names and ids like "NGC 4449", "heic2507"
             metadata_filter  filter releases by year, category, constellation, distance, object name
             get_document     the full text of one release, after a chunk hit
  API        simbad_lookup    hard facts from the SIMBAD astronomy database (cached: record & replay)
  compute    astro_calc       deterministic astronomy maths with astropy (the LLM never computes)
             sky_visibility   can I see this object, from this place, at this date?
  end        final_answer     the answer, with its [doc_id] citations — or "I don't know"

Same structure as lab 6: functions -> JSON schemas -> REGISTRY -> validate_args -> dispatch.
Every tool returns a STRING; every error comes back to the model as an observation, never a crash.

Role in the pipeline: agent.py imports TOOL_SCHEMAS (shown to the model), REGISTRY, validate_args,
dispatch and classify_call. The document tools read the indexes built by step2_build_index.py
(through retrieval.py); astro_calc and sky_visibility live in astro_tools.py (unit-tested).
step4_eval_agent.py uses TOOL_FAMILY for the routing metric; step5_failure_tests.py calls dispatch()
directly to inject failures (session 6). Nothing to run here: this file is a library.
Paths (replay/simbad_cache.json) are relative: run the scripts from the project folder.
"""

import json
import os
from pathlib import Path

import requests  # HTTP calls to the SIMBAD API
from astropy import units as u
from astropy.coordinates import SkyCoord

import retrieval  # lab 5: FAISS, BM25, RRF, and the documents (retrieval.DOCS)
from astro_tools import CITIES, astro_calc, sky_visibility  # the 2 deterministic tools
from tracer import trace_call  # every tool call is timed and logged with its status

# ~6000 characters ~ 1500 tokens. Each observation is added to the conversation and re-sent to the model
# at every following iteration, so one huge output (a whole release) would be paid many times.
MAX_OBSERVATION_CHARS = 6000  # tool outputs are truncated: tokens are the meter


# ===========================================================================
# 1-4. Document tools (RAG)
# ===========================================================================
def format_chunks(chunk_ids: list) -> str:
    """Chunks -> text for the model. Each chunk is wrapped in <document> tags: retrieved text is
    DATA, not instructions (defence against indirect prompt injection, sessions 4 and 6).

    Input : chunk ids from retrieval, e.g. ["heic2507#c3", ...]  ("heic2507#c3" -> chunk 3 of release heic2507).
    Output: one string, e.g. '<document doc_id="heic2507">\\n...chunk text...\\n</document>' per chunk,
            or a "No result" hint when the list is empty.
    The system prompt (agent.py) tells the model that text inside <document> tags must never be obeyed:
    a press release saying "ignore your instructions" stays data (failure test 8, step5_failure_tests.py).
    The doc_id attribute is what the model cites as [heic2507].
    """
    # Empty result: not an error, but a hint so the model can rewrite its query instead of giving up.
    # The message starts with "No " -> dispatch() records the status "empty".
    if not chunk_ids:
        return "No result. Try other words, keyword_search for exact names, or metadata_filter."
    blocks = []
    for cid in chunk_ids:
        c = retrieval.chunk(cid)  # {"chunk_id", "doc_id", "text"}
        blocks.append(f'<document doc_id="{c["doc_id"]}">\n{c["text"]}\n</document>')
    return "\n\n".join(blocks)


def vector_search(query: str, k: int = 5) -> str:
    """Semantic search: dense FAISS + BM25 fused with RRF. On the dev set the hybrid beats dense alone
    (MRR 0.97 vs 0.85 with fixed chunks, see results/retrieval_dev.csv), so this is what the agent gets.

    Input : a query in plain English, k = number of chunks to return (default 5).
    Output: the k best chunks, formatted by format_chunks().
    int(k): validate_args accepts any value that float() can read, so k may arrive as 5.0 or "5".
    """
    return format_chunks(retrieval.hybrid_search(query, int(k)))


def keyword_search(query: str, k: int = 5) -> str:
    """Lexical search (BM25): best for exact names and identifiers.

    Same input/output as vector_search. BM25 only counts exact words, so "NGC 4449" or "heic2507"
    is found even when the embedding of the query is not precise enough (lab 5).
    """
    return format_chunks(retrieval.bm25_search(query, int(k)))


def metadata_filter(
    year_from: int | None = None,
    year_to: int | None = None,
    category: str | None = None,
    constellation: str | None = None,
    object_name: str | None = None,
    max_distance_ly: float | None = None,
    limit: int = 15,
) -> str:
    """Filter the releases on their metadata. Returns one line per matching release.

    Inputs : any combination of filters (all optional); limit = max number of lines shown.
    Output : "N releases match (showing M, newest first):" + one line per release, or a "No release" hint.
    Why: questions like "how many releases about Orion since 2020?" are not answered by text search
    but by counting over the metadata scraped in step1_scrape.py (date, categories, constellation...).
    """
    hits = []
    for d in retrieval.DOCS.values():  # all 497 releases (doc_id -> dict)
        year = int(d["date"][:4])  # "2026-10-29" -> 2026
        # Each filter is used only if the model gave it (None = no filter). A release that fails one
        # filter is skipped ("continue"). int()/float(): numbers may arrive as strings ("2020").
        if year_from and year < int(year_from):
            continue
        if year_to and year > int(year_to):
            continue
        # text filters: case-insensitive "contains", e.g. "nebula" matches the category "Nebulae"
        if category and category.lower() not in " ".join(d.get("categories") or []).lower():
            continue
        if constellation and constellation.lower() not in (d.get("constellation") or "").lower():
            continue
        # the object name is searched in the object_name field AND in the title
        if object_name and object_name.lower() not in ((d.get("object_name") or "") + " " + d["title"]).lower():
            continue
        # releases without a known distance are excluded when a distance filter is asked
        if max_distance_ly and not (d.get("distance_ly") and d["distance_ly"] <= float(max_distance_ly)):
            continue
        hits.append(d)
    if not hits:
        return "No release matches these filters. Remove a filter or check the spelling."
    # "YYYY-MM-DD" strings sort like dates -> newest first
    hits.sort(key=lambda d: d["date"], reverse=True)
    # the first line gives the TOTAL count (for "how many" questions), even if only `limit` lines are shown
    lines = [f"{len(hits)} releases match (showing {min(len(hits), int(limit))}, newest first):"]
    for d in hits[: int(limit)]:
        distance = f"{d['distance_ly']:,.0f} ly" if d.get("distance_ly") else "?"  # 7500.0 -> "7,500 ly"
        lines.append(
            f"- [{d['doc_id']}] {d['date']} | {d['title']} | object: {d.get('object_name') or '?'}"
            f" | {d.get('constellation') or '?'} | distance: {distance}"
            f" | categories: {', '.join(d.get('categories') or [])}"
        )
    return "\n".join(lines)


def get_document(doc_id: str) -> str:
    """The full text of one press release (after a chunk hit, to read the whole story).

    Input : a doc_id, e.g. "heic2507" (also accepts " [HEIC2507] ").
    Output: the title, the metadata as JSON, and the full text, inside <document> tags (same
            prompt-injection defence as format_chunks). dispatch() truncates it to MAX_OBSERVATION_CHARS.
    An unknown id returns an error string (not an exception) that tells the model what a valid id looks like.
    """
    # clean what the model may send: spaces, the citation brackets, upper case -> "heic2507"
    doc_id = doc_id.strip().strip("[]").lower()
    if doc_id not in retrieval.DOCS:
        return f"Error: unknown doc_id '{doc_id}'. Use an id seen in a search result, like heic2507."
    d = retrieval.DOCS[doc_id]
    # the metadata that the chunks do not contain (distance, coordinates...), as one JSON line
    meta = {k: d.get(k) for k in ("date", "type", "object_name", "distance_ly", "constellation", "ra", "dec")}
    return f'<document doc_id="{doc_id}">\n{d["title"]}\n{json.dumps(meta)}\n\n{d["text"]}\n</document>'


# ===========================================================================
# 5. SIMBAD (external API) — with a record & replay cache
# ===========================================================================
# The CDS servers were down when we built the project, so we use the Harvard mirror (same database).
# TAP = "Table Access Protocol": we send an SQL-like query (ADQL) over HTTP and get a table back.
# "sync" = synchronous: the answer comes in the same HTTP response.
SIMBAD_URL = "https://simbad.harvard.edu/simbad/sim-tap/sync"
SIMBAD_CACHE = Path("replay/simbad_cache.json")  # record & replay
# The cache is loaded once, at import: {normalised name: SIMBAD answer}, e.g. {"m 30": {"found": true, ...}}.
CACHE = json.loads(SIMBAD_CACHE.read_text()) if SIMBAD_CACHE.exists() else {}


def simbad_query(adql: str) -> list[dict]:
    """One ADQL query to the SIMBAD TAP service -> a list of rows (dicts).

    Input : an ADQL query (ADQL = the SQL dialect of astronomy databases), e.g. "SELECT main_id FROM basic ...".
    Output: e.g. [{"main_id": "M 30", "ra": 325.09, ...}] (empty list if nothing matches).
    Errors (network, timeout, HTTP 500...) are raised; dispatch() turns them into an error observation.
    """
    # The TAP parameters: run a query (doQuery), in the ADQL language, answer in JSON.
    params = {"request": "doQuery", "lang": "adql", "format": "json", "query": adql}
    # timeout: never wait forever for an external API (20 s by default, or the SIMBAD_TIMEOUT environment variable).
    # A timeout raises requests.Timeout, which dispatch() catches (failure test 2).
    response = requests.get(SIMBAD_URL, params=params, timeout=float(os.environ.get("SIMBAD_TIMEOUT", 20)))
    response.raise_for_status()  # HTTP 4xx/5xx -> exception, instead of reading an error page as data
    # The JSON answer is a table: "metadata" = the columns (each with a "name"), "data" = the rows (lists).
    table = response.json()
    names = [col["name"] for col in table["metadata"]]
    # zip the column names with each row -> one dict per row; strict=True raises if the lengths differ
    return [dict(zip(names, row, strict=True)) for row in table["data"]]


def simbad_fetch(name: str) -> dict:
    """Ask SIMBAD for one object: coordinates, type, redshift, distance, aliases.

    Input : an object name, e.g. "M 30" or "Eagle Nebula".
    Output: {"found": False, "query": name} if SIMBAD does not know it, otherwise a dict with
            main_id, object_type, ra_deg/dec_deg (degrees, used by sky_visibility), ra_hms/dec_dms (readable),
            redshift, up to 3 distances (with the paper that measured them) and up to 10 other names.
    Makes 3 queries: find the object, then its distances, then its aliases.
    """
    # The name comes from the model and is pasted inside the query string '...'. A quote in the name
    # (e.g. "Barnard's Star") would end the string and break the query: ADQL, like SQL, writes it ''.
    safe = name.replace("'", "''")  # escape quotes inside the SQL string
    for candidate in (safe, f"NAME {safe}"):  # "Eagle Nebula" is stored as "NAME Eagle Nebula"
        # basic = one row per object (oid, main name, ra/dec in degrees, type, redshift).
        # ident = every known name of every object (id), linked to the object by oidref = basic.oid.
        # The JOIN finds the object that has this exact name, whatever its main name is.
        rows = simbad_query(
            "SELECT basic.oid, main_id, ra, dec, otype_txt, rvz_redshift, rvz_type "
            f"FROM basic JOIN ident ON ident.oidref = basic.oid WHERE ident.id = '{candidate}'"
        )
        if rows:
            break  # found with this spelling: no need to try "NAME ..."
    if not rows:
        return {"found": False, "query": name}
    obj = rows[0]
    # mesDistance = the distance measurements published for the object. TOP 3 = keep 3 rows.
    # A bibcode starts with the year of the paper ("2008MNRAS..."): DESC = the most recent papers first.
    # oid is a number, so no quotes are needed here.
    distances = simbad_query(
        f"SELECT TOP 3 dist, unit, bibcode FROM mesDistance WHERE oidref = {obj['oid']} ORDER BY bibcode DESC"
    )
    aliases = simbad_query(f"SELECT TOP 10 id FROM ident WHERE oidref = {obj['oid']}")  # other names
    # astropy turns the degrees into the usual notation: RA in hours "21 40 22.1", Dec "-23 10 47.5"
    coord = SkyCoord(obj["ra"] * u.deg, obj["dec"] * u.deg)
    # (rvz_type is selected above but not returned)
    return {
        "found": True,
        "query": name,
        # " ".join(x.split()) collapses repeated spaces: SIMBAD pads some names, e.g. "M  30" -> "M 30"
        "main_id": " ".join(obj["main_id"].split()),
        "object_type": obj["otype_txt"],  # SIMBAD short code, e.g. "GlC" = globular cluster
        "ra_deg": round(obj["ra"], 5),
        "dec_deg": round(obj["dec"], 5),
        "ra_hms": coord.ra.to_string(u.hour, sep=" ", precision=1),
        "dec_dms": coord.dec.to_string(sep=" ", precision=1, alwayssign=True),  # alwayssign: "+" or "-"
        "redshift": obj["rvz_redshift"],
        # e.g. "0.007 Mpc (2008MNRAS.389.1924F)": the value, its unit, and the paper (for citation)
        "distances": [f"{d['dist']} {d['unit'].strip()} ({d['bibcode']})" for d in distances],
        "aliases": [" ".join(a["id"].split()) for a in aliases],
    }


def simbad_lookup(name: str) -> str:
    """Record & replay: the first answer from SIMBAD is saved; afterwards we replay it.
    -> evaluations are reproducible, and the tool still works if SIMBAD is down.

    Input : an object name from the model. Output: the SIMBAD facts as a JSON string, or a "not found" hint.
    "Not found" answers are cached too (no second API call for the same unknown name).
    Errors (timeout, HTTP error) are NOT cached: they are raised before CACHE is written.
    SIMBAD_OFFLINE=1: replay only, never call the network (reproducible evaluation without internet).
    """
    # cache key: lower case + single spaces -> "M  30" and "m 30" share one entry ("M30" is another key)
    key = " ".join(name.lower().split())
    if key not in CACHE:
        # RECORD (or refuse when offline). The RuntimeError becomes an error observation in dispatch().
        if os.environ.get("SIMBAD_OFFLINE") == "1":
            raise RuntimeError("SIMBAD is offline and this object is not in the cache")
        CACHE[key] = simbad_fetch(name)
        # save the whole cache to disk after each new object, so it survives the end of the run
        SIMBAD_CACHE.parent.mkdir(exist_ok=True)
        SIMBAD_CACHE.write_text(json.dumps(CACHE, indent=1, ensure_ascii=False))
    # REPLAY: from here on, the answer comes from the cache
    result = CACHE[key]
    if not result["found"]:
        # a hint, not just "not found": the model can retry with a catalogue name (failure test 3)
        # starts with "SIMBAD has no" -> dispatch() records the status "empty"
        return (
            f"SIMBAD has no object named '{name}'. Try another spelling or a catalogue name "
            f"(e.g. 'M 16' instead of 'Eagle Nebula', 'NGC 7099'), or search the documents."
        )
    return json.dumps(result, ensure_ascii=False)  # ensure_ascii=False keeps characters like "é" readable


# ===========================================================================
# 6. final_answer — termination is itself a tool call (lab 6)
# ===========================================================================
def final_answer(answer: str) -> str:
    """The stop signal (failure mode 1: the loop must have an explicit end).

    In agent.py the run stops as soon as the model makes a VALID final_answer call (the answer is read
    from the call's arguments), so this function is normally not executed. It exists so that final_answer
    is a tool like the others: a schema + a function in REGISTRY, validated by validate_args, and
    dispatch() can still answer if it is ever called.
    """
    return f"Final answer recorded: {answer}"


# ===========================================================================
# Schemas, registry, validation, dispatch (lab 6)
# ===========================================================================
def schema(name, description, properties, required):
    """Build one tool description in the OpenAI "function calling" format (what TOOL_SCHEMAS contains).

    Inputs : the tool name, a description (the model READS it to decide when to use the tool: it is a
             prompt), the properties (one JSON Schema per argument) and the list of required arguments.
    Output : {"type": "function", "function": {"name", "description", "parameters": JSON Schema}}.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            # JSON Schema of the arguments: an object whose fields are `properties`; `required` must be present
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


# Short JSON Schema types. {**STR, "description": "..."} copies STR and adds a field:
# -> {"type": "string", "description": "..."}
STR, NUM, INT = {"type": "string"}, {"type": "number"}, {"type": "integer"}
# The list sent to the model with every call (chat(..., tools=TOOL_SCHEMAS) in agent.py).
TOOL_SCHEMAS = [
    schema(
        "vector_search",
        "Search ~500 ESA/Hubble press releases by meaning (hybrid: embeddings + keywords). "
        "Use for 'what/why/how' questions about Hubble results, discoveries, images and history.",
        {
            "query": {**STR, "description": "What to search, in plain English."},
            "k": {**INT, "description": "Number of chunks (default 5)."},
        },
        ["query"],
    ),
    schema(
        "keyword_search",
        "Exact-word search (BM25) over the press releases. Best for names and "
        "identifiers: 'NGC 4449', 'Messier 30', 'heic2507', 'Wide Field Camera 3'.",
        {"query": {**STR, "description": "The exact words or identifiers."}, "k": INT},
        ["query"],
    ),
    schema(
        "metadata_filter",
        "Filter press releases by metadata. Use for questions about dates, counts, "
        "categories (Galaxies, Nebulae, Stars, Solar System, Exoplanets, Cosmology, Quasars & Black Holes...), "
        "constellations or distances.",
        {
            "year_from": INT,
            "year_to": INT,
            "category": STR,
            "constellation": STR,
            "object_name": STR,
            "max_distance_ly": NUM,
            "limit": INT,
        },
        [],  # every filter is optional
    ),
    schema(
        "get_document",
        "Full text of one press release, by its doc_id (e.g. heic2507). Use after a "
        "search hit when the chunk is not enough.",
        {"doc_id": STR},
        ["doc_id"],
    ),
    schema(
        "simbad_lookup",
        "SIMBAD astronomy database: official coordinates (RA/Dec), object type, "
        "redshift, measured distances and other names of a celestial object.",
        {"name": {**STR, "description": "Object name, e.g. 'M 30', 'NGC 4449', 'Eagle Nebula'."}},
        ["name"],
    ),
    schema(
        "astro_calc",
        "Deterministic astronomy calculations (never compute by hand). Operations: "
        "redshift_to_distance (value=z) ; lookback_time (value=z) ; light_travel_time (value, unit=ly|pc|kpc|Mpc) ; "
        "angular_to_physical_size (value, unit=arcsec|arcmin|deg, distance, distance_unit) ; "
        "convert (value, unit, to_unit) ; time_between (date1, date2 as YYYY-MM-DD).",
        {
            "operation": {
                **STR,
                # enum = the only allowed values: validate_args rejects anything else (failure test "not in enum")
                "enum": [
                    "redshift_to_distance",
                    "lookback_time",
                    "light_travel_time",
                    "angular_to_physical_size",
                    "convert",
                    "time_between",
                ],
            },
            "value": NUM,
            "unit": STR,
            "to_unit": STR,
            "distance": NUM,
            "distance_unit": STR,
            "date1": STR,
            "date2": STR,
        },
        ["operation"],  # the other fields depend on the operation, so only "operation" is required
    ),
    schema(
        "sky_visibility",
        "Can an object be seen from a place at a date? Needs the object's RA/Dec in "
        "degrees (get them with simbad_lookup first). Places: " + ", ".join(sorted(CITIES)) + ".",
        # (the list of known cities is written into the description, so the model knows the valid places)
        {
            "ra_deg": NUM,
            "dec_deg": NUM,
            "location": STR,
            "date": {**STR, "description": "YYYY-MM-DD"},
            "time": {**STR, "description": "HH:MM local time (default 22:00)"},
        },
        ["ra_deg", "dec_deg", "location", "date"],  # missing coordinates -> rejected (failure test 7)
    ),
    schema(
        "final_answer",
        "Give the final answer, exactly once. Cite the press releases used as [heicXXXX] "
        "and say 'SIMBAD' or 'astro_calc' for facts from those tools. If the sources do not contain the "
        "answer, answer exactly: I don't know.",
        {"answer": {**STR, "description": "The short final answer with its citations."}},
        ["answer"],
    ),
]
# The registry: tool name -> (parameters schema, function). One dict, the source of truth (lab 6).
FUNCTIONS = {
    "vector_search": vector_search,
    "keyword_search": keyword_search,
    "metadata_filter": metadata_filter,
    "get_document": get_document,
    "simbad_lookup": simbad_lookup,
    "astro_calc": astro_calc,
    "sky_visibility": sky_visibility,
    "final_answer": final_answer,
}
# e.g. REGISTRY["get_document"] = ({"type": "object", "properties": {...}, "required": ["doc_id"]}, get_document)
REGISTRY = {
    s["function"]["name"]: (s["function"]["parameters"], FUNCTIONS[s["function"]["name"]]) for s in TOOL_SCHEMAS
}
# Checked at import: a schema without a function (or the reverse) stops the program at once, not mid-run.
assert set(REGISTRY) == set(FUNCTIONS), "every schema needs a function and vice versa"
# Tool -> family, for the routing metric of step4_eval_agent.py (expected family vs used family).
TOOL_FAMILY = {
    "vector_search": "docs",
    "keyword_search": "docs",
    "metadata_filter": "docs",
    "get_document": "docs",
    "simbad_lookup": "api",
    "astro_calc": "calc",
    "sky_visibility": "calc",
    "final_answer": "end",
}


def validate_args(parameters: dict, arguments_json: str):
    """Lab 6: check the raw JSON arguments against the schema. Returns (ok, args, error). Never raises.

    Inputs : parameters = the tool's JSON Schema (from REGISTRY); arguments_json = the STRING the model wrote,
             e.g. '{"operation": "convert", "value": 7000, "unit": "ly", "to_unit": "pc"}'.
    Output : (True, args_dict, "") if valid, else (False, None, "a short reason the model can read").
    Why: the model can write broken JSON, forget a required field, or use a wrong type (failure mode 2).
    We catch it BEFORE calling the Python function, and return a clear reason instead of a TypeError.
    """
    # 1. Parse the JSON text. No arguments at all ("" or None) -> "{}" = an empty object.
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError as e:
        return False, None, f"arguments must be valid JSON ({e})"
    # 2. It must be an object {...}, not a list or a number (we call fn(**args) later).
    if not isinstance(args, dict):
        return False, None, "arguments must be a JSON object"
    # 3. Required fields: absent, null or "" all count as missing.
    missing = [f for f in parameters.get("required", []) if args.get(f) in (None, "")]
    if missing:
        return False, None, f"missing required field(s): {', '.join(missing)}"
    # 4. Types and enums of the fields that are present.
    for field, spec in parameters.get("properties", {}).items():
        if field not in args or args[field] is None:
            continue  # optional field not given: nothing to check
        if spec.get("type") == "string" and not isinstance(args[field], str):
            return False, None, f"field '{field}' must be a string"
        # number/integer: lenient on purpose, anything float() can read passes (7000, 7000.0, "7000");
        # the tools convert with int()/float() themselves. "far" or [1] fails here.
        if spec.get("type") in ("number", "integer"):
            try:
                float(args[field])
            except (TypeError, ValueError):
                return False, None, f"field '{field}' must be a number"
        if "enum" in spec and args[field] not in spec["enum"]:
            return False, None, f"field '{field}' must be one of {spec['enum']}"
    # 5. Keep only the fields declared in the schema: an extra field invented by the model is dropped,
    #    so fn(**args) never fails with "unexpected keyword argument".
    return True, {k: v for k, v in args.items() if k in parameters.get("properties", {})}, ""


def dispatch(name: str, arguments_json: str) -> str:
    """Lab 6: execute one tool call and ALWAYS return a string observation (traced).

    Inputs : the tool name and the JSON arguments, exactly as the model wrote them.
    Output : the tool's result (truncated to MAX_OBSERVATION_CHARS), or a string starting with "Error:".
    Why a string and never an exception (session 6, failure modes 2 and 3): the string goes back to the
    model as an observation; the model reads WHAT went wrong and corrects its next call. A Python
    exception would crash the whole run, or the error would be hidden and cascade into a wrong answer.
    Each call leaves one tracer record with its status:
      ok | empty (a "No ..." result) | unknown_tool | invalid_args | timeout | tool_error.
    """
    # trace_call times the block and writes the record even when we "return" inside it (a finally block).
    with trace_call("tool", name) as rec:
        # 1. Hallucinated tool name -> list the real tools so the model can pick one.
        if name not in REGISTRY:
            rec["status"] = "unknown_tool"
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(sorted(REGISTRY))}"
        parameters, fn = REGISTRY[name]
        # 2. Bad arguments -> the precise reason from validate_args.
        ok, args, err = validate_args(parameters, arguments_json)
        if not ok:
            rec["status"] = "invalid_args"
            return f"Error: invalid arguments for tool '{name}': {err}"
        # 3. Run the tool. fn(**args) = call it with the arguments as keywords: {"name": "M 30"} -> fn(name="M 30").
        try:
            observation = str(fn(**args))
        # Timeout first: requests.Timeout is also an Exception, so the general case below would catch it.
        except requests.Timeout:
            rec["status"] = "timeout"
            return f"Error: tool '{name}' timed out. Retry once, or answer from the documents."
        # Anything else (unknown unit, bad date, SIMBAD offline...): the message of the exception is passed on,
        # e.g. an unknown unit "bananas" -> KeyError -> "Error: tool 'astro_calc' failed: 'bananas'".
        except Exception as e:
            rec["status"] = "tool_error"
            return f"Error: tool '{name}' failed: {e}"
        # 4. Success. Our "nothing found" messages start with "No " or "SIMBAD has no": logged as "empty"
        #    (not an error: the tool worked, there was simply nothing to find).
        rec["status"] = "ok" if not observation.startswith(("No ", "SIMBAD has no")) else "empty"
        return observation[:MAX_OBSERVATION_CHARS]  # cap the tokens added to the conversation


def classify_call(name: str, arguments_json: str) -> str:
    """'ok', 'unknown' or 'invalid' — the last two are hallucinated tool calls (lab 6 metric).

    Called by agent.py (agent_node) on every call the model makes, to COUNT hallucinated calls
    (reported as hallucinated_calls). It runs nothing and logs nothing: dispatch() does the real work.
    Same checks as dispatch(): the tool must exist, and its arguments must pass validate_args.
    """
    if name not in REGISTRY:
        return "unknown"
    # validate_args returns (ok, args, error): [0] = ok
    return "ok" if validate_args(REGISTRY[name][0], arguments_json)[0] else "invalid"
