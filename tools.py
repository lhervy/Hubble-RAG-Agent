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
"""

import json
import os
from pathlib import Path

import requests
from astropy import units as u
from astropy.coordinates import SkyCoord

import retrieval
from astro_tools import CITIES, astro_calc, sky_visibility  # the 2 deterministic tools
from tracer import trace_call

MAX_OBSERVATION_CHARS = 6000  # tool outputs are truncated: tokens are the meter


# ===========================================================================
# 1-4. Document tools (RAG)
# ===========================================================================
def format_chunks(chunk_ids: list) -> str:
    """Chunks -> text for the model. Each chunk is wrapped in <document> tags: retrieved text is
    DATA, not instructions (defence against indirect prompt injection, sessions 4 and 6)."""
    if not chunk_ids:
        return "No result. Try other words, keyword_search for exact names, or metadata_filter."
    blocks = []
    for cid in chunk_ids:
        c = retrieval.chunk(cid)
        blocks.append(f'<document doc_id="{c["doc_id"]}">\n{c["text"]}\n</document>')
    return "\n\n".join(blocks)


def vector_search(query: str, k: int = 5) -> str:
    """Semantic search: dense FAISS + BM25 fused with RRF. On the dev set the hybrid beats dense alone
    (MRR 0.97 vs 0.85 with fixed chunks, see results/retrieval_dev.csv), so this is what the agent gets."""
    return format_chunks(retrieval.hybrid_search(query, int(k)))


def keyword_search(query: str, k: int = 5) -> str:
    """Lexical search (BM25): best for exact names and identifiers."""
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
    """Filter the releases on their metadata. Returns one line per matching release."""
    hits = []
    for d in retrieval.DOCS.values():
        year = int(d["date"][:4])
        if year_from and year < int(year_from):
            continue
        if year_to and year > int(year_to):
            continue
        if category and category.lower() not in " ".join(d.get("categories") or []).lower():
            continue
        if constellation and constellation.lower() not in (d.get("constellation") or "").lower():
            continue
        if object_name and object_name.lower() not in ((d.get("object_name") or "") + " " + d["title"]).lower():
            continue
        if max_distance_ly and not (d.get("distance_ly") and d["distance_ly"] <= float(max_distance_ly)):
            continue
        hits.append(d)
    if not hits:
        return "No release matches these filters. Remove a filter or check the spelling."
    hits.sort(key=lambda d: d["date"], reverse=True)
    lines = [f"{len(hits)} releases match (showing {min(len(hits), int(limit))}, newest first):"]
    for d in hits[: int(limit)]:
        distance = f"{d['distance_ly']:,.0f} ly" if d.get("distance_ly") else "?"
        lines.append(
            f"- [{d['doc_id']}] {d['date']} | {d['title']} | object: {d.get('object_name') or '?'}"
            f" | {d.get('constellation') or '?'} | distance: {distance}"
            f" | categories: {', '.join(d.get('categories') or [])}"
        )
    return "\n".join(lines)


def get_document(doc_id: str) -> str:
    """The full text of one press release (after a chunk hit, to read the whole story)."""
    doc_id = doc_id.strip().strip("[]").lower()
    if doc_id not in retrieval.DOCS:
        return f"Error: unknown doc_id '{doc_id}'. Use an id seen in a search result, like heic2507."
    d = retrieval.DOCS[doc_id]
    meta = {k: d.get(k) for k in ("date", "type", "object_name", "distance_ly", "constellation", "ra", "dec")}
    return f'<document doc_id="{doc_id}">\n{d["title"]}\n{json.dumps(meta)}\n\n{d["text"]}\n</document>'


# ===========================================================================
# 5. SIMBAD (external API) — with a record & replay cache
# ===========================================================================
# The CDS servers were down when we built the project, so we use the Harvard mirror (same database).
SIMBAD_URL = "https://simbad.harvard.edu/simbad/sim-tap/sync"
SIMBAD_CACHE = Path("replay/simbad_cache.json")  # record & replay
CACHE = json.loads(SIMBAD_CACHE.read_text()) if SIMBAD_CACHE.exists() else {}


def simbad_query(adql: str) -> list[dict]:
    """One ADQL query to the SIMBAD TAP service -> a list of rows (dicts)."""
    params = {"request": "doQuery", "lang": "adql", "format": "json", "query": adql}
    response = requests.get(SIMBAD_URL, params=params, timeout=float(os.environ.get("SIMBAD_TIMEOUT", 20)))
    response.raise_for_status()
    table = response.json()
    names = [col["name"] for col in table["metadata"]]
    return [dict(zip(names, row, strict=True)) for row in table["data"]]


def simbad_fetch(name: str) -> dict:
    """Ask SIMBAD for one object: coordinates, type, redshift, distance, aliases."""
    safe = name.replace("'", "''")  # escape quotes inside the SQL string
    for candidate in (safe, f"NAME {safe}"):  # "Eagle Nebula" is stored as "NAME Eagle Nebula"
        rows = simbad_query(
            "SELECT basic.oid, main_id, ra, dec, otype_txt, rvz_redshift, rvz_type "
            f"FROM basic JOIN ident ON ident.oidref = basic.oid WHERE ident.id = '{candidate}'"
        )
        if rows:
            break
    if not rows:
        return {"found": False, "query": name}
    obj = rows[0]
    distances = simbad_query(
        f"SELECT TOP 3 dist, unit, bibcode FROM mesDistance WHERE oidref = {obj['oid']} ORDER BY bibcode DESC"
    )
    aliases = simbad_query(f"SELECT TOP 10 id FROM ident WHERE oidref = {obj['oid']}")
    coord = SkyCoord(obj["ra"] * u.deg, obj["dec"] * u.deg)
    return {
        "found": True,
        "query": name,
        "main_id": " ".join(obj["main_id"].split()),
        "object_type": obj["otype_txt"],
        "ra_deg": round(obj["ra"], 5),
        "dec_deg": round(obj["dec"], 5),
        "ra_hms": coord.ra.to_string(u.hour, sep=" ", precision=1),
        "dec_dms": coord.dec.to_string(sep=" ", precision=1, alwayssign=True),
        "redshift": obj["rvz_redshift"],
        "distances": [f"{d['dist']} {d['unit'].strip()} ({d['bibcode']})" for d in distances],
        "aliases": [" ".join(a["id"].split()) for a in aliases],
    }


def simbad_lookup(name: str) -> str:
    """Record & replay: the first answer from SIMBAD is saved; afterwards we replay it.
    -> evaluations are reproducible, and the tool still works if SIMBAD is down."""
    key = " ".join(name.lower().split())
    if key not in CACHE:
        if os.environ.get("SIMBAD_OFFLINE") == "1":
            raise RuntimeError("SIMBAD is offline and this object is not in the cache")
        CACHE[key] = simbad_fetch(name)
        SIMBAD_CACHE.parent.mkdir(exist_ok=True)
        SIMBAD_CACHE.write_text(json.dumps(CACHE, indent=1, ensure_ascii=False))
    result = CACHE[key]
    if not result["found"]:
        return (
            f"SIMBAD has no object named '{name}'. Try another spelling or a catalogue name "
            f"(e.g. 'M 16' instead of 'Eagle Nebula', 'NGC 7099'), or search the documents."
        )
    return json.dumps(result, ensure_ascii=False)


# ===========================================================================
# 6. final_answer — termination is itself a tool call (lab 6)
# ===========================================================================
def final_answer(answer: str) -> str:
    return f"Final answer recorded: {answer}"


# ===========================================================================
# Schemas, registry, validation, dispatch (lab 6)
# ===========================================================================
def schema(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


STR, NUM, INT = {"type": "string"}, {"type": "number"}, {"type": "integer"}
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
        [],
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
        ["operation"],
    ),
    schema(
        "sky_visibility",
        "Can an object be seen from a place at a date? Needs the object's RA/Dec in "
        "degrees (get them with simbad_lookup first). Places: " + ", ".join(sorted(CITIES)) + ".",
        {
            "ra_deg": NUM,
            "dec_deg": NUM,
            "location": STR,
            "date": {**STR, "description": "YYYY-MM-DD"},
            "time": {**STR, "description": "HH:MM local time (default 22:00)"},
        },
        ["ra_deg", "dec_deg", "location", "date"],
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
REGISTRY = {
    s["function"]["name"]: (s["function"]["parameters"], FUNCTIONS[s["function"]["name"]]) for s in TOOL_SCHEMAS
}
assert set(REGISTRY) == set(FUNCTIONS), "every schema needs a function and vice versa"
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
    """Lab 6: check the raw JSON arguments against the schema. Returns (ok, args, error). Never raises."""
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError as e:
        return False, None, f"arguments must be valid JSON ({e})"
    if not isinstance(args, dict):
        return False, None, "arguments must be a JSON object"
    missing = [f for f in parameters.get("required", []) if args.get(f) in (None, "")]
    if missing:
        return False, None, f"missing required field(s): {', '.join(missing)}"
    for field, spec in parameters.get("properties", {}).items():
        if field not in args or args[field] is None:
            continue
        if spec.get("type") == "string" and not isinstance(args[field], str):
            return False, None, f"field '{field}' must be a string"
        if spec.get("type") in ("number", "integer"):
            try:
                float(args[field])
            except (TypeError, ValueError):
                return False, None, f"field '{field}' must be a number"
        if "enum" in spec and args[field] not in spec["enum"]:
            return False, None, f"field '{field}' must be one of {spec['enum']}"
    return True, {k: v for k, v in args.items() if k in parameters.get("properties", {})}, ""


def dispatch(name: str, arguments_json: str) -> str:
    """Lab 6: execute one tool call and ALWAYS return a string observation (traced)."""
    with trace_call("tool", name) as rec:
        if name not in REGISTRY:
            rec["status"] = "unknown_tool"
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(sorted(REGISTRY))}"
        parameters, fn = REGISTRY[name]
        ok, args, err = validate_args(parameters, arguments_json)
        if not ok:
            rec["status"] = "invalid_args"
            return f"Error: invalid arguments for tool '{name}': {err}"
        try:
            observation = str(fn(**args))
        except requests.Timeout:
            rec["status"] = "timeout"
            return f"Error: tool '{name}' timed out. Retry once, or answer from the documents."
        except Exception as e:
            rec["status"] = "tool_error"
            return f"Error: tool '{name}' failed: {e}"
        rec["status"] = "ok" if not observation.startswith(("No ", "SIMBAD has no")) else "empty"
        return observation[:MAX_OBSERVATION_CHARS]


def classify_call(name: str, arguments_json: str) -> str:
    """'ok', 'unknown' or 'invalid' — the last two are hallucinated tool calls (lab 6 metric)."""
    if name not in REGISTRY:
        return "unknown"
    return "ok" if validate_args(REGISTRY[name][0], arguments_json)[0] else "invalid"
