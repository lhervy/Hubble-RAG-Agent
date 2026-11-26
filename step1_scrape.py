"""
STEP 1 — Scrape the ~500 ESA/Hubble press releases (role A: scraping and cleaning).

Where this file sits in the pipeline (the OFFLINE path, run once):
    step1_scrape.py  ->  data/docs.jsonl  ->  step2_build_index.py (chunks + embeddings)  ->  retrieval.py

Based on Ines' scraping notebook (requests + BeautifulSoup), with two additions:
  1. we also open each release to get its FULL TEXT (the listing only has a teaser);
  2. we open the release's main image page to get the object's METADATA
     (name, distance, constellation, category, RA/Dec) -> used by the metadata_filter tool.

Input:  the website https://esahubble.org (no API key, no LLM, free).
Output: data/docs.jsonl — one JSON line per press release (497 releases when we ran it):
  {"doc_id": "heic2507", "title": ..., "date": "2025-04-18", "type": "Photo Release",
   "url": ..., "text": ..., "image_url": ..., "object_name": ..., "distance_ly": ..., "constellation": ...,
   "categories": [...], "ra": ..., "dec": ...}
  (the 6 metadata fields are missing when a release has no main image)

Why JSON Lines (one JSON object per line)? We can append one line per release as soon as it is scraped,
and read the file back line by line -> if the script stops, nothing already written is lost.

Run:  uv run step1_scrape.py     (~10-20 minutes: the site is slow; 4 pages in parallel, 0.3 s pause each)
      Run it again after a crash: the releases already in data/docs.jsonl are skipped (resume).
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE = "https://esahubble.org"
# We send a browser-like User-Agent that also says who we are: some sites refuse the default
# "python-requests/2.x" one, and being honest about the source is the polite way to scrape.
HEADERS = {"User-Agent": "Mozilla/5.0 (student project, Albert School) Chrome/141.0 Safari/537.36"}
OUT = Path("data/docs.jsonl")  # relative path: run the script from the project folder


def get_soup(url: str) -> BeautifulSoup:
    """Download one page and return it parsed by BeautifulSoup (a tree of HTML tags we can search).

    Input: a full URL. Output: the parsed page.
    Why the retries? The site is slow (4-8 s per page) and sometimes does not answer at all.
    On a timeout or a connection error we try again, up to 3 attempts in total:
        attempt 1 fails -> wait 2 s -> attempt 2 fails -> wait 4 s -> attempt 3 fails -> the error is raised.
    This is "exponential backoff": the wait doubles (2**attempt), so a busy server gets time to recover.
    An HTTP error code (403, 404, 500...) is NOT retried: raise_for_status() raises it at once.
    """
    for attempt in range(1, 4):  # attempt = 1, 2, 3
        time.sleep(0.3)  # politeness pause before EVERY request: we never hammer the server
        try:
            # timeout=60: give up if the server sends nothing for 60 s (without it, a dead server
            # could block the script forever)
            response = requests.get(url, headers=HEADERS, timeout=60)
            response.raise_for_status()  # crash loudly on 403/404 instead of parsing an error page
            # "html.parser" = the parser built into Python (no extra library to install)
            return BeautifulSoup(response.text, "html.parser")
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == 3:
                raise  # 3 failures: give up and pass the error to the caller (scrape_one skips the page)
            print(f"  {type(e).__name__} on {url}, retry {attempt}/2")
            time.sleep(2**attempt)  # backoff: 2 s after the 1st failure, 4 s after the 2nd


# ---------------------------------------------------------------------------
# 1. The listing pages -> the list of release ids (heic2507, heic2506, ...)
# ---------------------------------------------------------------------------
def list_release_ids() -> list[str]:
    """Walk through all the listing pages (/news/, /news/page/2/, ...) and collect the release ids.

    Output: the ids in the order of the site (newest first), each id once, e.g. ["heic2614", "heic2613", ...].
    """
    first = get_soup(f"{BASE}/news/")
    # The pagination links look like /news/page/25/ -> the biggest number is the last page.
    # str(first) = the whole HTML as text; (\d+) captures the digits: "/news/page/25/" -> "25".
    last_page = max(int(n) for n in re.findall(r"/news/page/(\d+)/", str(first)))

    ids = []
    for page in tqdm(range(1, last_page + 1), desc="listing pages"):  # tqdm = progress bar
        # page 1 is already downloaded: reuse it instead of asking the server twice
        soup = first if page == 1 else get_soup(f"{BASE}/news/page/{page}/")
        for a in soup.find_all("a", href=True):  # every link <a href="..."> of the page
            # fullmatch = the WHOLE href must have this shape: "/news/heic2507/" -> group(1) = "heic2507".
            # "heic" + digits + an optional lowercase letter. Other links (/news/page/2/, /images/...) do not match.
            m = re.fullmatch(r"/news/(heic\d+[a-z]?)/", a["href"])
            # A list (not a set) keeps the site order; "not in ids" removes duplicates.
            if m and m.group(1) not in ids:  # each release is linked twice (image + title)
                ids.append(m.group(1))
    return ids


# ---------------------------------------------------------------------------
# 2. One release page -> title, date, type, full text, link to its main image
# ---------------------------------------------------------------------------
def parse_release(doc_id: str) -> dict:
    """Download one press release page and extract its fields.

    Input: an id like "heic2507". Output: a dict with doc_id, title, date (YYYY-MM-DD), type, url,
    text (the clean full text, paragraphs separated by a blank line) and image_url (or None).
    If the page does not have the expected layout, .find() returns None and the next line raises
    an AttributeError -> scrape_one() catches it and skips this release.
    """
    url = f"{BASE}/news/{doc_id}/"
    soup = get_soup(url)
    # The article itself (title, date, type, text) is inside <div class="left-column">:
    # we search only there, so menus and the rest of the page cannot leak into our text.
    body = soup.find("div", class_="left-column")

    title = body.find("h1").get_text(strip=True)  # get_text = the text without the tags; strip = trim spaces
    date = body.find("p", class_="date").get_text(strip=True)  # "18 April 2025"
    # The type heading ends with "— <type>": split on the long dash "—", keep the last part,
    # e.g. "... — Photo Release" -> "Photo Release".
    release_type = body.find("h3", class_="pr_typeid").get_text(strip=True).split("—")[-1].strip()

    # The text = every paragraph of the left column, until the "More information" section
    # (after it: credits, links and press contacts — useless for answering questions).
    paragraphs = []
    for p in body.find_all("p"):
        # find_previous("h3") = the closest <h3> heading ABOVE this paragraph = the section it belongs to
        section = p.find_previous("h3").get_text(strip=True)
        if section in ("More information", "Links", "Contacts"):
            break  # the article itself is over: stop reading paragraphs
        # " " as separator: "<p>Hubble saw <a>NGC 4449</a>.</p>" -> "Hubble saw NGC 4449 ." (no glued words)
        text = p.get_text(" ", strip=True)
        if len(text) > 40:  # skip captions, dates, empty <p> (40 characters, not words)
            paragraphs.append(text)

    # The main image of the release, e.g. /images/heic2507a/ (here the final letter is required).
    # We search the whole page (soup), not only the left column.
    image_link = soup.find("a", href=re.compile(r"^/images/heic\d+[a-z]/$"))
    return {
        "doc_id": doc_id,
        "title": title,
        # "18 April 2025" -> parse with %d %B %Y (day, English month name, year) -> "2025-04-18".
        # ISO dates sort correctly as text and metadata_filter reads the year as date[:4].
        "date": time.strftime("%Y-%m-%d", time.strptime(date, "%d %B %Y")),
        "type": release_type,
        "url": url,
        # "\n\n" (blank line) between paragraphs: step2's paragraph chunker splits on it
        "text": "\n\n".join(paragraphs),
        "image_url": BASE + image_link["href"] if image_link else None,
    }


# ---------------------------------------------------------------------------
# 3. The image page -> metadata of the object (name, distance, constellation, ...)
# ---------------------------------------------------------------------------
def read_table_value(soup: BeautifulSoup, label: str):
    """The image page has small tables: <th>Distance:</th><td>7000 light years</td>.
    Several values in one cell (e.g. 2 categories) are separated by <br> -> we join them with '|'.

    Inputs: the parsed image page, and the label as a REGEX (that is why "(" is written "\\(" by the caller).
    Output: the text of the cell next to the label, or None if the page has no such row.
    """
    # The <th> whose text starts with the label (^ = start, \s* = optional spaces before it)
    header = soup.find("th", string=re.compile(rf"^\s*{label}"))
    if header is None:
        return None  # e.g. no "Distance:" row for this image -> the field stays empty, no crash
    # find_next_sibling("td") = the cell just after the <th>, on the same row.
    # get_text("|") puts a "|" between the pieces of the cell: "Galaxy<br>Spiral" -> "Galaxy|Spiral".
    # The unit can be a separate piece too ("7000|light years"): we glue it back -> "7000 light years".
    return header.find_next_sibling("td").get_text("|", strip=True).replace("|light years", " light years")


def parse_image(image_url: str) -> dict:
    """Download the main image page of a release and read the metadata of the object it shows.

    Input: e.g. "https://esahubble.org/images/heic2507a/".
    Output: object_name, distance_ly (a number in light years, or None), constellation,
    categories (a list), ra, dec (kept as the text shown by the site).
    These fields feed the metadata_filter and get_document tools (tools.py).
    """
    soup = get_soup(image_url)
    distance = read_table_value(soup, "Distance:") or ""  # "7000 light years", "25 million light years"

    # Turn the distance text into ONE number in light years, so the agent can filter "closer than X ly":
    #   [\d.,]+ = the first run of digits, dots and commas: "7,000 light years" -> "7,000"
    number = re.search(r"[\d.,]+", distance)
    distance_ly = None  # stays None if there is no number or the unit is not light years (we do not guess)
    if number and "light year" in distance:
        distance_ly = float(number.group().replace(",", ""))  # "7,000" -> 7000.0 (float() refuses commas)
        if "million" in distance:
            distance_ly *= 1e6  # "25 million light years" -> 25 * 1,000,000 = 25,000,000.0
        if "billion" in distance:
            distance_ly *= 1e9  # "1.3 billion light years" -> 1,300,000,000.0
    categories = read_table_value(soup, "Category:")
    names = read_table_value(soup, "Name:")  # "Messier 51|,|Whirlpool Galaxy"
    return {
        # drop the "," pieces and join the names: "Messier 51, Whirlpool Galaxy"
        "object_name": ", ".join(n for n in names.split("|") if n != ",") if names else None,
        "distance_ly": distance_ly,
        "constellation": read_table_value(soup, "Constellation:"),
        "categories": categories.split("|") if categories else [],  # "Galaxies|Nebulae" -> ["Galaxies", "Nebulae"]
        # the label is a regex: "\(" means a real "(" character (a bare "(" would start a regex group)
        "ra": read_table_value(soup, r"Position \(RA\):"),
        "dec": read_table_value(soup, r"Position \(Dec\):"),
    }


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)  # create data/ if needed (no error if it already exists)
    # RESUME: the ids already saved in a previous (maybe interrupted) run -> we will not scrape them again
    done = {json.loads(line)["doc_id"] for line in OUT.open()} if OUT.exists() else set()

    ids = list_release_ids()
    print(f"{len(ids)} releases found, {len(done)} already scraped")

    def scrape_one(doc_id: str):
        """Scrape one release + its image page. Returns the full dict, or None if anything failed."""
        try:
            doc = parse_release(doc_id)
            if doc["image_url"]:
                doc.update(parse_image(doc["image_url"]))  # add the metadata fields to the same dict
            return doc
        except Exception as e:  # one broken page must not stop 500 others
            print(f"skip {doc_id}: {type(e).__name__} {e}")
            return None  # not written to the file -> it will be tried again at the next run

    todo = [doc_id for doc_id in ids if doc_id not in done]
    # The site answers in ~4 s per page: 4 downloads in parallel (still polite) instead of 1.
    # Threads work well here because the time is spent WAITING for the network, not computing.
    # Why 4 and not 50? 4 x faster, while the server still sees a small load (plus the 0.3 s pause).
    # Append mode "a": new lines go to the END of the file, the old ones are kept -> we can stop & resume.
    with ThreadPoolExecutor(max_workers=4) as pool, OUT.open("a") as f:  # append mode: stop & resume
        # pool.map runs scrape_one on every id in the 4 threads and gives back the results IN ORDER.
        # Only this main thread writes to the file, so two threads never write at the same time.
        for doc in tqdm(pool.map(scrape_one, todo), total=len(todo), desc="releases"):
            if doc:  # None = skipped page
                # ensure_ascii=False keeps accents and symbols readable ("é", "—") instead of "é"
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
