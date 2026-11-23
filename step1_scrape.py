"""
STEP 1 — Scrape the ~500 ESA/Hubble press releases.

Based on Ines' scraping notebook (requests + BeautifulSoup), with two additions:
  1. we also open each release to get its FULL TEXT (the listing only has a teaser);
  2. we open the release's main image page to get the object's METADATA
     (name, distance, constellation, category, RA/Dec) -> used by the metadata_filter tool.

Output: data/docs.jsonl — one JSON line per press release:
  {"doc_id": "heic2507", "title": ..., "date": "2025-04-18", "type": "Photo Release",
   "url": ..., "text": ..., "object_name": ..., "distance_ly": ..., "constellation": ...,
   "categories": [...], "ra": ..., "dec": ...}

Run:  python step1_scrape.py          (~10 minutes, polite 0.3 s pause between requests)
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
HEADERS = {"User-Agent": "Mozilla/5.0 (student project, Albert School) Chrome/141.0 Safari/537.36"}
OUT = Path("data/docs.jsonl")


def get_soup(url: str) -> BeautifulSoup:
    """Download one page and parse it (with a pause, to be polite with the server).
    The site is slow (4-8 s per page): on a timeout or a 5xx we retry, waiting 2, 4, then 8 s."""
    for attempt in range(1, 4):
        time.sleep(0.3)
        try:
            response = requests.get(url, headers=HEADERS, timeout=60)
            response.raise_for_status()  # crash loudly on 403/404 instead of parsing an error page
            return BeautifulSoup(response.text, "html.parser")
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == 3:
                raise
            print(f"  {type(e).__name__} on {url}, retry {attempt}/2")
            time.sleep(2**attempt)


# ---------------------------------------------------------------------------
# 1. The listing pages -> the list of release ids (heic2507, heic2506, ...)
# ---------------------------------------------------------------------------
def list_release_ids() -> list[str]:
    first = get_soup(f"{BASE}/news/")
    # The pagination links look like /news/page/25/ -> the biggest number is the last page.
    last_page = max(int(n) for n in re.findall(r"/news/page/(\d+)/", str(first)))

    ids = []
    for page in tqdm(range(1, last_page + 1), desc="listing pages"):
        soup = first if page == 1 else get_soup(f"{BASE}/news/page/{page}/")
        for a in soup.find_all("a", href=True):
            m = re.fullmatch(r"/news/(heic\d+[a-z]?)/", a["href"])
            if m and m.group(1) not in ids:  # each release is linked twice (image + title)
                ids.append(m.group(1))
    return ids


# ---------------------------------------------------------------------------
# 2. One release page -> title, date, type, full text, link to its main image
# ---------------------------------------------------------------------------
def parse_release(doc_id: str) -> dict:
    url = f"{BASE}/news/{doc_id}/"
    soup = get_soup(url)
    body = soup.find("div", class_="left-column")

    title = body.find("h1").get_text(strip=True)
    date = body.find("p", class_="date").get_text(strip=True)  # "18 April 2025"
    release_type = body.find("h3", class_="pr_typeid").get_text(strip=True).split("—")[-1].strip()

    # The text = every paragraph of the left column, until the "More information" section
    # (after it: credits, links and press contacts — useless for answering questions).
    paragraphs = []
    for p in body.find_all("p"):
        section = p.find_previous("h3").get_text(strip=True)
        if section in ("More information", "Links", "Contacts"):
            break
        text = p.get_text(" ", strip=True)
        if len(text) > 40:  # skip captions, dates, empty <p>
            paragraphs.append(text)

    # The main image of the release, e.g. /images/heic2507a/
    image_link = soup.find("a", href=re.compile(r"^/images/heic\d+[a-z]/$"))
    return {
        "doc_id": doc_id,
        "title": title,
        "date": time.strftime("%Y-%m-%d", time.strptime(date, "%d %B %Y")),
        "type": release_type,
        "url": url,
        "text": "\n\n".join(paragraphs),
        "image_url": BASE + image_link["href"] if image_link else None,
    }


# ---------------------------------------------------------------------------
# 3. The image page -> metadata of the object (name, distance, constellation, ...)
# ---------------------------------------------------------------------------
def read_table_value(soup: BeautifulSoup, label: str):
    """The image page has small tables: <th>Distance:</th><td>7000 light years</td>.
    Several values in one cell (e.g. 2 categories) are separated by <br> -> we join them with '|'."""
    header = soup.find("th", string=re.compile(rf"^\s*{label}"))
    if header is None:
        return None
    return header.find_next_sibling("td").get_text("|", strip=True).replace("|light years", " light years")


def parse_image(image_url: str) -> dict:
    soup = get_soup(image_url)
    distance = read_table_value(soup, "Distance:") or ""  # "7000 light years", "25 million light years"
    number = re.search(r"[\d.,]+", distance)
    distance_ly = None
    if number and "light year" in distance:
        distance_ly = float(number.group().replace(",", ""))
        if "million" in distance:
            distance_ly *= 1e6
        if "billion" in distance:
            distance_ly *= 1e9
    categories = read_table_value(soup, "Category:")
    names = read_table_value(soup, "Name:")  # "Messier 51|,|Whirlpool Galaxy"
    return {
        "object_name": ", ".join(n for n in names.split("|") if n != ",") if names else None,
        "distance_ly": distance_ly,
        "constellation": read_table_value(soup, "Constellation:"),
        "categories": categories.split("|") if categories else [],
        "ra": read_table_value(soup, r"Position \(RA\):"),
        "dec": read_table_value(soup, r"Position \(Dec\):"),
    }


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    done = {json.loads(line)["doc_id"] for line in OUT.open()} if OUT.exists() else set()

    ids = list_release_ids()
    print(f"{len(ids)} releases found, {len(done)} already scraped")

    def scrape_one(doc_id: str):
        try:
            doc = parse_release(doc_id)
            if doc["image_url"]:
                doc.update(parse_image(doc["image_url"]))
            return doc
        except Exception as e:  # one broken page must not stop 500 others
            print(f"skip {doc_id}: {type(e).__name__} {e}")
            return None

    todo = [doc_id for doc_id in ids if doc_id not in done]
    # The site answers in ~4 s per page: 4 downloads in parallel (still polite) instead of 1.
    with ThreadPoolExecutor(max_workers=4) as pool, OUT.open("a") as f:  # append mode: stop & resume
        for doc in tqdm(pool.map(scrape_one, todo), total=len(todo), desc="releases"):
            if doc:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
