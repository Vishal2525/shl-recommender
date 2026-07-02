"""
Scrapes the SHL Product Catalog (Individual Test Solutions only) and writes
data/catalog.json.

Usage:
    pip install requests beautifulsoup4 tenacity
    python scraper/scrape_shl.py

Notes / design choices:
- The catalog listing page is paginated with `?start=N&type=1` where N steps
  by 12 and `type=1` restricts results to "Individual Test Solutions" (type=2
  is "Pre-packaged Job Solutions", which is explicitly out of scope per the
  assignment).
- We first hit start=0 to discover the total page count from the pagination
  control, then fetch every page.
- For each listing row we get: name, url, remote_testing (bool), adaptive_irt
  (bool), and test_type (list of single-letter codes: A/B/C/D/E/K/P/S).
- We optionally visit each individual product page to pull its description
  paragraph and job-level tags for richer retrieval. This roughly doubles
  request count (~372 + 372) so it's behind --with-descriptions and is
  rate-limited and retried; safe to skip for a first working pass.
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

BASE = "https://www.shl.com/products/product-catalog/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SHLCatalogResearchBot/1.0; "
                  "+educational-assignment)"
}
PAGE_SIZE = 12
TEST_TYPE_CODES = set("ABCDEKPS")


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=20))
def fetch(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return resp.text


def discover_last_start(html: str) -> int:
    """Find the highest `start=` value in the pagination links for type=1."""
    soup = BeautifulSoup(html, "html.parser")
    max_start = 0
    for a in soup.find_all("a", href=True):
        m = re.search(r"start=(\d+).*type=1", a["href"])
        if m:
            max_start = max(max_start, int(m.group(1)))
    return max_start


def parse_listing_page(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    # The Individual Test Solutions table is the one whose header row contains
    # that exact text; page structure sometimes shows two tables (job
    # solutions + individual tests) so we anchor on the header.
    for table in soup.find_all("table"):
        header_text = table.get_text(" ", strip=True)
        if "Individual Test Solutions" not in header_text:
            continue
        for tr in table.find_all("tr"):
            link = tr.find("a", href=True)
            if not link or "/view/" not in link["href"]:
                continue
            name = link.get_text(strip=True)
            url = link["href"]
            if url.startswith("/"):
                url = "https://www.shl.com" + url
            cells = tr.find_all("td")
            remote_testing = False
            adaptive_irt = False
            test_type: list[str] = []
            if len(cells) >= 4:
                remote_testing = bool(cells[1].find(class_=re.compile("yes|check", re.I)))
                adaptive_irt = bool(cells[2].find(class_=re.compile("yes|check", re.I)))
                letters = cells[3].get_text(" ", strip=True)
                test_type = [c for c in letters.replace(" ", "") if c in TEST_TYPE_CODES]
            rows.append({
                "name": name,
                "url": url,
                "remote_testing": remote_testing,
                "adaptive_irt": adaptive_irt,
                "test_type": test_type,
                "description": "",
            })
    return rows


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
def fetch_description(url: str) -> str:
    html = fetch(url)
    soup = BeautifulSoup(html, "html.parser")
    # The product detail page renders the description as the first
    # substantial paragraph after the H1. We take a heuristic approach:
    # grab the longest <p> on the page that isn't boilerplate nav/footer text.
    candidates = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    candidates = [c for c in candidates if len(c) > 40 and "cookies" not in c.lower()]
    return max(candidates, key=len) if candidates else ""


def scrape(with_descriptions: bool = False, delay: float = 0.5) -> list[dict]:
    first_url = f"{BASE}?start=0&type=1"
    first_html = fetch(first_url)
    last_start = discover_last_start(first_html)

    all_rows = parse_listing_page(first_html)
    print(f"page start=0: {len(all_rows)} rows")

    start = PAGE_SIZE
    while start <= last_start:
        url = f"{BASE}?start={start}&type=1"
        html = fetch(url)
        rows = parse_listing_page(html)
        print(f"page start={start}: {len(rows)} rows")
        all_rows.extend(rows)
        start += PAGE_SIZE
        time.sleep(delay)

    # de-duplicate by url (catalog occasionally lists the same test twice)
    seen = {}
    for r in all_rows:
        seen[r["url"]] = r
    all_rows = list(seen.values())

    if with_descriptions:
        for i, row in enumerate(all_rows):
            try:
                row["description"] = fetch_description(row["url"])
            except Exception as e:  # noqa: BLE001
                print(f"  ! failed description for {row['name']}: {e}")
            if i % 20 == 0:
                print(f"  described {i}/{len(all_rows)}")
            time.sleep(delay)

    return all_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-descriptions", action="store_true",
                         help="Also fetch each product detail page for a description (slower).")
    parser.add_argument("--out", default="data/catalog.json")
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    rows = scrape(with_descriptions=args.with_descriptions, delay=args.delay)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\nWrote {len(rows)} assessments to {out_path}")


if __name__ == "__main__":
    main()
