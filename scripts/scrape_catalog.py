"""
Scrape SHL Individual Test Solutions catalog -> data/catalog.json.

The catalog page IS server-rendered (HTML available without JS), at:
  https://www.shl.com/products/product-catalog/?start=N&type=1
Pagination: start = 0, 12, 24, ..., 372 (32 pages, ~384 items total).

Each row in the table:
  | <a href="/products/product-catalog/view/<slug>/">Name</a> | Remote? | Adaptive? | Type letters |

Test type letters can be combined (e.g. "A S"). We capture all of them.

Run:
    python scripts/scrape_catalog.py
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("scraper")

BASE = "https://www.shl.com"
LISTING_PATH = "/products/product-catalog/"
PAGE_STEP = 12
MAX_START = 400  # safe upper bound; loop stops earlier when a page returns 0 new items

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"


def fetch(url: str, retries: int = 3) -> str:
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:
            log.warning("Fetch failed (%d/%d) %s: %s", i + 1, retries, url, e)
            time.sleep(2 ** i)
    raise RuntimeError(f"Could not fetch {url}")


def parse_listing(html: str) -> List[Dict]:
    """
    Catalog table layout (4 columns):
      [Name link] | [Remote tick] | [Adaptive tick] | [Type letters like "A S" or "K"]
    """
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict] = []

    table = soup.find("table")
    if table is None:
        log.warning("No <table> found in listing page")
        return rows

    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) < 4:
            continue
        a = cells[0].find("a", href=True)
        if not a:
            continue  # header row
        name = a.get_text(strip=True)
        href = urljoin(BASE, a["href"])
        if "/view/" not in href:
            continue

        # Remote / Adaptive: empty cell = false, any content (icon/span/text) = true
        remote = bool(cells[1].find(["span", "img", "i"]) or cells[1].get_text(strip=True))
        adaptive = bool(cells[2].find(["span", "img", "i"]) or cells[2].get_text(strip=True))

        # Type letters: K/P/A/B/C/D/E/S
        type_text = cells[3].get_text(" ", strip=True)
        type_codes = re.findall(r"\b([KPABCDES])\b", type_text)

        rows.append({
            "name": name,
            "url": href,
            "test_type": type_codes[0] if type_codes else "",
            "test_types_all": type_codes,
            "remote_testing": remote,
            "adaptive": adaptive,
        })
    return rows


def parse_detail(html: str) -> Dict:
    """Extract description, job_levels, languages, duration_minutes from a product page."""
    soup = BeautifulSoup(html, "html.parser")
    out: Dict = {
        "description": "",
        "job_levels": [],
        "languages": [],
        "duration_minutes": None,
    }

    main = soup.find("main") or soup.find("div", class_=re.compile("page|content")) or soup
    p = main.find("p")
    if p:
        out["description"] = re.sub(r"\s+", " ", p.get_text(" ", strip=True))[:2000]

    # Labeled sections via headings or <strong> labels
    for h in main.find_all(["h2", "h3", "h4", "strong"]):
        label = h.get_text(" ", strip=True).lower().rstrip(":")
        nxt = h.find_next(["p", "span", "div"])
        if not nxt:
            continue
        val = re.sub(r"\s+", " ", nxt.get_text(" ", strip=True))
        if "job level" in label and not out["job_levels"]:
            out["job_levels"] = [s.strip() for s in re.split(r"[,/;]", val) if s.strip()]
        elif "language" in label and not out["languages"]:
            out["languages"] = [s.strip() for s in re.split(r"[,/;]", val) if s.strip()]
        elif ("assessment length" in label or "duration" in label) and not out["duration_minutes"]:
            m = re.search(r"(\d+)\s*minute", val, re.I)
            if m:
                out["duration_minutes"] = int(m.group(1))

    # Fallback whole-text scan for duration if heading-based parse missed it.
    if out["duration_minutes"] is None:
        text = soup.get_text(" ", strip=True)
        m = re.search(r"Assessment length[^0-9]*(\d+)\s*minute", text, re.I)
        if m:
            out["duration_minutes"] = int(m.group(1))
    return out


def crawl_listings(max_start: int = MAX_START) -> List[Dict]:
    seen: set = set()
    items: List[Dict] = []
    for start in range(0, max_start + 1, PAGE_STEP):
        url = f"{BASE}{LISTING_PATH}?start={start}&type=1"
        log.info("Listing start=%d -> %s", start, url)
        try:
            html = fetch(url)
        except Exception as e:
            log.error("Listing fetch failed at start=%d: %s", start, e)
            continue
        rows = parse_listing(html)
        new = 0
        for row in rows:
            if row["url"] in seen:
                continue
            seen.add(row["url"])
            items.append(row)
            new += 1
        log.info("  +%d new (total %d)", new, len(items))
        if new == 0:
            log.info("No new items at start=%d, stopping pagination.", start)
            break
        time.sleep(0.8)
    return items


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # PASS 1: listings only — fast, ~30 seconds total. Saves immediately.
    log.info("=== Pass 1: listing pages ===")
    items = crawl_listings()
    if not items:
        log.error("Listing scrape returned 0 items. Check network / site structure.")
        sys.exit(1)
    OUT_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Wrote %d items (listings only) to %s", len(items), OUT_PATH)

    # PASS 2: detail-page hydration — slower, ~5 min for ~400 items at 0.5 s each.
    # We save every 25 items so a crash never loses meaningful progress.
    log.info("=== Pass 2: hydrating detail pages ===")
    log.info("Tip: you can Ctrl+C anytime — partial hydration is saved every 25 items.")
    for i, item in enumerate(items):
        try:
            html = fetch(item["url"])
            item.update(parse_detail(html))
        except Exception as e:
            log.warning("Detail fetch failed for %s: %s", item["name"], e)
        time.sleep(0.5)
        if (i + 1) % 25 == 0:
            log.info("  %d/%d hydrated, saving partial...", i + 1, len(items))
            OUT_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    OUT_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Done. Wrote %d items to %s", len(items), OUT_PATH)


if __name__ == "__main__":
    main()
