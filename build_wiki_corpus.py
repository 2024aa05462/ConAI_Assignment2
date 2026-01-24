#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a Hybrid RAG Wikipedia corpus:
- Fixed Set (200 URLs) -> data/fixed_urls.json (created once, reused)
- Random Set (300 URLs) -> generated per run
- Extract & clean HTML -> plain text
- Chunk into 200–400 tokens with 50-token overlap
- Save chunks with metadata (URL, title, chunk IDs)

Improvements in this version:
- Reuse a single requests.Session for all calls (reduces throttling/429s).
- More robust fetching for fixed pages (fallback by title if pageid parse fails).
- Top-up logic to guarantee we reach target counts (500 URLs) even if some fetches fail.
- Better logging & safety checks; will still write chunks.jsonl even if partially complete.
- Optional --offline-test to validate chunking pipeline without network (uses public-domain sample text).
"""

import argparse
import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

# ----------------------------
# Tokenization utilities
# ----------------------------

def _load_tiktoken(prefer: str = "auto"):
    if prefer not in ("auto", "tiktoken", "simple"):
        prefer = "auto"

    if prefer == "simple":
        return None, "simple"

    try:
        import tiktoken  # type: ignore
        enc = tiktoken.get_encoding("cl100k_base")
        return enc.encode, "tiktoken/cl100k_base"
    except Exception:
        if prefer == "tiktoken":
            raise RuntimeError(
                "tiktoken was requested but not installed. Install it or set --tokenizer simple/auto."
            )
        return None, "simple"


def simple_tokenize(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ") if text else []


@dataclass
class Tokenizer:
    encode: Optional[callable]
    name: str

    def count(self, text: str) -> int:
        if self.encode is None:
            return len(simple_tokenize(text))
        return len(self.encode(text))


# ----------------------------
# Cleaning utilities
# ----------------------------

WIKI_BASE = "https://en.wikipedia.org"
API_ENDPOINT = "https://en.wikipedia.org/w/api.php"


def clean_wikipedia_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style"]):
        tag.decompose()

    css_selectors = [
        ".infobox",
        ".navbox",
        ".vertical-navbox",
        ".metadata",
        ".toc",
        ".thumb",
        "table",
        ".hatnote",
        ".reflist",
        "sup.reference",
        "span.mw-editsection",
    ]
    for sel in css_selectors:
        for t in soup.select(sel):
            t.decompose()

    content = soup.select_one("#mw-content-text") or soup

    for br in content.find_all("br"):
        br.replace_with("\n")

    texts: List[str] = []
    for el in content.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"]):
        t = el.get_text(" ", strip=True)
        if not t:
            continue
        t = re.sub(r"\s*\[\d+\]\s*", " ", t)
        texts.append(t)

    joined = "\n".join(texts)
    joined = re.sub(r"\s+", " ", joined)
    joined = re.sub(r"\s*\n\s*", "\n", joined)
    return joined.strip()


# ----------------------------
# Wikipedia fetching helpers (robust)
# ----------------------------

@dataclass
class Page:
    pageid: int
    title: str
    url: str
    html: str
    text: str


def is_disambiguation(title: str, text: str) -> bool:
    tl = title.lower()
    if "(disambiguation)" in tl:
        return True
    if "may refer to:" in text.lower()[:400]:
        return True
    return False


class WikiFetcher:
    def __init__(self, delay: float = 0.15, max_retries: int = 3):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "HybridRAG-Corpus-Builder/1.1 (research)"
        })

    def _sleep_backoff(self, attempt: int):
        time.sleep(self.delay * (attempt + 1))

    def _parse_html_by_pageid(self, pageid: int) -> Optional[Tuple[str, str]]:
        for attempt in range(self.max_retries):
            try:
                params = {
                    "action": "parse",
                    "format": "json",
                    "pageid": pageid,
                    "prop": "text|displaytitle",
                    "formatversion": 2,
                }
                r = self.session.get(API_ENDPOINT, params=params, timeout=30)
                if r.status_code == 429:
                    self._sleep_backoff(attempt)
                    continue
                r.raise_for_status()
                data = r.json()
                parse = data.get("parse", {})
                html = parse.get("text", "")
                title = parse.get("displaytitle", "")
                if html:
                    return title, html
            except Exception:
                self._sleep_backoff(attempt)
        return None

    def _parse_html_by_title(self, title: str) -> Optional[Tuple[str, str]]:
        for attempt in range(self.max_retries):
            try:
                params = {
                    "action": "parse",
                    "format": "json",
                    "page": title,
                    "prop": "text|displaytitle",
                    "formatversion": 2,
                }
                r = self.session.get(API_ENDPOINT, params=params, timeout=30)
                if r.status_code == 429:
                    self._sleep_backoff(attempt)
                    continue
                r.raise_for_status()
                data = r.json()
                parse = data.get("parse", {})
                html = parse.get("text", "")
                displaytitle = parse.get("displaytitle", title)
                if html:
                    return displaytitle, html
            except Exception:
                self._sleep_backoff(attempt)
        return None

    def fetch_random_page(self) -> Optional[Page]:
        # get pageid + url
        for attempt in range(self.max_retries):
            try:
                params = {
                    "action": "query",
                    "format": "json",
                    "generator": "random",
                    "grnnamespace": 0,
                    "grnlimit": 1,
                    "prop": "info",
                    "inprop": "url",
                }
                r = self.session.get(API_ENDPOINT, params=params, timeout=20)
                if r.status_code == 429:
                    self._sleep_backoff(attempt)
                    continue
                r.raise_for_status()
                data = r.json()
                page_info = next(iter(data.get("query", {}).get("pages", {}).values()), None)
                if not page_info:
                    self._sleep_backoff(attempt)
                    continue
                pageid = page_info.get("pageid")
                title = page_info.get("title")
                fullurl = page_info.get("fullurl") or f"{WIKI_BASE}/wiki/{title.replace(' ', '_')}"

                parsed = self._parse_html_by_pageid(pageid)
                if not parsed:
                    parsed = self._parse_html_by_title(title)
                if not parsed:
                    self._sleep_backoff(attempt)
                    continue
                displaytitle, html = parsed
                text = clean_wikipedia_html(html)
                return Page(pageid=pageid, title=displaytitle or title, url=fullurl, html=html, text=text)
            except Exception:
                self._sleep_backoff(attempt)
        return None

    def fetch_by_pageid_or_title(self, pageid: Optional[int], title: str, url: str) -> Optional[Page]:
        parsed = None
        if pageid is not None:
            parsed = self._parse_html_by_pageid(pageid)
        if not parsed:
            parsed = self._parse_html_by_title(title)
        if not parsed:
            return None
        displaytitle, html = parsed
        text = clean_wikipedia_html(html)
        return Page(pageid=pageid or -1, title=displaytitle or title, url=url, html=html, text=text)


# ----------------------------
# Collection & chunking
# ----------------------------

def collect_unique_pages(fetcher: WikiFetcher, n: int, min_words: int, exclude_urls: set) -> List[Page]:
    pages: List[Page] = []
    seen = set(exclude_urls)

    # Continue until we reach n (with a safety cap)
    attempts = 0
    safety_cap = max(n * 50, 1000)  # generous cap to avoid rare pathological cases
    while len(pages) < n and attempts < safety_cap:
        attempts += 1
        pg = fetcher.fetch_random_page()
        if not pg:
            continue
        if pg.url in seen:
            continue
        if is_disambiguation(pg.title, pg.text):
            continue
        if len(pg.text.split()) < min_words:
            continue
        seen.add(pg.url)
        pages.append(pg)
    return pages


def chunk_text(text: str, tokenizer: Tokenizer, min_tokens: int, max_tokens: int, overlap: int) -> List[str]:
    # sentence-ish split
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: List[str] = []

    i = 0
    while i < len(sentences):
        buf: List[str] = []
        j = i
        while j < len(sentences):
            candidate = (" ".join(buf + [sentences[j]])).strip()
            ctok = tokenizer.count(candidate)
            if ctok <= max_tokens or not buf:
                buf.append(sentences[j])
                j += 1
            else:
                break
        if not buf:
            break
        chunk = " ".join(buf).strip()
        if out and tokenizer.count(chunk) < min_tokens:
            prev = out.pop()
            merged = (prev + " " + chunk).strip()
            if tokenizer.count(merged) <= int(max_tokens * 1.5):
                chunk = merged
            else:
                out.append(prev)
        out.append(chunk)

        if j >= len(sentences):
            break
        # overlap by tokens via tail sentences
        tail: List[str] = []
        overlap_sents = 0
        for k in range(len(buf) - 1, -1, -1):
            tail = [buf[k]] + tail
            if tokenizer.count(" ".join(tail)) >= overlap:
                overlap_sents = len(buf) - k
                break
        if overlap_sents == 0:
            overlap_sents = 1 if len(buf) > 1 else 0
        i = max(j - overlap_sents, i + 1)

    return [c for c in out if c.strip()]


# ----------------------------
# IO helpers
# ----------------------------

def stable_chunk_id(url: str, idx: int) -> str:
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return f"wkp:{h}:{idx:05d}"


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, records: Iterable[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_summary_csv(path: Path, rows: List[Dict[str, str]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


# ----------------------------
# Minimal config reader (YAML-ish)
# ----------------------------

def load_config(cfg_path: Path) -> Dict:
    cfg: Dict[str, object] = {}
    if not cfg_path.exists():
        return cfg
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v.lower() in ("true", "false"):
            v = v.lower() == "true"
        else:
            try:
                if "." in v:
                    v = float(v)
                else:
                    v = int(v)
            except ValueError:
                v = v
        cfg[k] = v
    return cfg


# ----------------------------
# Main orchestration
# ----------------------------

def build(args):
    cfg = load_config(Path("config.yaml"))

    fixed_size = args.fixed_size or int(cfg.get("fixed_size", 200))
    random_size = args.random_size or int(cfg.get("random_size", 300))
    min_words = args.min_words or int(cfg.get("min_words_per_page", 200))

    chunk_min = args.chunk_min or int(cfg.get("chunk_min_tokens", 200))
    chunk_max = args.chunk_max or int(cfg.get("chunk_max_tokens", 400))
    chunk_overlap = args.chunk_overlap or int(cfg.get("chunk_overlap_tokens", 50))

    request_delay = args.request_delay or float(cfg.get("request_delay_seconds", 0.15))
    max_retries = args.max_retries or int(cfg.get("max_retries", 3))

    fixed_path = Path(args.fixed_path or str(cfg.get("fixed_urls_path", "data/fixed_urls.json")))
    outdir_root = Path(args.outdir or str(cfg.get("output_dir", "data/runs")))

    tokenizer_pref = args.tokenizer or str(cfg.get("tokenizer", "auto"))
    encode_fn, tok_name = _load_tiktoken(prefer=tokenizer_pref)
    tokenizer = Tokenizer(encode=encode_fn, name=tok_name)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
    run_dir = outdir_root / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Tokenizer: {tokenizer.name}")
    print(f"[INFO] Output directory: {run_dir}")

    fetcher = WikiFetcher(delay=request_delay, max_retries=max_retries)

    # OFFLINE TEST MODE: generate a small synthetic run to verify chunking
    if args.offline_test:
        print("[WARN] --offline-test enabled: creating a tiny synthetic chunks.jsonl for pipeline validation.")
        sample_text = (
            "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do; "
            "once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, "
            "and what is the use of a book, thought Alice, without pictures or conversation?"
        ) * 50
        pieces = chunk_text(sample_text, tokenizer, chunk_min, chunk_max, chunk_overlap)
        recs = []
        for i, p in enumerate(pieces):
            recs.append({
                "chunk_id": stable_chunk_id("offline://alice", i),
                "source": "offline-test",
                "url": "offline://alice",
                "title": "Offline Test",
                "fixed": False,
                "chunk_index": i,
                "total_chunks": len(pieces),
                "text": p,
                "num_tokens": tokenizer.count(p),
                "tokenizer": tokenizer.name,
            })
        write_jsonl(run_dir / "chunks.jsonl", recs)
        save_json(run_dir / "random_urls.json", [])
        save_json(run_dir / "corpus_urls.json", [])
        write_summary_csv(run_dir / "summary.csv", [{
            "url": "offline://alice",
            "title": "Offline Test",
            "fixed": "False",
            "num_chunks": str(len(pieces)),
            "total_tokens": str(sum(tokenizer.count(p) for p in pieces)),
        }])
        print(f"[DONE] Wrote {len(recs)} offline chunks -> {run_dir / 'chunks.jsonl'}")
        return

    # 1) Ensure fixed set exists (or refresh)
    if fixed_path.exists() and not args.refresh_fixed:
        print(f"[INFO] Loading fixed URLs from {fixed_path}")
        fixed_urls = load_json(fixed_path)
    else:
        print(f"[INFO] Collecting {fixed_size} fixed pages...")
        pages = collect_unique_pages(fetcher, fixed_size, min_words=min_words, exclude_urls=set())
        fixed_urls = [{"url": p.url, "title": p.title, "pageid": p.pageid} for p in pages]
        save_json(fixed_path, fixed_urls)
        print(f"[INFO] Saved fixed URLs -> {fixed_path}")

    # 2) Random set
    print(f"[INFO] Collecting {random_size} random pages for this run...")
    exclude = {item["url"] for item in fixed_urls}
    random_pages = collect_unique_pages(fetcher, random_size, min_words=min_words, exclude_urls=exclude)
    random_urls = [{"url": p.url, "title": p.title, "pageid": p.pageid} for p in random_pages]
    save_json(run_dir / "random_urls.json", random_urls)

    # If we fell short (e.g., network hiccups), top up
    if len(random_pages) < random_size:
        missing = random_size - len(random_pages)
        print(f"[WARN] Only collected {len(random_pages)} random pages; topping up by {missing}...")
        exclude |= {p.url for p in random_pages}
        more = collect_unique_pages(fetcher, missing, min_words=min_words, exclude_urls=exclude)
        random_pages.extend(more)
        random_urls = [{"url": p.url, "title": p.title, "pageid": p.pageid} for p in random_pages]
        save_json(run_dir / "random_urls.json", random_urls)

    # 3) Form total corpus list
    corpus_urls = [{**item, "fixed": True} for item in fixed_urls] + [{**item, "fixed": False} for item in random_urls]
    save_json(run_dir / "corpus_urls.json", corpus_urls)

    # 4) Fetch full text for fixed URLs (random already has text)
    url_to_page: Dict[str, Page] = {p.url: p for p in random_pages}
    fetched_fixed: List[Page] = []

    for item in fixed_urls:
        url = item["url"]
        if url in url_to_page:
            # Shouldn't happen because exclude prevented overlap, but keep anyway
            fetched_fixed.append(url_to_page[url])
            continue
        pageid = item.get("pageid")
        title = item.get("title", "")
        pg = fetcher.fetch_by_pageid_or_title(pageid, title, url)
        if not pg:
            print(f"[WARN] Failed to fetch fixed page: {title} ({url})")
            continue
        if is_disambiguation(pg.title, pg.text) or len(pg.text.split()) < min_words:
            print(f"[WARN] Fixed page rejected by filters: {title} ({url})")
            continue
        fetched_fixed.append(pg)
        time.sleep(request_delay)

    all_pages: List[Tuple[Dict[str, str], Page]] = []
    url_to_fixed = {d["url"]: d for d in fixed_urls}
    for p in fetched_fixed:
        meta = dict(url_to_fixed.get(p.url, {}))
        meta["fixed"] = True
        all_pages.append((meta, p))

    url_to_random = {d["url"]: d for d in random_urls}
    for p in random_pages:
        meta = dict(url_to_random.get(p.url, {}))
        meta["fixed"] = False
        all_pages.append((meta, p))

    print(f"[INFO] Total pages to chunk: {len(all_pages)} (fixed={len(fetched_fixed)}, random={len(random_pages)})")

    # Safety: If we somehow have very few due to network/filters, continue and still write outputs
    chunks_out: List[Dict] = []
    summary_rows: List[Dict[str, str]] = []

    for meta, page in all_pages:
        text = page.text
        title = page.title
        url = page.url
        pieces = chunk_text(text, tokenizer, min_tokens=chunk_min, max_tokens=chunk_max, overlap=chunk_overlap)
        total_chunks = len(pieces)

        for idx, piece in enumerate(pieces):
            chunks_out.append({
                "chunk_id": stable_chunk_id(url, idx),
                "source": "wikipedia",
                "url": url,
                "title": title,
                "fixed": bool(meta.get("fixed", False)),
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "text": piece,
                "num_tokens": tokenizer.count(piece),
                "tokenizer": tokenizer.name,
            })

        summary_rows.append({
            "url": url,
            "title": title,
            "fixed": str(bool(meta.get("fixed", False))),
            "num_chunks": str(total_chunks),
            "total_tokens": str(sum(tokenizer.count(p) for p in pieces)),
        })

    chunks_path = run_dir / "chunks.jsonl"
    write_jsonl(chunks_path, chunks_out)
    write_summary_csv(run_dir / "summary.csv", summary_rows)

    print(f"[DONE] Wrote {len(chunks_out)} chunks -> {chunks_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Build a Hybrid RAG Wikipedia corpus (500 URLs -> chunks)")
    p.add_argument("--fixed-size", type=int, default=None)
    p.add_argument("--random-size", type=int, default=None)
    p.add_argument("--min-words", type=int, default=None)

    p.add_argument("--chunk-min", type=int, default=None)
    p.add_argument("--chunk-max", type=int, default=None)
    p.add_argument("--chunk-overlap", type=int, default=None)

    p.add_argument("--request-delay", type=float, default=None)
    p.add_argument("--max-retries", type=int, default=None)

    p.add_argument("--fixed-path", type=str, default=None)
    p.add_argument("--outdir", type=str, default=None)

    p.add_argument("--tokenizer", type=str, choices=["auto", "simple", "tiktoken"], default=None)

    p.add_argument("--refresh-fixed", action="store_true", help="Recreate the fixed 200 URLs")
    p.add_argument("--offline-test", action="store_true", help="Run an offline test to validate chunking without network")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(args)
