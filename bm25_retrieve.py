#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BM25 retrieval over the index produced by bm25_index.py.

- Loads index.json, docmeta.json, stats.json
- Tokenizes the query
- Computes BM25 scores and returns top-K results

Usage:
    python bm25_retrieve.py --index data/indexes/bm25 --query "quantum annealing applications" --k 5
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List

DEFAULT_STOPWORDS = {
    'a','an','the','and','or','but','if','then','else','when','at','by','for','in','of','on','to','from','with','as',
    'is','am','are','was','were','be','been','being','it','its','this','that','these','those','he','she','they','we','you',
    'him','her','them','us','your','our','their','my','mine','yours','ours','theirs','i','me','do','does','did','doing',
    'have','has','had','having','not','no','nor','so','too','very','can','could','should','would','will','shall','may','might',
    'about','into','over','after','before','between','through','during','above','below','up','down','out','off','again','further',
}


def simple_tokenize(text: str, use_stopwords: bool = True) -> List[str]:
    text = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    tokens = [t for t in tokens if t]
    if use_stopwords:
        tokens = [t for t in tokens if t not in DEFAULT_STOPWORDS]
    return tokens


def load_index(index_dir: Path):
    postings = json.loads((index_dir / 'index.json').read_text(encoding='utf-8'))
    docmeta = json.loads((index_dir / 'docmeta.json').read_text(encoding='utf-8'))
    stats = json.loads((index_dir / 'stats.json').read_text(encoding='utf-8'))
    return postings, docmeta, stats


def bm25_scores(query_terms: List[str], postings: Dict, stats: Dict) -> Dict[int, float]:
    N = stats['N']
    avgdl = stats['avgdl']
    k1 = stats.get('k1', 1.2)
    b = stats.get('b', 0.75)

    # Precompute idf per term
    idf = {}
    for term in set(query_terms):
        node = postings.get(term)
        if node is None:
            continue
        df = node['df']
        # BM25 idf variant
        idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    scores: Dict[int, float] = {}
    # we need doc lengths; derive from docmeta text lengths (tokens) to avoid a separate file
    # use the same tokenizer setting as during indexing (assume stopwords on by default)
    doc_lengths = None

    # Build a transient doc length cache on-demand (first call)
    def get_doc_length(doc_id: int) -> int:
        nonlocal doc_lengths
        if doc_lengths is None:
            # Lazy init: compute once
            doc_lengths = [len(simple_tokenize(m['text'], use_stopwords=True)) for m in docmeta]
        return doc_lengths[doc_id]

    for term, idf_t in idf.items():
        node = postings[term]
        plist = node['postings']
        for doc_id, tf in plist:
            dl = get_doc_length(doc_id)
            denom = tf + k1 * (1 - b + b * (dl / (avgdl + 1e-12)))
            score_add = idf_t * (tf * (k1 + 1)) / (denom + 1e-12)
            scores[doc_id] = scores.get(doc_id, 0.0) + score_add

    return scores


def main():
    ap = argparse.ArgumentParser(description='BM25 retrieval over chunks')
    ap.add_argument('--index', default='data/indexes/bm25', help='BM25 index directory')
    ap.add_argument('--query', required=True)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--no-stopwords', action='store_true', help='Disable stopword removal for the query')
    args = ap.parse_args()

    index_dir = Path(args.index)
    global docmeta
    postings, docmeta, stats = load_index(index_dir)

    qterms = simple_tokenize(args.query, use_stopwords=(not args.no_stopwords))
    if not qterms:
        print('[WARN] Empty query after tokenization. Nothing to retrieve.')
        return

    scores = bm25_scores(qterms, postings, stats)
    if not scores:
        print('[INFO] No matches found.')
        return

    # Rank and print top-K
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:args.k]
    for rank, (doc_id, s) in enumerate(top, 1):
        m = docmeta[doc_id]
        snippet = m['text'][:500] + ('...' if len(m['text']) > 500 else '')
        print(f"\n[{rank}] score={s:.4f}  title={m['title']}  url={m['url']}")
        print(f"chunk {m['chunk_index']}/{m['total_chunks']}: {snippet}")

if __name__ == '__main__':
    main()
