#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BM25 index builder over chunks.jsonl produced by build_wiki_corpus.py.

- Reads: chunks.jsonl (one JSON per chunk)
- Tokenizes each chunk text
- Builds term statistics (df, tf) and doc statistics (length, avgdl)
- Saves index artifacts under an output directory

Artifacts written to --out (default: data/indexes/bm25):
- index.json            : { term: {"df": int, "postings": [[doc_id, tf], ...]} }
- docmeta.json          : list index by doc_id with per-chunk metadata
- stats.json            : {"N": int, "avgdl": float, "k1": float, "b": float}

Usage examples:
    python bm25_index.py --chunks data/runs/<ts>/chunks.jsonl --out data/indexes/bm25
    python bm25_index.py --chunks data/runs/<ts>/chunks.jsonl --out data/indexes/bm25 --no-stopwords
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_STOPWORDS = {
    'a','an','the','and','or','but','if','then','else','when','at','by','for','in','of','on','to','from','with','as',
    'is','am','are','was','were','be','been','being','it','its','this','that','these','those','he','she','they','we','you',
    'him','her','them','us','your','our','their','my','mine','yours','ours','theirs','i','me','do','does','did','doing',
    'have','has','had','having','not','no','nor','so','too','very','can','could','should','would','will','shall','may','might',
    'about','into','over','after','before','between','through','during','above','below','up','down','out','off','again','further',
}

def simple_tokenize(text: str, use_stopwords: bool = True) -> List[str]:
    # Lowercase
    text = text.lower()
    # Keep alphanumerics, split on non-alnum
    tokens = re.split(r"[^a-z0-9]+", text)
    tokens = [t for t in tokens if t]
    if use_stopwords:
        tokens = [t for t in tokens if t not in DEFAULT_STOPWORDS]
    return tokens


def load_chunks(chunks_path: Path) -> List[Dict]:
    recs: List[Dict] = []
    with chunks_path.open('r', encoding='utf-8') as f:
        for line in f:
            recs.append(json.loads(line))
    return recs


def build_index(chunks: List[Dict], use_stopwords: bool, k1: float = 1.2, b: float = 0.75):
    # Prepare data structures
    postings: Dict[str, Dict[str, object]] = {}
    docmeta: List[Dict] = []
    doc_lengths: List[int] = []

    for doc_id, rec in enumerate(chunks):
        text = rec.get('text', '')
        tokens = simple_tokenize(text, use_stopwords=use_stopwords)
        doc_lengths.append(len(tokens))

        # term frequencies within doc
        tf: Dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1

        # add postings
        for term, freq in tf.items():
            node = postings.get(term)
            if node is None:
                node = {"df": 0, "postings": []}
                postings[term] = node
            node["df"] += 1
            node["postings"].append([doc_id, freq])

        # Keep aligned metadata for retrieval
        docmeta.append({
            'chunk_id': rec['chunk_id'],
            'url': rec['url'],
            'title': rec['title'],
            'fixed': rec.get('fixed', False),
            'chunk_index': rec['chunk_index'],
            'total_chunks': rec['total_chunks'],
            'text': text,
        })

    N = len(docmeta)
    avgdl = sum(doc_lengths)/N if N else 0.0

    return postings, docmeta, {"N": N, "avgdl": avgdl, "k1": k1, "b": b, "use_stopwords": use_stopwords}


def save_artifacts(out_dir: Path, postings: Dict, docmeta: List[Dict], stats: Dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'index.json').open('w', encoding='utf-8') as f:
        json.dump(postings, f, ensure_ascii=False)
    with (out_dir / 'docmeta.json').open('w', encoding='utf-8') as f:
        json.dump(docmeta, f, ensure_ascii=False)
    with (out_dir / 'stats.json').open('w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description='Build BM25 index over chunks.jsonl')
    ap.add_argument('--chunks', required=True, help='Path to chunks.jsonl')
    ap.add_argument('--out', default='data/indexes/bm25', help='Output directory for BM25 index')
    ap.add_argument('--no-stopwords', action='store_true', help='Disable stopword removal')
    ap.add_argument('--k1', type=float, default=1.2)
    ap.add_argument('--b', type=float, default=0.75)
    args = ap.parse_args()

    chunks_path = Path(args.chunks)
    chunks = load_chunks(chunks_path)
    postings, docmeta, stats = build_index(chunks, use_stopwords=(not args.no_stopwords), k1=args.k1, b=args.b)
    save_artifacts(Path(args.out), postings, docmeta, stats)
    print(f"[DONE] BM25 index built for {stats['N']} documents -> {args.out}")

if __name__ == '__main__':
    main()
