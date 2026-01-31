#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation Metrics – Recall@K & nDCG@K at URL level (with robust URL-level RRF)

Why this file?
- Avoids chunk-level dependencies (e.g., 'chunk_index') by performing URL-level fusion.
- Works with FAISS, Chroma, BM25, and RRF (FAISS+BM25).

Metrics:
- Recall@K (URL): |R ∩ L| / |R|
- nDCG@K (URL): DCG@K / IDCG@K with binary relevance
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import rrf_retrieve as RRF


# ---------------- Utilities ----------------

def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> List[Dict]:
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _dedup_urls(hits: List[Dict]) -> List[str]:
    """Convert a list of dicts containing 'url' into a deduped URL list (preserving order)."""
    seen = set()
    urls = []
    for h in hits:
        u = h.get('url')
        if not u or u in seen:
            continue
        seen.add(u)
        urls.append(u)
    return urls


# ------------- Retrieval wrappers (URL lists) -------------

def _dense_faiss_urls(query: str, faiss_dir: Path, dense_model: str, k: int) -> List[str]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])
    import faiss, json as _json
    index = faiss.read_index(str(faiss_dir / 'index.faiss'))
    meta = _json.loads((faiss_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, int(k))
    hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        m = meta[idx]
        hits.append({'url': m['url']})
    return _dedup_urls(hits)


def _dense_chroma_urls(query: str, chroma_dir: Path, dense_model: str, k: int) -> List[str]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
    coll = client.get_collection('wikipedia_chunks')
    out = coll.query(query_embeddings=[qvec[0].tolist()], n_results=int(k), include=['metadatas'])
    hits = [{'url': m.get('url')} for m in out['metadatas'][0]]
    return _dedup_urls(hits)


def _sparse_bm25_urls(query: str, bm25_dir: Path, k: int) -> List[str]:
    res = RRF.bm25_topk(bm25_dir, query, k, use_stopwords=True)
    hits = [{'url': r.get('url')} for r in res]
    return _dedup_urls(hits)


def _rrf_urls(query: str, faiss_dir: Path, bm25_dir: Path, dense_model: str, k: int) -> List[str]:
    """
    URL-level RRF fusion that only needs URL ranks (robust to missing chunk fields).
    1) Get top-k URL lists from dense FAISS and sparse BM25.
    2) Compute RRF scores at URL level: score(url)=sum(1/(k_rrf+rank_i)).
    3) Return fused URL list (top-k by score).
    """
    dense_urls = _dense_faiss_urls(query, faiss_dir, dense_model, k)
    sparse_urls = _sparse_bm25_urls(query, bm25_dir, k)
    k_rrf = 60
    scores: Dict[str, float] = {}

    def add_list(urls: List[str]):
        for r, u in enumerate(urls, start=1):
            scores[u] = scores.get(u, 0.0) + 1.0 / (k_rrf + r)

    add_list(dense_urls)
    add_list(sparse_urls)

    fused_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return [u for u, _ in fused_sorted]


# ---------------- Metrics ----------------

def recall_at_k(correct: List[str], retrieved: List[str]) -> float:
    if not correct:
        return 0.0
    R = set(correct)
    L = set(retrieved)
    return float(len(R & L)) / float(len(R))


def ndcg_at_k(correct: List[str], retrieved: List[str], k: int) -> float:
    if not correct:
        return 0.0
    R = set(correct)
    gains = []
    for i, u in enumerate(retrieved[:k], start=1):
        rel = 1.0 if u in R else 0.0
        gains.append(rel / math.log2(i + 1))
    dcg = sum(gains)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(R)) + 1))
    return (dcg / ideal) if ideal > 0 else 0.0


# ---------------- Evaluation loop ----------------

def main():
    ap = argparse.ArgumentParser(description='Evaluate Recall@K and nDCG@K at URL level')
    ap.add_argument('--qa', required=True, help='Path to qa_pairs.jsonl')
    ap.add_argument('--mode', choices=['dense-faiss','dense-chroma','sparse-bm25','rrf'], required=True)
    ap.add_argument('--k', type=int, default=50)
    ap.add_argument('--out', required=True, help='Output directory for evaluation artifacts')
    ap.add_argument('--faiss-index', default=None)
    ap.add_argument('--chroma-dir', default=None)
    ap.add_argument('--bm25-index', default=None)
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    args = ap.parse_args()

    qa_path = Path(args.qa)
    out_dir = Path(args.out)
    _ensure_dir(out_dir)

    qas = _read_jsonl(qa_path)

    rows = []
    recalls = []
    ndcgs = []

    for rec in qas:
        qid = rec.get('id')
        question = rec.get('question')
        correct_urls = rec.get('urls', [])

        if args.mode == 'dense-faiss':
            urls = _dense_faiss_urls(question, Path(args.faiss_index), args.dense_model, args.k)
        elif args.mode == 'dense-chroma':
            urls = _dense_chroma_urls(question, Path(args.chroma_dir), args.dense_model, args.k)
        elif args.mode == 'sparse-bm25':
            urls = _sparse_bm25_urls(question, Path(args.bm25_index), args.k)
        else:  # rrf
            urls = _rrf_urls(question, Path(args.faiss_index), Path(args.bm25_index), args.dense_model, args.k)

        r = recall_at_k(correct_urls, urls[:args.k])
        nd = ndcg_at_k(correct_urls, urls[:args.k], args.k)
        recalls.append(r)
        ndcgs.append(nd)
        rows.append({
            'id': qid,
            'question': question,
            f'recall@{args.k}': r,
            f'ndcg@{args.k}': nd,
            'retrieved_urls': urls,
            'correct_urls': correct_urls,
        })

    # per-question
    (out_dir / 'per_question.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows),
        encoding='utf-8'
    )

    # summary
    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric','value'])
        w.writerow([f'recall@{args.k}', f"{float(np.mean(recalls)):.6f}"])
        w.writerow([f'ndcg@{args.k}', f"{float(np.mean(ndcgs)):.6f}"])

    print(f"[DONE] Mode={args.mode} K={args.k} "
          f"recall@K={float(np.mean(recalls)):.6f} ndcg@K={float(np.mean(ndcgs)):.6f} -> {out_dir}")


if __name__ == '__main__':
    main()