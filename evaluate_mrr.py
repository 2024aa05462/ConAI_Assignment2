#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation Metrics – Mean Reciprocal Rank (MRR) at URL Level

For each question in a QA set, retrieve top-K results and compute the rank of the
**first correct Wikipedia URL** (as listed in the QA record). The metric is:

  MRR = average_i ( 1 / rank_i )

where rank_i is the 1-based position of the first correct URL for question i
(or 0 if not found; contributes 0 to the mean).

This script supports evaluating any of the retrieval modes you already built:
  - dense-faiss     : FAISS over sentence-transformer embeddings
  - dense-chroma    : ChromaDB over the same embeddings
  - sparse-bm25     : BM25 over chunk texts
  - rrf             : RRF fusion of dense + sparse

Outputs:
  - JSON lines with per-question ranks and matches
  - CSV summary with aggregate metrics (MRR, hit@K)

Usage examples:

# Evaluate FAISS dense retrieval
python evaluate_mrr.py \
  --qa data/eval/qa_pairs.jsonl \
  --mode dense-faiss \
  --faiss-index data/indexes/faiss \
  --dense-model all-MiniLM-L6-v2 \
  --k 50 \
  --out data/eval/mrr_faiss

# Evaluate RRF fusion (FAISS + BM25)
python evaluate_mrr.py \
  --qa data/eval/qa_pairs.jsonl \
  --mode rrf \
  --faiss-index data/indexes/faiss \
  --dense-model all-MiniLM-L6-v2 \
  --bm25-index data/indexes/bm25 \
  --k 50 \
  --out data/eval/mrr_rrf
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

# We import helpers from your existing modules
import rrf_retrieve as RRF

# ------------------------------
# Utilities
# ------------------------------

def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> List[Dict]:
    out = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _reciprocal_rank(correct_urls: List[str], retrieved_urls: List[str]) -> Tuple[float, int]:
    """Return (rr, rank).
    rank is 1-based index of first retrieved url in correct_urls; 0 if none.
    RR = 1/rank if rank>0 else 0.0
    """
    correct = {u for u in correct_urls}
    for i, u in enumerate(retrieved_urls, 1):
        if u in correct:
            return 1.0 / i, i
    return 0.0, 0


def _dedup_urls_from_hits(hits: List[Dict]) -> List[str]:
    seen = set()
    out = []
    for h in hits:
        u = h.get('url')
        if not u:
            continue
        if u in seen:
            continue
        seen.add(u)
        out.append(u)
    return out

# ------------------------------
# Retrieval wrappers
# ------------------------------

def _dense_faiss_urls(query: str, faiss_dir: Path, dense_model: str, k: int) -> List[Dict]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])
    # Direct FAISS search
    import faiss, json as _json
    index = faiss.read_index(str(faiss_dir / 'index.faiss'))
    meta = _json.loads((faiss_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, int(k))
    hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        m = meta[idx]
        hits.append({
            'url': m['url'],
            'title': m['title'],
            'chunk_id': m['chunk_id'],
            'score': float(score)
        })
    return hits


def _dense_chroma_urls(query: str, chroma_dir: Path, dense_model: str, k: int) -> List[Dict]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
    coll = client.get_collection('wikipedia_chunks')
    out = coll.query(query_embeddings=[qvec[0].tolist()], n_results=int(k), include=['documents','metadatas','distances'])
    hits = []
    for i in range(len(out['ids'][0])):
        m = out['metadatas'][0][i]
        hits.append({
            'url': m.get('url'),
            'title': m.get('title'),
            'chunk_id': m.get('chunk_id'),
            'score': None
        })
    return hits


def _sparse_bm25_urls(query: str, bm25_dir: Path, k: int) -> List[Dict]:
    res = RRF.bm25_topk(bm25_dir, query, k, use_stopwords=True)
    # RRF.bm25_topk returns dicts with url/title
    return [{'url': r.get('url'), 'title': r.get('title'), 'chunk_id': r.get('chunk_id'), 'score': r.get('score')} for r in res]


def _rrf_urls(query: str, faiss_dir: Path, bm25_dir: Path, dense_model: str, k: int) -> List[Dict]:
    # Assemble top-k lists then fuse; take top-k fused hits
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])

    # FAISS part
    import faiss, json as _json
    index = faiss.read_index(str(faiss_dir / 'index.faiss'))
    meta = _json.loads((faiss_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, int(k))
    dense_hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        m = meta[idx]
        dense_hits.append({
            'doc_id': idx,
            'score': float(score),
            'chunk_id': m['chunk_id'],
            'title': m['title'],
            'url': m['url'],
            'chunk_index': m['chunk_index'],
            'total_chunks': m['total_chunks'],
            'text': m['text'],
        })

    # BM25 part
    sparse_hits = RRF.bm25_topk(bm25_dir, query, k, use_stopwords=True)

    fused = RRF.rrf_fuse(dense_hits, sparse_hits, k_rrf=60, topn=k)
    # Convert to minimal hits format
    return [{'url': f['url'], 'title': f['title'], 'chunk_id': f['chunk_id'], 'score': f.get('rrf_score')} for f in fused]


# ------------------------------
# Evaluation loop
# ------------------------------

def evaluate_mrr(qa_path: Path, mode: str, k: int, out_dir: Path,
                 faiss_index: Optional[Path] = None,
                 chroma_dir: Optional[Path] = None,
                 bm25_index: Optional[Path] = None,
                 dense_model: Optional[str] = None):
    _ensure_dir(out_dir)
    qas = _read_jsonl(qa_path)

    perq = []
    rr_list = []

    for rec in qas:
        qid = rec.get('id')
        question = rec.get('question')
        correct_urls = rec.get('urls', [])

        # Retrieve hits depending on mode
        if mode == 'dense-faiss':
            assert faiss_index and dense_model
            hits = _dense_faiss_urls(question, faiss_index, dense_model, k)
        elif mode == 'dense-chroma':
            assert chroma_dir and dense_model
            hits = _dense_chroma_urls(question, chroma_dir, dense_model, k)
        elif mode == 'sparse-bm25':
            assert bm25_index
            hits = _sparse_bm25_urls(question, bm25_index, k)
        elif mode == 'rrf':
            assert faiss_index and bm25_index and dense_model
            hits = _rrf_urls(question, faiss_index, bm25_index, dense_model, k)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Collapse to URL-level ranking
        retrieved_urls = _dedup_urls_from_hits(hits)
        rr, rank = _reciprocal_rank(correct_urls, retrieved_urls)
        rr_list.append(rr)
        perq.append({
            'id': qid,
            'question': question,
            'correct_urls': correct_urls,
            'retrieved_urls': retrieved_urls,
            'rank': rank,
            'rr': rr,
        })

    mrr = float(np.mean(rr_list)) if rr_list else 0.0

    # Write outputs
    (out_dir / 'per_question.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in perq), encoding='utf-8')

    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric','value'])
        w.writerow(['MRR@URL', f"{mrr:.6f}"])
        # Also compute hit@K as a convenience
        hit_at_k = float(np.mean([1.0 if r['rank']>0 and r['rank']<=k else 0.0 for r in perq])) if perq else 0.0
        w.writerow([f'hit@{k}', f"{hit_at_k:.6f}"])

    print(f"[DONE] Mode={mode}  K={k}  MRR@URL={mrr:.6f}  -> {out_dir}")


# ------------------------------
# CLI
# ------------------------------

def main():
    ap = argparse.ArgumentParser(description='Evaluate URL-level MRR over QA pairs')
    ap.add_argument('--qa', required=True, help='Path to qa_pairs.jsonl')
    ap.add_argument('--mode', choices=['dense-faiss','dense-chroma','sparse-bm25','rrf'], required=True)
    ap.add_argument('--k', type=int, default=50)
    ap.add_argument('--out', required=True, help='Output directory for evaluation artifacts')

    # Retrieval resources
    ap.add_argument('--faiss-index', default=None)
    ap.add_argument('--chroma-dir', default=None)
    ap.add_argument('--bm25-index', default=None)
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')

    args = ap.parse_args()

    qa_path = Path(args.qa)
    out_dir = Path(args.out)

    faiss_index = Path(args.faiss_index) if args.faiss_index else None
    chroma_dir = Path(args.chroma_dir) if args.chroma_dir else None
    bm25_index = Path(args.bm25_index) if args.bm25_index else None

    evaluate_mrr(
        qa_path=qa_path,
        mode=args.mode,
        k=int(args.k),
        out_dir=out_dir,
        faiss_index=faiss_index,
        chroma_dir=chroma_dir,
        bm25_index=bm25_index,
        dense_model=args.dense_model,
    )


if __name__ == '__main__':
    main()
