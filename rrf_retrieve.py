#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reciprocal Rank Fusion (RRF) over dense (FAISS/Chroma) and sparse (BM25) retrieval.

Formula:
    RRF_score(d) = sum_i 1 / (k + rank_i(d))    with k=60 by default

Usage examples:
    # Fuse FAISS (dense) + BM25 (sparse)
    python rrf_retrieve.py \
      --query "quantum error correction stabilizer codes" \
      --dense-backend faiss --faiss-index data/indexes/faiss --model all-MiniLM-L6-v2 --topk-dense 20 \
      --sparse-index data/indexes/bm25 --topk-sparse 50 \
      --k-rrf 60 --topn 10

    # Fuse Chroma (dense) + BM25 (sparse)
    python rrf_retrieve.py \
      --query "french revolution political causes" \
      --dense-backend chroma --chroma-dir data/indexes/chroma --model all-mpnet-base-v2 --topk-dense 20 \
      --sparse-index data/indexes/bm25 --topk-sparse 50 \
      --topn 10

Outputs:
  - Prints fused top-N results with source metadata and snippets.
  - Optionally writes a JSON file with top-N (`--out-json`).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ------------------------
# Dense retrieval helpers
# ------------------------

# In rrf_retrieve.py

def get_st_model(name: str):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name)
    # Enforce safe max length to avoid >512 warnings on BERT/RoBERTa-like models
    try:
        if hasattr(m, "max_seq_length") and (m.max_seq_length is None or m.max_seq_length > 512):
            m.max_seq_length = 512
        tok = getattr(m, "tokenizer", None)
        if tok is not None:
            try:
                # Keep tokenizer capped at 512 so any encode() calls truncate
                tok.model_max_length = min(getattr(tok, "model_max_length", 512) or 512, 512)
                if hasattr(tok, "init_kwargs"):
                    tok.init_kwargs["model_max_length"] = 512
            except Exception:
                pass
    except Exception:
        pass
    return m


def embed_and_normalize(model, texts: List[str]) -> np.ndarray:
    vecs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return (vecs / norms).astype('float32')


def faiss_search(index_dir: Path, qvec: np.ndarray, k: int):
    import faiss
    index = faiss.read_index(str(index_dir / 'index.faiss'))
    meta = json.loads((index_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, k)
    out = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        m = meta[idx]
        out.append({
            'doc_id': idx,
            'score': float(score),
            'chunk_id': m['chunk_id'],
            'title': m['title'],
            'url': m['url'],
            'chunk_index': m['chunk_index'],
            'total_chunks': m['total_chunks'],
            'text': m['text'],
        })
    return out


def chroma_search(chroma_dir: Path, qvec: np.ndarray, k: int):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
    coll = client.get_collection('wikipedia_chunks')
    out = coll.query(query_embeddings=[qvec[0].tolist()], n_results=k, include=['documents','metadatas','distances'])
    results = []
    for i in range(len(out['ids'][0])):
        m = out['metadatas'][0][i]
        doc = out['documents'][0][i]
        # Chroma may return distance, not cosine; we keep raw doc and meta; rank drives RRF
        results.append({
            'doc_id': i,  # local to this result set; unique key for fusion will be chunk_id
            'score': None,
            'chunk_id': m.get('chunk_id'),
            'title': m.get('title'),
            'url': m.get('url'),
            'chunk_index': m.get('chunk_index'),
            'total_chunks': m.get('total_chunks'),
            'text': doc,
        })
    return results

# ------------------------
# Sparse (BM25) helpers
# ------------------------

DEFAULT_STOPWORDS = {
    'a','an','the','and','or','but','if','then','else','when','at','by','for','in','of','on','to','from','with','as',
    'is','am','are','was','were','be','been','being','it','its','this','that','these','those','he','she','they','we','you',
    'him','her','them','us','your','our','their','my','mine','yours','ours','theirs','i','me','do','does','did','doing',
    'have','has','had','having','not','no','nor','so','too','very','can','could','should','would','will','shall','may','might',
    'about','into','over','after','before','between','through','during','above','below','up','down','out','off','again','further',
}


def simple_tokenize(text: str, use_stopwords: bool = True):
    import re
    text = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    tokens = [t for t in tokens if t]
    if use_stopwords:
        tokens = [t for t in tokens if t not in DEFAULT_STOPWORDS]
    return tokens


def load_bm25_index(index_dir: Path):
    postings = json.loads((index_dir / 'index.json').read_text(encoding='utf-8'))
    docmeta = json.loads((index_dir / 'docmeta.json').read_text(encoding='utf-8'))
    stats = json.loads((index_dir / 'stats.json').read_text(encoding='utf-8'))
    return postings, docmeta, stats


def bm25_scores(query_terms, postings, docmeta, stats):
    import math
    N = stats['N']
    avgdl = stats['avgdl']
    k1 = stats.get('k1', 1.2)
    b = stats.get('b', 0.75)

    # Precompute idf
    idf = {}
    for term in set(query_terms):
        node = postings.get(term)
        if not node:
            continue
        df = node['df']
        idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    # cache doc lengths
    dls = [len(simple_tokenize(m['text'], use_stopwords=True)) for m in docmeta]

    scores: Dict[int, float] = {}
    for term, idf_t in idf.items():
        node = postings[term]
        for doc_id, tf in node['postings']:
            dl = dls[doc_id]
            denom = tf + k1 * (1 - b + b * (dl / (avgdl + 1e-12)))
            add = idf_t * (tf * (k1 + 1)) / (denom + 1e-12)
            scores[doc_id] = scores.get(doc_id, 0.0) + add

    return scores


def bm25_topk(index_dir: Path, query: str, k: int, use_stopwords: bool = True):
    postings, docmeta, stats = load_bm25_index(index_dir)
    qterms = simple_tokenize(query, use_stopwords=use_stopwords)
    if not qterms:
        return []
    scores = bm25_scores(qterms, postings, docmeta, stats)
    if not scores:
        return []
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    out = []
    for rank, (doc_id, s) in enumerate(ranked, 1):
        m = docmeta[doc_id]
        out.append({
            'doc_id': doc_id,
            'score': float(s),
            'chunk_id': m['chunk_id'],
            'title': m['title'],
            'url': m['url'],
            'chunk_index': m['chunk_index'],
            'total_chunks': m['total_chunks'],
            'text': m['text'],
        })
    return out

# ------------------------
# RRF fusion
# ------------------------

def rrf_fuse(dense_hits: List[Dict], sparse_hits: List[Dict], k_rrf: int, topn: int) -> List[Dict]:
    # Map chunk_id to best metadata and accumulate scores
    scores: Dict[str, float] = {}
    meta: Dict[str, Dict] = {}

    # helper to add ranks from a list
    def add_list(hits: List[Dict]):
        for r, h in enumerate(hits, 1):  # ranks start at 1
            cid = h['chunk_id']
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + r)
            # store rich meta (first time wins; they should match regardless of source)
            if cid not in meta:
                meta[cid] = h

    add_list(dense_hits)
    add_list(sparse_hits)

    # sort by fused score
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:topn]

    out = []
    # Build rank maps to show per-source rank (for transparency)
    dense_rank = {h['chunk_id']: r+1 for r, h in enumerate(dense_hits)}
    sparse_rank = {h['chunk_id']: r+1 for r, h in enumerate(sparse_hits)}

    for cid, s in fused:
        m = meta[cid]
        out.append({
            'rrf_score': float(s),
            'dense_rank': dense_rank.get(cid),
            'sparse_rank': sparse_rank.get(cid),
            'chunk_id': m['chunk_id'],
            'title': m['title'],
            'url': m['url'],
            'chunk_index': m['chunk_index'],
            'total_chunks': m['total_chunks'],
            'text': m['text'],
        })
    return out

# ------------------------
# CLI
# ------------------------

def main():
    ap = argparse.ArgumentParser(description='Reciprocal Rank Fusion (RRF) over dense + sparse retrieval')
    ap.add_argument('--query', required=True)

    # Dense parameters
    ap.add_argument('--dense-backend', choices=['faiss','chroma'], default='faiss')
    ap.add_argument('--faiss-index', default='data/indexes/faiss')
    ap.add_argument('--chroma-dir', default='data/indexes/chroma')
    ap.add_argument('--model', default='all-MiniLM-L6-v2')
    ap.add_argument('--topk-dense', type=int, default=20)

    # Sparse parameters
    ap.add_argument('--sparse-index', default='data/indexes/bm25')
    ap.add_argument('--topk-sparse', type=int, default=50)

    # Fusion
    ap.add_argument('--k-rrf', type=int, default=60)
    ap.add_argument('--topn', type=int, default=10)

    # Output
    ap.add_argument('--out-json', default=None, help='Optional path to write fused top-N JSON')

    args = ap.parse_args()

    # Dense
    model = get_st_model(args.model)
    qvec = embed_and_normalize(model, [args.query])
    if args.dense_backend == 'faiss':
        dense_hits = faiss_search(Path(args.faiss_index), qvec, args.topk_dense)
    else:
        dense_hits = chroma_search(Path(args.chroma_dir), qvec, args.topk_dense)

    # Sparse
    sparse_hits = bm25_topk(Path(args.sparse_index), args.query, args.topk_sparse, use_stopwords=True)

    # RRF
    fused = rrf_fuse(dense_hits, sparse_hits, k_rrf=args.k_rrf, topn=args.topn)

    # Print results
    for rank, r in enumerate(fused, 1):
        snippet = r['text'][:500] + ('...' if len(r['text']) > 500 else '')
        print(f"\n[{rank}] RRF={r['rrf_score']:.4f}  dense_rank={r['dense_rank']}  sparse_rank={r['sparse_rank']}")
        print(f"title={r['title']}  url={r['url']}  chunk {r['chunk_index']}/{r['total_chunks']}")
        print(snippet)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(fused, f, ensure_ascii=False, indent=2)
        print(f"\n[WROTE] {args.out_json}")

if __name__ == '__main__':
    main()
