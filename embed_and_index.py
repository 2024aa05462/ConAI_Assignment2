#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Embed Wikipedia chunks and build a vector index (FAISS or ChromaDB).
- Input: chunks.jsonl (from build_wiki_corpus.py)
- Backends: faiss | chroma
- Similarity: cosine (via inner product on L2-normalized vectors)
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict

import numpy as np

# Lazy imports to allow partial environments

def load_chunks(path: Path) -> List[Dict]:
    recs = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            recs.append(json.loads(line))
    return recs


def get_model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def embed_texts(model, texts: List[str], batch_size: int = 64) -> np.ndarray:
    vecs = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=False)
    # L2 normalize for cosine via inner product
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs = vecs / norms
    return vecs.astype('float32')


def build_faiss(vecs: np.ndarray, meta: List[Dict], outdir: Path):
    import faiss
    outdir.mkdir(parents=True, exist_ok=True)
    d = vecs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(vecs)
    faiss.write_index(index, str(outdir / 'index.faiss'))
    # Save metadata aligned by row
    with (outdir / 'meta.json').open('w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False)


def build_chroma(vecs: np.ndarray, meta: List[Dict], chroma_dir: Path):
    import chromadb
    from chromadb.config import Settings
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
    coll = client.get_or_create_collection(name='wikipedia_chunks')
    ids = [m['chunk_id'] for m in meta]
    texts = [m['text'] for m in meta]
    metadatas = [{k: v for k, v in m.items() if k not in ('text',)} for m in meta]
    coll.upsert(ids=ids, documents=texts, embeddings=vecs.tolist(), metadatas=metadatas)


def main():
    ap = argparse.ArgumentParser(description='Embed chunks and build FAISS/Chroma index')
    ap.add_argument('--chunks', required=True, help='Path to chunks.jsonl')
    ap.add_argument('--model', default='all-MiniLM-L6-v2', help='SentenceTransformer model name')
    ap.add_argument('--backend', choices=['faiss','chroma'], default='faiss')
    ap.add_argument('--out', default='data/indexes/faiss', help='Output dir for FAISS')
    ap.add_argument('--chroma-dir', default='data/indexes/chroma', help='Chroma persistence directory')
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()

    chunks_path = Path(args.chunks)
    recs = load_chunks(chunks_path)
    texts = [r['text'] for r in recs]

    # Prepare metadata set aligned with embeddings
    meta = [{
        'chunk_id': r['chunk_id'],
        'url': r['url'],
        'title': r['title'],
        'fixed': r.get('fixed', False),
        'chunk_index': r['chunk_index'],
        'total_chunks': r['total_chunks'],
        'text': r['text'],
    } for r in recs]

    print(f"[INFO] Loading model: {args.model}")
    model = get_model(args.model)
    print(f"[INFO] Encoding {len(texts)} chunks...")
    vecs = embed_texts(model, texts, batch_size=args.batch_size)

    if args.backend == 'faiss':
        outdir = Path(args.out)
        print(f"[INFO] Building FAISS index -> {outdir}")
        build_faiss(vecs, meta, outdir)
        print("[DONE] FAISS index built.")
    else:
        cdir = Path(args.chroma_dir)
        print(f"[INFO] Building Chroma index -> {cdir}")
        build_chroma(vecs, meta, cdir)
        print("[DONE] Chroma index built.")

if __name__ == '__main__':
    main()
