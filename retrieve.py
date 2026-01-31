#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Retrieve top-K chunks from FAISS or Chroma using cosine similarity.
- For FAISS: we normalize query embedding and use IndexFlatIP (inner product).
- For Chroma: we use the collection's query interface.
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict

import numpy as np


def get_model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def embed_query(model, text: str) -> np.ndarray:
    vec = model.encode([text], convert_to_numpy=True, normalize_embeddings=False)
    vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
    return vec.astype('float32')


def load_faiss_index(index_dir: Path):
    import faiss
    index = faiss.read_index(str(index_dir / 'index.faiss'))
    meta = json.loads((index_dir / 'meta.json').read_text(encoding='utf-8'))
    return index, meta


def search_faiss(index_dir: Path, qvec: np.ndarray, k: int):
    import faiss
    index, meta = load_faiss_index(index_dir)
    D, I = index.search(qvec, k)
    results = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        m = meta[idx]
        results.append({
            'score': float(score),
            'chunk_id': m['chunk_id'],
            'title': m['title'],
            'url': m['url'],
            'chunk_index': m['chunk_index'],
            'total_chunks': m['total_chunks'],
            'text': m['text'][:500] + ('...' if len(m['text']) > 500 else '')
        })
    return results


def search_chroma(chroma_dir: Path, qtext: str, k: int,  model_name: str):
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils import embedding_functions
    from sentence_transformers import SentenceTransformer
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))

    # Load the same embedding model you specify in CLI
    model = SentenceTransformer(model_name)
    qvec = model.encode([qtext], convert_to_numpy=True).tolist()

    coll = client.get_collection('wikipedia_chunks')
    out = coll.query(query_embeddings=[qvec], n_results=k, include=['documents','metadatas','distances'])
    # ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    # coll = client.get_collection('wikipedia_chunks', embedding_function=ef)

    # try:
    #     out = coll.query(query_texts=[qtext], n_results=k, include=['documents', 'metadatas', 'distances'])
    # except Exception as e:
    #     hint = (f"Chroma query failed. If the collection was built with a different embedding model, "
    #             f"" f"re-run with --model set to that original model, or rebuild the collection with '{model_name}'. "
    #             f"Original error: {e}")
    #     raise RuntimeError(hint)

    results = []
    for i in range(len(out['ids'][0])):
        m = out['metadatas'][0][i]
        doc = out['documents'][0][i]
        dist = out.get('distances', [[None]])[0][i]
        score = 1.0 - float(dist) if dist is not None else None  # approximate cosine if distance provided
        results.append({
            'score': score,
            'chunk_id': m.get('chunk_id'),
            'title': m.get('title'),
            'url': m.get('url'),
            'chunk_index': m.get('chunk_index'),
            'total_chunks': m.get('total_chunks'),
            'text': doc[:500] + ('...' if len(doc) > 500 else '')
        })
    return results


def main():
    ap = argparse.ArgumentParser(description='Retrieve top-K chunks via cosine similarity')
    ap.add_argument('--backend', choices=['faiss','chroma'], default='faiss')
    ap.add_argument('--index', default='data/indexes/faiss', help='FAISS index dir')
    ap.add_argument('--chroma-dir', default='data/indexes/chroma', help='Chroma persistence dir')
    ap.add_argument('--model', default='all-MiniLM-L6-v2')
    ap.add_argument('--query', required=True)
    ap.add_argument('--k', type=int, default=5)
    args = ap.parse_args()

    if args.backend == 'faiss':
        model = get_model(args.model)
        qvec = embed_query(model, args.query)
        results = search_faiss(Path(args.index), qvec, args.k)
    else:
        results = search_chroma(Path(args.chroma_dir), args.query, args.k, args.model)

    for rank, r in enumerate(results, 1):
        print(f"\n[{rank}] score={r['score']:.4f}  title={r['title']}  url={r['url']}")
        print(f"chunk {r['chunk_index']}/{r['total_chunks']}: {r['text']}")

if __name__ == '__main__':
    main()
