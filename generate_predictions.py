#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch Prediction Generator

Reads a QA file (gold) and produces a predictions.jsonl by running the project's
retrieval + generation pipeline per question.

Supported retrieval modes:
  - rrf (FAISS + BM25)  [default]
  - dense-faiss
  - dense-chroma
  - sparse-bm25

Generation uses generate_answer.generate_answer() with robust packing, optional
reorder-by-overlap and per-block trimming to fit tight encoder budgets.

Example:
python generate_predictions.py \
  --qa data/eval/qa_pairs.jsonl \
  --out data/eval/predictions.jsonl \
  --mode rrf \
  --faiss-index data/indexes/faiss \
  --bm25-index data/indexes/bm25 \
  --dense-model all-MiniLM-L6-v2 \
  --topk 50 --topn 10 \
  --gen-model google/flan-t5-base \
  --max-input-tokens 512 --max-new-tokens 160 \
  --use-beams --num-beams 4 --min-new-tokens 64 --no-repeat-ngram-size 3
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import rrf_retrieve as RRF
import generate_answer as GA


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> List[Dict]:
    out = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------- Retrieval helpers (hits with text, url, title, chunk_id, chunk_index, total_chunks) ----------

def _dense_faiss_hits(query: str, faiss_dir: Path, dense_model: str, k: int) -> List[Dict]:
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
        # meta is expected to have these keys from embed_and_index.py
        hits.append({
            'doc_id': idx,
            'score': float(score),
            'chunk_id': m.get('chunk_id'),
            'title': m.get('title'),
            'url': m.get('url'),
            'chunk_index': m.get('chunk_index'),
            'total_chunks': m.get('total_chunks'),
            'text': m.get('text'),
        })
    return hits


def _dense_chroma_hits(query: str, chroma_dir: Path, dense_model: str, k: int) -> List[Dict]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
    coll = client.get_collection('wikipedia_chunks')
    out = coll.query(query_embeddings=[qvec[0].tolist()], n_results=int(k), include=['documents','metadatas'])
    hits = []
    for i in range(len(out['ids'][0])):
        m = out['metadatas'][0][i]
        doc = out['documents'][0][i]
        hits.append({
            'doc_id': i,
            'score': None,
            'chunk_id': m.get('chunk_id'),
            'title': m.get('title'),
            'url': m.get('url'),
            'chunk_index': m.get('chunk_index'),
            'total_chunks': m.get('total_chunks'),
            'text': doc,
        })
    return hits


def _bm25_hits(query: str, bm25_dir: Path, k: int) -> List[Dict]:
    res = RRF.bm25_topk(bm25_dir, query, k, use_stopwords=True)
    # Already includes url/title/text from docmeta
    return res


# ---------- Batch predictor ----------

def main():
    ap = argparse.ArgumentParser(description='Batch-generate predictions.jsonl from a QA set')
    ap.add_argument('--qa', required=True, help='Path to qa_pairs.jsonl')
    ap.add_argument('--out', required=True, help='Output predictions.jsonl')

    ap.add_argument('--mode', choices=['rrf','dense-faiss','dense-chroma','sparse-bm25'], default='rrf')
    ap.add_argument('--faiss-index', default='data/indexes/faiss')
    ap.add_argument('--bm25-index', default='data/indexes/bm25')
    ap.add_argument('--chroma-dir', default='data/indexes/chroma')
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    ap.add_argument('--topk', type=int, default=50, help='Top-K per retriever')
    ap.add_argument('--topn', type=int, default=10, help='Top-N fused for RRF / truncated for single-mode')

    # Generation settings
    ap.add_argument('--gen-model', default='google/flan-t5-base')
    ap.add_argument('--max-input-tokens', type=int, default=512)
    ap.add_argument('--max-new-tokens', type=int, default=160)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=50)

    # Decoding knobs
    ap.add_argument('--use-beams', action='store_true')
    ap.add_argument('--num-beams', type=int, default=4)
    ap.add_argument('--min-new-tokens', type=int, default=64)
    ap.add_argument('--no-repeat-ngram-size', type=int, default=3)
    ap.add_argument('--length-penalty', type=float, default=1.0)
    ap.add_argument('--repetition-penalty', type=float, default=1.0)
    ap.add_argument('--early-stopping', action='store_true', default=True)

    # Packing aids
    ap.add_argument('--reorder-by-overlap', action='store_true', default=True)
    ap.add_argument('--trim-per-block', type=int, default=160)

    args = ap.parse_args()

    qa_path = Path(args.qa)
    out_path = Path(args.out)
    _ensure_dir(out_path.parent)

    qa = _read_jsonl(qa_path)

    preds = []

    # Temporary fused path reused per item
    fused_tmp = Path('data/indexes/rrf/_batch_fused.json')
    _ensure_dir(fused_tmp.parent)

    for i, rec in enumerate(qa, 1):
        qid = str(rec.get('id'))
        question = rec.get('question', '')

        # Build fused hits according to mode
        if args.mode == 'rrf':
            dense_hits = _dense_faiss_hits(question, Path(args.faiss_index), args.dense_model, args.topk)
            sparse_hits = _bm25_hits(question, Path(args.bm25_index), args.topk)
            fused = RRF.rrf_fuse(dense_hits, sparse_hits, k_rrf=60, topn=args.topn)
        elif args.mode == 'dense-faiss':
            fused = _dense_faiss_hits(question, Path(args.faiss_index), args.dense_model, args.topk)[:args.topn]
        elif args.mode == 'dense-chroma':
            fused = _dense_chroma_hits(question, Path(args.chroma_dir), args.dense_model, args.topk)[:args.topn]
        else:  # sparse-bm25
            fused = _bm25_hits(question, Path(args.bm25_index), args.topk)[:args.topn]

        # Write fused to temp JSON for GA (expects file path)
        fused_tmp.write_text(json.dumps(fused, ensure_ascii=False), encoding='utf-8')

        # Build generation kwargs
        gen_kwargs = dict(
            model_name=args.gen_model,
            query=question,
            fused_path=fused_tmp,
            max_input_tokens=int(args.max_input_tokens),
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            top_k=int(args.top_k),
            system_prompt=None,
            out_path=None,
            reorder_by_overlap=bool(args.reorder_by_overlap),
            trim_per_block=int(args.trim_per_block),
        )

        # Extra decoding knobs (optional)
        # Note: the current GA.generate_answer API supports these optional args if present.
        if hasattr(GA, 'generate_answer'):
            # Attempt to pass decoding knobs only if GA supports them
            try:
                gen_kwargs.update(dict(
                    min_new_tokens=int(args.min_new_tokens),
                    num_beams=int(args.num_beams) if args.use_beams else None,
                    no_repeat_ngram_size=int(args.no_repeat_ngram_size) if args.no_repeat_ngram_size > 0 else None,
                    length_penalty=float(args.length_penalty),
                    repetition_penalty=float(args.repetition_penalty) if args.repetition_penalty > 0 else None,
                    early_stopping=bool(args.early_stopping),
                ))
            except Exception:
                pass

        # Generate
        try:
            answer = GA.generate_answer(**gen_kwargs)
        except TypeError:
            # Fallback: call with the original signature if decoding knobs unsupported
            gen_kwargs_fallback = {k:v for k,v in gen_kwargs.items() if k in {
                'model_name','query','fused_path','max_input_tokens','max_new_tokens',
                'temperature','top_p','top_k','system_prompt','out_path','reorder_by_overlap','trim_per_block'
            }}
            answer = GA.generate_answer(**gen_kwargs_fallback)

        preds.append({'id': qid, 'prediction': answer})
        if i % 10 == 0:
            print(f"[INFO] processed {i}/{len(qa)} questions...")

    out_path.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in preds), encoding='utf-8')
    print(f"[DONE] Wrote predictions -> {out_path}")


if __name__ == '__main__':
    main()
