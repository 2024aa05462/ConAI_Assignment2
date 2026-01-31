#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Novel Metrics for RAG
- Hallucination Rate: fraction of answers whose tokens are NOT found in any retrieved context
- Entity Coverage: fraction of named entities in gold that appear in retrieved context
- Answer Diversity: distinct bigram ratio across predictions

Usage:
python novel_metrics.py \
  --qa data/eval/qa_pairs.jsonl \
  --pred data/eval/predictions.jsonl \
  --mode rrf --faiss-index data/indexes/faiss --bm25-index data/indexes/bm25 --dense-model all-MiniLM-L6-v2 \
  --topn 6 \
  --out data/eval/novel
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import rrf_retrieve as RRF


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(p: Path) -> List[Dict]:
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _retrieve_context(q: str, faiss_dir: Path, bm25_dir: Path, dense_model: str, topn: int) -> List[str]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [q])
    import faiss, json as _json
    index = faiss.read_index(str(faiss_dir / 'index.faiss'))
    meta = _json.loads((faiss_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, int(topn))
    dense_hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1: continue
        m = meta[idx]
        dense_hits.append(m.get('text',''))
    sparse_hits = RRF.bm25_topk(bm25_dir, q, topn, use_stopwords=True)
    fused = RRF.rrf_fuse([{'text':t} for t in dense_hits], sparse_hits, k_rrf=60, topn=topn)
    return [h.get('text','') for h in fused]


def _tokens(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r"[\W_]+"," ",s)
    return s.split()


def _bigrams(tokens: List[str]) -> List[tuple]:
    return list(zip(tokens, tokens[1:])) if len(tokens) > 1 else []


def main():
    ap = argparse.ArgumentParser(description='Novel RAG metrics')
    ap.add_argument('--qa', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--faiss-index', default='data/indexes/faiss')
    ap.add_argument('--bm25-index', default='data/indexes/bm25')
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    ap.add_argument('--topn', type=int, default=6)
    ap.add_argument('--out', default='data/eval/novel')
    args = ap.parse_args()

    qa = _read_jsonl(Path(args.qa))
    pred = _read_jsonl(Path(args.pred))
    pred_map = {str(p['id']): p.get('prediction','') for p in pred}

    hallu = []
    entcov = []
    all_bigrams = []

    CAP_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]+)\b")

    for r in qa:
        qid = str(r.get('id'))
        q = r.get('question','')
        gold = r.get('answer','')
        ans = pred_map.get(qid,'')
        ctx = "\n\n".join(_retrieve_context(q, Path(args.faiss_index), Path(args.bm25_index), args.dense_model, args.topn))

        # hallucination if most answer tokens not found in context
        atok = _tokens(ans)
        ctok = set(_tokens(ctx))
        present = sum(1 for t in atok if t in ctok)
        hallu.append(0.0 if atok and present/len(atok) >= 0.5 else 1.0)

        # entity coverage: fraction of gold entities seen in context
        ents = list(set(CAP_RE.findall(gold)))
        seen = sum(1 for e in ents if e in ctx)
        entcov.append((seen/len(ents)) if ents else 1.0)

        all_bigrams.extend(_bigrams(_tokens(ans)))

    div = len(set(all_bigrams))/max(1,len(all_bigrams))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/'summary.json').write_text(json.dumps({
        'hallucination_rate': float(np.mean(hallu)) if hallu else 0.0,
        'entity_coverage': float(np.mean(entcov)) if entcov else 0.0,
        'answer_diversity_bigram_ratio': float(div)
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    print('[DONE] Novel metrics ->', out_dir)


if __name__ == '__main__':
    main()
