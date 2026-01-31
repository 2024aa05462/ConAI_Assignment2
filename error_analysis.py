#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Error Analysis Toolkit

Categorizes failures into:
- retrieval failure: correct URL NOT in top-K
- generation failure: correct URL IN top-K but F1 < threshold
- context issue: predicted tokens not present in any top-N retrieved chunks

Also aggregates by question category (from QA file) if present and saves bar plots.

Usage:
python error_analysis.py \
  --qa data/eval/qa_pairs.jsonl \
  --pred data/eval/predictions.jsonl \
  --mode rrf \
  --faiss-index data/indexes/faiss \
  --bm25-index data/indexes/bm25 \
  --dense-model all-MiniLM-L6-v2 \
  --k 50 --topn 10 \
  --out data/eval/error_analysis
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rrf_retrieve as RRF

# --- normalization for F1 ---
ARTICLES = {"a","an","the"}

def _normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\W_]+", " ", s)
    toks = [t for t in s.split() if t not in ARTICLES]
    return " ".join(toks)


def _f1(gold: str, pred: str) -> float:
    from collections import Counter
    g = _normalize(gold).split()
    p = _normalize(pred).split()
    cg = Counter(g)
    cp = Counter(p)
    common = sum(min(cg[w], cp.get(w,0)) for w in cg)
    if len(p)==0 and len(g)==0:
        return 1.0
    prec = common/len(p) if p else 0.0
    rec = common/len(g) if g else 0.0
    return (2*prec*rec/(prec+rec)) if (prec+rec)>0 else 0.0


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(p: Path) -> List[Dict]:
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _dense_faiss_hits(query: str, faiss_dir: Path, dense_model: str, k: int) -> List[Dict]:
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])
    import faiss, json as _json
    index = faiss.read_index(str(faiss_dir / 'index.faiss'))
    meta = _json.loads((faiss_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, int(k))
    hits = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1: continue
        m = meta[idx]
        hits.append({'url': m['url'], 'text': m['text']})
    return hits


def _bm25_hits(query: str, bm25_dir: Path, k: int) -> List[Dict]:
    return RRF.bm25_topk(bm25_dir, query, k, use_stopwords=True)


def main():
    ap = argparse.ArgumentParser(description='Error analysis & plots')
    ap.add_argument('--qa', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--mode', choices=['rrf','dense-faiss','sparse-bm25'], default='rrf')
    ap.add_argument('--faiss-index', default='data/indexes/faiss')
    ap.add_argument('--bm25-index', default='data/indexes/bm25')
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    ap.add_argument('--k', type=int, default=50)
    ap.add_argument('--topn', type=int, default=10)
    ap.add_argument('--out', default='data/eval/error_analysis')
    args = ap.parse_args()

    _ensure_dir(Path(args.out))

    qa = _read_jsonl(Path(args.qa))
    pred = _read_jsonl(Path(args.pred))
    pred_map = {str(p['id']): p.get('prediction','') for p in pred}

    rows = []
    cat_counts = {'retrieval_failure':0,'generation_failure':0,'context_issue':0,'success':0}

    for r in qa:
        qid = str(r.get('id'))
        q = r.get('question','')
        gold = r.get('answer','')
        ans = pred_map.get(qid,'')
        f1 = _f1(gold, ans)

        # Retrieve contexts
        if args.mode in ('rrf','dense-faiss'):
            dense = _dense_faiss_hits(q, Path(args.faiss_index), args.dense_model, args.k)
        else:
            dense = []
        if args.mode in ('rrf','sparse-bm25'):
            sparse = _bm25_hits(q, Path(args.bm25_index), args.k)
        else:
            sparse = []

        # URL presence check
        correct_urls = set(r.get('urls', []))
        retrieved_urls = []
        for h in dense+sparse:
            u = h.get('url')
            if u and u not in retrieved_urls:
                retrieved_urls.append(u)
        in_topk = any(u in correct_urls for u in retrieved_urls[:args.k]) if correct_urls else False

        # Context containment check (any overlap of answer tokens in contexts)
        ctx_texts = [h.get('text','') for h in (dense+sparse)[:args.topn]]
        norm_ans = set(_normalize(ans).split())
        in_ctx = any(norm_ans & set(_normalize(t).split()) for t in ctx_texts) if ans.strip() else False

        if not in_topk and correct_urls:
            label = 'retrieval_failure'
        elif in_topk and f1 < 0.5:
            label = 'generation_failure'
        elif in_topk and f1 >= 0.5 and not in_ctx:
            label = 'context_issue'
        else:
            label = 'success'

        cat_counts[label]+=1
        rows.append({'id':qid,'label':label,'f1':f1,'in_topk':in_topk,'in_ctx':in_ctx})

    # Save jsonl
    Path(args.out, 'errors.jsonl').write_text('\n'.join(json.dumps(x) for x in rows), encoding='utf-8')

    # Plot bar chart
    labels = list(cat_counts.keys())
    vals = [cat_counts[k] for k in labels]
    plt.figure(figsize=(7,4))
    plt.bar(labels, vals, color=['#e57373','#ffb74d','#64b5f6','#81c784'])
    plt.ylabel('Count')
    plt.title('Error categories')
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(Path(args.out,'error_categories.png'), dpi=160)

    print('[DONE] Error analysis ->', args.out)


if __name__ == '__main__':
    main()
