#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM-as-Judge

Scores each prediction on: factual_accuracy, completeness, relevance, coherence (0-5)
Optionally returns a short explanation. Uses a local HF model (e.g., flan-t5-base).

Usage:
python llm_judge.py \
  --qa data/eval/qa_pairs.jsonl \
  --pred data/eval/predictions.jsonl \
  --mode rrf --faiss-index data/indexes/faiss --bm25-index data/indexes/bm25 --dense-model all-MiniLM-L6-v2 \
  --topn 6 \
  --judge-model google/flan-t5-base \
  --out data/eval/judge
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import rrf_retrieve as RRF

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
except Exception:
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(p: Path) -> List[Dict]:
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _retrieve_context(q: str, faiss_dir: Path, bm25_dir: Path, dense_model: str, topn: int) -> List[Dict]:
    # simple rrf: take topn fused chunks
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
        dense_hits.append({'chunk_id': m.get('chunk_id'),'title': m.get('title'),'url': m.get('url'),'text': m.get('text')})
    sparse_hits = RRF.bm25_topk(bm25_dir, q, topn, use_stopwords=True)
    fused = RRF.rrf_fuse(dense_hits, sparse_hits, k_rrf=60, topn=topn)
    return fused


def main():
    ap = argparse.ArgumentParser(description='LLM-as-Judge scorer')
    ap.add_argument('--qa', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--mode', choices=['rrf'], default='rrf')
    ap.add_argument('--faiss-index', default='data/indexes/faiss')
    ap.add_argument('--bm25-index', default='data/indexes/bm25')
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    ap.add_argument('--topn', type=int, default=6)
    ap.add_argument('--judge-model', default='google/flan-t5-base')
    ap.add_argument('--out', default='data/eval/judge')
    args = ap.parse_args()

    if AutoTokenizer is None:
        raise SystemExit('Transformers not installed. See requirements.txt')

    tok = AutoTokenizer.from_pretrained(args.judge_model)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(args.judge_model)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mdl.to(device)

    qa = _read_jsonl(Path(args.qa))
    pred = _read_jsonl(Path(args.pred))
    pred_map = {str(p['id']): p.get('prediction','') for p in pred}

    rows = []

    for r in qa:
        qid = str(r.get('id'))
        q = r.get('question','')
        gold = r.get('answer','')
        ans = pred_map.get(qid,'')
        ctx = _retrieve_context(q, Path(args.faiss_index), Path(args.bm25_index), args.dense_model, args.topn)
        ctx_text = "\n\n".join([f"[{i+1}] {c.get('title','')} — {c.get('url','')}\n{c.get('text','')}" for i,c in enumerate(ctx)])

        prompt = (
            "You are a strict evaluator. Score the given ANSWER against the QUESTION and CONTEXT with 4 criteria from 0 to 5.\n"
            "Return JSON: {\"factual_accuracy\":int,\"completeness\":int,\"relevance\":int,\"coherence\":int,\"explanation\":str}.\n\n"
            f"QUESTION: {q}\n\nGOLD (for reference): {gold}\n\nCONTEXT:\n{ctx_text}\n\nANSWER: {ans}\n\nOUTPUT:"
        )
        enc = tok(prompt, return_tensors='pt', truncation=True, max_length=512).to(device)
        out = mdl.generate(**enc, max_new_tokens=256, temperature=0.0)
        txt = tok.decode(out[0], skip_special_tokens=True)
        try:
            import re, json as _json
            m = re.search(r"\{.*\}", txt, flags=re.S)
            obj = _json.loads(m.group(0)) if m else {}
        except Exception:
            obj = {}
        row = {'id':qid,'scores':obj,'answer':ans}
        rows.append(row)

    out_dir = Path(args.out)
    _ensure_dir(out_dir)
    (out_dir/'judge.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in rows), encoding='utf-8')

    # summary
    import numpy as np
    fa = [x['scores'].get('factual_accuracy',0) for x in rows]
    comp = [x['scores'].get('completeness',0) for x in rows]
    rel = [x['scores'].get('relevance',0) for x in rows]
    coh = [x['scores'].get('coherence',0) for x in rows]
    (out_dir/'summary.json').write_text(json.dumps({
        'factual_accuracy': float(np.mean(fa) if fa else 0.0),
        'completeness': float(np.mean(comp) if comp else 0.0),
        'relevance': float(np.mean(rel) if rel else 0.0),
        'coherence': float(np.mean(coh) if coh else 0.0),
        'count': len(rows),
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    print('[DONE] LLM-as-Judge ->', out_dir)


if __name__ == '__main__':
    main()
