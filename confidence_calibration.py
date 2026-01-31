#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Confidence Calibration

Estimates per-answer confidence and plots calibration curve (confidence vs accuracy).
Two confidence sources:
- retrieval-based: max URL-level RRF contribution (1/(k_rrf + rank)) among fused URLs
- self-judged: ask an LLM to rate confidence in [0,1]

Outputs ECE-style summary and a PNG calibration plot.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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


def _url_rrf_confidence(question: str, faiss_dir: Path, bm25_dir: Path, dense_model: str, topk: int, k_rrf: int) -> float:
    # URL-only RRF score of best URL
    model = RRF.get_st_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [question])
    import faiss, json as _json
    index = faiss.read_index(str(faiss_dir / 'index.faiss'))
    meta = _json.loads((faiss_dir / 'meta.json').read_text(encoding='utf-8'))
    D, I = index.search(qvec, int(topk))
    dense_urls = []
    for rank, idx in enumerate(I[0].tolist(), start=1):
        if idx == -1: continue
        m = meta[idx]
        dense_urls.append(m.get('url'))
    sparse_hits = RRF.bm25_topk(bm25_dir, question, topk, use_stopwords=True)
    sparse_urls = [h.get('url') for h in sparse_hits]
    scores: Dict[str, float] = {}
    def add(urls):
        for r,u in enumerate(urls, start=1):
            if not u: continue
            scores[u] = scores.get(u,0.0) + 1.0/(k_rrf + r)
    add(dense_urls); add(sparse_urls)
    return max(scores.values()) if scores else 0.0


def _self_judged_conf(tok, mdl, device, question: str, answer: str, max_len=512) -> float:
    prompt = (
        "Rate your confidence in the ANSWER to the QUESTION from 0 to 1 (decimals allowed).\n"
        "Return just a number.\n\n"
        f"QUESTION: {question}\nANSWER: {answer}\nCONFIDENCE:" )
    enc = tok(prompt, return_tensors='pt', truncation=True, max_length=max_len).to(device)
    out = mdl.generate(**enc, max_new_tokens=16, temperature=0.0)
    txt = tok.decode(out[0], skip_special_tokens=True).strip()
    try:
        val = float(txt.split()[0])
        return max(0.0, min(1.0, val))
    except Exception:
        return 0.5


def main():
    ap = argparse.ArgumentParser(description='Confidence calibration')
    ap.add_argument('--qa', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--faiss-index', default='data/indexes/faiss')
    ap.add_argument('--bm25-index', default='data/indexes/bm25')
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    ap.add_argument('--topk', type=int, default=50)
    ap.add_argument('--k-rrf', type=int, default=60)
    ap.add_argument('--use-self-judge', action='store_true')
    ap.add_argument('--judge-model', default='google/flan-t5-base')
    ap.add_argument('--out', default='data/eval/calibration')
    args = ap.parse_args()

    qa = _read_jsonl(Path(args.qa))
    pred = _read_jsonl(Path(args.pred))
    pred_map = {str(p['id']): p.get('prediction','') for p in pred}

    tok = mdl = device = None
    if args.use_self_judge and AutoTokenizer is not None:
        tok = AutoTokenizer.from_pretrained(args.judge_model)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(args.judge_model)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        mdl.to(device)

    confs = []
    accs = []

    # Accuracy proxy: EM (normalized exact match)
    import re
    ARTICLES={"a","an","the"}
    def norm(s):
        s=s.lower().strip(); s=re.sub(r"[\W_]+"," ",s); return " ".join([t for t in s.split() if t not in ARTICLES])

    for r in qa:
        qid = str(r.get('id'))
        q = r.get('question','')
        gold = r.get('answer','')
        ans = pred_map.get(qid,'')
        conf_r = _url_rrf_confidence(q, Path(args.faiss_index), Path(args.bm25_index), args.dense_model, args.topk, args.k_rrf)
        conf = conf_r
        if tok:
            conf_s = _self_judged_conf(tok, mdl, device, q, ans)
            conf = max(conf_r, conf_s)  # combine conservatively
        em = 1.0 if norm(gold)==norm(ans) else 0.0
        confs.append(conf)
        accs.append(em)

    # Calibration curve (binning)
    bins = np.linspace(0.0, 1.0, 11)
    bin_idx = np.digitize(confs, bins) - 1
    bucket_conf = []
    bucket_acc = []
    for b in range(10):
        idx = [i for i,bi in enumerate(bin_idx) if bi==b]
        if not idx:
            bucket_conf.append((bins[b]+bins[b+1])/2)
            bucket_acc.append(0.0)
            continue
        bucket_conf.append(float(np.mean([confs[i] for i in idx])))
        bucket_acc.append(float(np.mean([accs[i] for i in idx])))

    # ECE
    ece = float(np.mean([abs(bucket_conf[i]-bucket_acc[i]) for i in range(10)]))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/'calibration.json').write_text(json.dumps({'ece':ece,'bins':list(bins),'bucket_conf':bucket_conf,'bucket_acc':bucket_acc}, ensure_ascii=False, indent=2), encoding='utf-8')

    # plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5,5))
    plt.plot([0,1],[0,1],'k--',label='perfect')
    plt.plot(bucket_conf, bucket_acc, 'o-', label='system')
    plt.xlabel('Confidence')
    plt.ylabel('Accuracy (EM)')
    plt.title(f'Calibration Curve (ECE={ece:.3f})')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir/'calibration.png', dpi=160)
    print('[DONE] Calibration ->', out_dir)


if __name__ == '__main__':
    main()
