#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Answer Quality Metrics – Exact Match (EM) and Token-level F1

Justification
-------------
- F1 (token-level): Many correct answers differ from ground truth by morphology or small phrasing.
  F1 measures token overlap between predicted and gold answers, rewarding partial correctness and is
  a de facto standard in QA evaluation (e.g., SQuAD).
- Exact Match (EM): Captures strict correctness; complements F1 by indicating how often the model
  predicts the gold answer string exactly (after normalization).

Calculation Method
------------------
Let G be the gold answer text and P be the model prediction (strings). Define normalization:
- Lowercase, remove articles (a/an/the), remove punctuation/symbols (Unicode), collapse whitespace.
Tokenize by whitespace; then:
- Precision = |g ∩ p| / |p|
- Recall    = |g ∩ p| / |g|
- F1        = 2PR / (P+R)  (define 0 when denominator=0)
- EM        = 1 if normalized(G) == normalized(P) else 0.

Interpretation
--------------
- F1 close to 1.0 indicates the prediction covers most gold tokens with few spurious tokens (good fidelity).
- EM near 1.0 means the system often reproduces the exact gold string (useful for extractive-style answers).

Inputs / Outputs
----------------
Inputs:
- --qa   : gold QA JSONL (each line has at least: {"id", "question", "answer"})
- --pred : predictions JSONL (each line: {"id", "prediction"})

Outputs (to --out directory):
- per_question.jsonl : per-ID F1 and EM
- summary.csv        : aggregate mean F1 and mean EM
"""

import argparse
import csv
import json
import unicodedata
from pathlib import Path
from typing import Dict, List

import numpy as np

ARTICLES = {"a", "an", "the"}


def _strip_punct_and_symbols(text: str) -> str:
    """
    Remove all Unicode punctuation (category 'P*') and symbols (category 'S*'),
    replacing them with space to preserve token boundaries when collapsing later.
    """
    out_chars = []
    for ch in text:
        cat = unicodedata.category(ch)  # e.g., 'Ll', 'Po', 'Sm', ...
        if cat.startswith("P") or cat.startswith("S"):
            out_chars.append(" ")
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def _normalize(s: str) -> str:
    """
    Lowercase, remove Unicode punctuation/symbols, remove articles,
    and collapse multiple spaces.
    """
    s = s.lower().strip()
    s = _strip_punct_and_symbols(s)
    toks = [t for t in s.split() if t not in ARTICLES]
    return " ".join(toks)


def _f1_em(gold: str, pred: str):
    """
    Compute token-level F1 and EM after normalization.
    """
    g = _normalize(gold).split()
    p = _normalize(pred).split()

    # Count overlap with multiplicity (like SQuAD)
    from collections import Counter
    cg = Counter(g)
    cp = Counter(p)
    common = sum(min(cg[w], cp.get(w, 0)) for w in cg)

    # Handle empty cases
    if len(p) == 0 and len(g) == 0:
        return 1.0, 1.0  # both empty strings match perfectly

    precision = common / len(p) if p else 0.0
    recall = common / len(g) if g else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    em = 1.0 if " ".join(g) == " ".join(p) else 0.0
    return f1, em


def _read_jsonl(path: Path) -> List[Dict]:
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser(description='Evaluate answer quality via F1 and EM')
    ap.add_argument('--qa', required=True, help='Path to qa_pairs.jsonl (gold)')
    ap.add_argument('--pred', required=True, help='Path to predictions.jsonl ({"id":..., "prediction":...})')
    ap.add_argument('--out', required=True, help='Output directory for evaluation artifacts')
    args = ap.parse_args()

    qa = _read_jsonl(Path(args.qa))
    pred = _read_jsonl(Path(args.pred))

    # Build lookup for predictions by id
    pred_map: Dict[str, str] = {}
    for p in pred:
        pid = str(p.get('id'))
        pred_map[pid] = p.get('prediction', '')

    rows = []
    f1s = []
    ems = []

    for r in qa:
        qid = str(r.get('id'))
        gold = r.get('answer', '')
        pred_text = pred_map.get(qid, '')
        f1, em = _f1_em(gold, pred_text)
        f1s.append(f1)
        ems.append(em)
        rows.append({
            'id': qid,
            'question': r.get('question'),
            'gold': gold,
            'pred': pred_text,
            'f1': f1,
            'em': em,
        })

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-question
    (out_dir / 'per_question.jsonl').write_text(
        '\n'.join(json.dumps(x, ensure_ascii=False) for x in rows),
        encoding='utf-8'
    )

    # Summary
    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value'])
        w.writerow(['F1', f"{float(np.mean(f1s)):.6f}"])
        w.writerow(['EM', f"{float(np.mean(ems)):.6f}"])

    print(f"[DONE] Answer metrics -> {out_dir}  F1={float(np.mean(f1s)):.6f}  EM={float(np.mean(ems)):.6f}")


if __name__ == '__main__':
    main()