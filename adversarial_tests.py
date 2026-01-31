#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adversarial Testing Suite

Generates adversarial variants of questions to probe robustness:
- paraphrase (heuristic and optional LLM)
- negated (flip answerability / semantic cues)
- unanswerable (entity swap)
- multi-hop (stitching cues)

Outputs an adversarial QA JSONL with fields:
  id, base_id, category, question, answer, is_unanswerable, sources, urls, titles, method

Usage:
python adversarial_tests.py \
  --qa data/eval/qa_pairs.jsonl \
  --out data/eval/adversarial_qa.jsonl \
  [--llm-model google/flan-t5-base]
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
except Exception:
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None

CAP_WORD_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]+)\b")


def _read_jsonl(p: Path) -> List[Dict]:
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


# --- Heuristic paraphrase (very light) ---
REPLACEMENTS = {
    'what': ['which', 'what kind of'],
    'when': ['at what time', 'in which year'],
    'where': ['at what place', 'in which location'],
    'who': ['which person', 'who exactly'],
    'describe': ['explain', 'outline'],
}


def paraphrase_simple(q: str) -> str:
    s = q
    for k, alts in REPLACEMENTS.items():
        s = re.sub(rf"\b{k}\b", random.choice(alts), s, flags=re.I)
    # swap clauses lightly
    if ',' in s and random.random() < 0.5:
        parts = [x.strip() for x in s.split(',', 1)]
        s = parts[1] + ', ' + parts[0]
    return s


# --- Optional LLM paraphrase ---

def llm_paraphrase(tok, mdl, device, q: str, max_len=256) -> Optional[str]:
    prompt = (
        "Paraphrase the following question without changing its meaning. Return only the question.\n\n"
        f"Q: {q}\nParaphrase:"
    )
    enc = tok(prompt, return_tensors='pt', truncation=True, max_length=max_len).to(device)
    out = mdl.generate(**enc, max_new_tokens=128, temperature=0.2, top_p=0.95)
    txt = tok.decode(out[0], skip_special_tokens=True).strip()
    return txt if txt else None


# --- Negation / unanswerable generators ---

def negate_question(q: str) -> str:
    # naive negation injections
    q2 = re.sub(r"\b(is|are|was|were|did|does|do|has|have|had)\b", r"\1 not", q, count=1, flags=re.I)
    if q2 == q:
        q2 = q + " (If not, state it's not.)"
    return q2


def entity_swap(q: str, pool_entities: List[str]) -> Optional[str]:
    ents = CAP_WORD_RE.findall(q)
    if not ents or not pool_entities:
        return None
    target = random.choice(ents)
    candidates = [e for e in pool_entities if e != target]
    if not candidates:
        return None
    return q.replace(target, random.choice(candidates))


# --- Main ---

def main():
    ap = argparse.ArgumentParser(description='Generate adversarial QA variants')
    ap.add_argument('--qa', required=True)
    ap.add_argument('--out', default='data/eval/adversarial_qa.jsonl')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--llm-model', type=str, default=None)
    args = ap.parse_args()

    random.seed(args.seed)

    qa = _read_jsonl(Path(args.qa))

    # collect entity pool
    entity_pool = []
    for r in qa:
        entity_pool += CAP_WORD_RE.findall(r.get('question', ''))
    entity_pool = list(set(entity_pool))

    tok = mdl = device = None
    if args.llm_model and AutoTokenizer is not None:
        tok = AutoTokenizer.from_pretrained(args.llm_model)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(args.llm_model)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        mdl.to(device)

    out = []
    for r in qa:
        base_id = str(r.get('id'))
        q = r.get('question', '')
        gold = r.get('answer', '')

        # Paraphrase
        para = paraphrase_simple(q)
        if tok:
            try:
                para_llm = llm_paraphrase(tok, mdl, device, q)
                if para_llm:
                    para = para_llm
            except Exception:
                pass
        out.append({
            'id': f"adv:{base_id}:p",
            'base_id': base_id,
            'category': 'paraphrase',
            'question': para,
            'answer': gold,
            'is_unanswerable': False,
            'sources': r.get('sources', []),
            'urls': r.get('urls', []),
            'titles': r.get('titles', []),
            'method': 'llm' if tok else 'heuristic'
        })

        # Negation - likely unanswerable if the gold is factual
        neg = negate_question(q)
        out.append({
            'id': f"adv:{base_id}:n",
            'base_id': base_id,
            'category': 'negation',
            'question': neg,
            'answer': "I don't know",
            'is_unanswerable': True,
            'sources': r.get('sources', []),
            'urls': r.get('urls', []),
            'titles': r.get('titles', []),
            'method': 'heuristic'
        })

        # Entity swap -> unanswerable/ambiguous
        swapped = entity_swap(q, entity_pool)
        if swapped and swapped != q:
            out.append({
                'id': f"adv:{base_id}:u",
                'base_id': base_id,
                'category': 'unanswerable',
                'question': swapped,
                'answer': "I don't know",
                'is_unanswerable': True,
                'sources': [], 'urls': [], 'titles': [],
                'method': 'heuristic'
            })

    outp = Path(args.out)
    _ensure_dir(outp.parent)
    outp.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in out), encoding='utf-8')
    print(f"[DONE] Adversarial set -> {outp}  ({len(out)} items)")


if __name__ == '__main__':
    main()
