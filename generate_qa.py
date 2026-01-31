#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Evaluation – Question Generation

Generate ~N Q&A pairs from your Wikipedia corpus (chunks.jsonl) using:
  1) Template-based extraction (factual, comparative-from-years, simple multi-hop)
  2) Optional LLM (e.g., Flan-T5-base) to create inferential and richer questions

Categories produced: factual, comparative, inferential, multi-hop
Each record includes: question, answer (ground truth), sources (chunk_ids), urls, titles, category, method, and timestamp.

Usage examples:

# Minimal (template-only) – no LLM, 100 QAs
python generate_qa.py \
  --chunks data/runs/<timestamp>/chunks.jsonl \
  --out data/eval/qa_pairs.jsonl \
  --total 100

# With LLM for inferential questions
python generate_qa.py \
  --chunks data/runs/<timestamp>/chunks.jsonl \
  --out data/eval/qa_pairs.jsonl \
  --total 100 \
  --llm-model google/flan-t5-base \
  --inferential 30

You can override per-category counts; defaults sum to --total.
"""

import argparse
import json
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
except Exception:
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None


@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    text: str


def load_chunks(path: Path) -> List[Chunk]:
    items: List[Chunk] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            items.append(Chunk(
                chunk_id=rec['chunk_id'],
                url=rec['url'],
                title=rec.get('title',''),
                text=rec['text']
            ))
    return items


# ---------------------------
# Helpers: sentence splitting & cleaning
# ---------------------------
SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[str]:
    sents = SPLIT_RE.split(text)
    # Basic clean
    out = []
    for s in sents:
        s = s.strip()
        if len(s) < 20:
            continue
        out.append(s)
    return out


# ---------------------------
# Template-based factual QA
# ---------------------------
# A few simple patterns for Who/What/When/Where from sentences
PAT_WHAT_IS = re.compile(r"^([A-Z][A-Za-z0-9\-()'\s]{2,}?)\s+is\s+an?\s+([^\.;]{5,})[\.;]$")
PAT_WHAT_ARE = re.compile(r"^([A-Z][A-Za-z0-9\-()'\s]{2,}?)\s+are\s+([^\.;]{5,})[\.;]$")
PAT_WHO_IS = re.compile(r"^([A-Z][A-Za-z0-9\-()'\s]{2,}?)\s+is\s+(?:a|an)\s+([^\.;]{5,})[\.;]$")
PAT_WHEN = re.compile(r"\b(in|on|by|around)\s+(\d{3,4})\b")
PAT_WHERE = re.compile(r"\b(in|at|near|from)\s+([A-Z][A-Za-z\-()'\s]{2,})\b")


def derive_factual_qas(sent: str) -> List[Tuple[str,str,str]]:
    """Return list of (category, question, answer) from one sentence."""
    out: List[Tuple[str,str,str]] = []

    m = PAT_WHAT_IS.match(sent)
    if m:
        subj, desc = m.group(1).strip(), m.group(2).strip()
        q = f"What is {subj}?"
        a = desc.rstrip('.').strip()
        out.append(("factual", q, a))

    m = PAT_WHAT_ARE.match(sent)
    if m:
        subj, desc = m.group(1).strip(), m.group(2).strip()
        q = f"What are {subj}?"
        a = desc.rstrip('.').strip()
        out.append(("factual", q, a))

    m = PAT_WHO_IS.match(sent)
    if m:
        subj, role = m.group(1).strip(), m.group(2).strip()
        q = f"Who is {subj}?"
        a = role.rstrip('.').strip()
        out.append(("factual", q, a))

    # When-question if a 3-4 digit year appears
    m = PAT_WHEN.search(sent)
    if m:
        year = m.group(2)
        # derive a subject phrase naive: take leading 6 words
        head = ' '.join(sent.split()[:6])
        q = f"When did the following occur: '{head} ...'?"
        a = year
        out.append(("factual", q, a))

    # Where-question heuristic
    m = PAT_WHERE.search(sent)
    if m:
        place = m.group(2).strip()
        head = ' '.join(sent.split()[:6])
        q = f"Where did the following take place: '{head} ...'?"
        a = place
        out.append(("factual", q, a))

    return out


# ---------------------------
# Comparative QAs (year earlier/later)
# ---------------------------
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")


def extract_years(s: str) -> List[int]:
    return [int(y) for y in YEAR_RE.findall(s)]


def build_year_comparison(s1: str, s2: str) -> Optional[Tuple[str,str]]:
    y1s, y2s = extract_years(s1), extract_years(s2)
    if not y1s or not y2s:
        return None
    y1, y2 = y1s[0], y2s[0]
    subj1 = ' '.join(s1.split()[:8])
    subj2 = ' '.join(s2.split()[:8])
    q = f"Which occurred earlier: '{subj1} ...' or '{subj2} ...'?"
    a = f"'{subj1} ...' in {y1} is earlier than '{subj2} ...' in {y2}." if y1 < y2 else \
        f"'{subj2} ...' in {y2} is earlier than '{subj1} ...' in {y1}."
    return q, a


# ---------------------------
# Multi-hop QAs (simple stitching across 2 sentences same page)
# ---------------------------

def build_multihop(s1: str, s2: str) -> Optional[Tuple[str,str]]:
    # Build a why/how style requiring combining facts
    if len(s1.split()) < 8 or len(s2.split()) < 8:
        return None
    q = (
        "Using both statements, answer: "
        f"'{s1.strip()}' and '{s2.strip()}'. "
        "What conclusion can be drawn that is not explicit in either sentence alone?"
    )
    # For ground-truth, we stitch a plausible inference (simple heuristic)
    a = (
        "Together, the statements imply a relationship between their subjects; "
        "considering both suggests a causal/temporal/role link that is not evident from either alone."
    )
    return q, a


# ---------------------------
# LLM-based inferential QAs
# ---------------------------

def llm_prepare(model_name: str):
    if AutoTokenizer is None or AutoModelForSeq2SeqLM is None:
        raise RuntimeError("Transformers not installed. Install via requirements.txt.")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = 'cuda' if hasattr(torch, 'cuda') and torch.cuda.is_available() else 'cpu'
    mdl.to(device)
    return tok, mdl, device


def llm_generate_inferential(tok, mdl, device, context: str, max_len: int = 512) -> Optional[Tuple[str,str]]:
    prompt = (
        "You are a data curator. From the CONTEXT below, create ONE challenging QA pair.\n"
        "- The question must require inference beyond a single fact (inferential or multi-hop).\n"
        "- The answer must be concise, grounded ONLY in the context.\n"
        "Return JSON: {\"question\": str, \"answer\": str}.\n\n"
        f"CONTEXT:\n{context}\n\nOUTPUT:"
    )
    enc = tok(prompt, return_tensors='pt', truncation=True, max_length=max_len).to(device)
    out = mdl.generate(**enc, max_new_tokens=256, temperature=0.3, top_p=0.95)
    txt = tok.decode(out[0], skip_special_tokens=True)
    # Attempt JSON parse
    try:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            return None
        obj = json.loads(m.group(0))
        q = obj.get('question')
        a = obj.get('answer')
        if q and a:
            return q.strip(), a.strip()
    except Exception:
        return None
    return None


# ---------------------------
# Main generation
# ---------------------------

def main():
    ap = argparse.ArgumentParser(description='Generate automated QA pairs from Wikipedia chunks')
    ap.add_argument('--chunks', required=True)
    ap.add_argument('--out', default='data/eval/qa_pairs.jsonl')
    ap.add_argument('--total', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    # category quotas (will be adjusted to sum to total)
    ap.add_argument('--factual', type=int, default=40)
    ap.add_argument('--comparative', type=int, default=20)
    ap.add_argument('--inferential', type=int, default=20)
    ap.add_argument('--multihop', type=int, default=20)
    # LLM model (optional for inferential)
    ap.add_argument('--llm-model', type=str, default=None)
    args = ap.parse_args()

    random.seed(args.seed)

    chunks = load_chunks(Path(args.chunks))
    if len(chunks) == 0:
        raise SystemExit('No chunks found.')

    # Group by URL/title for diversity
    by_url: Dict[str, List[Chunk]] = defaultdict(list)
    for c in chunks:
        by_url[c.url].append(c)

    urls = list(by_url.keys())
    random.shuffle(urls)

    # Prepare LLM if requested
    tok = mdl = device = None
    if args.llm_model:
        tok, mdl, device = llm_prepare(args.llm_model)

    # Normalize quotas to sum to total
    quotas = {
        'factual': max(0, args.factual),
        'comparative': max(0, args.comparative),
        'inferential': max(0, args.inferential),
        'multihop': max(0, args.multihop),
    }
    scale = args.total / max(1, sum(quotas.values()))
    for k in quotas:
        quotas[k] = int(round(quotas[k] * scale))
    # Adjust rounding drift
    diff = args.total - sum(quotas.values())
    if diff != 0:
        quotas['factual'] += diff

    # Accumulators
    qa_records: List[Dict] = []
    ts = int(time.time())

    # ---------- Factual ----------
    need = quotas['factual']
    if need > 0:
        cand_urls = urls.copy()
        random.shuffle(cand_urls)
        for u in cand_urls:
            if need <= 0:
                break
            # pick a random chunk and sentence
            cc = random.choice(by_url[u])
            sents = split_sentences(cc.text)
            random.shuffle(sents)
            made_any = False
            for s in sents:
                qas = derive_factual_qas(s)
                for _, q, a in qas:
                    qa_records.append({
                        'id': f'qa:{ts}:{len(qa_records):05d}',
                        'category': 'factual',
                        'question': q,
                        'answer': a,
                        'sources': [cc.chunk_id],
                        'urls': [cc.url],
                        'titles': [cc.title],
                        'method': 'template',
                    })
                    need -= 1
                    made_any = True
                    if need <= 0:
                        break
                if need <= 0:
                    break
            # If no QA derived, continue to next URL

    # ---------- Comparative (years) ----------
    need = quotas['comparative']
    if need > 0:
        cand_urls = urls.copy()
        random.shuffle(cand_urls)
        for u in cand_urls:
            if need <= 0:
                break
            cc = random.choice(by_url[u])
            sents = split_sentences(cc.text)
            # Find a sentence with a year
            s_with_year = [s for s in sents if extract_years(s)]
            if len(s_with_year) < 1:
                continue
            # Compare with another random sentence (maybe from another URL)
            other_u = random.choice(urls)
            cc2 = random.choice(by_url[other_u])
            sents2 = split_sentences(cc2.text)
            s2_year = [s for s in sents2 if extract_years(s)]
            if not s2_year:
                continue
            s1 = random.choice(s_with_year)
            s2 = random.choice(s2_year)
            built = build_year_comparison(s1, s2)
            if not built:
                continue
            q, a = built
            qa_records.append({
                'id': f'qa:{ts}:{len(qa_records):05d}',
                'category': 'comparative',
                'question': q,
                'answer': a,
                'sources': [cc.chunk_id, cc2.chunk_id],
                'urls': [cc.url, cc2.url],
                'titles': [cc.title, cc2.title],
                'method': 'template',
            })
            need -= 1

    # ---------- Multi-hop (two sents same page) ----------
    need = quotas['multihop']
    if need > 0:
        cand_urls = urls.copy()
        random.shuffle(cand_urls)
        for u in cand_urls:
            if need <= 0:
                break
            # pick one page, two sentences from possibly different chunks
            cc1 = random.choice(by_url[u])
            cc2 = random.choice(by_url[u])
            s1s = split_sentences(cc1.text)
            s2s = split_sentences(cc2.text)
            if not s1s or not s2s:
                continue
            s1 = random.choice(s1s)
            s2 = random.choice(s2s)
            built = build_multihop(s1, s2)
            if not built:
                continue
            q, a = built
            qa_records.append({
                'id': f'qa:{ts}:{len(qa_records):05d}',
                'category': 'multihop',
                'question': q,
                'answer': a,
                'sources': [cc1.chunk_id, cc2.chunk_id],
                'urls': [cc1.url, cc2.url],
                'titles': [cc1.title, cc2.title],
                'method': 'template',
            })
            need -= 1

    # ---------- Inferential (LLM) ----------
    need = quotas['inferential']
    if need > 0:
        if not tok or not mdl:
            print('[WARN] --llm-model not provided; skipping inferential QAs.')
        else:
            # sample diverse contexts
            cand_urls = urls.copy()
            random.shuffle(cand_urls)
            for u in cand_urls:
                if need <= 0:
                    break
                cc = random.choice(by_url[u])
                # Keep context modest to fit encoder; trim ~400 tokens
                context = cc.text
                # tokenizer-based trimming
                ids = tok.encode(context, add_special_tokens=False, truncation=True, max_length=400)
                context_small = tok.decode(ids, skip_special_tokens=True)
                qa = llm_generate_inferential(tok, mdl, device, context_small)
                if not qa:
                    continue
                q, a = qa
                qa_records.append({
                    'id': f'qa:{ts}:{len(qa_records):05d}',
                    'category': 'inferential',
                    'question': q,
                    'answer': a,
                    'sources': [cc.chunk_id],
                    'urls': [cc.url],
                    'titles': [cc.title],
                    'method': 'llm',
                })
                need -= 1

    # If we still lack items (e.g., templates failed), top up with factual from random sentences
    while len(qa_records) < args.total:
        u = random.choice(urls)
        cc = random.choice(by_url[u])
        sents = split_sentences(cc.text)
        if not sents:
            continue
        s = random.choice(sents)
        qas = derive_factual_qas(s)
        if not qas:
            # fallback trivial Q&A
            head = ' '.join(s.split()[:10])
            q = f"What is described in this statement: '{head} ...'?"
            a = head
            qa_records.append({
                'id': f'qa:{ts}:{len(qa_records):05d}',
                'category': 'factual',
                'question': q,
                'answer': a,
                'sources': [cc.chunk_id],
                'urls': [cc.url],
                'titles': [cc.title],
                'method': 'fallback',
            })
        else:
            _, q, a = random.choice(qas)
            qa_records.append({
                'id': f'qa:{ts}:{len(qa_records):05d}',
                'category': 'factual',
                'question': q,
                'answer': a,
                'sources': [cc.chunk_id],
                'urls': [cc.url],
                'titles': [cc.title],
                'method': 'template',
            })

    # Write JSONL
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open('w', encoding='utf-8') as f:
        for rec in qa_records[:args.total]:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    # Print category breakdown
    cat_counts = defaultdict(int)
    for r in qa_records[:args.total]:
        cat_counts[r['category']] += 1
    print('[DONE] Wrote', args.total, 'QA pairs ->', outp)
    print('Category counts:', dict(cat_counts))


if __name__ == '__main__':
    main()
