
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate an answer using an open-source LLM (Flan-T5-base, DistilGPT2, Llama-2, etc.)
by concatenating the RRF-fused top-N chunks with the query, under a token budget.

Hardened:
- Robust max-length detection using tokenizer + model.config.
- Token-budgeted packing (pop blocks until prompt fits).
- Tokenizer-level truncation (truncation=True, max_length=limit).
- Final strict clamp of input_ids/attention_mask to encoder limit (2D only).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

# --- add near imports ---
import re

def _keywords(text: str) -> set:
    toks = re.findall(r"[a-zA-Z0-9]+", text.lower())
    stop = {"the","a","an","and","or","of","to","in","on","for","with","as","is","are","was","were"}
    return {t for t in toks if len(t) > 2 and t not in stop}

def _overlap_score(query: str, chunk_text: str) -> int:
    qk = _keywords(query)
    ck = _keywords(chunk_text)
    return len(qk & ck)

def _trim_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    if max_tokens is None or max_tokens <= 0:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=max_tokens)
    return tokenizer.decode(ids, skip_special_tokens=True)

def load_fused(path: Path) -> List[Dict]:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError('Fused JSON must be a list of result objects')
    return data


def detect_model_type(model_name: str) -> str:
    name = model_name.lower()
    if 't5' in name or 'flan' in name:
        return 'seq2seq'
    return 'causal'


def format_context_items(items: List[Dict]) -> List[str]:
    formatted = []
    for i, it in enumerate(items, 1):
        title = it.get('title') or ''
        url = it.get('url') or ''
        text = it.get('text') or ''
        formatted.append(f"[{i}] {title} — {url}\n{text}")
    return formatted


def build_prompt_seq2seq(query: str, context_blocks: List[str], system_prompt: str = None) -> str:
    sys_default = (
        "You are a helpful assistant. Answer the question using ONLY the provided context. "
        "If the answer is not in the context, reply with: I don't know. Be concise and cite the source indices in brackets like [1], [2] when relevant."
    )
    sys = system_prompt or sys_default
    context = "\n\n".join(context_blocks)
    prompt = (
        f"{sys}\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        f"Answer:"
    )
    return prompt


def build_prompt_causal(query: str, context_blocks: List[str], system_prompt: str = None) -> str:
    sys_default = (
        "System: You are a helpful assistant. Answer the user using ONLY the provided context. "
        "If unknown, say: I don't know. Be concise and cite source indices like [1], [2]."
    )
    sys = system_prompt or sys_default
    context = "\n\n".join(context_blocks)
    prompt = (
        f"{sys}\n\n"
        f"User: Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        f"Assistant:"
    )
    return prompt


def _get_encoder_limit(tokenizer, model) -> int:
    # Prefer tokenizer.model_max_length when reasonable, else model.config.max_position_embeddings
    tmax = getattr(tokenizer, 'model_max_length', None)
    if tmax is not None and tmax < 10**6:
        return int(tmax)
    cmax = getattr(getattr(model, 'config', None), 'max_position_embeddings', None)
    if cmax is not None:
        return int(cmax)
    # Conservative fallback
    return 2048


def pack_context(tokenizer, prompt_builder, query: str, fused: List[Dict],
                 encoder_limit: int, reserve_new_tokens: int, system_prompt: str = None) -> Tuple[str, List[Dict]]:
    """Greedy pack context blocks, ensuring final tokenized prompt length <= encoder_limit - reserve_new_tokens"""
    formatted_blocks = format_context_items(fused)
    selected_blocks: List[str] = []
    selected_items: List[Dict] = []

    budget = max(0, encoder_limit - reserve_new_tokens)

    # Helper that returns token count with truncation to avoid max-length warnings
    def count_tokens(s: str) -> int:
        return len(
            tokenizer.encode(
                s,
                add_special_tokens=True,
                truncation=True,
                max_length=encoder_limit,
            )
        )

    for block, item in zip(formatted_blocks, fused):
        trial_blocks = selected_blocks + [block]
        trial_prompt = prompt_builder(query, trial_blocks, system_prompt)
        tlen = count_tokens(trial_prompt)
        if tlen <= budget:
            selected_blocks.append(block)
            selected_items.append(item)
        else:
            break

    final_prompt = prompt_builder(query, selected_blocks, system_prompt)

    # Extra safety: pop until it fits in case of tokenizer quirks
    while count_tokens(final_prompt) > budget and selected_blocks:
        selected_blocks.pop()
        selected_items.pop()
        final_prompt = prompt_builder(query, selected_blocks, system_prompt)

    return final_prompt, selected_items


def generate_answer(model_name: str, query: str, fused_path: Path, max_input_tokens: int, max_new_tokens: int,
                    temperature: float, top_p: float, top_k: int, system_prompt: str = None, out_path: Path = None,
                    strict_truncate: bool = True,reorder_by_overlap: bool = True,trim_per_block: int | None = 160,
                    min_new_tokens: int = 64,
                    num_beams: int | None = None,
                    no_repeat_ngram_size: int | None = 3,
                    length_penalty: float | None = 1.0,
                    repetition_penalty: float | None = None,
                    early_stopping: bool | None = True
):
    fused = load_fused(fused_path)
    if not fused:
        raise ValueError(...)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    fused = load_fused(fused_path)
    if not fused:
        raise ValueError('Fused results are empty. Run rrf_retrieve.py first or provide a non-empty file.')

    mtype = detect_model_type(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # For GPT-style tokenizers with no pad token, use eos as pad
    if mtype == 'causal' and tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Reorder by query-keyword overlap (descending) ---
    if reorder_by_overlap:
        for it in fused:
            it["_kw_score"] = _overlap_score(query, it.get("text", ""))
        fused.sort(key=lambda x: x.get("_kw_score", 0), reverse=True)

    # --- Trim each block to conserve encoder budget ---
    if trim_per_block is not None and trim_per_block > 0:
        trimmed = []
        for it in fused:
            it2 = dict(it)
            it2["text"] = _trim_to_tokens(tokenizer, it.get("text", ""), int(trim_per_block))
            trimmed.append(it2)
        fused = trimmed

    if mtype == 'seq2seq':
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)

    model.to(device)
    model.eval()

    encoder_limit = _get_encoder_limit(tokenizer, model)
    effective_encoder_limit = min(int(max_input_tokens), int(encoder_limit))

    prompt_builder = build_prompt_seq2seq if mtype == 'seq2seq' else build_prompt_causal
    prompt, used_items = pack_context(
        tokenizer,
        prompt_builder,
        query=query,
        fused=fused,
        encoder_limit=effective_encoder_limit,
        reserve_new_tokens=int(max_new_tokens),
        system_prompt=system_prompt,
    )

    # --- Tokenizer-level truncation to avoid > limit ---
    enc = tokenizer(
        prompt,
        return_tensors='pt',
        add_special_tokens=True,
        truncation=True,
        max_length=effective_encoder_limit,   # the key line to prevent 551 > 512 etc.
    )
    input_ids = enc['input_ids']                    # (1, L)
    attention_mask = enc.get('attention_mask', None)  # (1, L) or None

    # Final strict clamp (2D, slice on dim=1) — belt & suspenders
    if input_ids.shape[-1] > effective_encoder_limit:
        input_ids = input_ids[:, :effective_encoder_limit]
        if attention_mask is not None:
            attention_mask = attention_mask[:, :effective_encoder_limit]

    if strict_truncate and input_ids.shape[-1] > effective_encoder_limit:
        input_ids = input_ids[:, :effective_encoder_limit]
        if attention_mask is not None:
            attention_mask = attention_mask[:, :effective_encoder_limit]

    inputs = {'input_ids': input_ids.to(device)}
    if attention_mask is not None:
        inputs['attention_mask'] = attention_mask.to(device)

    # Generation args
    gen_kwargs = dict(
        max_new_tokens=int(max_new_tokens),
        temperature=max(0.0, float(temperature)),
        top_p=float(top_p),
        do_sample=(float(temperature) > 0.0),
        min_new_tokens=max(0, int(min_new_tokens)),
    )

    # Apply seq2seq-friendly defaults if none provided
    if num_beams is not None and int(num_beams) > 0:
        gen_kwargs["num_beams"] = int(num_beams)
        # When using beams, sampling is typically off
        gen_kwargs["do_sample"] = False

    if no_repeat_ngram_size is not None:
        gen_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)

    if length_penalty is not None:
        gen_kwargs["length_penalty"] = float(length_penalty)

    if repetition_penalty is not None:
        gen_kwargs["repetition_penalty"] = float(repetition_penalty)

    if early_stopping is not None:
        gen_kwargs["early_stopping"] = bool(early_stopping)

    if top_k is not None and int(top_k) > 0:
        gen_kwargs['top_k'] = int(top_k)

    with torch.no_grad():
        if mtype == 'seq2seq':
            output = model.generate(**inputs, **gen_kwargs)
        else:
            output = model.generate(**inputs, **gen_kwargs, pad_token_id=tokenizer.pad_token_id)

    out_text = tokenizer.decode(output[0], skip_special_tokens=True)

    # For causal LMs, decoded output may include the prompt; remove it
    if mtype == 'causal':
        prompt_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
        if out_text.startswith(prompt_text):
            out_text = out_text[len(prompt_text):].lstrip()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'query': query,
            'model': model_name,
            'encoder_limit': encoder_limit,
            'effective_encoder_limit': effective_encoder_limit,
            'max_new_tokens': max_new_tokens,
            'temperature': temperature,
            'top_p': top_p,
            'top_k': top_k,
            'used_chunks': [
                {
                    'chunk_id': it.get('chunk_id'),
                    'title': it.get('title'),
                    'url': it.get('url'),
                    'dense_rank': it.get('dense_rank'),
                    'sparse_rank': it.get('sparse_rank'),
                } for it in used_items
            ],
            'answer': out_text,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    return out_text


def main():
    ap = argparse.ArgumentParser(description='Generate an answer from fused chunks using an open-source LLM')
    ap.add_argument('--query', required=True, help='User question')
    ap.add_argument('--fused', required=True, help='Path to RRF-fused JSON (from rrf_retrieve.py --out-json)')
    ap.add_argument('--model', default='google/flan-t5-base', help='HF model name (e.g., google/flan-t5-base, distilgpt2)')
    ap.add_argument('--max-input-tokens', type=int, default=3000)
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--temperature', type=float, default=0.3)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--system-prompt', type=str, default=None)
    ap.add_argument('--out', type=str, default=None, help='Optional path to write a JSON with answer + metadata')
    ap.add_argument('--no-strict-truncate', action='store_true', help='Disable hard token-level truncation (not recommended)')
    args = ap.parse_args()

    answer = generate_answer(
        model_name=args.model,
        query=args.query,
        fused_path=Path(args.fused),
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        system_prompt=args.system_prompt,
        out_path=Path(args.out) if args.out else None,
        strict_truncate=(not args.no_strict_truncate),
    )
    print("\n=== ANSWER ===\n" + answer)


if __name__ == '__main__':
    main()
