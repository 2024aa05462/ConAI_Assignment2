#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit UI for Hybrid RAG (Dense + Sparse + RRF + Generation)
Displays: query input, generated answer, top retrieved chunks with sources,
dense/sparse/RRF ranks & scores, and response times.
"""

import json
import time
from pathlib import Path
from typing import Dict, List

import streamlit as st

# Import pipeline utilities from existing project files
import rrf_retrieve as RRF
import generate_answer as GA

# Optional dense retrieval helper (FAISS metadata reading)

st.set_page_config(page_title="Hybrid RAG UI", layout="wide")

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("Retrieval Settings")
dense_backend = st.sidebar.selectbox("Dense backend", ["faiss", "chroma"], index=0)
faiss_index_dir = st.sidebar.text_input("FAISS index dir", value="data/indexes/faiss")
chroma_dir = st.sidebar.text_input("Chroma persistence dir", value="data/indexes/chroma")
dense_model = st.sidebar.text_input("Sentence-Transformers model", value="all-MiniLM-L6-v2")

topk_dense = st.sidebar.number_input("Top-K Dense", min_value=1, max_value=200, value=20, step=1)
bm25_index_dir = st.sidebar.text_input("BM25 index dir", value="data/indexes/bm25")
topk_sparse = st.sidebar.number_input("Top-K Sparse", min_value=1, max_value=200, value=50, step=1)

st.sidebar.subheader("Fusion (RRF)")
k_rrf = st.sidebar.number_input("k (RRF)", min_value=1, max_value=500, value=60)
topn_fuse = st.sidebar.number_input("Top-N fused", min_value=1, max_value=50, value=10)

st.sidebar.header("Generation Settings")
gen_model = st.sidebar.text_input("Generator model", value="google/flan-t5-base")
max_input_tokens = st.sidebar.number_input("Max input tokens", min_value=256, max_value=8192, value=3000, step=64)
max_new_tokens = st.sidebar.number_input("Max new tokens", min_value=32, max_value=1024, value=256, step=32)
temperature = st.sidebar.slider("Temperature", 0.0, 1.5, 0.3, 0.05)
top_p = st.sidebar.slider("Top-p", 0.1, 1.0, 0.95, 0.01)
top_k = st.sidebar.number_input("Top-k", min_value=0, max_value=200, value=50)

st.sidebar.caption("Note: Ensure indexes are built before querying.")
reorder_by_overlap = st.sidebar.checkbox("Reorder by query-keyword overlap", value=True)
trim_per_block = st.sidebar.number_input("Trim tokens per chunk", min_value=0, max_value=512, value=160, step=16)

# Decoding controls
st.sidebar.subheader("Decoding Controls")
# For T5-base, prefer beam search (deterministic) over sampling
use_beams = st.sidebar.checkbox("Use beam search (recommended for T5)", value=True)
num_beams = st.sidebar.number_input("num_beams", min_value=1, max_value=8, value=4, step=1)
min_new_tokens = st.sidebar.number_input("min_new_tokens", min_value=0, max_value=1024, value=64, step=16)
no_repeat_ngram_size = st.sidebar.number_input("no_repeat_ngram_size", min_value=0, max_value=10, value=3, step=1)
length_penalty = st.sidebar.number_input("length_penalty", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
repetition_penalty = st.sidebar.number_input("repetition_penalty", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
early_stopping = st.sidebar.checkbox("early_stopping", value=True)



# -----------------------------
# Caching loaders
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_dense_model(name: str):
    return RRF.get_st_model(name)

@st.cache_resource(show_spinner=False)
def load_faiss(index_dir: str):
    import faiss, json
    index = faiss.read_index(str(Path(index_dir) / 'index.faiss'))
    meta = json.loads((Path(index_dir) / 'meta.json').read_text(encoding='utf-8'))
    return index, meta

@st.cache_resource(show_spinner=False)
def load_chroma(chroma_dir: str):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
    coll = client.get_collection('wikipedia_chunks')
    return client, coll

@st.cache_resource(show_spinner=False)
def load_bm25(index_dir: str):
    return RRF.load_bm25_index(Path(index_dir))

@st.cache_resource(show_spinner=False)
def load_generator(model_name: str):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
    mtype = GA.detect_model_type(model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    if mtype == 'causal' and tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    if mtype == 'seq2seq':
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)
    return tok, model, mtype

# -----------------------------
# Main UI
# -----------------------------
st.title("🔎 Hybrid RAG: Dense + Sparse + RRF + Generation")
query = st.text_area("Enter your query", height=100, placeholder="e.g., What are stabilizer codes in quantum error correction?")
run = st.button("Retrieve & Generate", type="primary")

# Layout columns
col_answer, col_chunks = st.columns([1.1, 1])

if run:
    if not query.strip():
        st.warning("Please enter a query.")
        st.stop()

    # ---------------- Retrieval ----------------
    t0 = time.time()

    # Dense
    model = load_dense_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])

    if dense_backend == 'faiss':
        index, meta = load_faiss(faiss_index_dir)
        import numpy as np
        D, I = index.search(qvec, int(topk_dense))
        dense_hits = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx == -1:
                continue
            m = meta[idx]
            dense_hits.append({
                'doc_id': idx,
                'score': float(score),
                'chunk_id': m['chunk_id'],
                'title': m['title'],
                'url': m['url'],
                'chunk_index': m['chunk_index'],
                'total_chunks': m['total_chunks'],
                'text': m['text'],
            })
    else:
        client, coll = load_chroma(chroma_dir)
        out = coll.query(query_embeddings=[qvec[0].tolist()], n_results=int(topk_dense), include=['documents','metadatas','distances'])
        dense_hits = []
        for i in range(len(out['ids'][0])):
            m = out['metadatas'][0][i]
            doc = out['documents'][0][i]
            dense_hits.append({
                'doc_id': i,
                'score': None,  # rank will drive fusion
                'chunk_id': m.get('chunk_id'),
                'title': m.get('title'),
                'url': m.get('url'),
                'chunk_index': m.get('chunk_index'),
                'total_chunks': m.get('total_chunks'),
                'text': doc,
            })

    # Sparse (BM25)
    postings, docmeta, stats = load_bm25(bm25_index_dir)
    bm25_results = RRF.bm25_topk(Path(bm25_index_dir), query, int(topk_sparse), use_stopwords=True)

    # Build lookup maps for display of raw scores
    dense_score_map = {h['chunk_id']: h.get('score') for h in dense_hits}
    sparse_score_map = {h['chunk_id']: h.get('score') for h in bm25_results}

    # RRF fuse
    fused = RRF.rrf_fuse(dense_hits, bm25_results, k_rrf=int(k_rrf), topn=int(topn_fuse))

    t1 = time.time()
    retrieval_time = t1 - t0

    # ---------------- Generation ----------------
    # Write fused to a temp JSON for generator (re-uses generate_answer API cleanly)
    tmp_out = Path("data/indexes/rrf/_latest_fused.json")
    tmp_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out.write_text(json.dumps(fused, ensure_ascii=False), encoding='utf-8')

    t2 = time.time()
    answer = GA.generate_answer(
        model_name=gen_model,
        query=query,
        fused_path=tmp_out,
        max_input_tokens=int(max_input_tokens),
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        system_prompt=None,
        # out_path=None,

        out_path=Path("data/answers/_streamlit_latest.json"),
        reorder_by_overlap=reorder_by_overlap,
        trim_per_block=int(trim_per_block),

        min_new_tokens=int(min_new_tokens),
        num_beams=int(num_beams) if use_beams else None,
        no_repeat_ngram_size=int(no_repeat_ngram_size) if no_repeat_ngram_size > 0 else None,
        length_penalty=float(length_penalty),
        repetition_penalty=float(repetition_penalty) if repetition_penalty > 0 else None,
        early_stopping=bool(early_stopping),

    )
    t3 = time.time()
    generation_time = t3 - t2

    # ---------------- Display ----------------
    with col_answer:
        st.subheader("Answer")
        st.write(answer)
        st.caption(f"Retrieval: {retrieval_time:.2f}s · Generation: {generation_time:.2f}s · Total: {(t3 - t0):.2f}s")
    try:
        out_meta_path = Path("data/answers/_streamlit_latest.json")
        if out_meta_path.exists():
            meta = json.loads(out_meta_path.read_text(encoding='utf-8'))
            used = meta.get('used_chunks', [])
            st.caption(f"Packed {len(used)} chunk(s) into the prompt.")
    except Exception:
        pass
    with col_chunks:
        st.subheader("Top Fused Chunks (RRF)")
        for rank, item in enumerate(fused, 1):
            with st.expander(f"[{rank}] RRF={item['rrf_score']:.4f} · dense_rank={item['dense_rank']} · sparse_rank={item['sparse_rank']}"):
                st.markdown(f"**{item['title']}**")
                if item.get('url'):
                    st.markdown(f"Source: {item['url']}")
                st.write(item['text'][:1200] + ('...' if len(item['text']) > 1200 else ''))
                cid = item['chunk_id']
                dr = item.get('dense_rank')
                sr = item.get('sparse_rank')
                ds = dense_score_map.get(cid)
                ss = sparse_score_map.get(cid)
                st.caption(f"chunk {item['chunk_index']}/{item['total_chunks']} · dense_score={ds} · bm25_score={ss}")



