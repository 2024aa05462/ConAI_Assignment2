#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gradio UI for Hybrid RAG (optional minimal app)
"""

import json
from pathlib import Path
from typing import List, Dict

import gradio as gr
import rrf_retrieve as RRF
import generate_answer as GA

# Simple stateful components
_dense_model_cache = {}


def ensure_dense_model(name: str):
    m = _dense_model_cache.get(name)
    if m is None:
        m = RRF.get_st_model(name)
        _dense_model_cache[name] = m
    return m


def pipeline(query: str, dense_backend: str, faiss_index_dir: str, chroma_dir: str, bm25_index_dir: str,
             dense_model: str, topk_dense: int, topk_sparse: int, k_rrf: int, topn_fuse: int,
             gen_model: str, max_input_tokens: int, max_new_tokens: int, temperature: float, top_p: float, top_k: int):
    if not query.strip():
        return "Please enter a query.", []

    # Dense
    model = ensure_dense_model(dense_model)
    qvec = RRF.embed_and_normalize(model, [query])

    if dense_backend == 'faiss':
        import faiss, json
        index = faiss.read_index(str(Path(faiss_index_dir) / 'index.faiss'))
        meta = json.loads((Path(faiss_index_dir) / 'meta.json').read_text(encoding='utf-8'))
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
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
        coll = client.get_collection('wikipedia_chunks')
        out = coll.query(query_embeddings=[qvec[0].tolist()], n_results=int(topk_dense), include=['documents','metadatas','distances'])
        dense_hits = []
        for i in range(len(out['ids'][0])):
            m = out['metadatas'][0][i]
            doc = out['documents'][0][i]
            dense_hits.append({
                'doc_id': i,
                'score': None,
                'chunk_id': m.get('chunk_id'),
                'title': m.get('title'),
                'url': m.get('url'),
                'chunk_index': m.get('chunk_index'),
                'total_chunks': m.get('total_chunks'),
                'text': doc,
            })

    # Sparse
    bm25_hits = RRF.bm25_topk(Path(bm25_index_dir), query, int(topk_sparse), use_stopwords=True)

    fused = RRF.rrf_fuse(dense_hits, bm25_hits, k_rrf=int(k_rrf), topn=int(topn_fuse))

    # Write fused to temp and generate
    tmp_out = Path("data/indexes/rrf/_gradio_fused.json")
    tmp_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out.write_text(json.dumps(fused, ensure_ascii=False), encoding='utf-8')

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
        out_path=None,
    )
    # Return answer plus a compact display list
    display = []
    for r in fused:
        display.append({
            'rrf_score': round(r['rrf_score'], 4),
            'dense_rank': r.get('dense_rank'),
            'sparse_rank': r.get('sparse_rank'),
            'title': r.get('title'),
            'url': r.get('url'),
            'chunk_id': r.get('chunk_id'),
        })
    return answer, display


def build_ui():
    with gr.Blocks(title="Hybrid RAG UI") as demo:
        gr.Markdown("# 🔎 Hybrid RAG (Dense + Sparse + RRF + Generation)")
        with gr.Row():
            with gr.Column(scale=2):
                query = gr.Textbox(label="Query", lines=4, placeholder="Ask a question...")
                with gr.Accordion("Retrieval Settings", open=False):
                    dense_backend = gr.Dropdown(["faiss", "chroma"], value="faiss", label="Dense backend")
                    faiss_index_dir = gr.Textbox(value="data/indexes/faiss", label="FAISS index dir")
                    chroma_dir = gr.Textbox(value="data/indexes/chroma", label="Chroma dir")
                    bm25_index_dir = gr.Textbox(value="data/indexes/bm25", label="BM25 index dir")
                    dense_model = gr.Textbox(value="all-MiniLM-L6-v2", label="Dense model (ST)")
                    topk_dense = gr.Slider(1, 200, value=20, step=1, label="Top-K Dense")
                    topk_sparse = gr.Slider(1, 200, value=50, step=1, label="Top-K Sparse")
                    k_rrf = gr.Slider(1, 200, value=60, step=1, label="k (RRF)")
                    topn_fuse = gr.Slider(1, 50, value=10, step=1, label="Top-N Fused")
                with gr.Accordion("Generation Settings", open=False):
                    gen_model = gr.Textbox(value="google/flan-t5-base", label="Generator model")
                    max_input_tokens = gr.Slider(256, 8192, value=3000, step=64, label="Max input tokens")
                    max_new_tokens = gr.Slider(32, 1024, value=256, step=32, label="Max new tokens")
                    temperature = gr.Slider(0.0, 1.5, value=0.3, step=0.05, label="Temperature")
                    top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.01, label="Top-p")
                    top_k = gr.Slider(0, 200, value=50, step=1, label="Top-k")
                run = gr.Button("Retrieve & Generate")
            with gr.Column():
                answer = gr.Textbox(label="Answer", lines=12)
                table = gr.Dataframe(headers=["rrf_score","dense_rank","sparse_rank","title","url","chunk_id"], wrap=True)
        run.click(
            pipeline,
            inputs=[query, dense_backend, faiss_index_dir, chroma_dir, bm25_index_dir, dense_model, topk_dense, topk_sparse, k_rrf, topn_fuse, gen_model, max_input_tokens, max_new_tokens, temperature, top_p, top_k],
            outputs=[answer, table],
        )
    return demo


if __name__ == '__main__':
    demo = build_ui()
    demo.launch()
