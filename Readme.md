# Wikipedia Hybrid RAG Corpus Builder

This tool builds a 500-URL Wikipedia corpus for Hybrid RAG systems:

- **Fixed Set (200 URLs)**: Created once and stored in `data/fixed_urls.json`. Reused across runs.
- **Random Set (300 URLs)**: Sampled fresh on each run.
- **Extraction/Cleaning**: Fetches HTML via MediaWiki API, strips markup, tables, and boilerplate.
- **Chunking**: Token-based (200–400 tokens) with 50-token overlap, preserving metadata.

> **Note**: For precise tokenization, install `tiktoken`. If unavailable, a robust fallback approximates tokens using whitespace tokenization.

## Quick Start

```bash
# (Optional) Create and activate a virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies (uncomment tiktoken in requirements.txt for exact tokens)
pip install -r requirements.txt

# Run with defaults (creates fixed set if missing, then a new random set and chunks)
python build_wiki_corpus.py

# Example with overrides
python build_wiki_corpus.py   --fixed-size 200 --random-size 300   --min-words 200   --chunk-min 200 --chunk-max 400 --chunk-overlap 50   --tokenizer auto   --fixed-path data/fixed_urls.json   --outdir data/runs

# Force-refresh the fixed 200 URLs
python build_wiki_corpus.py --refresh-fixed
```

## Outputs
Each run creates a timestamped folder under `data/runs/`, for example:

```
data/
  fixed_urls.json                # Reusable 200-URL fixed set
  runs/
    2026-01-23_12-34-56Z/
      random_urls.json           # Fresh 300 URLs for this run
      corpus_urls.json           # 500 URLs (fixed + random) for this run
      chunks.jsonl               # One JSON object per chunk
      summary.csv                # Per-URL stats (tokens, chunks)
```

### `chunks.jsonl` record schema
```json
{
  "chunk_id": "wkp:8acb3f3f:00012",
  "source": "wikipedia",
  "url": "https://en.wikipedia.org/wiki/Alan_Turing",
  "title": "Alan Turing",
  "fixed": true,
  "chunk_index": 12,
  "total_chunks": 37,
  "text": "...chunk content...",
  "num_tokens": 348,
  "tokenizer": "tiktoken/cl100k_base"  
}
```

## Design Notes
- Uses MediaWiki API to sample random main-namespace pages and fetch HTML.
- Strips tables/infoboxes/navboxes/refs and collapses whitespace.
- Ensures **≥ 200 words** of clean text per accepted page.
- Skips disambiguation pages and stubs when detected.
- Deterministic, stable chunk IDs per (URL, index) using SHA-1.

## Tips for Diversity
Wikipedia random sampling naturally covers diverse topics. If you need curated diversity, seed from lists like:
- [Vital articles](https://en.wikipedia.org/wiki/Wikipedia:Vital_articles)
- [Featured articles](https://en.wikipedia.org/wiki/Wikipedia:Featured_articles)

You can modify `build_wiki_corpus.py` to blend curated sources with random sampling.




---

## Dense Vector Retrieval (FAISS / ChromaDB)

This adds sentence embedding + vector indexing over `chunks.jsonl`.


### Build embeddings and an index
```bash
# Build FAISS index (inner product on L2-normalized vectors ~ cosine similarity)
python embed_and_index.py   --chunks data/runs/<timestamp>/chunks.jsonl   --model all-MiniLM-L6-v2   --backend faiss   --out data/indexes/faiss

# Or build a ChromaDB persistent index
python embed_and_index.py   --chunks data/runs/<timestamp>/chunks.jsonl   --model all-mpnet-base-v2   --backend chroma   --chroma-dir data/indexes/chroma
```

### Query the index (top-K cosine)
```bash
# FAISS
python retrieve.py --backend faiss   --index data/indexes/faiss   --model all-MiniLM-L6-v2   --query "quantum error correction stabilizer codes"   --k 5

# Chroma
python retrieve.py --backend chroma   --chroma-dir data/indexes/chroma   --model all-MiniLM-L6-v2   --query "french revolution political causes"   --k 5
```

### Notes
- **Cosine similarity**: We use inner product on **L2-normalized** vectors.
- **Metadata**: URLs, titles, chunk IDs are carried through so you can display sources.
- **Reproducibility**: Embedding model is a CLI arg; indexes are written to disk.
- **Performance**: For large corpora, switch to FAISS IVF/HNSW or Chroma’s HNSW settings.



---

## Sparse Keyword Retrieval (BM25)

Build a **BM25** index over chunk texts and run keyword-based searches.

### Build the BM25 index
```bash
python bm25_index.py   --chunks data/runs/<timestamp>/chunks.jsonl   --out data/indexes/bm25
```

### Retrieve top‑K via BM25
```bash
python bm25_retrieve.py   --index data/indexes/bm25   --query "quantum annealing applications"   --k 5
```

**Notes**
- Default tokenizer: lowercased alphanumeric terms; simple stopword removal (toggle with `--no-stopwords`).
- BM25 formula: uses `k1=1.2`, `b=0.75` by default; can be overridden.
- Index artifacts: `index.json` (postings), `docmeta.json` (chunk metadata), `stats.json` (N, avgdl).
- Works side-by-side with dense retrieval (FAISS/Chroma); you can combine scores for **hybrid RAG**.




---

## Reciprocal Rank Fusion (RRF)

Fuse **dense** (FAISS/Chroma) and **sparse** (BM25) results using:

\[ RRF\_score(d) = \sum_i rac{1}{k + rank_i(d)} \]

with **k = 60** by default.

### Usage
```bash
# FAISS (dense) + BM25 (sparse)
python rrf_retrieve.py   --query "quantum error correction stabilizer codes"   --dense-backend faiss --faiss-index data/indexes/faiss --model all-MiniLM-L6-v2 --topk-dense 20   --sparse-index data/indexes/bm25 --topk-sparse 50   --k-rrf 60 --topn 10 --out-json data/indexes/rrf/top10.json

# Chroma (dense) + BM25 (sparse)
python rrf_retrieve.py   --query "french revolution political causes"   --dense-backend chroma --chroma-dir data/indexes/chroma --model all-mpnet-base-v2 --topk-dense 20   --sparse-index data/indexes/bm25 --topk-sparse 50   --topn 10
```

**Notes**
- Dense vectors are L2-normalized; FAISS uses **IndexFlatIP** (cosine via inner product). Chroma queries use **query_embeddings** for consistency with stored normalized embeddings.
- BM25 runs over your `data/indexes/bm25` artifacts.
- Output can be written as JSON (`--out-json`) for downstream context building.
```
[
  { "rrf_score": 0.0341, "dense_rank": 2, "sparse_rank": 1, "chunk_id": "...", "title": "...", "url": "...", "text": "..." },
  ...
]
```


---

## Response Generation

Use an open‑source LLM (e.g., **Flan‑T5‑base**, **DistilGPT2**, **Llama‑2‑7B***) to generate an answer using the **RRF‑fused** top‑N chunks.

> *Llama‑2 models require a Meta license and Hugging Face auth; the script will work if you have local access to the model or valid HF credentials.


### 1) Produce fused retrieval (JSON)
Use `rrf_retrieve.py` to fuse dense + sparse results and write JSON:
```bash
python rrf_retrieve.py   --query "quantum error correction stabilizer codes"   --dense-backend faiss --faiss-index data/indexes/faiss --model all-MiniLM-L6-v2 --topk-dense 20   --sparse-index data/indexes/bm25 --topk-sparse 50   --topn 12 --k-rrf 60   --out-json data/indexes/rrf/top12.json
```

### 2) Generate an answer from fused chunks
```bash
# Seq2Seq (recommended): Flan‑T5‑base
python generate_answer.py   --query "quantum error correction stabilizer codes"   --fused data/indexes/rrf/top12.json   --model google/flan-t5-base   --max-input-tokens 3000 --max-new-tokens 256   --temperature 0.3 --top-p 0.95 --top-k 50   --out data/answers/qecc.json

# Causal LM (example): DistilGPT2
python generate_answer.py   --query "quantum error correction stabilizer codes"   --fused data/indexes/rrf/top12.json   --model distilgpt2   --max-input-tokens 1500 --max-new-tokens 200   --temperature 0.7 --top-p 0.95 --top-k 50
```

**Notes**
- The script **packs** the top‑N chunks up to `--max-input-tokens`, leaving room for `--max-new-tokens`.
- It enforces an instruction to **only use the provided context** and to answer "I don't know" if not present in the context.
- Works with any HF model supported by `AutoTokenizer` / `AutoModelForSeq2SeqLM` / `AutoModelForCausalLM`.
- Outputs a JSON file with the prompt metadata, selected chunks (IDs), and the generated answer if `--out` is provided.




---

## User Interface (Streamlit & Gradio)

Interactive UI to:
- Enter a **query**
- See **generated answer**
- Inspect **top retrieved chunks** with sources
- View **dense / sparse / RRF** ranks & scores
- Track **response time** for retrieval & generation

### Streamlit App
```bash
# 1) (Optional) activate your venv and ensure requirements are installed
pip install -r requirements.txt

# 2) Run the app
streamlit run app_streamlit.py
```

**Sidebar settings:**
- Dense backend: FAISS / Chroma (paths configurable)
- Dense model (Sentence-Transformers): e.g., `all-MiniLM-L6-v2`
- BM25 index path
- Top‑K parameters for dense & sparse, RRF k, and Top‑N for fusion display
- Generator model (e.g., `google/flan-t5-base`, `distilgpt2`) with token & sampling params

### Gradio App (optional)
```bash
gradio app_gradio.py
# or
python app_gradio.py
```

> Ensure you have already built your **FAISS/Chroma** and **BM25** indexes, e.g.
> - `embed_and_index.py` → FAISS/Chroma
> - `bm25_index.py` → BM25
```
```
