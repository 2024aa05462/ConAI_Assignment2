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

# Chroma (dense) + BM25 (sparse)
python rrf_retrieve.py   --query "french revolution political causes"   --dense-backend chroma --chroma-dir data/indexes/chroma --model all-mpnet-base-v2 --topk-dense 20   --sparse-index data/indexes/bm25 --topk-sparse 50   --topn 12 --k-rrf 60   --out-json data/indexes/rrf/top12_chroma.json
```

### 2) Generate an answer from fused chunks
```bash
# Seq2Seq (recommended): Flan‑T5‑base
python generate_answer.py   --query "quantum error correction stabilizer codes"   --fused data/indexes/rrf/top12.json   --model google/flan-t5-base   --max-input-tokens 3000 --max-new-tokens 256   --temperature 0.3 --top-p 0.95 --top-k 50   --out data/answers/qecc.json

# Causal LM (example): DistilGPT2
python generate_answer.py   --query "quantum error correction stabilizer codes"   --fused data/indexes/rrf/top12.json   --model distilgpt2   --max-input-tokens 1500 --max-new-tokens 200   --temperature 0.7 --top-p 0.95 --top-k 50


# Causal LM (example): DistilGPT2
# Chroma (dense) + BM25 (sparse)
python generate_answer.py   --query "french revolution political causes"   --fused data/indexes/rrf/top12_chroma.json   --model distilgpt2   --max-input-tokens 1500 --max-new-tokens 200   --temperature 0.7 --top-p 0.95 --top-k 50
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
```
python generate_answer.py   --query "quantum error correction stabilizer codes"   --fused data/indexes/rrf/top12.json
   --model distilgpt2   --max-input-tokens 1000 --max-new-tokens 200   --temperature 0.3 --top-p 0.95 --top-k 50   --out data/answers/qecc.json

n the Streamlit sidebar:

Generator: google/flan-t5-base
Max input tokens: 512
Max new tokens: 160
Reorder by overlap: ✅
Trim tokens per chunk: 160
Use beam search: ✅
num_beams: 4
min_new_tokens: 64
no_repeat_ngram_size: 3
length_penalty: 1.0
early_stopping: ✅
```
## Automated Evaluation – Question Generation

Generate **100 Q&A pairs** from your Wikipedia corpus for automated evaluation. Produces diverse question types (**factual, comparative, inferential, multi-hop**) and stores ground truth with source IDs.

### Usage
```bash
# Template-only (no LLM)
python generate_qa.py   --chunks data/runs/<timestamp>/chunks.jsonl   --out data/eval/qa_pairs.jsonl   --total 100

# With LLM for inferential QAs (e.g., Flan-T5-base)
python generate_qa.py   --chunks data/runs/<timestamp>/chunks.jsonl   --out data/eval/qa_pairs.jsonl   --total 100   --llm-model google/flan-t5-base   --inferential 30
```

### Output (JSONL per line)
```json
{
  "id": "qa:1737640000:00012",
  "category": "comparative",
  "question": "Which occurred earlier: 'The treaty was signed ...' or 'The battle took place ...'?",
  "answer": "'The treaty ...' in 1815 is earlier than 'The battle ...' in 1853.",
  "sources": ["wkp:abcd1234:00005", "wkp:89ab77cd:00003"],
  "urls": ["https://en.wikipedia.org/wiki/Treaty_X", "https://en.wikipedia.org/wiki/Battle_Y"],
  "titles": ["Treaty X", "Battle Y"],
  "method": "template"
}
```

**Notes**
- Template generation requires no internet and works from your saved chunks.
- LLM-based generation (optional) uses `transformers`; install via `requirements.txt` and ensure the model is available locally or via HF.
- You can tune per-category counts with `--factual`, `--comparative`, `--inferential`, `--multihop`; script will rebalance to sum to `--total`.

## Evaluation Metrics – MRR@URL

Compute **Mean Reciprocal Rank (MRR)** at the **URL level** over your generated questions.
For each question, we look at the **rank of the first correct URL** among retrieved results.

**MRR** is the mean of `1/rank` across all questions (0 if the correct URL is not retrieved).

### Examples
```bash
# FAISS (dense) retrieval
python evaluate_mrr.py   --qa data/eval/qa_pairs.jsonl   --mode dense-faiss   --faiss-index data/indexes/faiss   --dense-model all-MiniLM-L6-v2   --k 50   --out data/eval/mrr_faiss

# BM25 (sparse)
python evaluate_mrr.py   --qa data/eval/qa_pairs.jsonl   --mode sparse-bm25   --bm25-index data/indexes/bm25   --k 50   --out data/eval/mrr_bm25

# RRF (dense + sparse)
python evaluate_mrr.py   --qa data/eval/qa_pairs.jsonl   --mode rrf   --faiss-index data/indexes/faiss   --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2   --k 50   --out data/eval/mrr_rrf
```

### Outputs
- `per_question.jsonl`: per-question details (retrieved URL list, rank, RR)
- `summary.csv`: overall MRR@URL and hit@K

This measures **how quickly the system identifies the correct source document**, independent of chunk ranks.

## Generating Predictions for Answer Metrics

The answer-quality evaluator (`evaluate_answer_metrics.py`) expects a predictions file:
`data/eval/predictions.jsonl` with lines like `{ "id": ..., "prediction": "..." }`.

Use the batch generator to create it from your QA set via the same retrieval + generation pipeline:

```bash
python generate_predictions.py   --qa data/eval/qa_pairs.jsonl   --out data/eval/predictions.jsonl   --mode rrf   --faiss-index data/indexes/faiss   --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2   --topk 50 --topn 10   --gen-model google/flan-t5-base   --max-input-tokens 512 --max-new-tokens 160   --use-beams --num-beams 4 --min-new-tokens 64 --no-repeat-ngram-size 3
```



## Additional Custom Metrics

We provide two additional metrics beyond MRR to holistically evaluate your RAG system.

### 1) Retrieval – Recall@K (URL) & nDCG@K (URL)
**Why important?**  
- *Recall@K* measures evidence coverage: can the retriever surface the correct Wikipedia URL(s) within top‑K?  
- *nDCG@K* measures ranking quality: are correct URLs near the top (discounted by position)?  
Both are critical because generators only see a small slice of retrieved context.

**Math**  
- **Recall@K** = |R ∩ L| / |R|, where R is the set of gold URLs, L is the top‑K retrieved URLs.  
- **nDCG@K** = DCG@K / IDCG@K, with binary relevance:  
  DCG@K = Σ_{i=1..K} (rel_i / log2(i+1)), rel_i∈{0,1};  
  IDCG@K = Σ_{i=1..min(K,|R|)} (1 / log2(i+1)).

**Interpretation**  
- *Recall@K*→1 implies the correct document is usually present; *nDCG@K*→1 implies it’s ranked high.

**Run**  
```bash
python evaluate_retrieval_metrics.py   --qa data/eval/qa_pairs.jsonl   --mode rrf   --faiss-index data/indexes/faiss   --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2   --k 50   --out data/eval/retrieval_rrf
```

### 2) Answer Quality – Token‑level F1 (and EM)
**Why important?**  
Generators may paraphrase; F1 captures partial correctness (overlapping tokens), while **EM** captures strict exactness. Together they reflect *fidelity* to gold answers.

**Math**  
Normalize (lowercase, remove punctuation & articles, collapse spaces); tokenize by whitespace.  
Precision = |overlap|/|pred|, Recall = |overlap|/|gold|, F1 = 2PR/(P+R).  
EM = 1 if normalized strings match exactly; otherwise 0.

**Interpretation**  
- *F1*→1 means predictions largely overlap with gold tokens; *EM*→1 means exact string match.

**Run**  
Provide a predictions file with lines like `{ "id": ..., "prediction": "..." }`. Then:
```bash
python evaluate_answer_metrics.py   --qa data/eval/qa_pairs.jsonl   --pred data/eval/predictions.jsonl   --out data/eval/answer_quality
```

## Innovative Evaluation Suite

This suite adds advanced evaluation capabilities:

### Adversarial Testing
Generate robust test questions (paraphrase, negation, unanswerable) to stress the pipeline.
```bash
python adversarial_tests.py   --qa data/eval/qa_pairs.jsonl   --out data/eval/adversarial_qa.jsonl   --llm-model google/flan-t5-base
```

### Ablation Studies
Compare **dense vs sparse vs RRF**, sweep **K/N/k_rrf**, and evaluate retrieval (MRR/Recall/nDCG) + answer (F1/EM).
```bash
python ablation_study.py   --qa data/eval/qa_pairs.jsonl   --out data/eval/ablation   --faiss-index data/indexes/faiss   --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2   --gen-model google/flan-t5-base   --Ks 20 50 --Ns 6 10 --k-rrf 30 60 90
```

### Error Analysis
Categorize failures (retrieval, generation, context issues) and produce plots.
```bash
python error_analysis.py   --qa data/eval/qa_pairs.jsonl   --pred data/eval/predictions.jsonl   --mode rrf --faiss-index data/indexes/faiss --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2 --k 50 --topn 10   --out data/eval/error_analysis
```

### LLM-as-Judge
Score answers on factual accuracy, completeness, relevance, and coherence with explanations.
```bash
python llm_judge.py   --qa data/eval/qa_pairs.jsonl   --pred data/eval/predictions.jsonl   --mode rrf --faiss-index data/indexes/faiss --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2 --topn 6   --judge-model google/flan-t5-base   --out data/eval/judge
```

### Confidence Calibration
Calibrate confidence (retrieval-based + self-judged) against correctness (EM) and plot curve.
```bash
python confidence_calibration.py   --qa data/eval/qa_pairs.jsonl   --pred data/eval/predictions.jsonl   --faiss-index data/indexes/faiss --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2 --topk 50 --k-rrf 60   --use-self-judge --judge-model google/flan-t5-base   --out data/eval/calibration
```

### Novel Metrics
Compute hallucination rate, entity coverage, and answer diversity.
```bash
python novel_metrics.py   --qa data/eval/qa_pairs.jsonl   --pred data/eval/predictions.jsonl   --mode rrf --faiss-index data/indexes/faiss --bm25-index data/indexes/bm25   --dense-model all-MiniLM-L6-v2 --topn 6   --out data/eval/novel
```

### Interactive Dashboard
Inspect all artifacts in one place.
```bash
streamlit run dashboard.py
```
Set **Base eval dir** to `data/eval` or any ablation folder.

**Note:** Some features use local HF models (Flan‑T5‑base) and require `transformers` installed.
