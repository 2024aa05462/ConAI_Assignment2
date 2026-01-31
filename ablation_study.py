#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation Study Runner

Compares modes (dense-faiss, sparse-bm25, rrf) and hyperparameters (K, topN, k_rrf)
across retrieval metrics (MRR@URL via evaluate_mrr.py, recall@K, nDCG@K) and answer
metrics (F1/EM) via generated predictions.

Note: Requires evaluate_mrr.py, evaluate_retrieval_metrics.py, evaluate_answer_metrics.py,
      and generate_predictions.py to be present.

Example:
python ablation_study.py \
  --qa data/eval/qa_pairs.jsonl \
  --out data/eval/ablation \
  --faiss-index data/indexes/faiss \
  --bm25-index data/indexes/bm25 \
  --dense-model all-MiniLM-L6-v2 \
  --gen-model google/flan-t5-base \
  --Ks 20 50 \
  --Ns 6 10 \
  --k-rrf 30 60 90
"""
import sys
import argparse
import json
import subprocess
from pathlib import Path
from typing import List


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def preflight(faiss_dir: Path, bm25_dir: Path):
    missing = []
    if faiss_dir:
        if not (faiss_dir / 'index.faiss').exists():
            missing.append(str(faiss_dir/'index.faiss'))
        if not (faiss_dir / 'meta.json').exists():
            missing.append(str(faiss_dir/'meta.json'))
    if bm25_dir:
        for fn in ['index.json','docmeta.json','stats.json']:
            if not (bm25_dir / fn).exists():
                missing.append(str(bm25_dir / fn))
    return missing



def run(cmd: List[str], log_path: Path):
    # use the same interpreter that runs ablation_study.py
    full_cmd = [sys.executable] + cmd[1:] if cmd and cmd[0] in ('python', 'python3') else cmd

    print('[RUN]', ' '.join(full_cmd))
    proc = subprocess.run(full_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, 'a', encoding='utf-8') as lf:
            lf.write('[CMD] ' + ' '.join(full_cmd) + '\n')
            lf.write('[STDOUT]\n' + (proc.stdout or '') + '\n')
            lf.write('[STDERR]\n' + (proc.stderr or '') + '\n')
        print('[WARN] Command failed; logged to', log_path)
    return proc.returncode



def main():
    ap = argparse.ArgumentParser(description='Ablation study for retrieval/generation settings')
    ap.add_argument('--qa', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--faiss-index', required=True)
    ap.add_argument('--bm25-index', required=True)
    ap.add_argument('--dense-model', default='all-MiniLM-L6-v2')
    ap.add_argument('--gen-model', default='google/flan-t5-base')
    ap.add_argument('--Ks', nargs='+', type=int, default=[50])
    ap.add_argument('--Ns', nargs='+', type=int, default=[10])
    ap.add_argument('--k-rrf', nargs='+', type=int, default=[60])
    args = ap.parse_args()

    qa = Path(args.qa)
    out_root = Path(args.out)
    _ensure_dir(out_root)

    #Preflight once
    missing = preflight(Path(args.faiss_index), Path(args.bm25_index))
    if missing:
        print('[ERROR] Missing required index files:')
        for m in missing:
            print('  -', m)
        print('Please build indexes before running ablation.')
        return

    # Baselines per mode
    modes = ['dense-faiss', 'sparse-bm25', 'rrf']

    for K in args.Ks:
        for N in args.Ns:
            for krrf in args.k_rrf:
                for mode in modes:
                    tag = f"{mode}_K{K}_N{N}_krrf{krrf}"
                    run_dir = out_root / tag
                    _ensure_dir(run_dir)

                    # Retrieval metrics
                    # MRR@URL

                    mrr_cmd = ['python', 'evaluate_mrr.py',
                               '--qa', str(qa), '--mode', 'rrf' if mode == 'rrf' else mode,
                               '--k', str(K), '--out', str(run_dir / 'mrr')]
                    if mode in ('dense-faiss', 'rrf'):
                        mrr_cmd += ['--faiss-index', args.faiss_index, '--dense-model', args.dense_model]
                    if mode in ('sparse-bm25', 'rrf'):
                        mrr_cmd += ['--bm25-index', args.bm25_index]
                    ret = run(mrr_cmd, run_dir / 'mrr' / 'ablation_errors.log')
                    if ret != 0:  # continue to next config
                        continue

                    # Recall/nDCG

                    rec_cmd = ['python', 'evaluate_retrieval_metrics.py',
                               '--qa', str(qa), '--mode', 'rrf' if mode == 'rrf' else mode,
                               '--k', str(K), '--out', str(run_dir / 'retrieval')]
                    if mode in ('dense-faiss', 'rrf'):
                        rec_cmd += ['--faiss-index', args.faiss_index, '--dense-model', args.dense_model]
                    if mode in ('sparse-bm25', 'rrf'):
                        rec_cmd += ['--bm25-index', args.bm25_index]
                    ret = run(rec_cmd, run_dir / 'retrieval' / 'ablation_errors.log')
                    if ret != 0:
                        continue

                    # Predictions + F1/EM

                    pred_path = run_dir / 'pred.jsonl'
                    gen_cmd = ['python', 'generate_predictions.py',
                               '--qa', str(qa), '--out', str(pred_path),
                               '--mode', 'rrf' if mode == 'rrf' else mode,
                               '--faiss-index', args.faiss_index,
                               '--bm25-index', args.bm25_index,
                               '--dense-model', args.dense_model,
                               '--topk', str(K), '--topn', str(N),
                               '--gen-model', args.gen_model,
                               '--max-input-tokens', '512', '--max-new-tokens', '160',
                               '--k-rrf', str(krrf)]
                    ret = run(gen_cmd, run_dir / 'gen' / 'ablation_errors.log')
                    if ret != 0:
                        continue
                    # 4) Answer metrics
                    ans_cmd = ['python', 'evaluate_answer_metrics.py',
                               '--qa', str(qa), '--pred', str(pred_path), '--out', str(run_dir / 'answer')]
                    ret = run(ans_cmd, run_dir / 'answer' / 'ablation_errors.log')
                    if ret != 0:
                        continue

    print('[DONE] Ablation study complete ->', out_root)


if __name__ == '__main__':
    main()
