#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive Evaluation Dashboard (Streamlit)

Displays:
- Retrieval metrics (MRR@URL, Recall@K, nDCG@K)
- Answer metrics (F1, EM)
- Error analysis breakdown and plot
- Novel metrics (hallucination, entity coverage, diversity)
- Calibration curve
- Ablation matrix comparison (load directories)

Run:
streamlit run dashboard.py
"""

import json
from pathlib import Path

import streamlit as st
import pandas as pd

st.set_page_config(page_title='RAG Evaluation Dashboard', layout='wide')

st.sidebar.header('Load Artifacts')
base_dir = Path(st.sidebar.text_input('Base eval dir', value='data/eval'))

st.title('📊 RAG Evaluation Dashboard')

col1, col2 = st.columns(2)

with col1:
    st.subheader('Retrieval Metrics')
    mrr_dir = base_dir / 'mrr'
    if (mrr_dir/'summary.csv').exists():
        mrr_df = pd.read_csv(mrr_dir/'summary.csv')
        st.table(mrr_df)
    ret_dir = base_dir / 'retrieval'
    if (ret_dir/'summary.csv').exists():
        ret_df = pd.read_csv(ret_dir/'summary.csv')
        st.table(ret_df)

with col2:
    st.subheader('Answer Quality')
    ans_dir = base_dir / 'answer_quality'
    if (ans_dir/'summary.csv').exists():
        ans_df = pd.read_csv(ans_dir/'summary.csv')
        st.table(ans_df)

st.subheader('Error Analysis')
err_dir = base_dir / 'error_analysis'
img = err_dir/'error_categories.png'
if img.exists():
    st.image(str(img))
if (err_dir/'errors.jsonl').exists():
    import json
    rows = [json.loads(x) for x in (err_dir/'errors.jsonl').read_text(encoding='utf-8').splitlines()]
    st.dataframe(pd.DataFrame(rows))

st.subheader('Novel Metrics')
nov_dir = base_dir / 'novel'
if (nov_dir/'summary.json').exists():
    st.json(json.loads((nov_dir/'summary.json').read_text(encoding='utf-8')))

st.subheader('Confidence Calibration')
cal_dir = base_dir / 'calibration'
if (cal_dir/'calibration.json').exists():
    st.json(json.loads((cal_dir/'calibration.json').read_text(encoding='utf-8')))
if (cal_dir/'calibration.png').exists():
    st.image(str(cal_dir/'calibration.png'))

st.sidebar.subheader('Ablation Folders')
abl_path = Path(st.sidebar.text_input('Ablation root (optional)', 'data/eval/ablation'))
if abl_path.exists():
    subdirs = sorted([p for p in abl_path.iterdir() if p.is_dir()])
    pick = st.sidebar.selectbox('Select run', ['(none)'] + [p.name for p in subdirs])
    if pick != '(none)':
        run_dir = abl_path / pick
        st.markdown(f"### Ablation: {pick}")
        for sub in ['mrr','retrieval','answer']:
            p = run_dir / sub / 'summary.csv'
            if p.exists():
                st.markdown(f"**{sub}**")
                st.table(pd.read_csv(p))
