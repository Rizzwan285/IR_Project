"""FinSearch — Financial Information Retrieval over BEIR FiQA-2018.

Launch from the repository root:  python -m streamlit run src/ui/app.py   (or ./run_app.sh)

Page code renders; it does not retrieve or score. Retrieval lives in src/base_models/ and
src/ui/search_service.py, report parsing in src/ui/report_service.py and src/evaluation/analysis.py.
Relevance judgments never reach a retriever: they are read only by the evaluator and by the
Query explorer's answer key.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from config import DATA_DIR, OUTPUT_DIR
from src.ui import theme
from src.ui.views import compare, dashboard, dataset, explorer, methods, overview, search

PAGES = {
    "Overview": (":material/home:", overview.render),
    "Search": (":material/search:", search.render),
    "Compare models": (":material/view_column:", compare.render),
    "Query explorer": (":material/target:", explorer.render),
    "Evaluation dashboard": (":material/monitoring:", dashboard.render),
    "Methods": (":material/function:", methods.render),
    "Dataset information": (":material/database:", dataset.render),
}

st.set_page_config(page_title="FinSearch — Financial Information Retrieval", page_icon="💹", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject()

with st.sidebar:
    theme.sidebar_brand()
    theme.sidebar_label("Navigate")
    page = st.radio("Explore", list(PAGES), format_func=lambda p: f"{PAGES[p][0]}  {p}", key="page",
                    label_visibility="collapsed")
    theme.sidebar_label("Retrieval models")
    theme.sidebar_models()
    if os.environ.get("FINSEARCH_PUBLIC") == "1":
        # Public deployment: visitors must not be able to point the app at arbitrary server paths.
        data_dir, output_dir = str(DATA_DIR), str(OUTPUT_DIR)
    else:
        theme.sidebar_label("Configuration")
        with st.expander("Data & report folders"):
            data_dir = st.text_input("Data directory", str(DATA_DIR))
            output_dir = st.text_input("Benchmark output directory", str(OUTPUT_DIR))
    st.markdown('<div class="fs-side-note" style="margin-top:1.2rem">Relevance judgments are never used at '
                'retrieval time. Fusion settings were tuned on the dev split only.</div>', unsafe_allow_html=True)

PAGES[page][1](data_dir, output_dir)
