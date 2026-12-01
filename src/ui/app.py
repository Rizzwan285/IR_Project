"""FinSearch: financial passage retrieval over BEIR FiQA-2018.

Launch from the repository root:  python -m streamlit run src/ui/app.py   (or ./run_app.sh)

Page code renders; it does not retrieve or score. Retrieval lives in src/base_models/ and
src/ui/search_service.py, report parsing in src/ui/report_service.py and src/evaluation/analysis.py.
Relevance judgments never reach a retriever: they are read only by the evaluator and to mark
known relevant passages for benchmark questions.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from config import DATA_DIR
from src.runtime import configure_threads
from src.ui import resources, theme
from src.ui.views import compare, dashboard, dataset, explorer, methods, overview, presentation, search

configure_threads()  # see src/runtime.py: avoids slow Dense queries from competing thread pools

PAGES = {
    "Overview": overview.render,
    "Presentation": presentation.render,
    "Search": search.render,
    "Compare models": compare.render,
    "Query explorer": explorer.render,
    "Evaluation dashboard": dashboard.render,
    "Methods": methods.render,
    "Dataset information": dataset.render,
}

st.set_page_config(page_title="FinSearch", page_icon=":material/search:", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject()

with st.sidebar:
    theme.sidebar_brand()
    page = st.radio("Pages", list(PAGES), key="page", label_visibility="collapsed")
    theme.sidebar_label("Models")
    theme.sidebar_models()
    if os.environ.get("FINSEARCH_PUBLIC") == "1":
        # Public deployment: visitors must not be able to point the app at arbitrary server paths.
        data_dir, output_dir = str(DATA_DIR), str(resources.default_output_dir())
    else:
        with st.expander("Data and report folders"):
            data_dir = st.text_input("Data directory", str(DATA_DIR))
            output_dir = st.text_input("Benchmark output directory", str(resources.default_output_dir()))
    st.markdown('<div class="fs-side-note" style="margin-top:1rem">Settings were chosen on the dev split and '
                'frozen before the test evaluation. Relevance judgments are never used to retrieve.</div>',
                unsafe_allow_html=True)

PAGES[page](data_dir, output_dir)
