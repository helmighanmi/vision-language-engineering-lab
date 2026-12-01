# Path: src/vlm_engineering/ui/app.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Streamlit entrypoint for the Vision-Language Engineering Lab.

Run it from a checkout with::

    pip install -e ".[ui]"
    streamlit run src/vlm_engineering/ui/app.py
"""

from __future__ import annotations

import streamlit as st

from vlm_engineering.ui.common import init_state, render_sidebar

st.set_page_config(
    page_title="Vision-Language Engineering Lab",
    page_icon="🔬",
    layout="wide",
)

init_state()
render_sidebar()

PAGES = [
    st.Page("pages/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("pages/ocr_parse.py", title="OCR & Parse", icon="🔎"),
    st.Page("pages/ingest_chunks.py", title="Ingest → Chunks", icon="🧩"),
    st.Page("pages/vlm.py", title="VLM Playground", icon="🖼️"),
    st.Page("pages/extraction.py", title="Extraction", icon="📋"),
    st.Page("pages/embed_rerank.py", title="Embed & Rerank", icon="🧭"),
    st.Page("pages/index_query.py", title="Index & Query", icon="🗂️"),
    st.Page("pages/evaluation.py", title="Evaluation", icon="📊"),
]

st.navigation(PAGES).run()
