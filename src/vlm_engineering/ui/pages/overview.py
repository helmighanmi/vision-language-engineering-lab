# Path: src/vlm_engineering/ui/pages/overview.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Environment and capability overview."""

from __future__ import annotations

import importlib.metadata

import streamlit as st

from vlm_engineering.ui.backend import Capabilities
from vlm_engineering.ui.common import current_backend, run_action

st.title("🔬 Vision-Language Engineering Lab")
st.caption(
    "Run OCRia-nano parsing, document ingestion, Qwen3-VL generation and "
    "NuExtract3 extraction from one place."
)

backend = current_backend()
mode_label = "Local (in-process)" if backend.mode == "local" else "HTTP service"
st.info(f"Active backend: **{mode_label}**")

left, right = st.columns([2, 1])

with left:
    st.subheader("Capabilities")
    st.caption("Probe the installed extras and, in HTTP mode, the service health.")
    if st.button("Probe environment", type="primary"):
        result = run_action("Probing environment", backend.probe)
        if result.ok:
            st.session_state["capabilities"] = result.value

    caps = st.session_state.get("capabilities")
    if isinstance(caps, Capabilities):
        rows = {
            "LiteParse / OCRia-nano": caps.liteparse,
            "Qwen3-VL (torch + transformers)": caps.qwen,
            "HTTP client (httpx)": caps.httpx,
            "FastAPI service": caps.service,
            "Vector stores": caps.stores,
        }
        for label, available in rows.items():
            st.write(f"{'✅' if available else '❌'} {label}")
        for note in caps.notes:
            st.warning(note)
    else:
        st.caption("Run a probe to detect what is available.")

with right:
    st.subheader("Package")
    try:
        version = importlib.metadata.version("vision-language-engineering-lab")
    except importlib.metadata.PackageNotFoundError:
        version = "not installed"
    st.metric("Version", version)
    st.metric("Backend", backend.mode)
    st.metric("Media root", "configured" if backend.mode == "local" else "server-side")

st.divider()
st.subheader("Suggested workflow")
st.markdown(
    """
1. **OCR & Parse** — accept the OCRia-nano license, pull the weights, then parse a PDF or image.
2. **Ingest → Chunks** — turn parsed pages into `VisualChunk` JSONL for indexing.
3. **VLM Playground** — describe an image or run structured visual analysis.
4. **Extraction** — run NuExtract3 with a JSON template or in Markdown mode.
5. **Embed & Rerank** — turn text/images into vectors and score candidates.
6. **Index & Query** — persist chunks to a vector store and run visual RAG.
7. **Evaluation** — measure recall, nDCG and MRR on labelled cases.
"""
)

st.caption(
    "OCRia-nano weights are licensed separately and are never downloaded "
    "implicitly. Model management is only available in local mode."
)
