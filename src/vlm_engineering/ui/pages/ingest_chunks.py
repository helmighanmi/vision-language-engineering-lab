# Path: src/vlm_engineering/ui/pages/ingest_chunks.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Ingest images and documents into VisualChunk JSONL."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from vlm_engineering.ui.backend import OCR_BACKENDS
from vlm_engineering.ui.common import (
    current_backend,
    download_text,
    model_kwargs,
    run_action,
    save_uploads,
    session_media_dir,
)

DOCUMENT_TYPES = [
    "pdf",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "bmp",
    "tiff",
    "doc",
    "docx",
    "odt",
    "rtf",
    "ppt",
    "pptx",
    "odp",
    "xls",
    "xlsx",
    "ods",
    "csv",
    "tsv",
]

backend = current_backend()
st.title("🧩 Ingest → Chunks")
st.caption(
    "Turn images and documents into traceable VisualChunk objects, optionally "
    "with OCR and Qwen3-VL analysis, then download JSONL for indexing."
)

uploaded = st.file_uploader(
    "Upload images or documents",
    type=DOCUMENT_TYPES,
    accept_multiple_files=True,
)
manual_paths = st.text_area(
    "…or enter paths, one per line",
    key="ingest_manual_paths",
    height=90,
)

col_a, col_b = st.columns(2)
with col_a:
    document_id = st.text_input("Document ID", value="ingested", key="ingest_document_id")
    ocr_backend = st.selectbox(
        "OCR / parser backend",
        ("none", *OCR_BACKENDS),
        key="ingest_ocr_backend",
        help="Use ocria-nano or tesseract for PDFs and Office documents.",
    )
with col_b:
    source_file = st.text_input("Source file label", value="images", key="ingest_source")
    no_vlm = st.checkbox(
        "Skip VLM analysis (native text only)",
        value=False,
        key="ingest_no_vlm",
    )

if backend.mode == "http":
    st.caption(
        "The service resolves these paths against its own media root. Uploads "
        "are saved locally, so only use them if the service sees the same "
        "directory."
    )

if st.button("Ingest", type="primary"):
    paths: list[str | Path] = [str(path) for path in save_uploads(uploaded or [])]
    paths.extend(line.strip() for line in manual_paths.splitlines() if line.strip())
    if not paths:
        st.warning("Upload at least one file or enter a path.")
    else:
        page_dir = session_media_dir() / "ingest" / document_id
        result = run_action(
            "Ingesting documents",
            lambda: backend.ingest(
                paths,
                document_id=document_id,
                source_file=source_file,
                ocr_backend=ocr_backend,
                no_vlm=no_vlm,
                page_image_dir=page_dir,
                **model_kwargs(),
            ),
            success="Ingestion finished",
        )
        if result.ok:
            st.session_state["ingest_outcome"] = result.value

outcome = st.session_state.get("ingest_outcome")
if outcome is not None:
    st.divider()
    metric_a, metric_b = st.columns(2)
    metric_a.metric("Chunks", len(outcome.chunks))
    metric_b.metric("Errors", len(outcome.errors))

    if outcome.errors:
        st.warning("Some pages produced errors:")
        for error in outcome.errors:
            st.caption(f"- {error}")

    if outcome.chunks:
        preview = [
            {
                "chunk_id": chunk.get("chunk_id"),
                "document_id": chunk.get("document_id"),
                "page": chunk.get("page"),
                "chunk_type": chunk.get("chunk_type"),
                "title": chunk.get("title"),
                "text": (chunk.get("text") or "")[:160],
                "image_ref": chunk.get("image_ref"),
            }
            for chunk in outcome.chunks
        ]
        st.dataframe(preview, use_container_width=True)
        download_text(
            outcome.to_jsonl(),
            f"{document_id}.jsonl",
            "Download JSONL",
            mime="application/x-ndjson",
        )
    else:
        st.info("No chunks were produced.")
