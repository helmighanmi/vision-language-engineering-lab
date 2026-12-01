# Path: src/vlm_engineering/ui/pages/embed_rerank.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Qwen3-VL embeddings and multimodal reranking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from vlm_engineering.exceptions import InputValidationError
from vlm_engineering.ui.common import (
    current_backend,
    download_json,
    read_records,
    retrieval_kwargs,
    run_action,
    save_upload,
)

IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"]

backend = current_backend()
st.title("🧭 Embed & Rerank")
st.caption(
    "Turn text, images or both into a single Qwen3-VL vector, and score "
    "candidate documents against a query."
)

if backend.mode == "http":
    st.caption(
        "HTTP mode resolves local image paths against the service media root "
        "and can fetch HTTP(S) URLs. Uploads stay local, so prefer a URL or a "
        "shared path."
    )

embed_tab, rerank_tab = st.tabs(["Embed", "Rerank"])

# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

with embed_tab:
    mode = st.radio(
        "Input",
        ("Text", "Image", "Text + image"),
        horizontal=True,
        key="embed_mode",
    )

    text_value: str | None = None
    image_value: str | Path | None = None

    if mode in ("Text", "Text + image"):
        text_value = st.text_area(
            "Text",
            value="A technical diagram of a retrieval pipeline.",
            height=100,
            key="embed_text",
        )

    if mode in ("Image", "Text + image"):
        uploaded = st.file_uploader(
            "Image", type=IMAGE_TYPES, key="embed_image_upload"
        )
        manual_path = st.text_input(
            "…or enter an image path / URL",
            key="embed_image_path",
        )
        if uploaded is not None:
            image_value = save_upload(uploaded)
        elif manual_path.strip():
            image_value = manual_path.strip()

    col_a, col_b = st.columns(2)
    with col_a:
        prompt = st.text_input(
            "Prompt (optional)",
            key="embed_prompt",
            help="Some embedding models use a task prompt.",
        )
        normalize = st.checkbox(
            "Normalize vector", value=True, key="embed_normalize"
        )
    with col_b:
        truncate = st.checkbox(
            "Truncate dimensions", value=False, key="embed_truncate"
        )
        dimensions = st.number_input(
            "Dimensions",
            min_value=1,
            max_value=8192,
            value=1024,
            step=64,
            disabled=not truncate,
            key="embed_dimensions",
        )

    if st.button("Embed", type="primary", key="embed_run"):
        if mode == "Image" and image_value is None:
            st.warning("Upload an image or enter a path.")
        elif mode == "Text" and not (text_value or "").strip():
            st.warning("Enter some text to embed.")
        else:
            result = run_action(
                "Embedding",
                lambda: backend.embed(
                    text=text_value or None,
                    image=image_value,
                    dimensions=int(dimensions) if truncate else None,
                    normalize=normalize,
                    prompt=prompt or None,
                    **retrieval_kwargs(),
                ),
                success="Embedded",
            )
            if result.ok:
                st.session_state["embedding_result"] = result.value

    outcome = st.session_state.get("embedding_result")
    if outcome is not None:
        st.divider()
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Dimensions", outcome.dimensions)
        metric_b.metric("Model", outcome.model)

        preview = [
            {"index": index, "value": value}
            for index, value in enumerate(outcome.vector[:32])
        ]
        st.caption("First 32 components")
        st.dataframe(preview, use_container_width=True, hide_index=True)
        download_json(outcome.to_dict(), "embedding.json", "Download vector")

# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------

DEFAULT_DOCUMENTS = json.dumps(
    [
        {"text": "A diagram of a multimodal retrieval pipeline."},
        {"text": "A photo of a cat sleeping on a keyboard."},
        {"text": "A table comparing OCR backends."},
    ],
    indent=2,
)

with rerank_tab:
    query = st.text_input(
        "Query",
        value="multimodal retrieval",
        key="rerank_query",
    )
    documents_text = st.text_area(
        "Candidates (JSON array or JSONL, each with text and/or image)",
        value=DEFAULT_DOCUMENTS,
        height=240,
        key="rerank_documents",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        top_k = st.number_input(
            "Top K (0 = all)", min_value=0, max_value=1000, value=0, key="rerank_top_k"
        )
        normalize_scores = st.checkbox(
            "Normalize scores (sigmoid)", value=False, key="rerank_normalize"
        )
    with col_b:
        rerank_prompt = st.text_input(
            "Prompt (optional)", key="rerank_prompt"
        )

    if st.button("Rerank", type="primary", key="rerank_run"):
        try:
            documents: list[dict[str, Any]] = read_records(documents_text)
        except (json.JSONDecodeError, InputValidationError) as exc:
            st.error(f"Invalid candidates: {exc}")
        else:
            if not query.strip():
                st.warning("Enter a query.")
            elif not documents:
                st.warning("Provide at least one candidate.")
            else:
                result = run_action(
                    "Reranking",
                    lambda: backend.rerank(
                        query,
                        documents,
                        top_k=int(top_k) or None,
                        normalize_scores=normalize_scores,
                        prompt=rerank_prompt or None,
                        **retrieval_kwargs(),
                    ),
                    success="Reranked",
                )
                if result.ok:
                    st.session_state["rerank_result"] = result.value

    outcome = st.session_state.get("rerank_result")
    if outcome is not None:
        st.divider()
        st.caption(f"Model: {outcome.model}")
        rows = [
            {
                "rank": item.rank,
                "score": item.score,
                "text": item.text,
                "image": item.image,
            }
            for item in outcome.results
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        download_json(outcome.to_dict(), "rerank.json", "Download results")
