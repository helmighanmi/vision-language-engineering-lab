# Path: src/vlm_engineering/ui/pages/index_query.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Index VisualChunks and answer retrieval-augmented questions."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from vlm_engineering.ui.common import (
    current_backend,
    download_json,
    model_kwargs,
    records_source_widget,
    retrieval_kwargs,
    run_action,
    save_upload,
)

IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"]

backend = current_backend()
st.title("🗂️ Index & Query")
st.caption(
    "Embed chunks into a vector store, then retrieve evidence and answer a "
    "question with Qwen3-VL."
)

if backend.mode == "http":
    st.caption(
        "HTTP mode resolves paths on the service host. Uploads stay local, so "
        "use a URL or a shared media path."
    )

index_tab, query_tab = st.tabs(["Index chunks", "Query (RAG)"])

# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

with index_tab:
    chunks = records_source_widget("index", allow_ingest=True)

    col_a, col_b = st.columns(2)
    with col_a:
        store = st.selectbox(
            "Vector store",
            ("memory", "sqlite-vec", "qdrant"),
            key="index_store",
            help="sqlite-vec and qdrant need the [stores] extra.",
        )
    with col_b:
        output = st.text_input(
            "Output path",
            value="index",
            key="index_output",
            help="Relative to the media root when one is configured.",
        )

    if chunks:
        st.caption(f"{len(chunks)} chunk(s) ready to index.")
    else:
        st.caption("Choose or paste VisualChunk records to index.")

    if st.button("Index", type="primary", key="index_run"):
        if not chunks:
            st.warning("Provide at least one chunk.")
        else:
            result = run_action(
                "Indexing chunks",
                lambda: backend.index(
                    chunks,
                    store=store,
                    output=output,
                    **retrieval_kwargs(),
                ),
                success="Indexed",
            )
            if result.ok:
                st.session_state["index_result"] = result.value

    outcome = st.session_state.get("index_result")
    if outcome is not None:
        st.divider()
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Indexed", outcome.indexed)
        metric_b.metric("Store", outcome.store)
        st.code(outcome.output, language=None)

# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

with query_tab:
    if backend.mode == "http":
        st.info(
            "The service answers from its own configured store. Chunks entered "
            "below are ignored in HTTP mode; index them first via `vlm-lab index` "
            "or the Index tab against the same store."
        )
        chunks = []
    else:
        st.caption(
            "Local mode rebuilds an in-memory index from these chunks. Reuse the "
            "ingestion result or upload the JSONL you indexed."
        )
        chunks = records_source_widget("query", allow_ingest=True)

    question = st.text_area(
        "Question",
        value="What does the document show?",
        height=100,
        key="query_question",
    )

    uploaded = st.file_uploader(
        "Query image (optional)", type=IMAGE_TYPES, key="query_image_upload"
    )
    manual_image = st.text_input(
        "…or enter a query image path / URL", key="query_image_path"
    )
    query_image: str | Path | None = None
    if uploaded is not None:
        query_image = save_upload(uploaded)
    elif manual_image.strip():
        query_image = manual_image.strip()

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        top_k = st.number_input(
            "Top K", min_value=1, max_value=100, value=3, key="query_top_k"
        )
    with col_b:
        candidate_k = st.number_input(
            "Candidate K",
            min_value=1,
            max_value=1000,
            value=12,
            key="query_candidate_k",
        )
    with col_c:
        max_new_tokens = st.number_input(
            "Max new tokens",
            min_value=1,
            max_value=4096,
            value=256,
            step=32,
            key="query_max_tokens",
        )

    if st.button("Answer", type="primary", key="query_run"):
        if not question.strip():
            st.warning("Enter a question.")
        elif backend.mode == "local" and not chunks:
            st.warning("Local query needs the chunks that were indexed.")
        else:
            retrieval_size: str | None = None
            retrieval_source: str | None = None
            gen_size: str | None = None
            gen_source: str | None = None
            if backend.mode == "local":
                retrieval = retrieval_kwargs()
                retrieval_size = retrieval["model_size"]
                retrieval_source = retrieval["model_source"]
                gen = model_kwargs()
                gen_size = gen["model_size"]
                gen_source = gen["model_source"]
            result = run_action(
                "Retrieving and answering",
                lambda: backend.query(
                    question,
                    chunks=chunks or None,
                    query_image=query_image,
                    top_k=int(top_k),
                    candidate_k=int(candidate_k),
                    max_new_tokens=int(max_new_tokens),
                    model_size=gen_size,
                    model_source=gen_source,
                    retrieval_model_size=retrieval_size,
                    retrieval_model_source=retrieval_source,
                ),
                success="Answered",
            )
            if result.ok:
                st.session_state["query_result"] = result.value

    outcome = st.session_state.get("query_result")
    if outcome is not None:
        st.divider()
        st.subheader("Answer")
        st.markdown(outcome.answer)
        if outcome.chunks:
            st.subheader("Cited chunks")
            rows = [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "document_id": chunk.get("document_id"),
                    "page": chunk.get("page"),
                    "title": chunk.get("title"),
                    "text": (chunk.get("text") or "")[:200],
                    "image_ref": chunk.get("image_ref"),
                }
                for chunk in outcome.chunks
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        download_json(outcome.to_dict(), "query.json", "Download answer")
