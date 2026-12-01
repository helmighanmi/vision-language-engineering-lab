# Path: src/vlm_engineering/ui/pages/evaluation.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Retrieval evaluation over labelled cases."""

from __future__ import annotations

import streamlit as st

from vlm_engineering.ui.common import (
    current_backend,
    download_json,
    records_source_widget,
    retrieval_kwargs,
    run_action,
)

backend = current_backend()
st.title("📊 Evaluation")
st.caption(
    "Measure recall, nDCG and MRR for retrieval over labelled chunk IDs. "
    "Relevance metrics are computed only for cases with relevant_ids."
)

st.markdown(
    """
Provide two datasets:

- **Chunks** — `VisualChunk` records (text and/or `image_ref`).
- **Cases** — each with `case_id`, `query`, and optionally `relevant_ids`,
  `query_image`, and `keypoints`.

Upload JSON/JSONL, paste records, or reuse the last ingestion result.
"""
)

cases_tab, run_tab = st.tabs(["Cases", "Run"])

with cases_tab:
    cases = records_source_widget("eval_cases", height=200)
    st.caption(f"{len(cases)} case(s) loaded.")

with run_tab:
    chunks = records_source_widget("eval_chunks", allow_ingest=True)
    st.caption(f"{len(chunks)} chunk(s) loaded.")

    col_a, col_b = st.columns(2)
    with col_a:
        k_values_text = st.text_input(
            "K values (comma separated)",
            value="1, 3, 5",
            key="eval_k_values",
        )
    with col_b:
        prompt = st.text_input(
            "Embedding prompt (optional)", key="eval_prompt"
        )

    if st.button("Evaluate", type="primary", key="eval_run"):
        try:
            k_values = tuple(
                sorted(
                    {
                        int(part.strip())
                        for part in k_values_text.split(",")
                        if part.strip()
                    }
                )
            )
        except ValueError:
            st.error("K values must be comma-separated integers.")
            k_values = ()

        if not k_values or any(value <= 0 for value in k_values):
            st.error("K values must be positive integers.")
        elif not cases:
            st.warning("Provide at least one evaluation case.")
        elif not chunks:
            st.warning("Provide at least one chunk.")
        else:
            result = run_action(
                "Evaluating retrieval",
                lambda: backend.evaluate(
                    cases,
                    chunks,
                    k_values=k_values,
                    prompt=prompt or None,
                    **retrieval_kwargs(),
                ),
                success="Evaluation finished",
            )
            if result.ok:
                st.session_state["evaluation_result"] = result.value

outcome = st.session_state.get("evaluation_result")
if outcome is not None:
    st.divider()
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Cases", outcome.case_count)
    metric_b.metric("k", ", ".join(str(value) for value in outcome.k_values))
    metric_c.metric("Mean latency", f"{outcome.latency_ms_mean:.1f} ms")

    st.subheader("Aggregate metrics")
    st.dataframe(
        [
            {"metric": name, "value": value}
            for name, value in sorted(outcome.aggregate.items())
        ],
        use_container_width=True,
        hide_index=True,
    )

    if outcome.cases:
        st.subheader("Per-case results")
        rows = []
        for case in outcome.cases:
            metrics = case.get("metrics") or {}
            rows.append(
                {
                    "case_id": case.get("case_id"),
                    "retrieved_ids": ", ".join(case.get("retrieved_ids") or ()),
                    "relevant_ids": ", ".join(case.get("relevant_ids") or ()),
                    "metrics": ", ".join(
                        f"{name}={value:.3f}"
                        for name, value in sorted(metrics.items())
                    ),
                    "latency_ms": round(float(case.get("latency_ms") or 0.0), 1),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

    download_json(outcome.to_dict(), "evaluation.json", "Download report")
