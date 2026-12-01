# Path: src/vlm_engineering/ui/pages/vlm.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Qwen3-VL description and structured visual analysis."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from vlm_engineering.ui.common import (
    current_backend,
    download_json,
    model_kwargs,
    run_action,
    save_upload,
)

IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"]

backend = current_backend()
st.title("🖼️ VLM Playground")
st.caption("Ask Qwen3-VL about an image, or extract structured visual analysis for RAG.")

uploaded = st.file_uploader("Upload an image", type=IMAGE_TYPES)
manual_path = st.text_input(
    "…or enter a local path or HTTP(S) URL",
    key="vlm_manual_path",
)

if backend.mode == "http":
    st.caption(
        "The service resolves local paths against its media root and can fetch "
        "HTTP(S) URLs. Uploads are saved locally, so prefer a URL or a shared path."
    )

source: str | Path | None = None
if uploaded is not None:
    source = save_upload(uploaded)
elif manual_path.strip():
    source = manual_path.strip()

if source is not None:
    st.image(str(source), caption=Path(str(source)).name, use_container_width=True)

describe_tab, analyze_tab = st.tabs(["Describe / ask", "Structured analysis"])

with describe_tab:
    prompt = st.text_area(
        "Prompt",
        value="Describe this image precisely.",
        height=120,
        key="vlm_prompt",
    )
    system_prompt = st.text_input("System prompt (optional)", key="vlm_system_prompt")
    max_new_tokens = st.number_input(
        "Max new tokens",
        min_value=1,
        max_value=4096,
        value=512,
        step=32,
        key="vlm_max_tokens",
    )
    if st.button("Generate", type="primary", disabled=source is None) and source is not None:
        image_source: str | Path = source
        result = run_action(
            "Generating with Qwen3-VL",
            lambda: backend.describe(
                image_source,
                prompt,
                max_new_tokens=int(max_new_tokens),
                system_prompt=system_prompt or None,
                **model_kwargs(),
            ),
            success="Generation finished",
        )
        if result.ok:
            st.session_state["vlm_describe_result"] = result.value

    answer = st.session_state.get("vlm_describe_result")
    if answer:
        st.subheader("Answer")
        st.markdown(str(answer))

with analyze_tab:
    if backend.mode == "http":
        st.info(
            "The HTTP service exposes `/v1/analyze` as an alias of describe, so "
            "structured analysis is only available in local mode."
        )
    else:
        st.caption(
            "Runs the package's structured RAG analysis prompt and validates the "
            "JSON into a VisualAnalysis object."
        )
        if (
            st.button("Analyze image", type="primary", disabled=source is None)
            and source is not None
        ):
            analyze_source: str | Path = source
            result = run_action(
                "Analyzing image",
                lambda: backend.analyze(analyze_source, **model_kwargs()),
                success="Analysis finished",
            )
            if result.ok:
                st.session_state["vlm_analyze_result"] = result.value

        analysis = st.session_state.get("vlm_analyze_result")
        if analysis is not None:
            st.json(analysis)
            download_json(analysis, "analysis.json")
