# Path: src/vlm_engineering/ui/pages/extraction.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""NuExtract3 template-guided and Markdown document extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from vlm_engineering.ui.common import (
    current_backend,
    download_json,
    download_text,
    model_kwargs,
    run_action,
    save_upload,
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

DEFAULT_TEMPLATE = json.dumps(
    {
        "invoice_number": "",
        "invoice_date": "",
        "vendor": "",
        "total": 0.0,
        "line_items": [
            {"description": "", "quantity": 0, "unit_price": 0.0, "amount": 0.0}
        ],
    },
    indent=2,
)

backend = current_backend()
st.title("📋 Extraction")
st.caption(
    "Run NuExtract3 to return template-guided JSON or transcribe a document as "
    "Markdown. The model is selected on the server or in the sidebar."
)

uploaded = st.file_uploader("Upload an image or document", type=DOCUMENT_TYPES)
manual_path = st.text_input(
    "…or enter a path or HTTP(S) URL",
    key="extract_manual_path",
)

source: str | Path | None = None
if uploaded is not None:
    source = save_upload(uploaded)
elif manual_path.strip():
    source = manual_path.strip()

if source is not None:
    st.caption(f"Input: `{Path(str(source)).name}`")

mode = st.radio(
    "Mode",
    ("Template JSON", "Markdown content"),
    horizontal=True,
    key="extract_mode",
)

template: dict[str, Any] | None = None
if mode == "Template JSON":
    template_text = st.text_area(
        "Template JSON",
        value=DEFAULT_TEMPLATE,
        height=280,
        key="extract_template",
    )
    try:
        parsed_template = json.loads(template_text)
        if not isinstance(parsed_template, dict):
            st.error("The template must be a JSON object.")
        else:
            template = parsed_template
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON template: {exc}")

instructions = st.text_area(
    "Instructions (optional)",
    height=100,
    key="extract_instructions",
    placeholder="For example: return amounts as numbers without currency symbols.",
)
enable_thinking = st.checkbox("Enable thinking", key="extract_thinking")
max_new_tokens = st.number_input(
    "Max new tokens",
    min_value=1,
    max_value=8192,
    value=2048,
    step=128,
    key="extract_max_tokens",
)

st.divider()
st.subheader("Generator")
base_url: str | None = None
served_model: str | None = None
api_key: str | None = None

if backend.mode == "http":
    st.info("Extraction uses the VLM configured on the service.")
else:
    generator = st.radio(
        "Generator",
        ("Local Qwen3-VL", "OpenAI-compatible server"),
        horizontal=True,
        key="extract_generator",
    )
    if generator == "OpenAI-compatible server":
        server_col, model_col = st.columns(2)
        base_url = server_col.text_input(
            "Base URL",
            value="http://localhost:1234/v1",
            key="extract_base_url",
        )
        served_model = model_col.text_input(
            "Served model",
            value="NuExtract3",
            key="extract_served_model",
        )
        api_key = st.text_input("API key (optional)", type="password", key="extract_api_key")

if st.button("Extract", type="primary", disabled=source is None) and source is not None:
    if mode == "Template JSON" and not template:
        st.warning("Provide a valid JSON template or switch to Markdown content.")
    else:
        extract_source: str | Path = source
        kwargs = model_kwargs() if base_url is None else {}
        result = run_action(
            "Running NuExtract3",
            lambda: backend.extract(
                extract_source,
                template=template,
                instructions=instructions or None,
                markdown=mode == "Markdown content",
                base_url=base_url,
                model=served_model,
                api_key=api_key,
                max_new_tokens=int(max_new_tokens),
                enable_thinking=enable_thinking,
                **kwargs,
            ),
            success="Extraction finished",
        )
        if result.ok:
            st.session_state["extraction_result"] = result.value

outcome = st.session_state.get("extraction_result")
if outcome is not None:
    st.divider()
    st.caption(f"Model: {outcome.model}")
    if outcome.data is not None:
        st.subheader("Structured JSON")
        st.json(outcome.data)
        download_json(outcome.data, "extraction.json")
    if outcome.markdown is not None:
        st.subheader("Markdown")
        st.markdown(outcome.markdown)
        download_text(outcome.markdown, "extraction.md", "Download Markdown")
