# Path: src/vlm_engineering/ui/pages/ocr_parse.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""OCRia-nano model management and document parsing."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from vlm_engineering.ui.backend import IMAGE_MODES, OCR_BACKENDS, PARSE_FORMATS
from vlm_engineering.ui.common import (
    current_backend,
    download_json,
    download_text,
    render_image_gallery,
    run_action,
    save_upload,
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
st.title("🔎 OCR & Parse")
st.caption(
    "Manage OCRia-nano once, then parse PDFs, images and Office documents to "
    "Markdown, text or structured JSON."
)

models_tab, parse_tab = st.tabs(["OCRia-nano models", "Parse a document"])

# ---------------------------------------------------------------------------
# Model management
# ---------------------------------------------------------------------------

with models_tab:
    if backend.mode == "http":
        st.info(
            "OCR model management runs on the service host. Switch to the local "
            "backend to pull or remove OCRia-nano weights."
        )
    else:
        ocr_backend = st.selectbox("Backend", OCR_BACKENDS, key="ocr_model_backend")

        if st.button("Check status", type="primary"):
            result = run_action(
                "Checking OCR models",
                lambda: backend.ocr_status(ocr_backend),
            )
            if result.ok:
                st.session_state["ocr_status"] = result.value

        status = st.session_state.get("ocr_status")
        if status is not None and status.backend == ocr_backend:
            col_a, col_b = st.columns(2)
            col_a.metric("LiteParse", "available" if status.liteparse_available else "missing")
            col_b.metric("Models", "installed" if status.models_installed else "missing")
            if status.installed_models:
                st.caption("Installed: " + ", ".join(status.installed_models))
            if status.detail:
                st.warning(status.detail)

        st.divider()
        st.subheader("Pull OCRia-nano")
        st.caption(
            "The OCRia-nano-1 weights are licensed separately from this package "
            "and are never downloaded implicitly."
        )
        accept = st.checkbox(
            "I have reviewed and accept the OCRia-nano-1 model license."
        )
        from_dir = st.text_input(
            "Install from a local directory (optional)",
            key="ocr_from_dir",
            help="Use this for an offline install.",
        )
        if st.button("Download models", disabled=not accept):
            result = run_action(
                "Downloading OCRia-nano weights",
                lambda: backend.ocr_pull(
                    ocr_backend,
                    accept_license=accept,
                    from_dir=from_dir or None,
                    quiet=True,
                ),
                success="Download finished",
            )
            if result.ok:
                if result.value:
                    st.success(f"Installed at {result.value}")
                else:
                    st.info("No download was needed.")
                st.session_state.pop("ocr_status", None)

        st.divider()
        st.subheader("Remove models")
        confirm = st.checkbox(
            "I understand this deletes the installed OCRia-nano weights."
        )
        if st.button("Remove OCRia-nano weights", disabled=not confirm):
            result = run_action(
                "Removing OCRia-nano weights",
                lambda: backend.ocr_remove(ocr_backend),
            )
            if result.ok:
                if result.value:
                    st.success(f"Removed {result.value}")
                else:
                    st.info("Nothing to remove.")
                st.session_state.pop("ocr_status", None)

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

with parse_tab:
    if backend.mode == "http":
        st.caption(
            "In HTTP mode the service resolves the path against its own media "
            "root. Uploads are saved locally, so only use them if the service "
            "sees the same directory; otherwise enter a server-side path."
        )

    uploaded = st.file_uploader(
        "Upload a PDF, image or Office document",
        type=DOCUMENT_TYPES,
    )
    manual_path = st.text_input(
        "…or enter a path (HTTP: must be visible to the service)",
        key="parse_manual_path",
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        parse_backend = st.selectbox("OCR backend", OCR_BACKENDS, key="parse_backend")
        output_format = st.selectbox("Format", PARSE_FORMATS, key="parse_format")
    with col_b:
        dpi = st.number_input(
            "DPI",
            min_value=50.0,
            max_value=600.0,
            value=250.0,
            step=10.0,
            key="parse_dpi",
        )
        pages = st.text_input("Pages (e.g. 1-5,10)", key="parse_pages")
    with col_c:
        max_pages = st.number_input(
            "Max pages",
            min_value=1,
            max_value=10000,
            value=1000,
            step=1,
            key="parse_max_pages",
        )
        extract_blocks = st.checkbox("Extract layout/table blocks", key="parse_blocks")
        extract_images = st.checkbox(
            "Extract embedded images", value=True, key="parse_images"
        )

    image_mode = st.selectbox("Markdown image mode", IMAGE_MODES, key="parse_image_mode")

    if st.button("Parse", type="primary"):
        if uploaded is None and not manual_path.strip():
            st.warning("Upload a file or enter a path.")
        else:
            source: str | Path
            if uploaded is not None:
                source = save_upload(uploaded)
            else:
                source = manual_path.strip()
            stem = Path(str(source)).stem or "document"
            pages_dir = session_media_dir() / "parsed" / stem / "pages"
            result = run_action(
                "Parsing document",
                lambda: backend.parse(
                    source,
                    backend=parse_backend,
                    output_format=output_format,
                    dpi=dpi,
                    pages=pages or None,
                    max_pages=int(max_pages),
                    extract_blocks=extract_blocks,
                    extract_images=extract_images,
                    image_mode=image_mode,
                    page_image_dir=pages_dir,
                ),
                success="Document parsed",
            )
            if result.ok:
                st.session_state["parse_result"] = result.value

    parsed = st.session_state.get("parse_result")
    if parsed is not None:
        st.divider()
        st.subheader(f"{Path(parsed.document).name} · {parsed.total_pages} page(s)")
        st.caption(
            f"format={parsed.format} · OCR={parsed.ocr_backend} · dpi={parsed.dpi:g}"
        )

        if parsed.markdown:
            st.markdown(parsed.markdown)
            download_text(parsed.markdown, "document.md", "Download Markdown")
        elif parsed.text:
            st.text_area("Extracted text", parsed.text, height=420)
            download_text(parsed.text, "document.txt", "Download text")
        else:
            st.json(parsed.pages)
            download_json(parsed.pages, "parse.json")

        with st.expander("Page details"):
            summary = [
                {
                    "page": page.get("page"),
                    "width": page.get("width"),
                    "height": page.get("height"),
                    "text_items": len(page.get("text_items") or ()),
                    "blocks": len(page.get("blocks") or ()),
                    "images": len(page.get("images") or ()),
                }
                for page in parsed.pages
            ]
            st.dataframe(summary, use_container_width=True)

        st.subheader("Page images")
        render_image_gallery(
            [page.get("image_path") for page in parsed.pages]
        )
