# Path: tests/e2e/test_ocr_real_models.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Opt-in real OCRia-nano extraction tests using committed diagram fixtures.

These tests never download model weights. They require:

* ``VLM_RUN_REAL_OCR_TESTS=1``;
* the optional ``[ocr]`` extra (``liteparse``);
* OCRia-nano weights already installed after explicit license acceptance
  (``vlm-lab ocr pull --backend ocria-nano --accept-license``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

pytestmark = [
    pytest.mark.real_ocr,
    pytest.mark.skipif(
        os.getenv("VLM_RUN_REAL_OCR_TESTS") != "1",
        reason="Set VLM_RUN_REAL_OCR_TESTS=1 explicitly.",
    ),
]

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "documents"
DIAGRAM_PNG = FIXTURES_DIR / "diagram_random_clean.png"
DIAGRAM_PDF = FIXTURES_DIR / "diagram_random_clean.pdf"

# Stable words from the diagram; OCR may misread punctuation/casing, so assert
# that enough anchors appear instead of matching full sentences.
ANCHOR_TOKENS = (
    "agent",
    "memory",
    "context",
    "prompt",
    "reply",
    "rag",
    "semantic",
    "episodic",
)


def _require_real_ocr_ready() -> None:
    """Skip unless liteparse and OCRia-nano weights are already installed."""
    from vlm_engineering.ingestion.liteparse_backend import LiteParseOCR

    if not LiteParseOCR.is_available():
        pytest.skip("liteparse is not installed; install the [ocr] extra to run this test.")
    probe = LiteParseOCR(backend="ocria-nano", quiet=True)
    try:
        if not probe.models_installed():
            pytest.skip(
                "OCRia-nano weights are not installed; run "
                "`vlm-lab ocr pull --backend ocria-nano --accept-license`."
            )
    finally:
        probe.close()


@pytest.fixture(autouse=True)
def _ocr_ready() -> None:
    _require_real_ocr_ready()


def _combined_text(pages: list[Any]) -> str:
    parts: list[str] = []
    for page in pages:
        parts.extend((page.text or "", page.markdown or ""))
    return "\n".join(parts).lower()


def _assert_anchor_tokens(text: str) -> None:
    matched = [token for token in ANCHOR_TOKENS if token in text]
    assert len(matched) >= 4, (
        f"Expected OCR text to contain at least 4 diagram anchors; matched={matched!r}; "
        f"text preview={text[:800]!r}"
    )


def test_fixtures_exist() -> None:
    assert DIAGRAM_PNG.is_file() and DIAGRAM_PNG.stat().st_size > 0
    assert DIAGRAM_PDF.is_file() and DIAGRAM_PDF.stat().st_size > 0


def test_parse_diagram_image_extracts_text() -> None:
    from vlm_engineering.ingestion.liteparse_backend import LiteParseOCR

    parser = LiteParseOCR(backend="ocria-nano", quiet=True)
    try:
        pages = parser.parse_document(DIAGRAM_PNG)
    finally:
        parser.close()

    assert len(pages) == 1
    text = _combined_text(pages)
    assert text.strip()
    _assert_anchor_tokens(text)
    assert pages[0].metadata["ocr_backend"] == "ocria-nano"
    assert pages[0].metadata["dpi"] == 250.0


def test_recognize_diagram_image_extracts_text() -> None:
    from vlm_engineering.ingestion.liteparse_backend import LiteParseOCR

    parser = LiteParseOCR(backend="ocria-nano", quiet=True)
    try:
        text = parser.recognize(DIAGRAM_PNG)
    finally:
        parser.close()

    assert text.strip()
    _assert_anchor_tokens(text.lower())


def test_parse_diagram_pdf_renders_page_and_extracts_text(tmp_path: Path) -> None:
    from vlm_engineering.ingestion.liteparse_backend import LiteParseOCR

    pages_dir = tmp_path / "pages"
    parser = LiteParseOCR(
        backend="ocria-nano",
        extract_blocks=True,
        extract_images=True,
        quiet=True,
    )
    try:
        pages = parser.parse_document(DIAGRAM_PDF, page_image_dir=pages_dir)
    finally:
        parser.close()

    assert len(pages) == 1
    page = pages[0]
    text = _combined_text(pages)
    assert text.strip()
    _assert_anchor_tokens(text)
    assert page.metadata["ocr_backend"] == "ocria-nano"

    page_image = Path(page.image_path)
    assert page_image.is_file()
    assert page_image.stat().st_size > 0
    assert page_image.read_bytes().startswith(b"\x89PNG")

    # The fixture PDF is one full-page raster diagram; LiteParse renders the
    # page but does not report full-page backgrounds as embedded inline images.


def test_cli_parse_diagram_pdf_to_markdown(tmp_path: Path) -> None:
    from vlm_engineering import cli

    output = tmp_path / "diagram.md"
    assert (
        cli.main(
            [
                "parse",
                str(DIAGRAM_PDF),
                "--ocr-backend",
                "ocria-nano",
                "--format",
                "markdown",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.is_file()
    text = output.read_text(encoding="utf-8")
    assert text.strip()
    _assert_anchor_tokens(text.lower())


def test_cli_parse_diagram_pdf_to_json(tmp_path: Path) -> None:
    from vlm_engineering import cli

    output = tmp_path / "diagram.json"
    assert (
        cli.main(
            [
                "parse",
                str(DIAGRAM_PDF),
                "--ocr-backend",
                "ocria-nano",
                "--format",
                "json",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert isinstance(payload, list) and len(payload) == 1
    page = payload[0]
    assert page["page"] == 1
    assert page["metadata"]["ocr_backend"] == "ocria-nano"


def test_ingestion_pipeline_processes_diagram_pdf(tmp_path: Path) -> None:
    from vlm_engineering.ingestion.liteparse_backend import LiteParseOCR
    from vlm_engineering.ingestion.pipeline import IngestionPipeline

    parser = LiteParseOCR(backend="ocria-nano", extract_images=True, quiet=True)
    pipeline = IngestionPipeline(
        None,
        ocr=parser,
        document_id="diagram",
        source_file="diagram_random_clean.pdf",
        page_image_dir=tmp_path / "pages",
        ocr_backend="ocria-nano",
    )
    try:
        results = pipeline.ingest_paths([DIAGRAM_PDF])
        chunks = pipeline.all_chunks(results)
    finally:
        pipeline.close()

    assert len(results) == 1
    assert results[0].errors == []
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.document_id == "diagram"
    assert chunk.page == 1
    assert _anchor_count(chunk.text) >= 4
    assert Path(chunk.image_ref).is_file()
    assert chunk.metadata["ocr_backend"] == "ocria-nano"


def _anchor_count(text: str) -> int:
    lowered = (text or "").lower()
    return sum(1 for token in ANCHOR_TOKENS if token in lowered)


def test_service_parse_endpoint_uses_ocria_nano(tmp_path: Path) -> None:
    pytest.importorskip("fastapi", reason="the service extra is not installed")
    pytest.importorskip("httpx", reason="the service extra is not installed")
    from fastapi.testclient import TestClient

    from vlm_engineering.service import create_app
    from vlm_engineering.service.config import ServiceConfig

    app = create_app(
        ServiceConfig(media_root=FIXTURES_DIR, output_root=tmp_path),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/parse",
            json={
                "document": DIAGRAM_PDF.name,
                "format": "markdown",
                "ocr_backend": "ocria-nano",
                "extract_images": True,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ocr_backend"] == "ocria-nano"
    assert body["total_pages"] == 1
    assert body["markdown"] and _anchor_count(body["markdown"]) >= 4
    page = body["pages"][0]
    assert page["page"] == 1
    assert page["image_path"].endswith("page-0001.png")
    assert _anchor_count(page["text"] or page["markdown"]) >= 4
    output_file = tmp_path / "parsed" / DIAGRAM_PDF.stem / "document.md"
    assert output_file.is_file()
