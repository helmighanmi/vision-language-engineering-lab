# Path: src/vlm_engineering/service/routers/parse.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Synchronous document parsing to Markdown, text or structured JSON."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import APIRouter, Request

from ...exceptions import InputValidationError
from ..policy import resolve_local_document
from ..schemas import (
    ParseImage,
    ParsePage,
    ParseRequest,
    ParseResponse,
    ParseTextItem,
)
from .dependencies import service_config, service_runtime

router = APIRouter(prefix="/v1", tags=["parsing"])


def _safe_document_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip(".-")
    return cleaned or "document"


@router.post("/parse", response_model=ParseResponse)
def parse_document(payload: ParseRequest, request: Request) -> ParseResponse:
    """Parse one local document/image with the configured OCR backend."""
    config = service_config(request)
    runtime = service_runtime(request)
    document = resolve_local_document(payload.document, config)

    output_dir: Path | None = None
    assets_dir: Path | None = None
    pages_dir: Path | None = None
    if config.output_root is not None:
        # Inline normalization + startswith so CodeQL's barrier guard applies
        # to the mkdir/write_text sinks below.
        root_str = os.path.realpath(str(config.output_root))
        rel = f"parsed/{_safe_document_id(document.stem)}"
        fullpath = os.path.realpath(os.path.join(root_str, rel))
        base_path = root_str + os.sep
        if not fullpath.startswith(base_path):
            raise InputValidationError(f"output escapes {config.output_root}: {fullpath}")
        output_dir = Path(fullpath)
        output_dir.mkdir(parents=True, exist_ok=True)
        if payload.extract_images:
            assets_dir = output_dir / "assets"
        pages_dir = output_dir / "pages"

    backend = payload.ocr_backend or config.ocr_backend
    if backend == "none":
        raise InputValidationError(
            "Parsing requires ocr_backend=ocria-nano or tesseract; "
            "configure VLM_SERVICE_OCR_BACKEND or set ocr_backend in the request."
        )

    adapter = runtime.build_ocr(
        backend=backend,
        dpi=payload.dpi,
        target_pages=payload.pages,
        extract_blocks=payload.extract_blocks,
        extract_images=payload.extract_images,
        image_output_dir=assets_dir,
    )
    try:
        with runtime.limiter.slot("ocr"):
            pages = adapter.parse_document(document, page_image_dir=pages_dir)
    finally:
        adapter.close()

    parsed_pages = [
        ParsePage(
            page=page.page,
            text=page.text,
            markdown=page.markdown,
            image_path=page.image_path,
            width=page.width,
            height=page.height,
            text_items=[
                ParseTextItem(
                    text=item.text,
                    bbox=list(item.bbox) if item.bbox is not None else None,
                    confidence=item.confidence,
                )
                for item in page.text_items
            ],
            blocks=list(page.blocks),
            images=[
                ParseImage(
                    name=image.name,
                    path=image.path,
                    page=image.page,
                    bbox=list(image.bbox) if image.bbox is not None else None,
                    width=image.width,
                    height=image.height,
                    format=image.image_format,
                    duplicate_of=image.duplicate_of,
                )
                for image in page.images
            ],
        )
        for page in pages
    ]
    all_images = [image for page in parsed_pages for image in page.images]

    if output_dir is not None:
        if payload.format == "markdown":
            (output_dir / "document.md").write_text(
                "\n\n".join(page.markdown or page.text for page in pages) + "\n",
                encoding="utf-8",
            )
        elif payload.format == "text":
            (output_dir / "document.txt").write_text(
                "\n\n".join(page.text for page in pages) + "\n",
                encoding="utf-8",
            )
        else:
            (output_dir / "parse.json").write_text(
                json.dumps(
                    [page.model_dump() for page in parsed_pages],
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

    return ParseResponse(
        document=str(document),
        format=payload.format,
        ocr_backend=backend,
        dpi=adapter.dpi,
        total_pages=len(parsed_pages),
        markdown=(
            "\n\n".join(page.markdown or page.text for page in pages)
            if payload.format == "markdown"
            else None
        ),
        text=(
            "\n\n".join(page.text for page in pages)
            if payload.format == "text"
            else None
        ),
        pages=parsed_pages,
        images=all_images,
        output_dir=(
            str(output_dir.relative_to(config.output_root))
            if output_dir is not None and config.output_root is not None
            else None
        ),
    )
