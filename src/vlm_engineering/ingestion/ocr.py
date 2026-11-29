# Path: src/vlm_engineering/ingestion/ocr.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Pluggable OCR and document-parsing interfaces.

``OCRAdapter`` stays deliberately small: it converts one image to text and is
all the ingestion pipeline needs for image-only workflows. ``DocumentParser``
adds page-aware Markdown, layout blocks and extracted images for PDF/Office
documents; :class:`~vlm_engineering.ingestion.liteparse_backend.LiteParseOCR`
implements both.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class OCRTextItem:
    """One recognised text line with its page-space bounding box."""

    text: str
    bbox: tuple[float, float, float, float] | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ParsedImage:
    """An image embedded in a document, written to disk by the parser."""

    name: str
    path: str
    page: int
    bbox: tuple[float, float, float, float] | None = None
    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    duplicate_of: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """One parsed page: text, Markdown, layout blocks and extracted images."""

    page: int
    text: str
    markdown: str
    text_items: tuple[OCRTextItem, ...] = ()
    blocks: tuple[dict[str, Any], ...] = ()
    images: tuple[ParsedImage, ...] = ()
    image_path: str = ""
    width: float = 0.0
    height: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class OCRAdapter(Protocol):
    """Recognize text in an image file."""

    def recognize(self, image_path: str | Path) -> str:
        """Return the OCR text for ``image_path``."""
        ...


@runtime_checkable
class DocumentParser(Protocol):
    """Parse a document into page-aware text, Markdown and images."""

    def parse_document(
        self,
        path: str | Path,
        *,
        page_image_dir: str | Path | None = None,
    ) -> list[ParsedPage]:
        """Return parsed pages for ``path``.

        When ``page_image_dir`` is provided, implementations should render each
        page to a PNG inside that directory and set :attr:`ParsedPage.image_path`.
        """
        ...


class NullOCR:
    """No-op OCR that returns an empty string."""

    def recognize(self, image_path: str | Path) -> str:
        return ""


__all__ = [
    "DocumentParser",
    "NullOCR",
    "OCRAdapter",
    "OCRTextItem",
    "ParsedImage",
    "ParsedPage",
]
