# Path: src/vlm_engineering/ingestion/__init__.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Document ingestion: page parsing, native text extraction and pluggable OCR."""

from .liteparse_backend import LiteParseOCR, list_models, pull_models, remove_models
from .ocr import (
    DocumentParser,
    NullOCR,
    OCRAdapter,
    OCRTextItem,
    ParsedImage,
    ParsedPage,
)
from .pipeline import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    IngestionPipeline,
    IngestionResult,
)

__all__ = [
    "DocumentParser",
    "IngestionPipeline",
    "IngestionResult",
    "LiteParseOCR",
    "NullOCR",
    "OCRAdapter",
    "OCRTextItem",
    "ParsedImage",
    "ParsedPage",
    "SUPPORTED_DOCUMENT_EXTENSIONS",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "list_models",
    "pull_models",
    "remove_models",
]
