# Path: src/vlm_engineering/ui/__init__.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Optional Streamlit lab UI and its backend adapters.

Importing this package does **not** import Streamlit. The adapter in
:mod:`vlm_engineering.ui.backend` is plain Python and is used by the tests;
:mod:`vlm_engineering.ui.app` is the Streamlit entrypoint and is only imported
by ``streamlit run``.
"""

from .backend import (
    BackendMode,
    Capabilities,
    EmbeddingOutcome,
    EvaluationOutcome,
    ExtractionOutcome,
    HttpBackend,
    IndexOutcome,
    IngestOutcome,
    LabBackend,
    LocalBackend,
    OcrStatus,
    ParsedDocument,
    QueryOutcome,
    RerankItem,
    RerankOutcome,
    build_backend,
)

__all__ = [
    "BackendMode",
    "Capabilities",
    "EmbeddingOutcome",
    "EvaluationOutcome",
    "ExtractionOutcome",
    "HttpBackend",
    "IndexOutcome",
    "IngestOutcome",
    "LabBackend",
    "LocalBackend",
    "OcrStatus",
    "ParsedDocument",
    "QueryOutcome",
    "RerankItem",
    "RerankOutcome",
    "build_backend",
]
