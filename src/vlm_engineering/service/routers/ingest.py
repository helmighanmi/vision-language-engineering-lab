# Path: src/vlm_engineering/service/routers/ingest.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Image/document ingestion as an asynchronous job.

Ingestion is long-running (one VLM analysis per page), so the route validates
the request, queues a job and returns ``202`` immediately. Directory expansion
mirrors the CLI: one level deep, supported image/document suffixes only, and
every expanded file stays inside ``VLM_SERVICE_MEDIA_ROOT``.
"""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Request, status

from ...exceptions import InputValidationError, OptionalDependencyError
from ...ingestion.pipeline import SUPPORTED_IMAGE_EXTENSIONS
from ..policy import resolve_document_entries, resolve_output_path
from ..schemas import IngestRequest, IngestResponse, IngestResultItem, JobResponse
from .dependencies import job_registry, service_config, service_runtime

router = APIRouter(prefix="/v1", tags=["ingestion"])


def _ingestion_pipeline() -> Any:
    """Import the pipeline lazily so a missing install maps to 503, not 500."""
    try:
        from ...ingestion.pipeline import IngestionPipeline
    except ImportError as exc:  # pragma: no cover - ingested extras are installed in tests
        raise OptionalDependencyError(
            'Ingestion needs the [ingest] extra: pip install "vision-language-engineering-lab[ingest]"'
        ) from exc
    return IngestionPipeline


def _safe_document_id(value: str) -> str:
    """Make a document id safe to use as a single output directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip(".-")
    return cleaned or "document"


def _run_ingest(
    pipeline_class: Any,
    payload: IngestRequest,
    runtime: Any,
    config: Any,
    entries: list[str],
) -> dict[str, Any]:
    """Execute ingestion inside the background task and shape the response."""
    backend = payload.resolved_ocr_backend(config.ocr_backend)
    if backend == "none" and any(
        Path(entry).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS for entry in entries
    ):
        raise InputValidationError(
            "PDF/Office ingestion requires ocr_backend=ocria-nano (or tesseract)."
        )

    generator: Any = None if payload.no_vlm else runtime.generator
    ocr: Any = None
    page_image_dir: Path | None = None
    if backend != "none":
        ocr = runtime.build_ocr(
            backend=backend,
            extract_images=True,
            image_mode="placeholder",
        )
        if config.output_root is not None:
            page_image_dir = resolve_output_path(
                f"pages/{_safe_document_id(payload.document_id)}", config
            )

    pipeline = pipeline_class(
        generator,
        ocr=ocr,
        document_id=payload.document_id,
        source_file=payload.source_file,
        page_image_dir=page_image_dir,
        ocr_backend=backend,
    )
    try:
        with runtime.limiter.slot("ingest"):
            results = pipeline.ingest_paths(entries)
    finally:
        pipeline.close()

    items = [
        IngestResultItem(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source_file=chunk.source_file,
            page=chunk.page,
            chunk_type=chunk.chunk_type,
            title=chunk.title,
            text=chunk.text,
            image_ref=chunk.image_ref,
            errors=list(result.errors),
        )
        for result in results
        for chunk in result.chunks
    ]
    response = IngestResponse(
        results=items,
        total_chunks=len(items),
        total_errors=sum(len(result.errors) for result in results),
    )
    return response.model_dump()


@router.post("/ingest", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest(
    payload: IngestRequest,
    request: Request,
    background: BackgroundTasks,
) -> JobResponse:
    """Queue ingestion of local images/documents (or directories) and return a job id."""
    config = service_config(request)
    runtime = service_runtime(request)
    registry = job_registry(request)
    pipeline_class = _ingestion_pipeline()
    if not payload.document_id or not payload.document_id.strip():
        raise InputValidationError("document_id must be a non-empty string.")
    if not payload.source_file or not payload.source_file.strip():
        raise InputValidationError("source_file must be a non-empty string.")
    references = [*payload.documents, *payload.images]
    entries = resolve_document_entries(references, config)
    backend = payload.resolved_ocr_backend(config.ocr_backend)
    if backend == "none" and any(
        Path(entry).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS for entry in entries
    ):
        raise InputValidationError(
            "PDF/Office ingestion requires ocr_backend=ocria-nano (or tesseract)."
        )
    job = registry.create("ingest")
    background.add_task(
        registry.run,
        job.job_id,
        partial(_run_ingest, pipeline_class, payload, runtime, config, entries),
    )
    return JobResponse(job_id=job.job_id)
