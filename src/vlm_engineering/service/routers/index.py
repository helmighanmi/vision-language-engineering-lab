# Path: src/vlm_engineering/service/routers/index.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Chunk indexing as an asynchronous job.

The request is validated and the target store is constructed before the job is
accepted, so an unreadable ``VLM_SERVICE_OUTPUT_ROOT``, a disabled remote
image, or a missing ``[stores]`` extra answers immediately instead of failing
silently inside the background task.
"""

from __future__ import annotations

import uuid
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Request, status

from ...exceptions import InputValidationError
from ..policy import reject_model_overrides, resolve_media_reference, resolve_output_path
from ..schemas import IndexRequest, IndexResponse, JobResponse
from .dependencies import job_registry, service_config, service_runtime

router = APIRouter(prefix="/v1", tags=["indexing"])


def _reject_embed_overrides(payload: IndexRequest, configured_size: str | None) -> None:
    """Reject per-request embedding model selection.

    ``embed_model_size`` carries a default so only an explicitly supplied value
    is compared against ``VLM_SERVICE_MODEL_SIZE``; callers that omit it simply
    get the service-wide model.
    """
    reject_model_overrides(model_path=payload.embed_model_path)
    if "embed_model_size" not in payload.model_fields_set:
        return
    if payload.embed_model_size != (configured_size or "2b"):
        raise InputValidationError(
            "Per-request model selection is not supported; "
            "configure VLM_SERVICE_MODEL_SIZE, VLM_SERVICE_MODEL_ID or "
            "VLM_SERVICE_MODEL_PATH instead."
        )


def _chunk_inputs(chunks: list[dict[str, Any]], config: Any) -> list[dict[str, str]]:
    """Build one embedding input per chunk, validating any media reference."""
    inputs: list[dict[str, str]] = []
    for chunk in chunks:
        value: dict[str, str] = {}
        text = chunk.get("text")
        if isinstance(text, str) and text.strip():
            value["text"] = text
        image = chunk.get("image_ref") or chunk.get("image")
        if isinstance(image, str) and image.strip():
            value["image"] = resolve_media_reference(image, config)
        if not value:
            raise InputValidationError("each chunk needs non-empty text or an image reference.")
        inputs.append(value)
    return inputs


def _store_for(
    payload: IndexRequest, request: Request, output: Path
) -> tuple[Any, str]:
    """Construct (or reuse) the store named by the request.

    When the request omits ``store``, fall back to ``VLM_SERVICE_STORE`` so
    indexing and querying hit the same store by default. Returns the store and
    the store kind actually used.
    """
    runtime = service_runtime(request)
    config = service_config(request)
    store_kind = payload.store if "store" in payload.model_fields_set else config.store
    if store_kind == "sqlite-vec":
        return runtime.store("sqlite-vec", path=output), store_kind
    if store_kind == "qdrant":
        return (
            runtime.store(
                "qdrant",
                host=config.qdrant_host,
                port=config.qdrant_port,
                collection=config.qdrant_collection,
                api_key=config.qdrant_api_key,
                https=config.qdrant_https,
            ),
            store_kind,
        )
    return runtime.store("memory"), store_kind


def _run_index(
    payload: IndexRequest,
    store: Any,
    runtime: Any,
    inputs: list[dict[str, str]],
    ids: list[str],
    output: Path,
    store_kind: str,
    effective_output: str,
) -> dict[str, Any]:
    """Embed and persist chunks inside the background task."""
    with runtime.limiter.slot("index"):
        embeddings = np.asarray(runtime.embedder.encode(inputs), dtype=np.float64)
        if embeddings.ndim != 2 or len(embeddings) != len(inputs):
            raise InputValidationError("Embedding provider returned an unexpected shape.")
        store.add(embeddings, payload.chunks, ids=ids)
        store.persist(output)
    response = IndexResponse(indexed=len(inputs), store=store_kind, output=effective_output)
    return response.model_dump()


@router.post("/index", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def index(
    payload: IndexRequest,
    request: Request,
    background: BackgroundTasks,
) -> JobResponse:
    """Queue embedding and indexing of chunks and return a job id."""
    config = service_config(request)
    runtime = service_runtime(request)
    registry = job_registry(request)
    _reject_embed_overrides(payload, config.model_size)
    # When the client omits output, index into the same path the query route
    # reads from (VLM_SERVICE_STORE_PATH, default "index") so index and query
    # hit the same sqlite-vec file instead of diverging silos.
    effective_output = (
        payload.output if "output" in payload.model_fields_set else config.store_path
    )
    output = resolve_output_path(effective_output, config)
    inputs = _chunk_inputs(payload.chunks, config)
    store, store_kind = _store_for(payload, request, output)
    explicit_ids: list[str] = []
    for chunk in payload.chunks:
        chunk_id = chunk.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id.strip():
            explicit_ids.append(chunk_id)
    if len(set(explicit_ids)) != len(explicit_ids):
        raise InputValidationError("chunk_id values must be unique within one indexing batch.")
    ids = [str(chunk.get("chunk_id") or uuid.uuid4()) for position, chunk in enumerate(payload.chunks)]
    job = registry.create("index")
    background.add_task(
        registry.run,
        job.job_id,
        partial(_run_index, payload, store, runtime, inputs, ids, output, store_kind, effective_output),
    )
    return JobResponse(job_id=job.job_id)
