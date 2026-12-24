# Path: src/vlm_engineering/ui/backend.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Backend adapters for the Streamlit lab UI.

Two adapters implement the same small protocol:

* :class:`LocalBackend` imports the library and runs everything in-process.
* :class:`HttpBackend` talks to a running ``vlm-lab serve`` instance.

This module deliberately does **not** import Streamlit or any optional backend
at module load time, so it can be unit-tested and reused from scripts. Optional
dependencies are imported lazily and missing extras surface as
:class:`~vlm_engineering.exceptions.OptionalDependencyError` with an install
hint instead of an ``ImportError`` traceback.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from ..exceptions import (
    InputValidationError,
    OptionalDependencyError,
    VLMEngineeringError,
)

BackendMode = Literal["local", "http"]

OCR_BACKENDS: tuple[str, ...] = ("ocria-nano",)
PARSE_FORMATS: tuple[str, ...] = ("markdown", "text", "json")
IMAGE_MODES: tuple[str, ...] = ("placeholder", "off", "embed")

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"})

_HTTP_HINT = (
    "The HTTP backend needs the [service] extra: "
    'pip install "vision-language-engineering-lab[service]"'
)


def _has_module(name: str) -> bool:
    """Return True when ``name`` can be imported, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken environments
        return False


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Capabilities:
    """Which optional capabilities are available in the current process."""

    liteparse: bool
    qwen: bool
    httpx: bool
    service: bool
    stores: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class OcrStatus:
    """State of the LiteParse / OCRia-nano installation."""

    backend: str
    liteparse_available: bool
    models_installed: bool
    installed_models: tuple[str, ...] = ()
    detail: str = ""

    @property
    def ready(self) -> bool:
        return self.liteparse_available and self.models_installed


@dataclass(frozen=True)
class ParsedDocument:
    """Page-aware parse result, independent of the backend that produced it."""

    document: str
    format: str
    ocr_backend: str
    dpi: float
    total_pages: int
    markdown: str | None
    text: str | None
    pages: tuple[dict[str, Any], ...]
    images: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class IngestOutcome:
    """VisualChunk payloads produced by ingestion."""

    chunks: tuple[dict[str, Any], ...]
    errors: tuple[str, ...]

    def to_jsonl(self) -> str:
        """Serialize chunks as JSONL, ready for ``vlm-lab index``."""
        return "\n".join(
            json.dumps(chunk, ensure_ascii=False, default=_json_default)
            for chunk in self.chunks
        )


@dataclass(frozen=True)
class ExtractionOutcome:
    """Structured JSON or Markdown produced by NuExtract3."""

    model: str
    data: dict[str, Any] | None = None
    markdown: str | None = None


@dataclass(frozen=True)
class EmbeddingOutcome:
    """One embedding vector for text, an image, or both."""

    vector: tuple[float, ...]
    dimensions: int
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "vector": list(self.vector),
        }


@dataclass(frozen=True)
class RerankItem:
    """One reranked candidate."""

    score: float
    rank: int
    text: str | None = None
    image: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "text": self.text,
            "image": self.image,
        }


@dataclass(frozen=True)
class RerankOutcome:
    """Candidates ordered by relevance to a query."""

    results: tuple[RerankItem, ...]
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "results": [result.to_dict() for result in self.results],
        }


@dataclass(frozen=True)
class IndexOutcome:
    """Result of embedding and persisting chunks."""

    indexed: int
    store: str
    output: str


@dataclass(frozen=True)
class QueryOutcome:
    """Retrieval-augmented answer and the evidence it cited."""

    answer: str
    chunks: tuple[dict[str, Any], ...]
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "answer": self.answer,
            "chunks": list(self.chunks),
        }


@dataclass(frozen=True)
class EvaluationOutcome:
    """Aggregate retrieval metrics and per-case results."""

    aggregate: dict[str, float]
    case_count: int
    k_values: tuple[int, ...]
    latency_ms_mean: float
    cases: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "aggregate": dict(self.aggregate),
            "case_count": self.case_count,
            "k_values": list(self.k_values),
            "latency_ms_mean": self.latency_ms_mean,
            "cases": list(self.cases),
        }


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LabBackend(Protocol):
    """The operations the lab UI needs from a backend."""

    mode: str

    def probe(self) -> Capabilities: ...

    def ocr_status(self, backend: str = "ocria-nano") -> OcrStatus: ...

    def ocr_pull(
        self,
        backend: str = "ocria-nano",
        *,
        accept_license: bool = False,
        from_dir: str | None = None,
        quiet: bool = True,
    ) -> str | None: ...

    def ocr_remove(self, backend: str = "ocria-nano") -> str | None: ...

    def parse(
        self,
        path: str | Path,
        *,
        backend: str = "ocria-nano",
        output_format: str = "markdown",
        dpi: float | None = None,
        pages: str | None = None,
        max_pages: int = 1000,
        extract_blocks: bool = False,
        extract_images: bool = True,
        image_mode: str = "placeholder",
        page_image_dir: str | Path | None = None,
    ) -> ParsedDocument: ...

    def ingest(
        self,
        paths: list[str | Path],
        *,
        document_id: str = "ingested",
        source_file: str = "images",
        ocr_backend: str = "none",
        no_vlm: bool = False,
        page_image_dir: str | Path | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> IngestOutcome: ...

    def describe(
        self,
        image: str | Path,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> str: ...

    def analyze(
        self,
        image: str | Path,
        *,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> dict[str, Any]: ...

    def extract(
        self,
        image: str | Path,
        *,
        template: dict[str, Any] | None = None,
        instructions: str | None = None,
        markdown: bool = False,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_new_tokens: int = 2048,
        enable_thinking: bool = False,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> ExtractionOutcome: ...

    def embed(
        self,
        *,
        text: str | None = None,
        image: str | Path | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> EmbeddingOutcome: ...

    def rerank(
        self,
        query: str,
        documents: list[dict[str, str]],
        *,
        top_k: int | None = None,
        normalize_scores: bool = False,
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> RerankOutcome: ...

    def index(
        self,
        chunks: list[dict[str, Any]],
        *,
        store: str = "memory",
        output: str = "index",
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> IndexOutcome: ...

    def query(
        self,
        question: str,
        *,
        chunks: list[dict[str, Any]] | None = None,
        query_image: str | Path | None = None,
        top_k: int = 3,
        candidate_k: int = 12,
        max_new_tokens: int = 256,
        store: str = "sqlite-vec",
        index_path: str = "index",
        model_size: str | None = None,
        model_source: str | None = None,
        retrieval_model_size: str | None = None,
        retrieval_model_source: str | None = None,
    ) -> QueryOutcome: ...

    def evaluate(
        self,
        cases: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        *,
        k_values: tuple[int, ...] = (1, 3, 5),
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> EvaluationOutcome: ...


# ---------------------------------------------------------------------------
# Local backend
# ---------------------------------------------------------------------------


class LocalBackend:
    """Run the library in-process.

    Model instances are cached per ``(model_size, model_source)`` so repeated
    Streamlit reruns do not reload weights. ``unload()`` drops them.
    """

    mode = "local"

    def __init__(self, *, media_root: str | Path | None = None) -> None:
        self.media_root = Path(media_root).expanduser() if media_root is not None else None
        self._generators: dict[tuple[str, str], Any] = {}
        self._embedders: dict[tuple[Any, ...], Any] = {}
        self._rerankers: dict[tuple[Any, ...], Any] = {}
        self._lock = threading.Lock()

    # -- environment -------------------------------------------------------

    def probe(self) -> Capabilities:
        notes: list[str] = []
        liteparse = _has_module("liteparse")
        qwen = _has_module("transformers") and _has_module("torch")
        httpx = _has_module("httpx")
        if not liteparse:
            notes.append(
                'OCR/parse needs the [ocr] extra: pip install "vision-language-engineering-lab[ocr]"'
            )
        if not qwen:
            notes.append(
                'Qwen3-VL needs the [qwen] extra: pip install "vision-language-engineering-lab[qwen]"'
            )
        return Capabilities(
            liteparse=liteparse,
            qwen=qwen,
            httpx=httpx,
            service=_has_module("fastapi"),
            stores=_has_module("sqlite_vec") or _has_module("qdrant_client"),
            notes=tuple(notes),
        )

    # -- OCRia-nano lifecycle ---------------------------------------------

    def ocr_status(self, backend: str = "ocria-nano") -> OcrStatus:
        _require_ocr_backend(backend)
        try:
            from ..ingestion.liteparse_backend import LiteParseOCR, list_models
        except OptionalDependencyError as exc:
            return OcrStatus(
                backend=backend,
                liteparse_available=False,
                models_installed=False,
                detail=str(exc),
            )

        available = LiteParseOCR.is_available()
        installed: tuple[str, ...] = ()
        if available:
            try:
                installed = tuple(list_models())
            except VLMEngineeringError:
                installed = ()

        models_installed = LiteParseOCR(backend=backend, quiet=True).models_installed()
        detail = ""
        if not available:
            detail = (
                'Install the OCR extra: pip install "vision-language-engineering-lab[ocr]"'
            )
        elif not models_installed:
            detail = (
                "OCRia-nano weights are not installed. Accept the license and pull them below."
            )
        return OcrStatus(
            backend=backend,
            liteparse_available=available,
            models_installed=models_installed,
            installed_models=installed,
            detail=detail,
        )

    def ocr_pull(
        self,
        backend: str = "ocria-nano",
        *,
        accept_license: bool = False,
        from_dir: str | None = None,
        quiet: bool = True,
    ) -> str | None:
        _require_ocr_backend(backend)
        from ..ingestion.liteparse_backend import pull_models

        path = pull_models(
            backend,
            accept_license=accept_license,
            from_dir=from_dir,
            quiet=quiet,
        )
        return str(path) if path is not None else None

    def ocr_remove(self, backend: str = "ocria-nano") -> str | None:
        _require_ocr_backend(backend)
        from ..ingestion.liteparse_backend import remove_models

        removed = remove_models(backend)
        return str(removed) if removed is not None else None

    # -- parsing -----------------------------------------------------------

    def parse(
        self,
        path: str | Path,
        *,
        backend: str = "ocria-nano",
        output_format: str = "markdown",
        dpi: float | None = None,
        pages: str | None = None,
        max_pages: int = 1000,
        extract_blocks: bool = False,
        extract_images: bool = True,
        image_mode: str = "placeholder",
        page_image_dir: str | Path | None = None,
    ) -> ParsedDocument:
        _require_ocr_backend(backend)
        _require_parse_format(output_format)
        _require_image_mode(image_mode)
        if type(max_pages) is not int or max_pages <= 0:
            raise InputValidationError("max_pages must be a positive integer.")

        from ..ingestion.liteparse_backend import LiteParseOCR

        source = self._resolve(path)
        render_dir = Path(page_image_dir) if page_image_dir is not None else None
        adapter = LiteParseOCR(
            backend=backend,
            output_format=output_format,
            dpi=dpi,
            extract_blocks=extract_blocks,
            extract_images=extract_images,
            image_mode=image_mode,
            max_pages=max_pages,
            target_pages=pages,
            page_image_dir=render_dir,
            quiet=True,
        )
        try:
            parsed_pages = adapter.parse_document(source, page_image_dir=render_dir)
        finally:
            adapter.close()

        page_dicts = tuple(_json_safe(asdict(page)) for page in parsed_pages)
        images = tuple(
            _json_safe(asdict(image))
            for page in parsed_pages
            for image in page.images
        )
        markdown = (
            "\n\n".join(page.markdown or page.text for page in parsed_pages)
            if output_format == "markdown"
            else None
        )
        text = (
            "\n\n".join(page.text for page in parsed_pages)
            if output_format == "text"
            else None
        )
        return ParsedDocument(
            document=source,
            format=output_format,
            ocr_backend=adapter.backend,
            dpi=float(adapter.dpi),
            total_pages=len(parsed_pages),
            markdown=markdown,
            text=text,
            pages=page_dicts,
            images=images,
        )

    # -- ingestion ---------------------------------------------------------

    def ingest(
        self,
        paths: list[str | Path],
        *,
        document_id: str = "ingested",
        source_file: str = "images",
        ocr_backend: str = "none",
        no_vlm: bool = False,
        page_image_dir: str | Path | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> IngestOutcome:
        if ocr_backend == "tesseract":
            raise InputValidationError(
                "The tesseract OCR backend was removed; use 'ocria-nano'."
            )
        if ocr_backend not in ("none", *OCR_BACKENDS):
            raise InputValidationError("ocr_backend must be none or ocria-nano.")
        if not paths:
            raise InputValidationError("Provide at least one image or document to ingest.")

        from ..ingestion.pipeline import IngestionPipeline

        resolved = [self._resolve(path) for path in paths]
        generator = None
        if not no_vlm:
            generator = self._generator(model_size=model_size, model_source=model_source)

        ocr = None
        if ocr_backend != "none":
            from ..ingestion.liteparse_backend import LiteParseOCR

            ocr = LiteParseOCR(
                backend=ocr_backend,
                extract_images=True,
                image_mode="placeholder",
                quiet=True,
            )

        pipeline = IngestionPipeline(
            generator,
            ocr=ocr,
            document_id=document_id,
            source_file=source_file,
            page_image_dir=Path(page_image_dir) if page_image_dir is not None else None,
            ocr_backend=ocr_backend,
        )
        try:
            results = pipeline.ingest_paths(resolved)
        finally:
            pipeline.close()

        chunks = tuple(
            _json_safe(chunk.to_dict())
            for result in results
            for chunk in result.chunks
        )
        errors = tuple(error for result in results for error in result.errors)
        return IngestOutcome(chunks=chunks, errors=errors)

    # -- generation --------------------------------------------------------

    def describe(
        self,
        image: str | Path,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> str:
        source = self._resolve_reference(image)
        generator = self._generator(model_size=model_size, model_source=model_source)
        return generator.generate(
            source,
            prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
        )

    def analyze(
        self,
        image: str | Path,
        *,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> dict[str, Any]:
        from ..documents.visual_analysis import analyze_visual_document

        source = self._resolve_reference(image)
        generator = self._generator(model_size=model_size, model_source=model_source)
        analysis = analyze_visual_document(generator, source)
        return _json_safe(asdict(analysis))

    def extract(
        self,
        image: str | Path,
        *,
        template: dict[str, Any] | None = None,
        instructions: str | None = None,
        markdown: bool = False,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_new_tokens: int = 2048,
        enable_thinking: bool = False,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> ExtractionOutcome:
        if not markdown and not template:
            raise InputValidationError(
                "Provide a non-empty template or select Markdown extraction."
            )

        from ..extraction.nuextract3 import (
            NuExtract3Extractor,
            create_nuextract3_extractor,
        )

        source = self._resolve_reference(image)
        if base_url:
            extractor = create_nuextract3_extractor(
                base_url=base_url,
                model=model,
                api_key=api_key,
                max_new_tokens=max_new_tokens,
            )
            model_name = model or "NuExtract3"
        else:
            generator = self._generator(
                model_size=model_size, model_source=model_source
            )
            extractor = NuExtract3Extractor(
                generator, max_new_tokens=max_new_tokens
            )
            model_name = model_source or f"Qwen3-VL-{(model_size or '2b').upper()}"

        if markdown:
            content = extractor.extract_markdown(
                [source],
                instructions=instructions,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
            )
            return ExtractionOutcome(model=model_name, markdown=content)

        data = extractor.extract(
            [source],
            template or {},
            instructions=instructions,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
        )
        return ExtractionOutcome(model=model_name, data=data)

    # -- retrieval ---------------------------------------------------------

    def embed(
        self,
        *,
        text: str | None = None,
        image: str | Path | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> EmbeddingOutcome:
        if text is None and image is None:
            raise InputValidationError("Provide text, an image, or both.")
        if text is not None and not text.strip():
            raise InputValidationError("text must not be empty when provided.")
        if dimensions is not None and (type(dimensions) is not int or dimensions <= 0):
            raise InputValidationError("dimensions must be a positive integer.")

        value: dict[str, str] = {}
        if text is not None:
            value["text"] = text
        if image is not None:
            value["image"] = self._resolve_reference(image)

        embedder = self._embedder(
            dimensions=dimensions,
            normalize=normalize,
            model_size=model_size,
            model_source=model_source,
        )
        vectors = embedder.encode([value], prompt=prompt)
        vector = tuple(float(component) for component in vectors[0])
        return EmbeddingOutcome(
            vector=vector,
            dimensions=len(vector),
            model=str(embedder.model_id),
        )

    def rerank(
        self,
        query: str,
        documents: list[dict[str, str]],
        *,
        top_k: int | None = None,
        normalize_scores: bool = False,
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> RerankOutcome:
        if not query.strip():
            raise InputValidationError("query must not be empty.")
        if not documents:
            raise InputValidationError("Provide at least one candidate document.")
        if len(documents) > 1000:
            raise InputValidationError("documents must contain at most 1000 entries.")

        prepared: list[dict[str, str]] = []
        for document in documents:
            entry: dict[str, str] = {}
            for key, value in document.items():
                if key == "image" and isinstance(value, str) and value.strip():
                    entry[key] = self._resolve_reference(value)
                else:
                    entry[key] = value
            prepared.append(entry)

        reranker = self._reranker(
            normalize_scores=normalize_scores,
            model_size=model_size,
            model_source=model_source,
        )
        results = reranker.rerank(
            {"text": query}, prepared, top_k=top_k, prompt=prompt
        )
        items = tuple(
            RerankItem(
                score=float(result.score),
                rank=int(result.rank),
                text=result.item.get("text"),
                image=result.item.get("image"),
            )
            for result in results
        )
        return RerankOutcome(results=items, model=str(reranker.model_id))

    def index(
        self,
        chunks: list[dict[str, Any]],
        *,
        store: str = "memory",
        output: str = "index",
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> IndexOutcome:
        if not chunks:
            raise InputValidationError("Provide at least one chunk to index.")
        if store not in ("memory", "sqlite-vec", "qdrant"):
            raise InputValidationError(
                "store must be memory, sqlite-vec, or qdrant."
            )

        inputs: list[dict[str, str]] = []
        for chunk in chunks:
            value: dict[str, str] = {}
            text = chunk.get("text")
            if isinstance(text, str) and text.strip():
                value["text"] = text
            image = chunk.get("image_ref") or chunk.get("image")
            if isinstance(image, str) and image.strip():
                value["image"] = self._resolve_reference(image)
            if not value:
                raise InputValidationError(
                    "each chunk needs non-empty text or an image reference."
                )
            inputs.append(value)

        ids = [
            str(chunk.get("chunk_id") or f"id-{position}")
            for position, chunk in enumerate(chunks)
        ]
        if len(set(ids)) != len(ids):
            raise InputValidationError(
                "chunk_id values must be unique within one indexing batch."
            )

        embedder = self._embedder(
            dimensions=None,
            normalize=True,
            model_size=model_size,
            model_source=model_source,
        )
        embeddings = embedder.encode(inputs)
        output_path = self._output_path(output)
        target = _build_store(store, output_path)

        try:
            target.add(embeddings, chunks, ids=ids)
            target.persist(output_path)
        finally:
            close = getattr(target, "close", None)
            if store == "sqlite-vec" and callable(close):
                close()

        return IndexOutcome(
            indexed=len(inputs),
            store=store,
            output=str(output_path),
        )

    def query(
        self,
        question: str,
        *,
        chunks: list[dict[str, Any]] | None = None,
        query_image: str | Path | None = None,
        top_k: int = 3,
        candidate_k: int = 12,
        max_new_tokens: int = 256,
        store: str = "sqlite-vec",
        index_path: str = "index",
        model_size: str | None = None,
        model_source: str | None = None,
        retrieval_model_size: str | None = None,
        retrieval_model_source: str | None = None,
    ) -> QueryOutcome:
        if not question.strip():
            raise InputValidationError("question must not be empty.")
        if candidate_k < top_k:
            raise InputValidationError(
                "candidate_k must be greater than or equal to top_k."
            )
        if not chunks:
            raise InputValidationError(
                "Local query needs the chunks that were indexed. "
                "Upload a VisualChunk JSONL or reuse an ingestion result."
            )

        from ..documents.schemas import VisualChunk
        from ..retrieval.multimodal_rag import MultimodalRAGPipeline

        embed_size = retrieval_model_size or model_size
        embed_source = retrieval_model_source or model_source
        chunk_objects = [VisualChunk.from_dict(chunk) for chunk in chunks]
        embedder = self._embedder(
            dimensions=None,
            normalize=True,
            model_size=embed_size,
            model_source=embed_source,
        )
        reranker = self._reranker(
            normalize_scores=False,
            model_size=embed_size,
            model_source=embed_source,
        )
        pipeline = MultimodalRAGPipeline(
            embedder,
            self._generator(model_size=model_size, model_source=model_source),
            reranker,
            top_k=top_k,
            candidate_k=candidate_k,
            max_new_tokens=max_new_tokens,
        )
        pipeline.index_chunks(chunk_objects)
        resolved_image = (
            self._resolve_reference(query_image) if query_image is not None else None
        )
        answer = pipeline.answer(
            question,
            query_image=resolved_image,
            top_k=top_k,
            candidate_k=candidate_k,
            max_new_tokens=max_new_tokens,
        )
        return QueryOutcome(
            answer=answer.answer,
            chunks=tuple(_json_safe(chunk.to_dict()) for chunk in answer.chunks),
            model="Qwen3-VL multimodal RAG",
        )

    def evaluate(
        self,
        cases: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        *,
        k_values: tuple[int, ...] = (1, 3, 5),
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> EvaluationOutcome:
        if not cases:
            raise InputValidationError("Provide at least one evaluation case.")
        if not chunks:
            raise InputValidationError("Provide at least one chunk to index.")
        if not k_values or any(type(value) is not int or value <= 0 for value in k_values):
            raise InputValidationError("k_values must contain positive integers.")

        from ..documents.schemas import VisualChunk
        from ..evaluation import EvaluationCase
        from ..evaluation import evaluate as run_evaluation
        from ..inputs import normalize_input
        from ..retrieval.in_memory import InMemoryVectorIndex
        from ..retrieval.multimodal_rag import chunk_input

        case_objects = [EvaluationCase.from_dict(case) for case in cases]
        chunk_objects = [VisualChunk.from_dict(chunk) for chunk in chunks]
        embedder = self._embedder(
            dimensions=None,
            normalize=True,
            model_size=model_size,
            model_source=model_source,
        )
        index = InMemoryVectorIndex()
        index.add(
            embedder.encode(
                [chunk_input(chunk) for chunk in chunk_objects], prompt=prompt
            ),
            chunk_objects,
        )
        max_k = max(k_values)

        def retrieve(case: Any) -> list[Any]:
            vector = embedder.encode(
                [normalize_input(case.retrieval_input())], prompt=prompt
            )[0]
            return [result.item for result in index.search(vector, top_k=max_k)]

        report = run_evaluation(retrieve, case_objects, k_values=k_values)
        aggregate = dict(report.aggregate)
        latency = float(aggregate.pop("latency_ms_mean", 0.0))
        return EvaluationOutcome(
            aggregate={str(key): float(value) for key, value in aggregate.items()},
            case_count=len(report.cases),
            k_values=tuple(report.k_values),
            latency_ms_mean=latency,
            cases=tuple(case.to_dict() for case in report.cases),
        )

    def unload(self) -> None:
        """Drop cached generators so their weights can be garbage-collected."""
        with self._lock:
            self._generators.clear()
            self._embedders.clear()
            self._rerankers.clear()
        gc.collect()

    # -- internals ---------------------------------------------------------

    def _generator(self, *, model_size: str | None, model_source: str | None) -> Any:
        key = (model_size or "2b", model_source or "")
        with self._lock:
            generator = self._generators.get(key)
            if generator is None:
                from ..qwen.model import QwenVLModel

                if model_source:
                    generator = QwenVLModel(model_source=model_source)
                else:
                    generator = QwenVLModel(model_size=model_size or "2b")
                self._generators[key] = generator
        return generator

    def _retrieval_options(
        self, *, model_size: str | None, model_source: str | None
    ) -> dict[str, Any]:
        """Map the UI's generation-style selection onto retrieval options."""
        options: dict[str, Any] = {}
        if model_source:
            candidate = Path(model_source).expanduser()
            if candidate.exists():
                options["model_path"] = str(candidate)
            else:
                options["model_id"] = model_source
        elif model_size:
            options["model_size"] = model_size
        return options

    def _embedder(
        self,
        *,
        dimensions: int | None,
        normalize: bool,
        model_size: str | None,
        model_source: str | None,
    ) -> Any:
        key = ("embed", model_size or "", model_source or "", dimensions, normalize)
        with self._lock:
            embedder = self._embedders.get(key)
            if embedder is None:
                from ..retrieval.multimodal_embedding import QwenVLEmbedder

                embedder = QwenVLEmbedder(
                    **self._retrieval_options(
                        model_size=model_size, model_source=model_source
                    ),
                    dimensions=dimensions,
                    normalize_embeddings=normalize,
                )
                self._embedders[key] = embedder
        return embedder

    def _reranker(
        self,
        *,
        normalize_scores: bool,
        model_size: str | None,
        model_source: str | None,
    ) -> Any:
        key = ("rerank", model_size or "", model_source or "", normalize_scores)
        with self._lock:
            reranker = self._rerankers.get(key)
            if reranker is None:
                from ..retrieval.reranker import QwenVLReranker

                reranker = QwenVLReranker(
                    **self._retrieval_options(
                        model_size=model_size, model_source=model_source
                    ),
                    normalize_scores=normalize_scores,
                )
                self._rerankers[key] = reranker
        return reranker

    def _output_path(self, output: str) -> Path:
        """Resolve an index path and keep it inside the media root."""
        candidate = Path(output).expanduser()
        base = self.media_root or Path.cwd()
        if not candidate.is_absolute():
            candidate = base / candidate
        resolved = candidate.resolve()
        if self.media_root is not None:
            root = self.media_root.resolve()
            try:
                resolved.relative_to(root)
            except ValueError as exc:
                raise InputValidationError(
                    f"Index path escapes the media root {root}: {output}"
                ) from exc
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    def _resolve(self, path: str | Path) -> str:
        """Resolve a file path and enforce the media root when one is set."""
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = (self.media_root or Path.cwd()) / candidate
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError as exc:
            raise InputValidationError(f"File not found: {path}") from exc
        if self.media_root is not None:
            root = self.media_root.resolve()
            try:
                resolved.relative_to(root)
            except ValueError as exc:
                raise InputValidationError(
                    f"Path escapes the media root {root}: {path}"
                ) from exc
        return str(resolved)

    def _resolve_reference(self, image: str | Path) -> str:
        """Allow HTTP(S) URLs, otherwise resolve a local path safely."""
        text = str(image).strip()
        if text.startswith(("http://", "https://")):
            return text
        return self._resolve(text)


# ---------------------------------------------------------------------------
# HTTP backend
# ---------------------------------------------------------------------------


class HttpBackend:
    """Talk to a running ``vlm-lab serve`` instance over HTTP.

    Uploaded files are not sent to the service: the service resolves
    server-side paths against its own media root. Point the UI at a shared
    directory, or enter a path/URL the service can already read.
    """

    mode = "http"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        poll_interval: float = 1.0,
        poll_timeout: float = 600.0,
    ) -> None:
        if not base_url.strip():
            raise InputValidationError("base_url must not be empty.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout

    # -- environment -------------------------------------------------------

    def probe(self) -> Capabilities:
        notes: list[str] = []
        httpx_ready = _has_module("httpx")
        if not httpx_ready:
            return Capabilities(False, False, False, False, False, (_HTTP_HINT,))
        try:
            self._request("GET", "/health")
            service = True
        except VLMEngineeringError as exc:
            service = False
            notes.append(str(exc))
        return Capabilities(
            liteparse=False,
            qwen=False,
            httpx=httpx_ready,
            service=service,
            stores=False,
            notes=tuple(notes),
        )

    # -- OCRia-nano lifecycle ---------------------------------------------

    def ocr_status(self, backend: str = "ocria-nano") -> OcrStatus:
        _require_ocr_backend(backend)
        return OcrStatus(
            backend=backend,
            liteparse_available=False,
            models_installed=False,
            detail=(
                "OCR model management runs on the service host. "
                "Use the local backend to pull or remove OCRia-nano weights."
            ),
        )

    def ocr_pull(
        self,
        backend: str = "ocria-nano",
        *,
        accept_license: bool = False,
        from_dir: str | None = None,
        quiet: bool = True,
    ) -> str | None:
        raise InputValidationError(
            "OCR model management is only available in local mode."
        )

    def ocr_remove(self, backend: str = "ocria-nano") -> str | None:
        raise InputValidationError(
            "OCR model management is only available in local mode."
        )

    # -- parsing -----------------------------------------------------------

    def parse(
        self,
        path: str | Path,
        *,
        backend: str = "ocria-nano",
        output_format: str = "markdown",
        dpi: float | None = None,
        pages: str | None = None,
        max_pages: int = 1000,
        extract_blocks: bool = False,
        extract_images: bool = True,
        image_mode: str = "placeholder",
        page_image_dir: str | Path | None = None,
    ) -> ParsedDocument:
        _require_ocr_backend(backend)
        _require_parse_format(output_format)
        payload = {
            "document": str(path),
            "format": output_format,
            "pages": pages,
            "dpi": dpi,
            "extract_blocks": extract_blocks,
            "extract_images": extract_images,
            "ocr_backend": backend,
        }
        data = self._request("POST", "/v1/parse", payload)
        pages_data = tuple(data.get("pages") or ())
        images = tuple(data.get("images") or ())
        return ParsedDocument(
            document=str(data.get("document", path)),
            format=str(data.get("format", output_format)),
            ocr_backend=str(data.get("ocr_backend", backend)),
            dpi=float(data.get("dpi") or 0.0),
            total_pages=int(data.get("total_pages") or len(pages_data)),
            markdown=data.get("markdown"),
            text=data.get("text"),
            pages=pages_data,
            images=images,
        )

    # -- ingestion ---------------------------------------------------------

    def ingest(
        self,
        paths: list[str | Path],
        *,
        document_id: str = "ingested",
        source_file: str = "images",
        ocr_backend: str = "none",
        no_vlm: bool = False,
        page_image_dir: str | Path | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> IngestOutcome:
        if ocr_backend == "tesseract":
            raise InputValidationError(
                "The tesseract OCR backend was removed; use 'ocria-nano'."
            )
        if ocr_backend not in ("none", *OCR_BACKENDS):
            raise InputValidationError("ocr_backend must be none or ocria-nano.")
        if not paths:
            raise InputValidationError("Provide at least one image or document to ingest.")

        entries = [str(path) for path in paths]
        images = [entry for entry in entries if _looks_like_image(entry)]
        documents = [entry for entry in entries if entry not in images]
        payload = {
            "images": images,
            "documents": documents,
            "document_id": document_id,
            "source_file": source_file,
            "ocr": ocr_backend != "none",
            "ocr_backend": None if ocr_backend == "none" else ocr_backend,
            "no_vlm": no_vlm,
        }
        job = self._request("POST", "/v1/ingest", payload)
        job_id = str(job.get("job_id") or "")
        if not job_id:
            raise VLMEngineeringError("The service did not return a job id.")

        deadline = time.monotonic() + self.poll_timeout
        while True:
            status = self._request("GET", f"/v1/jobs/{job_id}")
            state = str(status.get("status") or "")
            if state == "completed":
                result = status.get("result") or {}
                chunks = tuple(result.get("results") or ())
                errors = tuple(
                    error
                    for chunk in chunks
                    for error in (chunk.get("errors") or ())
                )
                return IngestOutcome(chunks=chunks, errors=errors)
            if state == "failed":
                raise VLMEngineeringError(
                    str(status.get("error") or "Ingestion job failed.")
                )
            if time.monotonic() >= deadline:
                raise VLMEngineeringError(
                    f"Ingestion job {job_id} did not finish within "
                    f"{self.poll_timeout:.0f}s."
                )
            time.sleep(self.poll_interval)

    # -- generation --------------------------------------------------------

    def describe(
        self,
        image: str | Path,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> str:
        payload = {
            "image": str(image),
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "system_prompt": system_prompt,
        }
        data = self._request("POST", "/v1/describe", payload)
        return str(data.get("answer") or "")

    def analyze(
        self,
        image: str | Path,
        *,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> dict[str, Any]:
        from ..documents.visual_analysis import VISUAL_RAG_PROMPT

        payload = {
            "image": str(image),
            "prompt": VISUAL_RAG_PROMPT,
            "max_new_tokens": 1200,
        }
        data = self._request("POST", "/v1/analyze", payload)
        return {"raw_response": str(data.get("answer") or "")}

    def extract(
        self,
        image: str | Path,
        *,
        template: dict[str, Any] | None = None,
        instructions: str | None = None,
        markdown: bool = False,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_new_tokens: int = 2048,
        enable_thinking: bool = False,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> ExtractionOutcome:
        if not markdown and not template:
            raise InputValidationError(
                "Provide a non-empty template or select Markdown extraction."
            )
        payload = {
            "image": str(image),
            "template": template,
            "markdown": markdown,
            "instructions": instructions,
            "enable_thinking": enable_thinking,
            "max_new_tokens": max_new_tokens,
        }
        data = self._request("POST", "/v1/extract", payload)
        return ExtractionOutcome(
            model=str(data.get("model") or "service"),
            data=data.get("data"),
            markdown=data.get("markdown"),
        )

    # -- retrieval ---------------------------------------------------------

    def embed(
        self,
        *,
        text: str | None = None,
        image: str | Path | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> EmbeddingOutcome:
        if text is None and image is None:
            raise InputValidationError("Provide text, an image, or both.")
        if text is not None and not text.strip():
            raise InputValidationError("text must not be empty when provided.")
        payload: dict[str, Any] = {
            "text": text,
            "image": None if image is None else str(image),
            "dimensions": dimensions,
            "normalize_embeddings": normalize,
            "prompt": prompt,
        }
        data = self._request("POST", "/v1/embed", payload)
        vector = tuple(float(value) for value in (data.get("vector") or ()))
        return EmbeddingOutcome(
            vector=vector,
            dimensions=len(vector),
            model=str(data.get("model") or "service"),
        )

    def rerank(
        self,
        query: str,
        documents: list[dict[str, str]],
        *,
        top_k: int | None = None,
        normalize_scores: bool = False,
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> RerankOutcome:
        if not query.strip():
            raise InputValidationError("query must not be empty.")
        if not documents:
            raise InputValidationError("Provide at least one candidate document.")
        payload = {
            "query": query,
            "documents": documents,
            "top_k": top_k,
            "normalize_scores": normalize_scores,
            "prompt": prompt,
        }
        data = self._request("POST", "/v1/rerank", payload)
        results = tuple(
            RerankItem(
                score=float(item.get("score") or 0.0),
                rank=int(item.get("rank") or 0),
                text=(item.get("item") or {}).get("text"),
                image=(item.get("item") or {}).get("image"),
            )
            for item in (data.get("results") or ())
        )
        return RerankOutcome(
            results=results,
            model=str(data.get("model") or "service"),
        )

    def index(
        self,
        chunks: list[dict[str, Any]],
        *,
        store: str = "memory",
        output: str = "index",
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> IndexOutcome:
        if not chunks:
            raise InputValidationError("Provide at least one chunk to index.")
        payload = {
            "chunks": chunks,
            "store": store,
            "output": output,
        }
        result = self._run_job("/v1/index", payload)
        return IndexOutcome(
            indexed=int(result.get("indexed") or 0),
            store=str(result.get("store") or store),
            output=str(result.get("output") or output),
        )

    def query(
        self,
        question: str,
        *,
        chunks: list[dict[str, Any]] | None = None,
        query_image: str | Path | None = None,
        top_k: int = 3,
        candidate_k: int = 12,
        max_new_tokens: int = 256,
        store: str = "sqlite-vec",
        index_path: str = "index",
        model_size: str | None = None,
        model_source: str | None = None,
        retrieval_model_size: str | None = None,
        retrieval_model_source: str | None = None,
    ) -> QueryOutcome:
        if not question.strip():
            raise InputValidationError("question must not be empty.")
        payload = {
            "question": question,
            "query_image": None if query_image is None else str(query_image),
            "top_k": top_k,
            "candidate_k": candidate_k,
            "max_new_tokens": max_new_tokens,
        }
        data = self._request("POST", "/v1/query", payload)
        return QueryOutcome(
            answer=str(data.get("answer") or ""),
            chunks=tuple(data.get("chunks") or ()),
            model=str(data.get("model") or "service"),
        )

    def evaluate(
        self,
        cases: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        *,
        k_values: tuple[int, ...] = (1, 3, 5),
        prompt: str | None = None,
        model_size: str | None = None,
        model_source: str | None = None,
    ) -> EvaluationOutcome:
        if not cases:
            raise InputValidationError("Provide at least one evaluation case.")
        if not chunks:
            raise InputValidationError("Provide at least one chunk to index.")
        payload = {
            "cases": cases,
            "chunks": chunks,
            "k_values": list(k_values),
            "prompt": prompt,
        }
        data = self._run_job("/v1/evaluate", payload)
        return EvaluationOutcome(
            aggregate={
                str(key): float(value)
                for key, value in (data.get("aggregate") or {}).items()
            },
            case_count=int(data.get("case_count") or 0),
            k_values=tuple(int(value) for value in (data.get("k_values") or ())),
            latency_ms_mean=float(data.get("latency_ms_mean") or 0.0),
            cases=tuple(data.get("cases") or ()),
        )

    # -- internals ---------------------------------------------------------

    def _run_job(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit an async job and poll it until completion."""
        job = self._request("POST", path, payload)
        job_id = str(job.get("job_id") or "")
        if not job_id:
            raise VLMEngineeringError("The service did not return a job id.")

        deadline = time.monotonic() + self.poll_timeout
        while True:
            status = self._request("GET", f"/v1/jobs/{job_id}")
            state = str(status.get("status") or "")
            if state == "completed":
                result = status.get("result") or {}
                return result if isinstance(result, dict) else {"result": result}
            if state == "failed":
                raise VLMEngineeringError(
                    str(status.get("error") or f"Job {job_id} failed.")
                )
            if time.monotonic() >= deadline:
                raise VLMEngineeringError(
                    f"Job {job_id} did not finish within {self.poll_timeout:.0f}s."
                )
            time.sleep(self.poll_interval)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise OptionalDependencyError(_HTTP_HINT) from exc

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            with httpx.Client(
                base_url=self.base_url,
                headers=headers,
                timeout=self.timeout,
            ) as client:
                response = client.request(method, path, json=payload)
                response.raise_for_status()
                if not response.content:
                    return None
                return response.json()
        except httpx.HTTPStatusError as exc:
            raise VLMEngineeringError(
                f"{method} {path} failed with HTTP "
                f"{exc.response.status_code}: {_error_detail(exc.response)}"
            ) from exc
        except httpx.HTTPError as exc:
            raise VLMEngineeringError(
                f"Cannot reach {self.base_url}: {exc}"
            ) from exc


def _error_detail(response: Any) -> str:
    try:
        data = response.json()
    except Exception:  # noqa: BLE001 - best-effort error rendering
        text = getattr(response, "text", "")
        return text[:500] if text else "no detail"
    if isinstance(data, dict):
        detail = data.get("detail")
        if detail is not None:
            return str(detail)
    return json.dumps(data, ensure_ascii=False)[:500]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_store(store: str, output: Path) -> Any:
    """Construct a vector store by name, with install hints for extras."""
    if store == "memory":
        from ..vectorstore.memory import MemoryVectorStore

        return MemoryVectorStore()
    if store == "sqlite-vec":
        try:
            from ..vectorstore.sqlite_vec import SqliteVecVectorStore
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise OptionalDependencyError(
                'sqlite-vec needs the [stores] extra: '
                'pip install "vision-language-engineering-lab[stores]"'
            ) from exc
        return SqliteVecVectorStore(output)
    if store == "qdrant":
        try:
            from ..vectorstore.qdrant import QdrantVectorStore
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise OptionalDependencyError(
                'qdrant needs the [stores] extra: '
                'pip install "vision-language-engineering-lab[stores]"'
            ) from exc
        return QdrantVectorStore()
    raise InputValidationError(f"Unknown vector store: {store!r}")


def build_backend(
    mode: BackendMode,
    *,
    media_root: str | Path | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> LabBackend:
    """Build the adapter selected by ``mode``."""
    if mode == "local":
        return LocalBackend(media_root=media_root)
    if mode == "http":
        if not base_url:
            raise InputValidationError("base_url is required for the HTTP backend.")
        return HttpBackend(base_url, api_key=api_key, timeout=timeout)
    raise InputValidationError(f"Unknown backend mode: {mode!r}")


def _require_ocr_backend(backend: str) -> None:
    if backend == "tesseract":
        raise InputValidationError(
            "The tesseract OCR backend was removed; use 'ocria-nano'."
        )
    if backend not in OCR_BACKENDS:
        raise InputValidationError(
            "OCR backend must be one of: " + ", ".join(OCR_BACKENDS) + "."
        )


def _require_parse_format(output_format: str) -> None:
    if output_format not in PARSE_FORMATS:
        raise InputValidationError(
            "Output format must be one of: " + ", ".join(PARSE_FORMATS) + "."
        )


def _require_image_mode(image_mode: str) -> None:
    if image_mode not in IMAGE_MODES:
        raise InputValidationError(
            "Image mode must be one of: " + ", ".join(IMAGE_MODES) + "."
        )


def _looks_like_image(path: str) -> bool:
    return Path(path.split("?", 1)[0]).suffix.lower() in _IMAGE_SUFFIXES


def _json_safe(value: Any) -> Any:
    """Make dataclass/tuple output safe for JSON and Streamlit display."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return tuple(_json_safe(item) for item in value)
    return value


__all__ = [
    "BackendMode",
    "Capabilities",
    "ExtractionOutcome",
    "HttpBackend",
    "IngestOutcome",
    "LabBackend",
    "LocalBackend",
    "OcrStatus",
    "ParsedDocument",
    "build_backend",
]
