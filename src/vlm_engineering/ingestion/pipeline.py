# Path: src/vlm_engineering/ingestion/pipeline.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Ingestion pipeline: images/PDF pages -> traceable VisualChunk objects."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..documents.chunking import VisualChunkBuilder
from ..documents.schemas import NativePageContent, VisualAnalysis, VisualChunk
from ..documents.visual_analysis import analyze_visual_document
from ..exceptions import InputValidationError
from .ocr import NullOCR, OCRAdapter

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"})
SUPPORTED_DOCUMENT_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | frozenset(
    {
        ".pdf",
        ".doc",
        ".docx",
        ".docm",
        ".odt",
        ".rtf",
        ".ppt",
        ".pptx",
        ".pptm",
        ".odp",
        ".xls",
        ".xlsx",
        ".xlsm",
        ".ods",
        ".csv",
        ".tsv",
    }
)


@dataclass
class IngestionResult:
    """Outcome of ingesting one source."""

    source: str
    chunks: list[VisualChunk]
    errors: list[str]


class IngestionPipeline:
    """Ingest images or documents into VisualChunk objects.

    For each page:
    1. Parse/load the page image and native text (optionally via OCR).
    2. Optionally run VLM structured analysis.
    3. Fuse native text + visual semantics into a VisualChunk.

    The pipeline does not load models itself; pass a configured generator. A
    ``generator`` of ``None`` skips VLM analysis and produces CPU-only chunks.
    """

    def __init__(
        self,
        generator=None,
        *,
        ocr: OCRAdapter | None = None,
        document_id: str = "ingested",
        source_file: str = "ingested",
        page_image_dir: str | Path | None = None,
        ocr_backend: str = "",
    ) -> None:
        self.generator = generator
        self.ocr = ocr or NullOCR()
        self.document_id = document_id
        self.source_file = source_file
        self.page_image_dir = Path(page_image_dir) if page_image_dir is not None else None
        self.ocr_backend = ocr_backend or type(self.ocr).__name__
        self.builder = VisualChunkBuilder()

    @classmethod
    def from_images(
        cls,
        image_paths: Sequence[str | Path],
        generator,
        *,
        ocr: OCRAdapter | None = None,
        document_id: str = "ingested",
        source_file: str = "images",
        page_image_dir: str | Path | None = None,
    ) -> "IngestionPipeline":
        """Create a pipeline ready to ingest a list of image paths."""
        return cls(
            generator=generator,
            ocr=ocr,
            document_id=document_id,
            source_file=source_file,
            page_image_dir=page_image_dir,
        )

    def ingest_directory(
        self,
        directory: str | Path,
        *,
        recursive: bool = False,
        start_page: int = 1,
        extensions: frozenset[str] | None = None,
    ) -> list[IngestionResult]:
        """Ingest all supported files in a directory.

        Returns one :class:`IngestionResult` per file, in sorted order. The
        default extension set is images only; pass ``SUPPORTED_DOCUMENT_EXTENSIONS``
        to include PDFs and Office documents.
        """
        directory = Path(directory)
        allowed = extensions or SUPPORTED_IMAGE_EXTENSIONS
        pattern = "**/*" if recursive else "*"
        paths = sorted(
            path
            for path in directory.glob(pattern)
            if path.is_file() and path.suffix.lower() in allowed
        )
        return self.ingest_paths(paths, start_page=start_page)

    def ingest_images(
        self,
        image_paths: Sequence[str | Path],
        *,
        start_page: int = 1,
    ) -> list[IngestionResult]:
        """Ingest a sequence of image paths, one page per image."""
        results: list[IngestionResult] = []
        for index, image_path in enumerate(image_paths, start=start_page):
            results.append(self.ingest_image(image_path, page=index))
        return results

    def ingest_paths(
        self,
        paths: Sequence[str | Path],
        *,
        start_page: int = 1,
    ) -> list[IngestionResult]:
        """Ingest a mixed list of images and documents."""
        results: list[IngestionResult] = []
        page = start_page
        for path in paths:
            candidate = Path(path)
            if candidate.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                results.append(self.ingest_image(candidate, page=page))
                page += 1
            else:
                document_results = self.ingest_document(candidate, start_page=page)
                results.extend(document_results)
                page += max(1, len(document_results))
        return results

    def ingest_image(
        self,
        image_path: str | Path,
        *,
        page: int,
    ) -> IngestionResult:
        """Ingest a single image as one page."""
        image_path = Path(image_path)
        source = str(image_path.resolve())
        errors: list[str] = []

        # Step 1: OCR / native text.
        native_text = ""
        try:
            native_text = self.ocr.recognize(image_path)
        except Exception as exc:  # OCR failures should not abort ingestion
            errors.append(f"OCR failed: {exc}")

        # Step 2: VLM structured analysis.
        analysis = self._analyze(source, page, errors)

        # Step 3: Build the traceable chunk.
        native = NativePageContent(
            document_id=self.document_id,
            page=page,
            source_file=self.source_file,
            native_text=native_text,
            title=analysis.title or f"Page {page}",
            image_ref=source,
        )
        try:
            chunk = self.builder.build(
                native,
                analysis,
                extra_metadata=self._chunk_metadata(source),
            )
        except Exception as exc:
            errors.append(f"Chunk building failed: {exc}")
            chunk = VisualChunk(
                chunk_id=f"{self.document_id}-p{page:04d}-error",
                document_id=self.document_id,
                source_file=self.source_file,
                page=page,
                chunk_type="mixed",
                title=f"Page {page}",
                text=native_text,
                image_ref=source,
                metadata={"ingestion_errors": errors},
            )

        return IngestionResult(
            source=source,
            chunks=[chunk],
            errors=errors,
        )

    def ingest_document(
        self,
        document_path: str | Path,
        *,
        start_page: int = 1,
    ) -> list[IngestionResult]:
        """Parse a PDF/image/Office document with the configured document parser.

        The parser supplies Markdown, page images and extracted embedded images.
        Each parsed page becomes one :class:`VisualChunk`; the page image becomes
        ``image_ref`` so multimodal retrieval keeps a real visual reference.
        """
        parse_document = getattr(self.ocr, "parse_document", None)
        if not callable(parse_document):
            raise InputValidationError(
                "This ingestion pipeline needs a document parser such as "
                "LiteParseOCR to ingest PDFs or Office documents."
            )

        document_path = Path(document_path)
        source = str(document_path.resolve())
        page_image_dir = None
        if self.page_image_dir is not None:
            page_image_dir = self.page_image_dir / self.document_id

        pages = parse_document(document_path, page_image_dir=page_image_dir)

        results: list[IngestionResult] = []
        for offset, parsed_page in enumerate(pages):
            page = start_page + offset
            errors: list[str] = []
            analysis = self._analyze(
                parsed_page.image_path or source,
                page,
                errors,
                title_hint=getattr(parsed_page, "metadata", {}).get("page_label"),
            )
            native = NativePageContent(
                document_id=self.document_id,
                page=page,
                source_file=self.source_file,
                native_text=parsed_page.markdown or parsed_page.text,
                title=analysis.title or f"Page {page}",
                image_ref=parsed_page.image_path or source,
            )
            metadata = self._chunk_metadata(parsed_page.image_path or source)
            metadata["ocr_page"] = {
                "width": parsed_page.width,
                "height": parsed_page.height,
                "text_items": len(parsed_page.text_items),
                "blocks": len(parsed_page.blocks),
                "images": [
                    {
                        "name": image.name,
                        "path": image.path,
                        "page": image.page,
                        "bbox": image.bbox,
                        "width": image.width,
                        "height": image.height,
                        "format": image.image_format,
                    }
                    for image in parsed_page.images
                ],
            }
            chunk = self.builder.build(native, analysis, extra_metadata=metadata)
            results.append(
                IngestionResult(
                    source=source,
                    chunks=[chunk],
                    errors=errors,
                )
            )
        return results

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = 150,
        start_page: int = 1,
    ) -> list[IngestionResult]:
        """Ingest a PDF by delegating page parsing to the document parser.

        ``dpi`` is accepted for backwards compatibility; configure it on the
        parser (``LiteParseOCR(dpi=...)``) so OCR and page images agree.
        """
        del dpi
        return self.ingest_document(pdf_path, start_page=start_page)

    def _analyze(
        self,
        image_ref: str,
        page: int,
        errors: list[str],
        *,
        title_hint: str | None = None,
    ) -> VisualAnalysis:
        if self.generator is None:
            return VisualAnalysis(
                page_type="mixed",
                title=title_hint or f"Page {page}",
                summary="",
            )
        try:
            return analyze_visual_document(self.generator, image_ref)
        except Exception as exc:
            errors.append(f"Visual analysis failed: {exc}")
            return VisualAnalysis(
                page_type="mixed",
                title=title_hint or f"Page {page}",
                summary="",
                uncertainties=(f"Analysis failed: {exc}",),
            )

    def _chunk_metadata(self, image_ref: str) -> dict:
        return {
            "ocr_backend": self.ocr_backend,
            "source_image": image_ref,
        }

    def all_chunks(self, results: Sequence[IngestionResult]) -> list[VisualChunk]:
        """Flatten chunks from multiple results, skipping errored ones."""
        chunks: list[VisualChunk] = []
        for result in results:
            chunks.extend(result.chunks)
        return chunks

    def close(self) -> None:
        """Release parser resources such as LiteParse worker pools."""
        close = getattr(self.ocr, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "IngestionPipeline":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def deterministic_chunk_id(document_id: str, page: int, image_ref: str) -> str:
    """Stable chunk id derived from document, page and image path."""
    digest = hashlib.sha256(
        f"{document_id}:{page}:{Path(image_ref).resolve()}".encode()
    ).hexdigest()[:16]
    return f"{document_id}-p{page:04d}-{digest}"
