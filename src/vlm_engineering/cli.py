# Path: src/vlm_engineering/cli.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Command-line interface for CLIP, Qwen3-VL and visual document workflows."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

from .documents.chunking import VisualChunkBuilder
from .documents.schemas import NativePageContent
from .documents.visual_analysis import analyze_visual_document
from .evaluation import EvaluationCase, evaluate, load_chunks, load_evaluation_cases
from .exceptions import InputValidationError, OptionalDependencyError, VLMEngineeringError
from .extraction import NuExtract3Extractor, create_nuextract3_extractor
from .inputs import normalize_input
from .operational import backend_errors
from .qwen.downloader import download_model_snapshot
from .qwen.model import QwenVLModel
from .qwen.registry import (
    DEFAULT_QWEN_MODEL_SIZE,
    QWEN3_VL_INSTRUCT_MODELS,
    default_model_directory,
    resolve_qwen_model_id,
)
from .retrieval import InMemoryVectorIndex, QwenVLEmbedder, QwenVLReranker
from .retrieval.multimodal_rag import chunk_input
from .runtime_config import load_runtime_config

try:  # pragma: no cover - optional dependency
    from .ingestion.pipeline import IngestionPipeline
    from .vectorstore.memory import MemoryVectorStore
except ImportError:  # pragma: no cover - optional dependency
    IngestionPipeline = None  # type: ignore
    MemoryVectorStore = None  # type: ignore


def _build_qwen(args: argparse.Namespace) -> QwenVLModel:
    """Build a Qwen wrapper from local path, explicit Hub ID, or size preset."""
    if getattr(args, "model_path", None):
        return QwenVLModel.from_local(
            args.model_path,
            trust_remote_code=args.trust_remote_code,
        )

    if getattr(args, "model_id", None):
        return QwenVLModel.from_hub(
            args.model_id,
            trust_remote_code=args.trust_remote_code,
        )

    return QwenVLModel.from_preset(
        getattr(args, "model_size", None) or DEFAULT_QWEN_MODEL_SIZE,
        trust_remote_code=args.trust_remote_code,
    )


def cmd_describe(args: argparse.Namespace) -> int:
    """Describe or answer a question about one image."""
    model = _build_qwen(args)
    print(
        model.generate(
            args.image,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
        )
    )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Produce structured visual-analysis JSON for one image."""
    model = _build_qwen(args)
    analysis = analyze_visual_document(model, args.image)
    print(json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_chunk(args: argparse.Namespace) -> int:
    """Build a semantic visual RAG chunk."""
    model = _build_qwen(args)
    analysis = analyze_visual_document(model, args.image)

    native = NativePageContent(
        document_id=args.document_id,
        page=args.page,
        source_file=args.source_file,
        native_text=(
            Path(args.native_text_file).read_text(encoding="utf-8") if args.native_text_file else ""
        ),
        image_ref=args.image,
    )

    chunk = VisualChunkBuilder().build(
        native,
        analysis,
        parent_context=args.parent_context,
    )

    print(json.dumps(chunk.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    """Download one Qwen snapshot into an explicit project-local directory."""
    if getattr(args, "embedding_size", None):
        model_id = f"Qwen/Qwen3-VL-Embedding-{args.embedding_size.upper()}"
    elif getattr(args, "reranker_size", None):
        model_id = f"Qwen/Qwen3-VL-Reranker-{args.reranker_size.upper()}"
    else:
        model_id = resolve_qwen_model_id(model_size=args.model_size, model_id=args.model_id)

    output = Path(args.output) if args.output else default_model_directory(model_id)

    path = download_model_snapshot(
        model_id,
        output_dir=output,
        revision=args.revision,
    )

    print(path)
    return 0


def cmd_models(_args: argparse.Namespace) -> int:
    """List supported friendly Qwen3-VL model presets."""
    print("Qwen3-VL Instruct presets:\n")

    for size, preset in QWEN3_VL_INSTRUCT_MODELS.items():
        default_marker = " (default)" if size == DEFAULT_QWEN_MODEL_SIZE else ""
        print(f"{size}{default_marker}: {preset.model_id} [{preset.parameter_class}]\n  {preset.description}")

    return 0


def cmd_ocr(args: argparse.Namespace) -> int:
    """Manage the optional LiteParse / OCRia-nano OCR models."""
    from .ingestion.liteparse_backend import (
        LiteParseOCR,
        list_models,
        pull_models,
        remove_models,
    )

    if args.ocr_command == "status":
        available = LiteParseOCR.is_available()
        installed: list[str] = []
        if available:
            try:
                installed = list_models()
            except VLMEngineeringError:
                installed = []
        adapter = LiteParseOCR(backend=args.backend, quiet=True)
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "liteparse_available": available,
                    "models_installed": adapter.models_installed(),
                    "installed_models": installed,
                },
                indent=2,
            )
        )
        if not available:
            print(
                'Install the extra with: pip install "vision-language-engineering-lab[ocr]"',
                file=sys.stderr,
            )
        return 0

    if args.ocr_command == "pull":
        path = pull_models(
            args.backend,
            accept_license=args.accept_license,
            from_dir=args.from_dir,
            quiet=args.quiet,
        )
        print(path if path is not None else f"{args.backend} models are already available")
        return 0

    if args.ocr_command == "rm":
        removed = remove_models(args.backend)
        print(removed if removed is not None else f"{args.backend} has no removable models")
        return 0

    raise InputValidationError(f"Unknown ocr command: {args.ocr_command}")


def cmd_parse(args: argparse.Namespace) -> int:
    """Parse one document/image to Markdown, text or structured JSON."""
    from .ingestion.liteparse_backend import LiteParseOCR

    backend = args.ocr_backend or "ocria-nano"
    image_output_dir = args.image_output_dir
    if args.extract_images and image_output_dir is None:
        base = args.output.parent if args.output else Path("output")
        stem = args.output.stem if args.output else "ocr"
        image_output_dir = base / f"{stem}-assets"

    parser = LiteParseOCR(
        backend=backend,
        output_format=args.format,
        dpi=args.dpi,
        extract_blocks=args.extract_blocks,
        extract_images=args.extract_images,
        image_mode=args.image_mode,
        image_output_dir=image_output_dir,
        page_image_dir=args.page_image_dir,
        max_pages=args.max_pages,
        target_pages=args.pages,
        pool_size=args.pool_size,
        parse_timeout=args.timeout,
        ocr_language=args.ocr_language,
        quiet=args.quiet,
    )
    try:
        pages = parser.parse_document(args.document, page_image_dir=args.page_image_dir)
    finally:
        parser.close()

    if args.format == "markdown":
        output = "\n\n".join(page.markdown or page.text for page in pages)
    elif args.format == "text":
        output = "\n\n".join(page.text for page in pages)
    else:
        output = json.dumps([asdict(page) for page in pages], indent=2, ensure_ascii=False)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(output)
    return 0


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Add mutually exclusive Qwen model-selection arguments."""
    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--model-size",
        choices=tuple(QWEN3_VL_INSTRUCT_MODELS),
        help="Friendly Qwen3-VL Instruct preset: 2b (default), 4b, or 8b.",
    )

    group.add_argument(
        "--model-id",
        help="Explicit compatible Hugging Face model ID; overrides the default preset.",
    )

    group.add_argument(
        "--model-path",
        help=(
            "Explicit local model directory. This enables local-files-only loading "
            "and is the recommended option for offline/Docker deployments."
        ),
    )

    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help=("Opt in to executing custom model repository code. Not required for current Qwen3-VL models."),
    )


def _ocr_backend(args: argparse.Namespace) -> str:
    """Resolve ``--ocr-backend`` with the deprecated ``--ocr`` alias."""
    backend = getattr(args, "ocr_backend", None) or "none"
    if backend == "none" and getattr(args, "ocr", False):
        return "ocria-nano"
    return backend


class _RetrievalOptions(TypedDict):
    model_size: str | None
    model_id: str | None
    model_path: str | None
    revision: str | None
    device: str | None
    cache_folder: str | None
    local_files_only: bool
    trust_remote_code: bool
    batch_size: int


def _retrieval_options(args: argparse.Namespace) -> _RetrievalOptions:
    return _RetrievalOptions(
        model_size=args.model_size,
        model_id=args.model_id,
        model_path=args.model_path,
        revision=args.revision,
        device=args.device,
        cache_folder=args.cache_folder,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        batch_size=args.batch_size,
    )


def cmd_embed(args: argparse.Namespace) -> int:
    value = {name: getattr(args, name) for name in ("text", "image") if getattr(args, name) is not None}
    prepared = normalize_input(value)
    embedder = QwenVLEmbedder(
        **_retrieval_options(args), dimensions=args.dimensions, normalize_embeddings=not args.no_normalize
    )
    print(json.dumps(embedder.encode([prepared], prompt=args.prompt).tolist(), allow_nan=False))
    return 0


def cmd_rerank(args: argparse.Namespace) -> int:
    query = {"text": args.query}
    if args.query_image is not None:
        query["image"] = args.query_image
    prepared = normalize_input(query)
    documents = json.loads(Path(args.documents_json).read_text(encoding="utf-8"))
    reranker = QwenVLReranker(**_retrieval_options(args), normalize_scores=args.normalize_scores)
    results = reranker.rerank(prepared, documents, top_k=args.top_k, prompt=args.prompt)
    print(json.dumps([asdict(result) for result in results], ensure_ascii=False, allow_nan=False))
    return 0


def cmd_validate_config(args: argparse.Namespace) -> int:
    config = load_runtime_config(args.path)
    print(json.dumps(asdict(config), indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the HTTP service with uvicorn using the ``VLM_SERVICE_*`` settings."""
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise OptionalDependencyError(
            "serve requires the [service] extra: "
            'pip install "vision-language-engineering-lab[service]"'
        ) from exc

    uvicorn.run(
        "vlm_engineering.service.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate retrieval quality against labelled chunk IDs."""
    if not args.k or any(type(value) is not int or value <= 0 for value in args.k):
        raise InputValidationError("--k values must be positive integers.")
    k_values = tuple(sorted(set(args.k)))

    cases = load_evaluation_cases(args.cases)
    chunks = load_chunks(args.chunks)
    if not chunks:
        raise InputValidationError("No chunks found; provide at least one chunk to index.")

    embedder = QwenVLEmbedder(
        **_retrieval_options(args),
        dimensions=args.dimensions,
    )
    index = InMemoryVectorIndex()
    index.add(
        embedder.encode([chunk_input(chunk) for chunk in chunks], prompt=args.prompt),
        chunks,
    )
    max_k = max(k_values)

    def retrieve(case: EvaluationCase) -> list[Any]:
        query = normalize_input(case.retrieval_input())
        vector = embedder.encode([query], prompt=args.prompt)[0]
        return [result.item for result in index.search(vector, top_k=max_k)]

    report = evaluate(retrieve, cases, k_values=k_values)
    if args.output:
        path = report.to_json(args.output)
        print(path)
    else:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    return 0


def add_retrieval_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model-size", choices=("2b", "8b"))
    group.add_argument("--model-id")
    group.add_argument("--model-path")
    parser.add_argument("--revision")
    parser.add_argument("--device")
    parser.add_argument("--cache-folder")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="vlm-lab",
        description="Vision-Language Engineering Lab CLI",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    models = sub.add_parser(
        "models",
        help="List supported Qwen3-VL model-size presets.",
    )
    models.set_defaults(func=cmd_models)

    ocr = sub.add_parser(
        "ocr",
        help="Manage LiteParse OCRia-nano models.",
    )
    ocr_sub = ocr.add_subparsers(dest="ocr_command", required=True)
    ocr_common = argparse.ArgumentParser(add_help=False)
    ocr_common.add_argument(
        "--backend",
        choices=("ocria-nano",),
        default="ocria-nano",
        help="OCR backend; only ocria-nano is supported.",
    )
    ocr_pull = ocr_sub.add_parser(
        "pull",
        parents=[ocr_common],
        help="Download OCRia-nano weights (requires --accept-license).",
    )
    ocr_pull.add_argument(
        "--accept-license",
        action="store_true",
        help="Accept the OCRia-nano-1 model license before downloading.",
    )
    ocr_pull.add_argument(
        "--from-dir",
        help="Install the model package from a local directory (offline).",
    )
    ocr_pull.add_argument("--quiet", action="store_true", help="Suppress download progress.")
    ocr_pull.set_defaults(func=cmd_ocr)
    ocr_status = ocr_sub.add_parser(
        "status",
        parents=[ocr_common],
        help="Report whether LiteParse and the models are available.",
    )
    ocr_status.set_defaults(func=cmd_ocr)
    ocr_rm = ocr_sub.add_parser(
        "rm",
        parents=[ocr_common],
        help="Remove installed OCRia-nano weights.",
    )
    ocr_rm.set_defaults(func=cmd_ocr)

    parse = sub.add_parser(
        "parse",
        help="Parse a PDF/image/document to Markdown, text or JSON (requires [ocr]).",
    )
    parse.add_argument("document", help="PDF, image or Office document.")
    parse.add_argument(
        "--format",
        choices=("markdown", "text", "json"),
        default="markdown",
        help="Output format; defaults to markdown.",
    )
    parse.add_argument(
        "--ocr-backend",
        choices=("ocria-nano",),
        default="ocria-nano",
        help="OCR backend; only ocria-nano is supported.",
    )
    parse.add_argument("--dpi", type=float, help="Page rendering DPI.")
    parse.add_argument("--pages", help='Page selection, e.g. "1-5,10".')
    parse.add_argument("--max-pages", type=int, default=1000)
    parse.add_argument("--extract-blocks", action="store_true", help="Include layout/table blocks.")
    parse.add_argument(
        "--extract-images",
        action="store_true",
        default=True,
        help="Extract embedded images (default).",
    )
    parse.add_argument(
        "--no-extract-images",
        dest="extract_images",
        action="store_false",
        help="Do not extract embedded images.",
    )
    parse.add_argument(
        "--image-mode",
        choices=("placeholder", "off", "embed"),
        default="placeholder",
        help="Markdown image reference mode.",
    )
    parse.add_argument("--image-output-dir", type=Path, help="Directory for extracted images.")
    parse.add_argument("--page-image-dir", type=Path, help="Directory for page PNG renders.")
    parse.add_argument("--pool-size", type=int, default=0, help="Worker-process pool size.")
    parse.add_argument("--timeout", type=float, help="Hard per-parse timeout in seconds.")
    parse.add_argument("--ocr-language", help="Optional OCR language code passed to LiteParse.")
    parse.add_argument("--quiet", action="store_true", help="Suppress parser progress output.")
    parse.add_argument("--output", type=Path, help="Write the result to this file.")
    parse.set_defaults(func=cmd_parse)

    describe = sub.add_parser(
        "describe",
        help="Describe or question an image with Qwen3-VL.",
    )
    describe.add_argument("image")
    describe.add_argument(
        "--prompt",
        default="Describe this image precisely.",
    )
    describe.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
    )
    add_model_args(describe)
    describe.set_defaults(func=cmd_describe)

    analyze = sub.add_parser(
        "analyze",
        help="Extract structured JSON for RAG from an image.",
    )
    analyze.add_argument("image")
    add_model_args(analyze)
    analyze.set_defaults(func=cmd_analyze)

    chunk = sub.add_parser(
        "chunk",
        help="Build a visual RAG chunk from an image and optional native text.",
    )
    chunk.add_argument("image")
    chunk.add_argument("--document-id", required=True)
    chunk.add_argument("--source-file", required=True)
    chunk.add_argument("--page", type=int, required=True)
    chunk.add_argument("--native-text-file")
    chunk.add_argument("--parent-context", default="")
    add_model_args(chunk)
    chunk.set_defaults(func=cmd_chunk)

    download = sub.add_parser(
        "download-model",
        help=(
            "Download a complete Hugging Face model snapshot into a project-local "
            "directory for predictable local/offline use."
        ),
    )

    download_group = download.add_mutually_exclusive_group()

    download_group.add_argument(
        "--model-size",
        choices=tuple(QWEN3_VL_INSTRUCT_MODELS),
        help="Download a supported Qwen3-VL preset: 2b, 4b, or 8b.",
    )

    download_group.add_argument(
        "--model-id",
        help="Download an explicit compatible Hugging Face model ID.",
    )

    download.add_argument(
        "--output",
        help=(
            "Destination directory. Defaults to models/<model-name>; for example, "
            "models/Qwen3-VL-2B-Instruct."
        ),
    )

    download.add_argument(
        "--revision",
        help="Optional Hugging Face branch, tag, or commit revision.",
    )

    download_group.add_argument("--embedding-size", choices=("2b", "8b"))
    download_group.add_argument("--reranker-size", choices=("2b", "8b"))
    download.set_defaults(func=cmd_download)

    embed = sub.add_parser("embed", help="Embed text, a local image, or both.")
    embed.add_argument("--text")
    embed.add_argument("--image")
    embed.add_argument("--dimensions", type=int)
    embed.add_argument("--no-normalize", action="store_true")
    add_retrieval_args(embed)
    embed.set_defaults(func=cmd_embed)

    rerank = sub.add_parser("rerank", help="Rank a JSON list of text/image candidates.")
    rerank.add_argument("--query", required=True)
    rerank.add_argument("--query-image")
    rerank.add_argument("--documents-json", required=True)
    rerank.add_argument("--top-k", type=int)
    rerank.add_argument("--normalize-scores", action="store_true")
    add_retrieval_args(rerank)
    rerank.set_defaults(func=cmd_rerank)

    validate = sub.add_parser("validate-config", help="Validate a YAML profile without loading models.")
    validate.add_argument("path")
    validate.set_defaults(func=cmd_validate_config)

    serve = sub.add_parser(
        "serve",
        help="Serve the HTTP API (requires the [service] extra).",
    )
    serve.add_argument("--host", default="127.0.0.1", help="Bind address; defaults to 127.0.0.1.")
    serve.add_argument("--port", type=int, default=8000, help="Bind port; defaults to 8000.")
    serve.add_argument(
        "--reload",
        action="store_true",
        help="Reload on source changes (development only).",
    )
    serve.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        help="uvicorn log level; defaults to info.",
    )
    serve.set_defaults(func=cmd_serve)

    evaluate_parser = sub.add_parser(
        "evaluate",
        help="Evaluate retrieval quality (Recall@K, nDCG, MRR) on labelled JSONL cases.",
    )
    evaluate_parser.add_argument("--cases", required=True, help="JSONL/JSON evaluation cases.")
    evaluate_parser.add_argument("--chunks", required=True, help="JSONL/JSON indexed chunks.")
    evaluate_parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=[1, 3, 5],
        help="Cutoff values; defaults to 1 3 5.",
    )
    evaluate_parser.add_argument("--output", help="Write the JSON report to this path.")
    evaluate_parser.add_argument("--dimensions", type=int)
    add_retrieval_args(evaluate_parser)
    evaluate_parser.set_defaults(func=cmd_evaluate)

    ingest = sub.add_parser(
        "ingest",
        help="Ingest images/documents into VisualChunk objects (JSONL output).",
    )
    ingest.add_argument(
        "images",
        nargs="+",
        help="Image/PDF/Office files or directories to ingest.",
    )
    ingest.add_argument("--document-id", default="ingested")
    ingest.add_argument("--source-file", default="images")
    ingest.add_argument("--output", type=Path, default=Path("output/chunks.jsonl"))
    ingest.add_argument(
        "--ocr",
        action="store_true",
        help="Deprecated alias for --ocr-backend ocria-nano.",
    )
    ingest.add_argument(
        "--ocr-backend",
        choices=("none", "ocria-nano"),
        default="none",
        help="OCR/document parser backend; defaults to none.",
    )
    ingest.add_argument("--ocr-dpi", type=float, help="Page rendering DPI for OCR.")
    ingest.add_argument("--ocr-pool-size", type=int, default=0, help="OCR worker-process pool size.")
    ingest.add_argument("--ocr-timeout", type=float, help="Hard per-document OCR timeout.")
    ingest.add_argument("--ocr-max-pages", type=int, default=1000, help="Maximum pages per document.")
    ingest.add_argument(
        "--ocr-image-mode",
        choices=("placeholder", "off", "embed"),
        default="placeholder",
        help="Markdown image reference mode.",
    )
    ingest.add_argument(
        "--extract-images",
        action="store_true",
        default=True,
        help="Extract embedded images from documents (default).",
    )
    ingest.add_argument(
        "--no-extract-images",
        dest="extract_images",
        action="store_false",
        help="Do not extract embedded images.",
    )
    ingest.add_argument(
        "--page-image-dir",
        type=Path,
        help="Directory for page PNG renders; defaults to <output>/pages.",
    )
    ingest.add_argument("--no-vlm", action="store_true", help="Skip VLM analysis (native text only).")
    add_model_args(ingest)
    ingest.set_defaults(func=cmd_ingest)

    index = sub.add_parser(
        "index",
        help="Index VisualChunk JSONL into a vector store.",
    )
    index.add_argument("chunks", help="JSONL file of VisualChunk objects.")
    index.add_argument(
        "--store",
        choices=("memory", "sqlite-vec", "qdrant"),
        default="memory",
        help="Vector store backend (sqlite-vec/qdrant require [stores]).",
    )
    index.add_argument("--output", type=Path, default=Path("output/index"))
    index.add_argument(
        "--embed-model-size",
        choices=("2b", "8b"),
        default="2b",
        help="Embedding model size.",
    )
    index.add_argument(
        "--embed-model-path",
        help="Local embedding model directory.",
    )
    add_retrieval_args(index)
    index.set_defaults(func=cmd_index)

    extract = sub.add_parser(
        "extract",
        help="NuExtract3 document extraction (template-guided JSON or Markdown).",
    )
    extract.add_argument("image", help="Image/document URL, or a local path with --local.")
    extract.add_argument(
        "--template",
        help="JSON object, JSON string, or path to a .json file (required unless --markdown).",
    )
    extract.add_argument("--instructions", help="Optional task-specific instructions.")
    extract.add_argument(
        "--markdown",
        action="store_true",
        help="Extract the full document as Markdown instead of template-guided JSON.",
    )
    extract.add_argument(
        "--base-url",
        help="OpenAI-compatible server base URL, e.g. http://localhost:1234/v1 (LM Studio/vLLM/Ollama).",
    )
    extract.add_argument(
        "--model",
        help="Served model alias on the local server; defaults to NuExtract3.",
    )
    extract.add_argument(
        "--local",
        action="store_true",
        help="Use a local Qwen model as the generator instead of an HTTP server.",
    )
    extract.add_argument("--max-new-tokens", type=int)
    extract.add_argument("--enable-thinking", action="store_true")
    extract.add_argument("--output", type=Path, help="Write the result to this file.")
    add_model_args(extract)
    extract.set_defaults(func=cmd_extract)

    return parser


def cmd_ingest(args: argparse.Namespace) -> int:
    """Ingest images/documents into VisualChunk JSONL."""
    if IngestionPipeline is None:
        raise ImportError(
            "ingest requires the [ingest] extra: pip install -e '.[ingest]'"
        )
    backend = _ocr_backend(args)
    if backend != "none":
        from .ingestion.liteparse_backend import LiteParseOCR

        ocr = LiteParseOCR(
            backend=backend,
            dpi=args.ocr_dpi,
            extract_images=args.extract_images,
            image_mode=args.ocr_image_mode,
            page_image_dir=args.page_image_dir,
            pool_size=args.ocr_pool_size,
            parse_timeout=args.ocr_timeout,
            max_pages=args.ocr_max_pages,
            quiet=True,
        )
    else:
        ocr = None

    generator = None if args.no_vlm else _build_qwen(args)
    entries = _expand_ingest_entries(args.images, include_documents=backend != "none")
    if backend == "none" and any(
        Path(entry).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
        for entry in entries
    ):
        raise InputValidationError(
            "PDF/Office ingestion requires --ocr-backend ocria-nano."
        )

    page_image_dir = args.page_image_dir
    if page_image_dir is None and backend != "none":
        page_image_dir = args.output.parent / "pages"

    pipeline = IngestionPipeline(
        generator,
        ocr=ocr,
        document_id=args.document_id,
        source_file=args.source_file,
        page_image_dir=page_image_dir,
        ocr_backend=backend,
    )
    try:
        results = pipeline.ingest_paths(entries)
    finally:
        pipeline.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            for chunk in result.chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            if result.errors:
                print(f"# errors for {result.source}: {'; '.join(result.errors)}", file=sys.stderr)

    print(args.output)
    return 0


def _expand_ingest_entries(
    entries: Sequence[str],
    *,
    include_documents: bool,
) -> list[Path]:
    """Expand directories using the image or document extension set."""
    from .ingestion.pipeline import (
        SUPPORTED_DOCUMENT_EXTENSIONS,
        SUPPORTED_IMAGE_EXTENSIONS,
    )

    allowed = SUPPORTED_DOCUMENT_EXTENSIONS if include_documents else SUPPORTED_IMAGE_EXTENSIONS
    paths: list[Path] = []
    for entry in entries:
        path = Path(entry)
        if path.is_dir():
            paths.extend(
                sorted(
                    candidate
                    for candidate in path.iterdir()
                    if candidate.is_file() and candidate.suffix.lower() in allowed
                )
            )
        else:
            paths.append(path)
    return paths


def cmd_index(args: argparse.Namespace) -> int:
    """Index VisualChunk JSONL into a vector store."""
    if MemoryVectorStore is None:
        raise ImportError(
            "index requires vector store support: pip install -e '.[stores]'"
        )
    options = _retrieval_options(args)
    options["model_path"] = args.embed_model_path
    options["model_size"] = args.embed_model_size
    embedder = QwenVLEmbedder(**options)

    store: Any = MemoryVectorStore()
    chunks: list[Any] = []
    with Path(args.chunks).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunks.append(data)

    # Embed chunks using their fused text.
    texts = [chunk.get("text", "") for chunk in chunks]
    embeddings = embedder.encode([{"text": text} for text in texts])
    ids = [chunk.get("chunk_id", str(uuid.uuid4())) for i, chunk in enumerate(chunks)]
    store.add(embeddings, chunks, ids=ids)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    persistent_store: Any = None
    if args.store == "sqlite-vec":
        try:
            from .vectorstore.sqlite_vec import SqliteVecVectorStore
        except ImportError as exc:
            raise ImportError(
                "sqlite-vec store requires the [stores] extra"
            ) from exc
        persistent_store = SqliteVecVectorStore(args.output)
        persistent_store.add(embeddings, chunks, ids=ids)
        persistent_store.close()
    elif args.store == "qdrant":
        try:
            from .vectorstore.qdrant import QdrantVectorStore
        except ImportError as exc:
            raise ImportError(
                "qdrant store requires the [stores] extra"
            ) from exc
        persistent_store = QdrantVectorStore()
        persistent_store.add(embeddings, chunks, ids=ids)

    target_store: Any = persistent_store if persistent_store is not None else store
    target_store.persist(args.output)
    print(f"indexed {len(chunks)} chunks -> {args.output}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    """Run NuExtract3 template-guided or Markdown document extraction."""
    if not args.markdown and not args.template:
        raise InputValidationError("--template is required unless --markdown is set.")

    if args.local:
        generator: Any = _build_qwen(args)
        extractor = NuExtract3Extractor(
            generator,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        if not args.base_url:
            raise InputValidationError("Provide --base-url for a local server, or use --local.")
        extractor = create_nuextract3_extractor(
            base_url=args.base_url,
            model=args.model,
            max_new_tokens=args.max_new_tokens,
        )

    if args.markdown:
        output = extractor.extract_markdown(
            [args.image],
            instructions=args.instructions,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        data = extractor.extract(
            [args.image],
            args.template,
            instructions=args.instructions,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
        )
        output = json.dumps(data, ensure_ascii=False, indent=2)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(output)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""
    args = build_parser().parse_args(argv)
    try:
        with backend_errors():
            return int(args.func(args))
    except (
        VLMEngineeringError,
        TypeError,
        ImportError,
        json.JSONDecodeError,
        FileNotFoundError,
        PermissionError,
        IsADirectoryError,
    ) as exc:
        print(f"vlm-lab: {exc}", file=sys.stderr)
        return 2
