<!--
Path: CHANGELOG.md
Author: GHANMI Helmi
Current Role: AI Engineer
Past Role: Researcher in Applied Mathematics
Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi
-->

# Changelog

## 0.6.0 — 2026-12-24: OCR backend cleanup

### Breaking changes

- Remove the `tesseract` OCR backend from the adapter, CLI, service, UI and
  documentation; only `ocria-nano` (and `none` to disable OCR) is accepted.
  Existing `tesseract` configuration fails early with a migration message:
  replace it with `ocria-nano` or `none`.

### OCR and documentation

- Clarify the OCRia-nano requirements in docs: `[ocr]` is optional, weights are
  never downloaded implicitly, model files come through `liteparse.models`, and
  unit tests mock LiteParse.
- Add real document fixtures and opt-in `real_ocr` end-to-end tests
  (`VLM_RUN_REAL_OCR_TESTS=1`) covering the diagram PDF/image pair.

## 0.5.1 — 2026-12-01: Streamlit lab UI

### Interactive lab

- Add the optional Streamlit front-end under `vlm_engineering.ui` with eight
  pages: Overview, OCR & Parse, Ingest → Chunks, VLM Playground, Extraction,
  Embed & Rerank, Index & Query, and Evaluation.
- Add the `[ui]` extra (`streamlit`, `pandas`). The package still imports
  without Streamlit: the adapter is plain Python and the heavy/optional
  backends are loaded lazily.
- Add `LocalBackend` (in-process) and `HttpBackend` (against `vlm-lab serve`)
  adapters behind a shared `LabBackend` protocol, covering OCRia-nano model
  management, parsing, ingestion, describe/analyze, NuExtract3 extraction,
  embedding, reranking, indexing, visual RAG and retrieval evaluation.
- HTTP mode reuses the service's asynchronous job flow for ingestion, indexing
  and evaluation; local mode enforces the configured media root for inputs and
  index outputs.
- Document the install, run command, backend modes, page reference and
  troubleshooting in `docs/streamlit-lab.md`, linked from the README.
- Add adapter unit tests covering the local media-root policy, result
  serialization, HTTP request shapes, job polling and error mapping.

### Validation

- Keep the deterministic suite independent of Streamlit; the presentation layer
  is excluded from the coverage floor while `ui/backend.py` stays measured.
- Fix the `mypy .` errors in the fake qdrant-client test module.

## 0.5.0 — 2026-11-20: NuExtract3 document extraction

### Document extraction

- Add `vlm_engineering.extraction.NuExtract3Extractor`, a thin
  template-guided document-extraction capability over an injected
  generator. It composes the NuExtract3 prompt, tolerates fenced or
  prose-wrapped JSON, retries malformed output, and validates the parsed
  object.
- Add `NuExtract3ModelPreset`/`NUEXTRACT3_MODEL` metadata kept separate
  from the Qwen3-VL Instruct registry, plus `load_extraction_template()`
  for dict, JSON-string and `.json`-file templates.
- Add `extract_markdown()` for full-page Markdown/OCR-style content
  extraction, and `create_nuextract3_extractor()` for LM Studio, vLLM,
  Ollama and any OpenAI-compatible `/v1/chat/completions` server.
- Add `vlm-lab extract` (`--template`, `--markdown`, `--instructions`,
  `--base-url`, `--local`, `--output`) and `POST /v1/extract` on the HTTP
  service (template-guided JSON or Markdown, media-root policy enforced,
  generation semaphore shared with the other VLM routes).
- Document the model, the GGUF `--image-min-tokens 8192` gotcha, and the
  Python/CLI/HTTP workflows in README example 10.
- No new third-party dependency: extraction reuses the existing Qwen and
  OpenAI-compatible providers.

## 0.4.0 — 2026-11-13: HTTP service API and retrieval platform

This release covers everything merged after 0.3.2: the v0.4 retrieval
platform, which had not been published yet, plus the new HTTP service API.

### HTTP service API (`[service]` extra)

- Add `vlm_engineering.service` with `create_app()`, a guarded import that
  explains how to install the extra, and `uvicorn
  vlm_engineering.service.app:app` support. `/health` serves without any
  model backend installed.
- Add synchronous routes: `GET /v1/models`, `POST /v1/describe`,
  `POST /v1/analyze`, `POST /v1/embed`, `POST /v1/rerank` and
  `POST /v1/query` (embed, search, rerank, answer).
- Add asynchronous job routes: `POST /v1/ingest`, `POST /v1/index`,
  `POST /v1/evaluate` return `202` with a UUID4 job id; `GET
  /v1/jobs/{id}` polls status/result/error and `DELETE /v1/jobs/{id}`
  removes finished jobs. The registry is bounded and TTL-based.
- Add environment configuration for every `VLM_SERVICE_*` setting:
  model selection, provider, request timeout, media/output roots, remote
  images (opt-in), store backend (`memory`, `sqlite-vec`, `qdrant`),
  Qdrant connection, concurrency, job retention and capacity.
- Reject per-request model overrides and confine local media/output
  references to their configured roots, including symlink escapes.
- Add per-capability admission control: saturated capabilities answer
  `503 service_busy` with `Retry-After` instead of queueing without bound.
- Add opt-in API-key authentication (`VLM_SERVICE_API_KEY`), a
  process-local token-bucket rate limit (`VLM_SERVICE_RATE_LIMIT`,
  `429` + `Retry-After`), request-body caps
  (`VLM_SERVICE_MAX_BODY_BYTES`, `413`) and per-request deadlines
  (`VLM_SERVICE_REQUEST_TIMEOUT`, `504`).
- Add one JSON access log line per request with a propagated
  `X-Request-ID`, plus Prometheus metrics at `/metrics`
  (`VLM_SERVICE_PUBLIC_METRICS`) and a `/ready` probe that reports
  built backends and store reachability.
- Add `vlm-lab serve --host/--port/--reload/--log-level` as the
  supported entry point (a thin uvicorn wrapper) and document every
  `VLM_SERVICE_*` setting, endpoint and error code in the README.
- Install the `service` extra in the Docker image, expose port `8000`
  and add a `vlm-service` compose service with the service environment,
  writable output volume and a `/health` healthcheck.
- Add `examples/service_client.py` as a minimal authenticated client.
- Record the service's single-process boundaries in ADR-004.
- Normalize every failure into one `ErrorResponse` shape (400/401/404/
  409/413/422/429/500/503/504) without leaking tracebacks or backend
  internals.

### Retrieval and ingestion platform

- Add interchangeable vector stores (`memory`, `sqlite-vec`, `qdrant`)
  behind a single `VectorStore` protocol with upsert/delete/filter
  support.
- Add the ingestion pipeline (images and pre-rendered pages to
  traceable `VisualChunk` objects), a pluggable OCR interface and the
  `vlm-lab ingest`/`vlm-lab index` commands.
- Add the evaluation runner with Recall@K, nDCG@K, MRR and keypoint
  coverage, plus JSONL/JSON dataset loading and `vlm-lab evaluate`.
- Add prompt templates, the embedding/reranking response cache, typed
  runtime YAML profiles and actionable optional-dependency errors.
- Add OpenAI-compatible HTTP providers for generation, embedding and
  reranking alongside the Qwen3-VL providers.

### Release engineering

- Add a `build-wheel` CI job: build sdist/wheel, `twine check`, verify
  the wheel contents, install it with the `service` extra into a clean
  environment, `pip check`, and run the contract tests against the
  installed wheel.
- Cover CLIP lazy loading/device placement and text-embedding loading
  error paths with deterministic tests (both modules at 100%).
- Validate the full gate on Python 3.11, 3.12 and 3.13 and fix a
  Python 3.11 NumPy typing issue in the OpenAI-compatible reranker
  fallback.
- Declare the Changelog project URL for PyPI.

## 0.3.2 — 2026-11-06: Reliability and security fixes

- Fix `TextChunker` so every emitted chunk respects `max_chars`, including an
  oversized paragraph after a non-empty chunk, and recognize CRLF paragraph
  boundaries; add regression tests for the budget contract.
- Raise Pillow to `>=13,<14` to clear 39 known CVEs flagged by `pip-audit`.
- Run CI on `feature/**` and `docs/**` branches, matching the repository's
  branch naming.
- Ship a PEP 561 `py.typed` marker and package it in wheels/sdists.
- Guard `python -m vlm_engineering` behind `__main__` and add subprocess tests.
- Replace the duplicate interactive-architecture page with a redirect to the
  Pages landing page; remove the tracked editor swap file.
- Add `make bootstrap` for a reproducible local virtual environment.

## 0.3.1 — Released: Multimodal retrieval / RAG

- Harden Qwen embedding/reranking adapters; preserve old names as aliases.
- Add 2B/8B/custom/local selection, batch size 1, dimensions, output validation,
  explicit raw/sigmoid scores, stable ranks, and unload support.
- Add strict local-image input contract and structural snapshot preflight.
- Add multimodal RAG with atomic re-indexing and all selected original images;
  fix stale state after empty re-indexing in the legacy visual RAG pipeline.
- Add bounded multi-image generation, local image preflight, inference mode,
  and a generation auto class compatible with Transformers 4.57.
- Add recognized operational error guidance without swallowing unknown errors.
- Add typed versioned runtime YAML and embed/rerank/validate-config CLI commands.
- Add qwen-retrieval/config extras; require Transformers v5 for the ST reranker.
- Add deterministic boundary tests and opt-in real-model embedding/reranker tests.
- Keep normal CI lightweight; add manual optional-runtime compatibility checks.
- Add Docker exclusions/config mount and correct incomplete contributor guidance.
- Compatibility: bare retrieval image paths now require explicit image objects;
  local corrupt images, unsupported modalities, malformed vectors and scores fail.

## Historical main changes — Configurable Qwen3-VL model selection

- Added first-class `2b`, `4b`, and `8b` Qwen3-VL Instruct presets.
- Kept `Qwen/Qwen3-VL-2B-Instruct` as the default model.
- Added arbitrary compatible Hugging Face `--model-id` support and explicit local/offline `--model-path`.
- Added `vlm-lab models` plus preset-aware model downloads.
- Added model-selection tests and user guidance for sizing, memory, offline loading and troubleshooting.
- Added a nine-scenario application cookbook covering captioning, VQA, diagram JSON, RAG chunking, text-only visual RAG, multimodal retrieval, model comparison, offline loading and batch analysis.

## Historical refactor notes (previously labeled 1.0.0)

The audited main package metadata was 0.2.1; this historical heading did not
match the package version and is not a claim that 1.0.0 was published.

### Production-oriented refactor

- Repositioned the repository as Vision-Language Engineering Lab.
- Added reusable CLIP encoder APIs.
- Added Qwen3-VL-2B-Instruct Hub/cache and explicit local/offline loading.
- Added explicit model downloader and secure `trust_remote_code` default.
- Added structured visual-document analysis, native+visual fusion and RAG-ready chunks.
- Added text-only visual RAG plus Qwen multimodal embedding/reranking adapters.
- Added CLI, examples, tests, Docker, CI/security workflows and bilingual teaching PDFs.
