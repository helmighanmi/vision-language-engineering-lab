<!--
Path: docs/decisions/005-ocr-backend.md
Author: GHANMI Helmi
Current Role: AI Engineer
Past Role: Researcher in Applied Mathematics
Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi
-->

# ADR-005: OCR backend integration via LiteParse / OCRia-nano

## Decision

Integrate LiteParse as the optional OCR/document-parsing backend with OCRia-nano-1 as the only supported backend. OCRia-nano weights are licensed separately and are never bundled or downloaded implicitly; explicit license acceptance (`--accept-license` or `VLM_SERVICE_OCR_AUTO_PULL=true`) is required. The earlier Tesseract fallback was removed: it relied on a system Tesseract installation and offered lower layout quality without embedded-image or Markdown support. `none` remains available to disable OCR.

## Why

Document OCR and layout parsing are needed for PDF and Office document ingestion. LiteParse provides a unified Python/Rust API that handles page rendering, OCR, image extraction, and Markdown generation from a single call. OCRia-nano-1 is a compact, CPU-friendly model that produces markdown output with embedded image references — exactly the behavior needed for the lab's pipeline.

Using LiteParse as an optional dependency (`[ocr]` extra) keeps the base install lightweight; users who need document parsing install the extra and accept the model license before first use.

## Alternatives considered

- **Tesseract-only**: Simpler (no extra weights), but lower quality on complex layouts, no embedded image extraction, and no Markdown output. Would require custom image rendering + Tesseract integration.
- **Commercial VLMs (e.g., Claude, GPT-4V)**: Higher quality but adds cost, network dependence, and is outside the scope of a local-first lab.
- **pymupdf / fitz alone**: Can extract text and positions but does not perform OCR on rasterized pages or extract embedded images with bounding boxes.

LiteParse was chosen as the best balance of quality, CPU efficiency, and feature set (Markdown + images + layout blocks) for the lab's use cases.

## Consequences

- New optional dependency: `liteparse>=2.21,<3` (added to `[ocr]` extra in `pyproject.toml`).
- New env vars: `VLM_SERVICE_OCR_BACKEND`, `VLM_SERVICE_OCR_MODEL_DIR`, `VLM_SERVICE_OCR_DPI`, `VLM_SERVICE_OCR_POOL_SIZE`, `VLM_SERVICE_OCR_TIMEOUT`, `VLM_SERVICE_OCR_MAX_PAGES`, `VLM_SERVICE_OCR_AUTO_PULL` (see `.env.example`).
- New CLI subcommands: `vlm-lab ocr pull|status|rm`, `vlm-lab parse`, and OCR options on `vlm-lab ingest`.
- New HTTP endpoints: `POST /v1/parse` (synchronous document parsing) and `POST /v1/ingest` with OCR support.
- Two new dataclasses in `src/vlm_engineering/ingestion/ocr.py`: `ParsedPage` and `ParsedImage`.
- The service catalog now lists `"ocr"` capability when `ocr_backend != "none"`.
- Supported OCR backend values are `"none"` and `"ocria-nano"`. The `"tesseract"`
  value is rejected with an explicit migration message.
- OCRia-nano weights must be pulled manually: `vlm-lab ocr pull --accept-license`.
- Base installation (without `[ocr]`) cannot parse PDFs or Office documents; calling `/v1/parse` or ingesting PDFs returns a 400 error.
- Unit tests mock LiteParse; real OCRia-nano extraction is covered by opt-in
  `real_ocr` e2e tests using committed diagram fixtures and requires explicit
  license acceptance plus installed weights.
