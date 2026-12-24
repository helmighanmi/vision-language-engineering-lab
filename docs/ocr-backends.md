# OCR backends

Document OCR and layout parsing use **LiteParse** with the **OCRia-nano**
backend. The backend is optional and supports only `ocria-nano`; Tesseract is
no longer a supported option. Set the service backend to `none` to disable
document parsing.

## Important caveats

1. **Optional dependency, not part of the base install.** LiteParse is supplied
   by the `[ocr]` extra (`liteparse>=2.21,<3`). Without it, importing
   `vlm_engineering` still works, but parsing and model management raise an
   `OptionalDependencyError` with an install hint.
   ```bash
   pip install "vision-language-engineering-lab[ocr]"
   # or, from a checkout:
   pip install -e ".[ocr]"
   ```
2. **Separate model license; weights are never downloaded implicitly.** The
   OCRia-nano-1 weights are licensed separately from this package
   (RAIL-M-based). They are never bundled and are not downloaded by default.
   Review the license, then explicitly accept it:
   ```bash
   vlm-lab ocr pull --backend ocria-nano --accept-license
   ```
   In the service, `VLM_SERVICE_OCR_AUTO_PULL=true` is an explicit operator
   opt-in that calls `ensure_models(accept_license=True)` at startup.
3. **Weights come through LiteParse.** Model management delegates to
   `liteparse.models.pull("ocria-nano")` / `models.list()` / `models.rm()`; the
   package does not load `llamaindex/OCRia-nano` directly from Hugging Face.
   The exact checkpoint and model revision therefore depend on the installed
   `liteparse` version.
4. **Tests are mostly mocked; real-weight tests are opt-in.** Unit tests fake
   the LiteParse module so the deterministic suite runs without the native
   dependency or weights. Real OCRia-nano extraction tests live in
   `tests/e2e/test_ocr_real_models.py`, are marked `real_ocr`, and only run
   when `VLM_RUN_REAL_OCR_TESTS=1` plus installed weights are present. CI does
   not download model weights.
5. **Tesseract was removed.** The `tesseract` backend is rejected with a
   migration message; use `ocria-nano` (or `none` to disable OCR). There is no
   `pytesseract` dependency or system Tesseract installation requirement.

## OCRia-nano (via LiteParse)

- **Package**: `liteparse>=2.21,<3` (`[ocr]` extra)
- **Backend**: `ocria-nano` (default and only OCR backend)
- **Licensing**: OCRia-nano-1 weights are licensed separately (RAIL-M-based).
  Non-commercial use is permitted, but redistribution or implicit download is
  prohibited. Run `vlm-lab ocr pull --accept-license` once after accepting the
  license.
- **Capabilities**:
  - Parse PDF and Office documents (Word, PowerPoint, Excel) into page-aware
    Markdown and structured text.
  - Extract embedded images with bounding boxes and store them on disk.
  - Classify layout blocks (headers, tables, etc.) when `extract_blocks` is
    enabled.
  - Render each page to a PNG image.
  - Output in Markdown, plain text, or JSON format.
- **DPI**: 250 by default.
- **CLI**: `vlm-lab ocr pull|status|rm`, `vlm-lab parse`, `vlm-lab ingest`.
- **Service**: `POST /v1/parse` synchronous endpoint and `POST /v1/ingest` with
  OCR; configure via `VLM_SERVICE_OCR_*` env vars.
- **When to use**: You need high-quality document parsing on CPU, with embedded
  image extraction and Markdown output.

## Installing and verifying

```bash
# 1. Install the optional OCR extra.
pip install -e ".[ocr]"

# 2. Check that LiteParse is importable and inspect model status.
vlm-lab ocr status --backend ocria-nano

# 3. Accept the OCRia-nano-1 license and download the weights once.
vlm-lab ocr pull --backend ocria-nano --accept-license

# 4. Parse a document or image.
vlm-lab parse data/some.pdf --ocr-backend ocria-nano
```

Run a quick real extraction check on the committed diagram fixtures:

```bash
vlm-lab parse tests/fixtures/documents/diagram_random_clean.pdf \
  --ocr-backend ocria-nano --page-image-dir /tmp/ocr-pages
vlm-lab parse tests/fixtures/documents/diagram_random_clean.png \
  --ocr-backend ocria-nano --format text
```

Run the opt-in real OCR end-to-end tests:

```bash
VLM_RUN_REAL_OCR_TESTS=1 pytest -m real_ocr tests/e2e/test_ocr_real_models.py
```

These tests skip when `liteparse` or the OCRia-nano weights are missing; they
never trigger a download themselves.

## Environment variables

| Variable                      | Default | Description                                                      |
|-------------------------------|---------|------------------------------------------------------------------|
| `VLM_SERVICE_OCR_BACKEND`     | `none`  | Service-time backend selection. One of: `none`, `ocria-nano`.     |
| `VLM_SERVICE_OCR_DPI`         | `250`   | Page rendering DPI.                                              |
| `VLM_SERVICE_OCR_POOL_SIZE`   | `0`     | LiteParse worker-process pool size. `0` = single process.        |
| `VLM_SERVICE_OCR_TIMEOUT`     | unset   | Hard per-document timeout in seconds. Unset disables it.         |
| `VLM_SERVICE_OCR_MAX_PAGES`   | `1000`  | Maximum pages parsed per document.                               |
| `VLM_SERVICE_OCR_AUTO_PULL`   | `false` | Explicit opt-in: auto-download OCRia-nano weights at startup after license acceptance. |
| `VLM_SERVICE_OCR_MODEL_DIR`   | unset   | Override LiteParse's model directory (`LITEPARSE_MODEL_DIR`).    |

## Troubleshooting

- **`OptionalDependencyError` mentioning `[ocr]`**: install the extra with
  `pip install "vision-language-engineering-lab[ocr]"` and retry.
- **`OCRia-nano models are not installed`**: run
  `vlm-lab ocr pull --backend ocria-nano --accept-license` (or set
  `VLM_SERVICE_OCR_AUTO_PULL=true` for the service after reviewing the license).
- **`The tesseract OCR backend was removed`**: update the CLI flag, request
  body, or `VLM_SERVICE_OCR_BACKEND` value to `ocria-nano` (or `none`).
- **Existing `VLM_SERVICE_OCR_BACKEND=tesseract`**: replace it with `ocria-nano`
  or `none`; configuration validation rejects the removed value.
- **`ocria-nano has no ONNX Runtime build for macos-x86_64`**: LiteParse 2.26.0
  does not ship an OCRia-nano ONNX Runtime for Intel macOS. Pull and run the
  model on Linux x86_64/aarch64, macOS arm64, or Windows, or inside a Linux
  container (for example `docker run --platform linux/amd64 ...`). The Python
  package still imports and the CLI/services work, but OCR parsing is unavailable
  on Intel macOS natively.
