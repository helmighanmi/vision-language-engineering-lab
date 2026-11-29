# OCR backends

This project supports two OCR/document-parsing backends through the optional
``[ocr]`` extra:

## OCRia-nano (via LiteParse)

- **Package**: `liteparse>=2.21,<3`
- **Default backend**: ``ocria-nano``
- **Licensing**: OCRia-nano-1 weights are licensed separately (RAIL-M-based).
  Non-commercial use is permitted, but redistribution or implicit download is
  prohibited. Run ``vlm-lab ocr pull --accept-license`` once after accepting
  the license.
- **Capabilities**:
  - Parse PDF and Office documents (Word, PowerPoint, Excel) into page-aware
    Markdown and structured text.
  - Extract embedded images with bounding boxes and store them on disk.
  - Classify layout blocks (headers, tables, etc.) when ``extract_blocks`` is
    enabled.
  - Render each page to a PNG image.
  - Output in Markdown, plain text, or JSON format.
- **DPI**: 250 (OCRia-nano) or 150 (Tesseract) by default.
- **CLI**: ``vlm-lab ocr pull``, ``vlm-lab ocr status``, ``vlm-lab ocr rm``,
  ``vlm-lab parse``.
- **Service**: ``POST /v1/parse`` synchronous endpoint; OCR config via
  ``VLM_SERVICE_OCR_BACKEND`` / ``VLM_SERVICE_OCR_AUTO_PULL`` env vars.
- **When to use**: You need high-quality document parsing on CPU, with embedded
  image extraction and Markdown output. This is the recommended default.

## Tesseract

- **Package**: system tesseract-ocr + Python wrapper (no extra pip dependency
  beyond the ``[ocr]`` extra which pulls `pytesseract`).
- **Licensing**: Open source (Apache 2.0). No separate model download.
- **Capabilities**:
  - OCR on image files (PNG, JPG, TIFF) and individual PDF pages rendered to
    images.
  - No embedded image extraction or Markdown generation beyond raw text.
  - Language files must be installed separately (e.g. ``tesseract-ocr-lang-eng``).
- **DPI**: 150 by default (configurable per request).
- **CLI**: ``vlm-lab parse`` with ``--ocr-backend tesseract``.
- **When to use**: You already have Tesseract installed, need simple text
  extraction from images/PDFs, or want zero-weight overhead. Quality is lower
  than OCRia-nano on complex layouts and it does not extract embedded images.

## Choosing a backend

| Goal                      | Recommended backend |
|---------------------------|----------------------|
| Best CPU quality + images | `ocria-nano` (default) |
| Simple text, Tesseract    | `tesseract` |
| No OCR (images only)      | `none`               |

## Environment variables

| Variable                      | Default | Description                                                      |
|-------------------------------|---------|------------------------------------------------------------------|
| ``VLM_SERVICE_OCR_BACKEND``   | ``none`` | Service-time backend selection. One of: ``none``, ``tesseract``, ``ocria-nano`` |
| ``VLM_SERVICE_OCR_DPI``       | varies   | Page rendering DPI. Overrides backend defaults.                    |
| ``VLM_SERVICE_OCR_POOL_SIZE`` | ``0``    | LiteParse worker-process pool size. 0 = single process.          |
| ``VLM_SERVICE_OCR_TIMEOUT``   | ``None`` | Hard per-document timeout in seconds. ``None`` disables.           |
| ``VLM_SERVICE_OCR_AUTO_PULL`` | ``false``| When ``True``, auto-download OCRia-nano weights after license accept. |
| ``VLM_SERVICE_OCR_MODEL_DIR`` | ``None   | Override LiteParse's model directory (``LITEPARSE_MODEL_DIR``).   |
