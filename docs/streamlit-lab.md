# Streamlit lab UI

The optional `[ui]` extra adds an interactive Streamlit front-end for the
package's core services: OCRia-nano parsing, ingestion into `VisualChunk`
JSONL, Qwen3-VL generation, NuExtract3 extraction, multimodal embedding and
reranking, vector indexing with visual RAG, and retrieval evaluation.

The UI code lives in `src/vlm_engineering/ui/`. The adapter
(`ui/backend.py`) is plain Python with no Streamlit import, so it is unit-tested
without the extra; only `ui/app.py` and the pages import Streamlit.

## Install

From a checkout:

```bash
python -m pip install -e ".[ui]"
```

Install the extras for the features you plan to use:

| Feature | Extra |
| --- | --- |
| OCR / document parsing (LiteParse / OCRia-nano) | `[ocr]` |
| Qwen3-VL generation and structured analysis | `[qwen]` |
| Embedding, reranking, retrieval | `[qwen]` |
| Persistent `sqlite-vec` / `qdrant` stores | `[stores]` |
| HTTP backend client (service health) | `[service]` |

Example for everything except the persistent stores:

```bash
python -m pip install -e ".[ui,ocr,qwen]"
```

## Run

From the repository root:

```bash
streamlit run src/vlm_engineering/ui/app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>).

To let other machines reach the app, bind to all interfaces:

```bash
streamlit run src/vlm_engineering/ui/app.py --server.address 0.0.0.0
```

The app is launched from a source checkout because `st.Page` paths are resolved
relative to `app.py`.

## Backends

Pick a backend in the sidebar.

- **Local** (default) runs the library in-process. Models are cached per
  selection and can be released with **Unload local models**. This is the only
  mode that manages OCRia-nano weights (license acceptance, download, removal).
- **HTTP** calls a running service:

  ```bash
  vlm-lab serve --host 127.0.0.1 --port 8000
  ```

  Enter the service URL (and API key, if configured) in the sidebar. The
  service resolves paths against **its own** media root and files are not
  uploaded by the UI, so use a URL or a path the service can read, or point
  both sides at a shared directory. The HTTP backend also queries the service's
  configured vector store rather than uploading chunks for `/v1/query`.

## Pages

| Page | What it does |
| --- | --- |
| **Overview** | Probe installed extras / service health, show package version. |
| **OCR & Parse** | Pull/remove OCRia-nano weights, parse PDFs, images and Office documents to Markdown/text/JSON, render page images. |
| **Ingest → Chunks** | Run ingestion (optional OCR and VLM analysis) and download `VisualChunk` JSONL. |
| **VLM Playground** | Describe/ask about an image, or run the structured visual analysis prompt. |
| **Extraction** | NuExtract3 template-guided JSON or Markdown transcription, local Qwen or an OpenAI-compatible server. |
| **Embed & Rerank** | Embed text/images into one vector; rerank JSON/JSONL candidates. |
| **Index & Query** | Persist chunks to `memory` / `sqlite-vec` / `qdrant`; ask a question with visual RAG. Local query rebuilds an in-memory index from the supplied chunks. |
| **Evaluation** | Recall@k, nDCG@k and MRR over labelled cases, with per-case results. |

## Files and outputs

The sidebar's **Media root** defaults to `~/.vlm-lab/media`. Uploads, rendered
page images, and index outputs stay inside it. In local mode, index paths must
resolve inside the media root.

Use **Download** buttons on each page to export Markdown, text, JSON, JSONL, or
the evaluation report.

## Model selection

The sidebar has two groups:

- **Qwen model size / source** for generation and extraction
  (`Qwen3-VL Instruct` presets `2b`, `4b`, `8b`).
- **Embedding/rerank size / source** for the retrieval pages.

Leave the source fields empty to use the preset, or enter a Hugging Face model
ID or a local snapshot directory.

## Troubleshooting

- **`OptionalDependencyError` / install hints** — install the extra named in
  the message, e.g. `pip install -e ".[ocr]"` or `".[stores]"`.
- **Local parse or ingestion fails immediately** — OCR needs `[ocr]`; local
  generation needs `[qwen]`.
- **HTTP table action fails with a path error** — the path is not visible to
  the service. Use a URL or a shared media root.
- **OCRia-nano weights missing** — accept the license and pull them on the
  **OCR & Parse** page, or run `vlm-lab ocr pull --accept-license`.
- **AppTest / headless checks** — `streamlit run` is not required; the adapter
  can be imported and tested directly (`tests/unit/test_ui_backend.py`).
