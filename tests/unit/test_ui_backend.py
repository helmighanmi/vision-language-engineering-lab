"""Tests for the Streamlit lab backend adapters.

These tests exercise the plain-Python adapter only. Streamlit is never
imported, so the suite runs without the ``[ui]`` extra. The HTTP adapter is
tested with a fake ``httpx.Client`` in the same style as the provider tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from vlm_engineering.exceptions import InputValidationError, VLMEngineeringError
from vlm_engineering.ui.backend import (
    Capabilities,
    HttpBackend,
    IngestOutcome,
    LocalBackend,
    build_backend,
)


class _FakeClient:
    def __init__(self, handler: Any, captured: list[Any]) -> None:
        self.handler = handler
        self.captured = captured

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        return None

    def request(self, method: str, path: str, json: Any = None) -> httpx.Response:
        self.captured.append((method, path, json))
        return self.handler(method, path, json)


def _patch_client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[Any]:
    captured: list[Any] = []

    def factory(**kwargs: Any) -> _FakeClient:
        return _FakeClient(handler, captured)

    monkeypatch.setattr(httpx, "Client", factory)
    return captured


def _response(method: str, path: str, data: Any, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=data,
        request=httpx.Request(method, f"http://example.com{path}"),
    )


# ---------------------------------------------------------------------------
# Local backend
# ---------------------------------------------------------------------------


def test_local_backend_probe_returns_capabilities() -> None:
    caps = LocalBackend().probe()
    assert isinstance(caps, Capabilities)
    assert isinstance(caps.liteparse, bool)
    assert isinstance(caps.qwen, bool)


def test_local_backend_enforces_media_root(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    inside = root / "page.png"
    inside.write_bytes(b"png")
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"png")

    backend = LocalBackend(media_root=root)

    assert backend._resolve(inside) == str(inside.resolve())
    with pytest.raises(InputValidationError, match="escapes the media root"):
        backend._resolve(outside)
    with pytest.raises(InputValidationError, match="File not found"):
        backend._resolve(root / "missing.png")


def test_local_backend_resolves_relative_paths_against_media_root(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    (root / "page.png").write_bytes(b"png")

    backend = LocalBackend(media_root=root)

    assert backend._resolve("page.png") == str((root / "page.png").resolve())


def test_local_backend_rejects_invalid_ocr_backend() -> None:
    with pytest.raises(InputValidationError, match="OCR backend"):
        LocalBackend().ocr_status("bogus")


def test_local_backend_rejects_removed_tesseract_backend(tmp_path: Path) -> None:
    backend = LocalBackend(media_root=tmp_path)
    with pytest.raises(InputValidationError, match="tesseract.*removed"):
        backend.ocr_status("tesseract")
    with pytest.raises(InputValidationError, match="tesseract.*removed"):
        backend.ingest([], ocr_backend="tesseract")


def test_http_backend_rejects_removed_tesseract_backend() -> None:
    backend = HttpBackend("http://example.com")
    with pytest.raises(InputValidationError, match="tesseract.*removed"):
        backend.parse("/data/a.pdf", backend="tesseract")
    with pytest.raises(InputValidationError, match="tesseract.*removed"):
        backend.ingest([], ocr_backend="tesseract")


def test_local_backend_extract_requires_template_or_markdown(tmp_path: Path) -> None:
    backend = LocalBackend(media_root=tmp_path)
    with pytest.raises(InputValidationError, match="template"):
        backend.extract(tmp_path / "page.png")


# ---------------------------------------------------------------------------
# Result objects and factory
# ---------------------------------------------------------------------------


def test_ingest_outcome_serializes_jsonl(tmp_path: Path) -> None:
    outcome = IngestOutcome(
        chunks=(
            {"chunk_id": "c1", "page": 1, "image_ref": tmp_path / "a.png"},
            {"chunk_id": "c2", "page": 2},
        ),
        errors=("one warning",),
    )
    lines = outcome.to_jsonl().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["image_ref"] == str(tmp_path / "a.png")
    assert json.loads(lines[1])["chunk_id"] == "c2"


def test_build_backend_selects_mode(tmp_path: Path) -> None:
    assert isinstance(build_backend("local", media_root=tmp_path), LocalBackend)
    assert isinstance(
        build_backend("http", base_url="http://localhost:8000"),
        HttpBackend,
    )
    with pytest.raises(InputValidationError, match="base_url"):
        build_backend("http")
    with pytest.raises(InputValidationError, match="Unknown backend"):
        build_backend("bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# HTTP backend
# ---------------------------------------------------------------------------


def test_http_backend_parse_sends_document_options(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        assert path == "/v1/parse"
        return _response(
            method,
            path,
            {
                "document": "/data/a.pdf",
                "format": "markdown",
                "ocr_backend": "ocria-nano",
                "dpi": 250.0,
                "total_pages": 1,
                "markdown": "# Page",
                "text": None,
                "pages": [{"page": 1}],
                "images": [],
            },
        )

    captured = _patch_client(monkeypatch, handler)
    parsed = backend.parse(
        "/data/a.pdf",
        backend="ocria-nano",
        output_format="markdown",
        dpi=250.0,
        pages="1",
    )

    assert parsed.total_pages == 1
    assert parsed.markdown == "# Page"
    method, path, payload = captured[0]
    assert (method, path) == ("POST", "/v1/parse")
    assert payload["document"] == "/data/a.pdf"
    assert payload["ocr_backend"] == "ocria-nano"


def test_http_backend_describe_forwards_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        return _response(method, path, {"answer": "a cat", "model": "qwen"})

    captured = _patch_client(monkeypatch, handler)
    answer = backend.describe("cat.png", "What is this?", max_new_tokens=64)

    assert answer == "a cat"
    method, path, payload = captured[0]
    assert (method, path) == ("POST", "/v1/describe")
    assert payload["prompt"] == "What is this?"
    assert payload["max_new_tokens"] == 64


def test_http_backend_ingest_polls_job(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0, poll_interval=0.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        if path == "/v1/ingest":
            return _response(
                method, path, {"job_id": "job-1", "status": "accepted"}, status_code=202
            )
        if path == "/v1/jobs/job-1":
            return _response(
                method,
                path,
                {
                    "job_id": "job-1",
                    "status": "completed",
                    "result": {
                        "results": [{"chunk_id": "c1", "errors": []}],
                        "total_chunks": 1,
                        "total_errors": 0,
                    },
                },
            )
        raise AssertionError(f"unexpected request {method} {path}")

    captured = _patch_client(monkeypatch, handler)
    outcome = backend.ingest(["/data/a.pdf"], ocr_backend="ocria-nano")

    assert len(outcome.chunks) == 1
    assert outcome.errors == ()
    assert captured[0][2]["documents"] == ["/data/a.pdf"]
    assert captured[0][2]["ocr_backend"] == "ocria-nano"


def test_http_backend_maps_status_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        return _response(method, path, {"detail": "bad api key"}, status_code=401)

    _patch_client(monkeypatch, handler)

    with pytest.raises(VLMEngineeringError, match="401"):
        backend.describe("cat.png", "hi")


def test_http_backend_ocr_management_is_local_only() -> None:
    backend = HttpBackend("http://example.com")
    status = backend.ocr_status("ocria-nano")
    assert status.models_installed is False
    assert "local backend" in status.detail
    with pytest.raises(InputValidationError, match="local mode"):
        backend.ocr_pull("ocria-nano", accept_license=True)


# ---------------------------------------------------------------------------
# Retrieval: local validation
# ---------------------------------------------------------------------------


def test_local_embed_requires_text_or_image() -> None:
    with pytest.raises(InputValidationError, match="text, an image, or both"):
        LocalBackend().embed()


def test_local_embed_rejects_blank_text() -> None:
    with pytest.raises(InputValidationError, match="text must not be empty"):
        LocalBackend().embed(text="   ")


def test_local_rerank_requires_query_and_documents() -> None:
    backend = LocalBackend()
    with pytest.raises(InputValidationError, match="query"):
        backend.rerank("", [{"text": "a"}])
    with pytest.raises(InputValidationError, match="candidate"):
        backend.rerank("q", [])


def test_local_query_requires_chunks() -> None:
    with pytest.raises(InputValidationError, match="chunks"):
        LocalBackend().query("what?")


def test_local_query_rejects_candidate_k_below_top_k() -> None:
    with pytest.raises(InputValidationError, match="candidate_k"):
        LocalBackend().query("what?", chunks=[{"text": "x"}], top_k=5, candidate_k=2)


def test_local_index_requires_chunks() -> None:
    with pytest.raises(InputValidationError, match="at least one chunk"):
        LocalBackend().index([])


def test_local_evaluate_requires_cases_and_chunks() -> None:
    backend = LocalBackend()
    with pytest.raises(InputValidationError, match="evaluation case"):
        backend.evaluate([], [{"text": "x"}])
    with pytest.raises(InputValidationError, match="at least one chunk"):
        backend.evaluate([{"case_id": "c", "query": "q"}], [])


# ---------------------------------------------------------------------------
# Retrieval: HTTP adapter
# ---------------------------------------------------------------------------


def test_http_backend_embed_returns_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        return _response(
            method,
            path,
            {"vector": [0.1, 0.2, 0.3], "shape": [3], "model": "qwen-embed"},
        )

    captured = _patch_client(monkeypatch, handler)
    outcome = backend.embed(text="hello", dimensions=3)

    assert outcome.dimensions == 3
    assert outcome.model == "qwen-embed"
    assert outcome.vector == (0.1, 0.2, 0.3)
    _, path, payload = captured[0]
    assert path == "/v1/embed"
    assert payload["text"] == "hello"
    assert payload["dimensions"] == 3


def test_http_backend_rerank_maps_results(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        return _response(
            method,
            path,
            {
                "results": [
                    {"item": {"text": "first"}, "score": 0.9, "rank": 1},
                    {"item": {"image": "a.png"}, "score": 0.1, "rank": 2},
                ],
                "model": "qwen-rerank",
            },
        )

    captured = _patch_client(monkeypatch, handler)
    outcome = backend.rerank("q", [{"text": "first"}, {"image": "a.png"}])

    assert outcome.model == "qwen-rerank"
    assert [item.rank for item in outcome.results] == [1, 2]
    assert outcome.results[0].text == "first"
    assert outcome.results[1].image == "a.png"
    _, path, payload = captured[0]
    assert path == "/v1/rerank"
    assert payload["query"] == "q"


def test_http_backend_index_polls_job(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0, poll_interval=0.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        if path == "/v1/index":
            return _response(
                method, path, {"job_id": "job-2", "status": "accepted"}, status_code=202
            )
        if path == "/v1/jobs/job-2":
            return _response(
                method,
                path,
                {
                    "job_id": "job-2",
                    "status": "completed",
                    "result": {"indexed": 2, "store": "sqlite-vec", "output": "index"},
                },
            )
        raise AssertionError(f"unexpected request {method} {path}")

    _patch_client(monkeypatch, handler)
    outcome = backend.index([{"text": "a"}, {"text": "b"}], store="sqlite-vec")

    assert outcome.indexed == 2
    assert outcome.store == "sqlite-vec"
    assert outcome.output == "index"


def test_http_backend_query_returns_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        return _response(
            method,
            path,
            {
                "answer": "It shows a pipeline.",
                "chunks": [{"item": {"text": "pipeline"}}],
                "model": "qwen",
            },
        )

    captured = _patch_client(monkeypatch, handler)
    outcome = backend.query("what?", top_k=2)

    assert outcome.answer == "It shows a pipeline."
    assert len(outcome.chunks) == 1
    _, path, payload = captured[0]
    assert path == "/v1/query"
    assert payload["question"] == "what?"
    assert payload["top_k"] == 2


def test_http_backend_evaluate_polls_job(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = HttpBackend("http://example.com", timeout=1.0, poll_interval=0.0)

    def handler(method: str, path: str, payload: Any) -> httpx.Response:
        if path == "/v1/evaluate":
            return _response(
                method, path, {"job_id": "job-3", "status": "accepted"}, status_code=202
            )
        if path == "/v1/jobs/job-3":
            return _response(
                method,
                path,
                {
                    "job_id": "job-3",
                    "status": "completed",
                    "result": {
                        "aggregate": {"recall@1": 0.5},
                        "case_count": 1,
                        "k_values": [1, 3, 5],
                        "latency_ms_mean": 3.2,
                    },
                },
            )
        raise AssertionError(f"unexpected request {method} {path}")

    _patch_client(monkeypatch, handler)
    outcome = backend.evaluate(
        [{"case_id": "c1", "query": "q"}], [{"chunk_id": "x", "text": "t"}]
    )

    assert outcome.case_count == 1
    assert outcome.aggregate["recall@1"] == 0.5
    assert outcome.k_values == (1, 3, 5)
    assert outcome.latency_ms_mean == 3.2


# ---------------------------------------------------------------------------
# Retrieval: local plumbing with fake models
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    model_id = "fake-embedder"

    def encode(self, inputs: Any, *, prompt: str | None = None) -> Any:
        import numpy as np

        return np.asarray([[1.0, 0.0] for _ in inputs], dtype=np.float32)


class _FakeReranker:
    model_id = "fake-reranker"

    def score(self, query: Any, documents: Any) -> Any:
        import numpy as np

        return np.asarray([1.0 - index * 0.1 for index in range(len(documents))])


class _FakeGenerator:
    def generate_images(self, images: Any, prompt: str, *, max_new_tokens: int = 512) -> str:
        return "image answer"

    def generate_text(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        return "text answer"


def _fake_models(backend: LocalBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "_embedder", lambda **kwargs: _FakeEmbedder())
    monkeypatch.setattr(backend, "_reranker", lambda **kwargs: _FakeReranker())
    monkeypatch.setattr(backend, "_generator", lambda **kwargs: _FakeGenerator())


def test_local_index_writes_memory_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalBackend(media_root=tmp_path)
    _fake_models(backend, monkeypatch)

    outcome = backend.index(
        [{"chunk_id": "c1", "text": "hello"}, {"chunk_id": "c2", "text": "world"}],
        store="memory",
        output="index.json",
    )

    assert outcome.indexed == 2
    assert outcome.store == "memory"
    assert Path(outcome.output).is_file()


def test_local_index_rejects_duplicate_chunk_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalBackend(media_root=tmp_path)
    _fake_models(backend, monkeypatch)

    with pytest.raises(InputValidationError, match="unique"):
        backend.index(
            [{"chunk_id": "dup", "text": "a"}, {"chunk_id": "dup", "text": "b"}]
        )


def test_local_index_keeps_output_inside_media_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "media"
    root.mkdir()
    backend = LocalBackend(media_root=root)
    _fake_models(backend, monkeypatch)

    with pytest.raises(InputValidationError, match="escapes the media root"):
        backend.index([{"text": "a"}], output="../outside.json")


def test_local_query_returns_answer_and_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalBackend(media_root=tmp_path)
    _fake_models(backend, monkeypatch)

    outcome = backend.query(
        "what?",
        chunks=[
            {"chunk_id": "c1", "document_id": "d", "source_file": "s", "page": 1,
             "chunk_type": "text", "title": "t", "text": "alpha", "image_ref": ""},
        ],
    )

    assert outcome.answer == "text answer"
    assert [chunk["chunk_id"] for chunk in outcome.chunks] == ["c1"]


def test_local_evaluate_returns_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalBackend(media_root=tmp_path)
    _fake_models(backend, monkeypatch)

    outcome = backend.evaluate(
        [{"case_id": "c1", "query": "q", "relevant_ids": ["c1"]}],
        [
            {"chunk_id": "c1", "document_id": "d", "source_file": "s", "page": 1,
             "chunk_type": "text", "title": "t", "text": "alpha", "image_ref": ""},
        ],
        k_values=(1,),
    )

    assert outcome.case_count == 1
    assert outcome.k_values == (1,)
    assert outcome.aggregate["recall@1"] == 1.0
    assert outcome.cases[0]["case_id"] == "c1"
