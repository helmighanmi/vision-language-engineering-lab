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
