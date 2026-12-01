# Path: src/vlm_engineering/ui/common.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Streamlit helpers shared by the lab pages.

Only the Streamlit entrypoint imports this module, so the adapter in
:mod:`vlm_engineering.ui.backend` stays importable without the ``[ui]`` extra.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import streamlit as st

from ..exceptions import InputValidationError, VLMEngineeringError
from .backend import (
    Capabilities,
    HttpBackend,
    LabBackend,
    LocalBackend,
    build_backend,
)

T = TypeVar("T")

DEFAULT_MEDIA_ROOT = Path.home() / ".vlm-lab" / "media"


@dataclass(frozen=True)
class ActionResult:
    """Outcome of a UI action; the message is already rendered on failure."""

    ok: bool
    value: Any = None
    error: Exception | None = None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def init_state() -> None:
    defaults: dict[str, Any] = {
        "backend_mode": "local",
        "media_root": str(DEFAULT_MEDIA_ROOT),
        "http_base_url": "http://127.0.0.1:8000",
        "http_api_key": "",
        "model_size": "2b",
        "model_source": "",
        "retrieval_model_size": "2b",
        "retrieval_model_source": "",
        "ocr_backend": "ocria-nano",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def media_root() -> Path:
    init_state()
    root = Path(st.session_state["media_root"]).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def session_media_dir() -> Path:
    """Per-session upload directory inside the configured media root."""
    key = "_session_media_dir"
    if key not in st.session_state:
        target = media_root() / "uploads" / uuid.uuid4().hex[:12]
        target.mkdir(parents=True, exist_ok=True)
        st.session_state[key] = str(target)
    return Path(st.session_state[key])


def model_kwargs() -> dict[str, Any]:
    """Model selection shared by the generation pages."""
    return {
        "model_size": st.session_state.get("model_size") or "2b",
        "model_source": st.session_state.get("model_source") or None,
    }


def retrieval_kwargs() -> dict[str, Any]:
    """Model selection shared by the embedding and reranking pages."""
    return {
        "model_size": st.session_state.get("retrieval_model_size") or "2b",
        "model_source": st.session_state.get("retrieval_model_source") or None,
    }


def read_records(data: bytes | str) -> list[dict[str, Any]]:
    """Parse a JSON array or JSONL payload into a list of mappings."""
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        value = json.loads(stripped)
        if not isinstance(value, list):
            raise InputValidationError("Expected a JSON array of records.")
        records = value
    else:
        records = [
            json.loads(line)
            for line in stripped.splitlines()
            if line.strip()
        ]
    result: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise InputValidationError("Every record must be a JSON object.")
        result.append(record)
    return result


def records_source_widget(
    key: str,
    *,
    allow_ingest: bool = False,
    height: int = 160,
) -> list[dict[str, Any]]:
    """Render an upload/paste/ingestion picker and parse the chosen records."""
    options = ["Upload JSON", "Paste JSON"]
    ingest = st.session_state.get("ingest_outcome")
    ingest_chunks = getattr(ingest, "chunks", None) if allow_ingest else None
    if ingest_chunks:
        options.insert(0, "Last ingestion result")

    choice = st.radio("Source", options, key=f"{key}_source", horizontal=True)

    if choice == "Last ingestion result":
        return [dict(chunk) for chunk in ingest_chunks or ()]

    if choice == "Upload JSON":
        uploaded = st.file_uploader(
            "JSON / JSONL file",
            type=["json", "jsonl", "ndjson"],
            key=f"{key}_upload",
        )
        if uploaded is None:
            return []
        raw: bytes | str = uploaded.getvalue()
    else:
        raw = st.text_area(
            "JSON / JSONL records",
            height=height,
            key=f"{key}_text",
        )
        if not raw.strip():
            return []

    try:
        return read_records(raw)
    except (json.JSONDecodeError, InputValidationError) as exc:
        st.error(f"Invalid records: {exc}")
        return []


# ---------------------------------------------------------------------------
# Backend construction (cached across reruns)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _local_backend(media_root_str: str) -> LocalBackend:
    return LocalBackend(media_root=Path(media_root_str))


@st.cache_resource(show_spinner=False)
def _http_backend(base_url: str, api_key: str) -> HttpBackend:
    return HttpBackend(base_url, api_key=api_key or None)


def current_backend() -> LabBackend:
    init_state()
    if st.session_state["backend_mode"] == "http":
        return _http_backend(
            st.session_state["http_base_url"],
            st.session_state["http_api_key"],
        )
    return _local_backend(str(media_root()))


def backend_factory() -> LabBackend:
    """Build an uncached backend (useful when settings change mid-session)."""
    if st.session_state["backend_mode"] == "http":
        return build_backend(
            "http",
            base_url=st.session_state["http_base_url"],
            api_key=st.session_state["http_api_key"] or None,
        )
    return build_backend("local", media_root=media_root())


# ---------------------------------------------------------------------------
# Actions and errors
# ---------------------------------------------------------------------------


def render_error(exc: Exception) -> None:
    if isinstance(exc, VLMEngineeringError):
        st.error(str(exc))
    else:
        st.error(f"{type(exc).__name__}: {exc}")


def run_action(
    label: str,
    action: Callable[[], T],
    *,
    success: str = "Done",
) -> ActionResult:
    """Run ``action`` inside a status widget and render any failure."""
    with st.status(label, expanded=False) as status:
        try:
            value = action()
        except Exception as exc:  # noqa: BLE001 - the UI must show domain errors
            status.update(label=f"Failed: {type(exc).__name__}", state="error")
            render_error(exc)
            return ActionResult(ok=False, error=exc)
        status.update(label=success, state="complete")
        return ActionResult(ok=True, value=value)


# ---------------------------------------------------------------------------
# Uploads and downloads
# ---------------------------------------------------------------------------


def save_upload(uploaded: Any) -> Path:
    """Persist one Streamlit upload inside the session media directory."""
    target_dir = session_media_dir()
    name = Path(str(uploaded.name)).name or "upload"
    target = target_dir / name
    if target.exists():
        target = target_dir / f"{target.stem}-{uuid.uuid4().hex[:6]}{target.suffix}"
    target.write_bytes(bytes(uploaded.getbuffer()))
    return target


def save_uploads(uploaded: list[Any]) -> list[Path]:
    return [save_upload(item) for item in uploaded]


def download_text(
    data: str,
    filename: str,
    label: str = "Download",
    *,
    mime: str = "text/plain",
) -> None:
    st.download_button(label, data=data, file_name=filename, mime=mime)


def download_json(data: Any, filename: str, label: str = "Download JSON") -> None:
    download_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        filename,
        label,
        mime="application/json",
    )


def render_image_gallery(paths: list[str | None]) -> None:
    valid = [str(path) for path in paths if path and Path(str(path)).is_file()]
    if not valid:
        st.caption("No page images are available.")
        return
    columns = st.columns(min(3, len(valid)))
    for index, path in enumerate(valid):
        columns[index % len(columns)].image(
            path,
            caption=Path(path).name,
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Lab settings")
        st.radio(
            "Backend",
            options=("local", "http"),
            key="backend_mode",
            horizontal=True,
            help=(
                "Local runs the package in-process. HTTP calls a running "
                "`vlm-lab serve` instance."
            ),
        )

        if st.session_state["backend_mode"] == "http":
            st.text_input(
                "Service URL",
                key="http_base_url",
                placeholder="http://127.0.0.1:8000",
            )
            st.text_input("API key", key="http_api_key", type="password")
        else:
            st.text_input(
                "Media root",
                key="media_root",
                help="Uploads and parse outputs stay inside this directory.",
            )

        st.text_input(
            "Qwen model size",
            key="model_size",
            help="Qwen3-VL Instruct preset: 2b, 4b or 8b.",
        )
        st.text_input(
            "Model source (optional)",
            key="model_source",
            help="Hugging Face model ID or local snapshot directory.",
        )

        st.divider()
        st.caption("Retrieval models")
        st.text_input(
            "Embedding/rerank size",
            key="retrieval_model_size",
            help="Qwen3-VL embedding and reranker preset: 2b or 8b.",
        )
        st.text_input(
            "Embedding/rerank source (optional)",
            key="retrieval_model_source",
            help="Hugging Face model ID or local snapshot directory.",
        )

        if st.button("Probe environment", use_container_width=True):
            probe = run_action("Probing environment", current_backend().probe)
            if probe.ok:
                st.session_state["capabilities"] = probe.value

        caps = st.session_state.get("capabilities")
        if isinstance(caps, Capabilities):
            _render_capabilities(caps)

        st.divider()
        if st.button("Unload local models", use_container_width=True):
            backend = current_backend()
            unload = getattr(backend, "unload", None)
            if callable(unload):
                unload()
                st.session_state.pop("capabilities", None)
                st.success("Local models unloaded.")
            else:
                st.info("Only the local backend holds models in this process.")


def _render_capabilities(caps: Capabilities) -> None:
    st.caption(
        " · ".join(
            [
                f"OCR {'✅' if caps.liteparse else '❌'}",
                f"Qwen {'✅' if caps.qwen else '❌'}",
                f"HTTP {'✅' if caps.httpx else '❌'}",
                f"Service {'✅' if caps.service else '❌'}",
            ]
        )
    )
    for note in caps.notes:
        st.caption(note)
