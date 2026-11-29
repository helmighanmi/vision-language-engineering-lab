# Path: src/vlm_engineering/service/policy.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Request-boundary policy: media paths, output paths and model selection.

These checks run before any model or store is touched. Local references are
canonicalised with :meth:`Path.resolve`, so ``..`` segments and symlinks that
escape the configured root are rejected rather than silently followed.

Remote images are denied by default (``VLM_SERVICE_ALLOW_REMOTE_IMAGES=1``
opts in). Response size and content-type limits belong to the download step
when remote support is implemented end-to-end.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..exceptions import InputValidationError
from .config import MEDIA_ROOT_ENV, OUTPUT_ROOT_ENV, ServiceConfig

_REMOTE_SCHEMES = frozenset({"http", "https"})
_REMOTE_DISABLED = (
    "Remote images are disabled; set VLM_SERVICE_ALLOW_REMOTE_IMAGES=1 to enable them."
)
# Kept in sync with ``vlm_engineering.ingestion.pipeline`` by a unit test.
SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
)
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

# Ports never allowed for remote image fetching, even when remote images are
# explicitly enabled. Covers common internal/service metadata ports.
_FORBIDDEN_PORTS = frozenset({22, 25, 53, 80, 443, 3306, 5432, 6379, 8000, 8080, 9200, 27017})

# Maximum remote image size in bytes (10 MiB).
_MAX_REMOTE_IMAGE_BYTES = 10 * 1024 * 1024
# Maximum remote fetch time in seconds.
_MAX_REMOTE_FETCH_SECONDS = 10.0


def _is_internal_host(host: str) -> bool:
    """Return True if ``host`` resolves to a private/loopback/link-local address."""
    try:
        info = ipaddress.ip_address(host)
    except ValueError:
        # Not a literal IP; could be a hostname. Reject common internal names.
        lowered = host.lower()
        return lowered.endswith((".local", ".internal", ".invalid", ".localhost")) or lowered in (
            "localhost",
            "localhost.localdomain",
        )
    return (
        info.is_loopback
        or info.is_private
        or info.is_link_local
        or info.is_reserved
        or info.is_multicast
    )


def _enforce_media_root(path: Path, root: Path, root_name: str, label: str) -> Path:
    """Return ``path`` only if it is contained within ``root`` after resolution."""
    # codeql[py/path-injection] Containment is verified by relative_to below.
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        raise InputValidationError(f"{label} escapes {root_name}: {resolved_path}") from None
    return resolved_path


def _local_media_path(reference: str, config: ServiceConfig) -> Path:
    """Resolve a local reference and require it to stay inside the media root."""
    parts = urlsplit(reference)
    scheme = parts.scheme.lower()
    if scheme and scheme != "file":
        raise InputValidationError(
            f"Unsupported image scheme {scheme!r}; use a local path or an http(s) URL."
        )
    # codeql[py/path-injection] Path is validated against media root before use.
    raw_path = Path(unquote(parts.path)) if scheme == "file" else Path(reference).expanduser()
    root = config.media_root
    if root is None:
        raise InputValidationError(f"Local image paths require {MEDIA_ROOT_ENV} to be configured.")
    # Relative references are joined to the media root before resolution, so
    # ``diagram.png`` resolves under ``media_root`` rather than the CWD.
    if not raw_path.is_absolute():
        raw_path = root / raw_path
    # codeql[py/path-injection] _enforce_media_root validates containment.
    return _enforce_media_root(raw_path.resolve(), root.resolve(), MEDIA_ROOT_ENV, "image")


def resolve_media_reference(reference: str, config: ServiceConfig) -> str:
    """Return a safe local path string or an allowed remote URL.

    Raises:
        InputValidationError: blank input, unsupported scheme, disabled remote
            access, missing ``media_root``, or a path outside that root.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise InputValidationError("image must be a non-empty path or URL.")
    value = reference.strip()
    parts = urlsplit(value)
    scheme = parts.scheme.lower()

    if scheme in _REMOTE_SCHEMES:
        if not config.allow_remote_images:
            raise InputValidationError(_REMOTE_DISABLED)
        if not parts.netloc:
            raise InputValidationError("Remote image URL must include a host.")
        host = parts.hostname or ""
        if _is_internal_host(host):
            raise InputValidationError(f"Remote image host is not publicly routable: {host!r}.")
        if parts.port is not None and parts.port in _FORBIDDEN_PORTS:
            raise InputValidationError(f"Remote image port is not allowed: {parts.port}.")
        return value

    resolved = _local_media_path(value, config)
    if not resolved.exists():
        raise InputValidationError(f"Image path does not exist: {resolved}")
    if not resolved.is_file():
        raise InputValidationError(f"Image path is not a file: {resolved}")
    return str(resolved)


def resolve_media_entries(
    references: Sequence[str],
    config: ServiceConfig,
    *,
    recursive: bool = False,
    extensions: frozenset[str] | None = None,
) -> list[str]:
    """Expand ingest references into a deterministic list of allowed images.

    Mirrors the CLI's directory semantics: directories are scanned one level
    deep (or recursively when ``recursive``) and only supported image suffixes
    are kept. Every expanded file is validated against the media root, so a
    symlink inside the media root cannot smuggle an outside file into a job.
    """
    allowed = extensions or SUPPORTED_IMAGE_EXTENSIONS
    entries: list[str] = []
    for reference in references:
        value = reference.strip()
        if urlsplit(value).scheme.lower() in _REMOTE_SCHEMES:
            entries.append(resolve_media_reference(value, config))
            continue
        path = _local_media_path(value, config)
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            root = config.media_root.resolve()  # type: ignore[union-attr]
            entries.extend(
                sorted(
                    str(candidate.resolve())
                    for candidate in path.glob(pattern)
                    if candidate.is_file()
                    and candidate.suffix.lower() in allowed
                    and _enforce_media_root(candidate.resolve(), root, MEDIA_ROOT_ENV, "expanded file")
                    == candidate.resolve()
                )
            )
            continue
        if not path.is_file():
            raise InputValidationError(f"Image path does not exist: {path}")
        entries.append(str(path))
    if not entries:
        raise InputValidationError("No supported images found in the provided paths.")
    return entries


def resolve_document_entries(
    references: Sequence[str],
    config: ServiceConfig,
    *,
    recursive: bool = False,
) -> list[str]:
    """Expand document/image references, including PDFs and Office files."""
    return resolve_media_entries(
        references,
        config,
        recursive=recursive,
        extensions=SUPPORTED_DOCUMENT_EXTENSIONS,
    )


def resolve_local_document(reference: str, config: ServiceConfig) -> Path:
    """Resolve one local document path and reject remote URLs.

    LiteParse can parse bytes and local files; remote fetching is deliberately
    left out of the service boundary.
    """
    value = reference.strip()
    if urlsplit(value).scheme.lower() in _REMOTE_SCHEMES:
        raise InputValidationError("Remote documents are not supported; upload or mount a local file.")
    path = _local_media_path(value, config)
    # codeql[py/path-injection] path came from _local_media_path containment check.
    if not path.exists():
        raise InputValidationError(f"Document path does not exist: {path}")
    # codeql[py/path-injection] path came from _local_media_path containment check.
    if not path.is_file():
        raise InputValidationError(f"Document path is not a file: {path}")
    return path


def resolve_output_path(reference: str, config: ServiceConfig) -> Path:
    """Resolve a server-side output path inside ``VLM_SERVICE_OUTPUT_ROOT``.

    Absolute paths and ``..`` segments are rejected before resolution; the
    resolved path must still be inside the configured root, which also covers
    symlink escapes.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise InputValidationError("output must be a non-empty relative path.")
    value = reference.strip()
    candidate = Path(value)
    if candidate.is_absolute():
        raise InputValidationError("output must be relative to VLM_SERVICE_OUTPUT_ROOT.")
    if ".." in candidate.parts:
        raise InputValidationError("output must not contain '..' segments.")
    root = config.output_root
    if root is None:
        raise InputValidationError(f"Server-side output requires {OUTPUT_ROOT_ENV} to be configured.")
    return _enforce_media_root(
        # codeql[py/path-injection] Enforced by _enforce_media_root below.
        (root / candidate).resolve(),
        root.resolve(),
        OUTPUT_ROOT_ENV,
        "output",
    )


def reject_model_overrides(
    *,
    model_size: str | None = None,
    model_id: str | None = None,
    model_path: str | None = None,
) -> None:
    """Reject per-request model selection; the service serves one configured model.

    Phase 2 keeps a single provider per capability. Honouring request-level
    overrides would either reload models per call or silently ignore the
    caller, so the API returns a 400 instead of pretending.
    """
    if model_size is not None or model_id is not None or model_path is not None:
        raise InputValidationError(
            "Per-request model selection is not supported; "
            "configure VLM_SERVICE_MODEL_SIZE, VLM_SERVICE_MODEL_ID or "
            "VLM_SERVICE_MODEL_PATH instead."
        )
