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
import os
import socket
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


def _ip_is_internal(ip: ipaddress._BaseAddress) -> bool:
    """Return True if an IP address is private/loopback/link-local/reserved."""
    return (
        getattr(ip, "is_loopback", False)
        or getattr(ip, "is_private", False)
        or getattr(ip, "is_link_local", False)
        or getattr(ip, "is_reserved", False)
        or getattr(ip, "is_multicast", False)
    )


def _is_internal_host(host: str) -> bool:
    """Return True if ``host`` resolves to a private/loopback/link-local address.

    A bare literal-IP check is not enough: hostnames can resolve to internal
    addresses (DNS rebinding, ``*.nip.io`` styles), and non-canonical IP forms
    (integer-encoded ``2130706433`` == 127.0.0.1) are not valid literal IPs.
    Every resolved address is checked so a single internal address rejects the
    host.
    """
    # Canonical literal IP.
    try:
        return _ip_is_internal(ipaddress.ip_address(host))
    except ValueError:
        pass
    # Integer-encoded IPv4 (for example "2130706433" == 127.0.0.1).
    if host.isdigit():
        num = int(host)
        if 0 <= num <= 0xFFFFFFFF:
            try:
                return _ip_is_internal(ipaddress.ip_address(num))
            except ValueError:
                pass
    # Hostname: resolve via DNS and reject if any address is internal.
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        # Unresolvable hostname cannot be an internal fetch target.
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if _ip_is_internal(ip):
            return True
    return False


def _enforce_media_root(path: Path | str, root: Path, root_name: str, label: str) -> Path:
    """Return ``path`` only if it is contained within ``root`` after resolution.

    Uses ``os.path.realpath`` for normalization and a ``startswith`` prefix
    check for containment. This is the pattern CodeQL recognises as a valid
    path-injection sanitizer (Path.resolve/relative_to are not recognised).
    """
    normalized = os.path.realpath(str(path))
    root_str = os.path.realpath(str(root))
    if normalized != root_str and not normalized.startswith(root_str + os.sep):
        raise InputValidationError(f"{label} escapes {root_name}: {normalized}")
    return Path(normalized)


def _local_media_path(reference: str, config: ServiceConfig) -> Path:
    """Resolve a local reference and require it to stay inside the media root."""
    parts = urlsplit(reference)
    scheme = parts.scheme.lower()
    if scheme and scheme != "file":
        raise InputValidationError(
            f"Unsupported image scheme {scheme!r}; use a local path or an http(s) URL."
        )
    raw = unquote(parts.path) if scheme == "file" else reference
    # Expand ~ on the string before normalization (os.path.expanduser is not a
    # filesystem access, unlike Path.expanduser).
    raw = os.path.expanduser(raw)
    root = config.media_root
    if root is None:
        raise InputValidationError(f"Local image paths require {MEDIA_ROOT_ENV} to be configured.")
    # Relative references are joined to the media root before normalization,
    # so ``diagram.png`` resolves under ``media_root`` rather than the CWD.
    if not os.path.isabs(raw):
        raw = os.path.join(str(root), raw)
    return _enforce_media_root(raw, root, MEDIA_ROOT_ENV, "image")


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
            assert config.media_root is not None  # guaranteed by _local_media_path
            root = config.media_root
            entries.extend(
                sorted(
                    str(_enforce_media_root(candidate, root, MEDIA_ROOT_ENV, "expanded file"))
                    for candidate in path.glob(pattern)
                    if candidate.is_file() and candidate.suffix.lower() in allowed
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
    # Inline the media-root validation so CodeQL's normalize+startswith
    # barrier guard applies directly to the path.exists()/is_file() sinks.
    parts = urlsplit(value)
    raw = unquote(parts.path) if parts.scheme.lower() == "file" else value
    raw = os.path.expanduser(raw)
    root = config.media_root
    if root is None:
        raise InputValidationError(f"Local image paths require {MEDIA_ROOT_ENV} to be configured.")
    if not os.path.isabs(raw):
        raw = os.path.join(str(root), raw)
    # Normalize then verify prefix with a simple startswith guard. This is the
    # exact pattern CodeQL's py/path-injection sanitizer recognises.
    fullpath = os.path.realpath(raw)
    base_path = os.path.realpath(str(root)) + os.sep
    if not fullpath.startswith(base_path):
        raise InputValidationError(f"document escapes {MEDIA_ROOT_ENV}: {fullpath}")
    # Reject the root itself (a directory) with the expected "not a file" error.
    if fullpath.rstrip(os.sep) == base_path.rstrip(os.sep):
        raise InputValidationError(f"Document path is not a file: {fullpath}")
    if not os.path.exists(fullpath):
        raise InputValidationError(f"Document path does not exist: {fullpath}")
    if not os.path.isfile(fullpath):
        raise InputValidationError(f"Document path is not a file: {fullpath}")
    return Path(fullpath)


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
    return _enforce_media_root(str(root / candidate), root, OUTPUT_ROOT_ENV, "output")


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
