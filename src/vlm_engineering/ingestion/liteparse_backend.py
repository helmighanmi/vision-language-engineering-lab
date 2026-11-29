# Path: src/vlm_engineering/ingestion/liteparse_backend.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""LiteParse document parser with the OCRia-nano CPU OCR backend.

LiteParse is an optional, Rust-backed dependency. Importing this module never
imports it: the native extension, its ONNX runtime and the OCRia-nano weights
are only touched when a parse or model-management call is made. That keeps a
base install (and the package's public API) usable without the ``[ocr]`` extra.

The OCRia-nano-1 weights are licensed separately from LiteParse. They are never
bundled with this package and are never downloaded implicitly; callers must run
:func:`pull_models` (``vlm-lab ocr pull --accept-license``) once.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

from ..exceptions import (
    InputValidationError,
    ModelLoadError,
    OCRError,
    OCRTimeoutError,
    OptionalDependencyError,
)
from .ocr import OCRTextItem, ParsedImage, ParsedPage

OCR_BACKENDS = ("ocria-nano", "tesseract")
OUTPUT_FORMATS = ("markdown", "text", "json")
IMAGE_MODES = ("placeholder", "off", "embed")
DEFAULT_DPI = {"ocria-nano": 250.0, "tesseract": 150.0}

_INSTALL_HINT = (
    'Document OCR needs the [ocr] extra: '
    'pip install "vision-language-engineering-lab[ocr]"'
)
_MODEL_HINT = (
    "OCRia-nano models are not installed. Run: "
    "vlm-lab ocr pull --backend ocria-nano --accept-license"
)
_LICENSE_HINT = (
    "The OCRia-nano-1 weights are licensed separately from this package. "
    "Review the model license and rerun with --accept-license (or "
    "accept_license=True) to download them."
)


def _liteparse():
    """Import the optional LiteParse package or raise an actionable error."""
    try:
        import liteparse  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise OptionalDependencyError(_INSTALL_HINT) from exc
    return liteparse


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    """Convert a LiteParse rect-like object into ``(x1, y1, x2, y2)``."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)) and len(value) == 4:
        try:
            return tuple(float(item) for item in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    names = ("x", "y", "width", "height")
    if all(hasattr(value, name) for name in names):
        x, y, width, height = (float(getattr(value, name)) for name in names)
        return (x, y, x + width, y + height)
    names = ("x1", "y1", "x2", "y2")
    if all(hasattr(value, name) for name in names):
        return tuple(float(getattr(value, name)) for name in names)  # type: ignore[return-value]
    names = ("left", "top", "right", "bottom")
    if all(hasattr(value, name) for name in names):
        return tuple(float(getattr(value, name)) for name in names)  # type: ignore[return-value]
    return None


def _json_safe(value: Any) -> Any:
    """Best-effort conversion of a LiteParse block into JSON-friendly data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    names = (
        "kind",
        "text",
        "level",
        "bold",
        "italic",
        "ordered",
        "marker",
        "lines",
        "lang",
        "header",
        "rows",
        "id",
        "format",
        "bbox",
        "text_item_indices",
    )
    if any(hasattr(value, name) for name in names):
        return {name: _json_safe(getattr(value, name)) for name in names if hasattr(value, name)}
    return str(value)


def _block_to_dict(block: Any) -> dict[str, Any]:
    converted = _json_safe(block)
    return converted if isinstance(converted, dict) else {"kind": "unknown", "text": str(converted)}


def _rewrite_image_refs(markdown: str, replacements: Iterable[tuple[str, str]]) -> str:
    """Point Markdown image references at the materialized relative path."""
    for name, relative in replacements:
        if not name or not relative or name == relative:
            continue
        markdown = markdown.replace(f"]({name})", f"]({relative})")
        markdown = markdown.replace(f'src="{name}"', f'src="{relative}"')
        markdown = re.sub(
            r"\]\(([^)]*/)?" + re.escape(name) + r"\)",
            f"]({relative})",
            markdown,
        )
    return markdown


class LiteParseOCR:
    """OCR and document parsing through LiteParse.

    Args:
        backend:
            ``"ocria-nano"`` (default) or ``"tesseract"``.
        output_format:
            ``"markdown"`` (default), ``"text"`` or ``"json"``.
        dpi:
            Page rendering DPI. Defaults to 250 for OCRia-nano and 150 for
            Tesseract.
        extract_blocks:
            Include classified layout/table blocks in :class:`ParsedPage.blocks`.
        extract_images:
            Materialize embedded images and expose them in
            :attr:`ParsedPage.images`.
        image_output_dir:
            Directory for extracted embedded images. When omitted, images are
            written next to ``page_image_dir`` (``assets/``) during parsing.
        page_image_dir:
            Optional default directory for per-page PNG renders.
        model_dir:
            Override LiteParse's model directory (``LITEPARSE_MODEL_DIR``).
        pool_size / parse_timeout:
            Enable LiteParse's worker-process pool and hard per-parse timeout.
    """

    def __init__(
        self,
        *,
        backend: str = "ocria-nano",
        output_format: str = "markdown",
        dpi: float | None = None,
        extract_blocks: bool = False,
        extract_images: bool = False,
        image_mode: str = "placeholder",
        image_output_dir: str | Path | None = None,
        page_image_dir: str | Path | None = None,
        max_pages: int = 1000,
        target_pages: str | None = None,
        pool_size: int = 0,
        parse_timeout: float | None = None,
        num_workers: int | None = None,
        model_dir: str | Path | None = None,
        ocr_language: str | None = None,
        ocr_enabled: bool = True,
        keep_headers_footers: bool = False,
        extract_links: bool = True,
        quiet: bool = True,
        parser_options: dict[str, Any] | None = None,
    ) -> None:
        if backend not in OCR_BACKENDS:
            options = ", ".join(OCR_BACKENDS)
            raise InputValidationError(f"OCR backend must be one of: {options}.")
        if output_format not in OUTPUT_FORMATS:
            options = ", ".join(OUTPUT_FORMATS)
            raise InputValidationError(f"OCR output_format must be one of: {options}.")
        if image_mode not in IMAGE_MODES:
            options = ", ".join(IMAGE_MODES)
            raise InputValidationError(f"OCR image_mode must be one of: {options}.")
        if type(max_pages) is not int or max_pages <= 0:
            raise InputValidationError("OCR max_pages must be a positive integer.")
        if type(pool_size) is not int or pool_size < 0:
            raise InputValidationError("OCR pool_size must be a non-negative integer.")
        if parse_timeout is not None and parse_timeout <= 0:
            raise InputValidationError("OCR parse_timeout must be positive.")

        self.backend = backend
        self.output_format = output_format
        self.dpi = float(dpi if dpi is not None else DEFAULT_DPI[backend])
        self.extract_blocks = extract_blocks
        self.extract_images = extract_images
        self.image_mode = image_mode
        self.image_output_dir = Path(image_output_dir) if image_output_dir is not None else None
        self.page_image_dir = Path(page_image_dir) if page_image_dir is not None else None
        self.max_pages = max_pages
        self.target_pages = target_pages
        self.pool_size = pool_size
        self.parse_timeout = parse_timeout
        self.num_workers = num_workers
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.ocr_language = ocr_language
        self.ocr_enabled = ocr_enabled
        self.keep_headers_footers = keep_headers_footers
        self.extract_links = extract_links
        self.quiet = quiet
        self.parser_options = dict(parser_options or {})
        self._parsers: dict[bool, Any] = {}

    # -- Availability / models --------------------------------------------

    @staticmethod
    def is_available() -> bool:
        """Return True when the optional LiteParse package can be imported."""
        try:
            import liteparse  # noqa: F401  # type: ignore[import-not-found]
        except ImportError:
            return False
        return True

    def models_installed(self) -> bool:
        """Return True when the configured backend's weights are available."""
        if self.backend == "tesseract":
            return True
        try:
            from liteparse import models  # type: ignore[import-not-found]
        except ImportError:
            return False
        try:
            installed = models.list()
        except Exception:
            return False
        return any("ocria" in _installed_name(item).lower() for item in installed)

    def ensure_models(
        self,
        *,
        accept_license: bool = False,
        from_dir: str | Path | None = None,
    ) -> Path | None:
        """Download the OCRia-nano weights after explicit license acceptance."""
        if self.backend != "ocria-nano":
            return None
        if not accept_license:
            raise InputValidationError(_LICENSE_HINT)
        if self.models_installed():
            return None
        return pull_models(
            "ocria-nano",
            accept_license=True,
            from_dir=from_dir,
            quiet=self.quiet,
        )

    # -- Parsing -----------------------------------------------------------

    def _build_parser(self, *, extract_screenshots: bool) -> Any:
        liteparse = _liteparse()
        if self.model_dir is not None:
            os.environ["LITEPARSE_MODEL_DIR"] = str(self.model_dir)
        kwargs: dict[str, Any] = {
            "ocr_enabled": self.ocr_enabled,
            "ocr_backend": self.backend,
            "dpi": self.dpi,
            "output_format": self.output_format,
            "max_pages": self.max_pages,
            "extract_screenshots": extract_screenshots,
            "extract_blocks": self.extract_blocks,
            "extract_images": self.extract_images,
            "image_mode": self.image_mode,
            "keep_headers_footers": self.keep_headers_footers,
            "extract_links": self.extract_links,
            "quiet": self.quiet,
        }
        if self.target_pages is not None:
            kwargs["target_pages"] = self.target_pages
        if self.image_output_dir is not None:
            kwargs["image_output_dir"] = str(self.image_output_dir)
        if self.ocr_language is not None:
            kwargs["ocr_language"] = self.ocr_language
        if self.num_workers is not None:
            kwargs["num_workers"] = self.num_workers
        if self.pool_size:
            kwargs["pool_size"] = self.pool_size
        if self.parse_timeout is not None:
            kwargs["parse_timeout"] = self.parse_timeout
        kwargs.update(self.parser_options)
        try:
            return liteparse.LiteParse(**kwargs)
        except TypeError as exc:
            raise OptionalDependencyError(
                "The installed liteparse version does not support the required "
                f"options ({exc}). Upgrade with: pip install -U 'liteparse>=2.21,<3'"
            ) from exc

    def _get_parser(self, *, extract_screenshots: bool) -> Any:
        parser = self._parsers.get(extract_screenshots)
        if parser is None:
            parser = self._build_parser(extract_screenshots=extract_screenshots)
            self._parsers[extract_screenshots] = parser
        return parser

    def recognize(self, image_path: str | Path) -> str:
        """Return the Markdown (or text) for one image."""
        pages = self.parse_document(image_path)
        if not pages:
            return ""
        return pages[0].markdown or pages[0].text

    def parse_document(
        self,
        path: str | Path,
        *,
        page_image_dir: str | Path | None = None,
    ) -> list[ParsedPage]:
        """Parse a PDF, image or Office document into :class:`ParsedPage` objects."""
        source = Path(path)
        if not source.exists():
            raise InputValidationError(f"Document does not exist: {source}")

        render_dir = Path(page_image_dir) if page_image_dir is not None else self.page_image_dir
        parser = self._get_parser(extract_screenshots=render_dir is not None)
        try:
            result = parser.parse(str(source))
        except Exception as exc:
            if type(exc).__name__ == "ParseTimeoutError":
                raise OCRTimeoutError(f"Document parse timed out for {source}: {exc}") from exc
            raise OCRError(f"Document parse failed for {source}: {exc}") from exc

        screenshots = {
            int(getattr(item, "page_num", 0)): item
            for item in getattr(result, "screenshots", ()) or ()
        }
        page_image_paths: dict[int, str] = {}
        if render_dir is not None:
            render_dir.mkdir(parents=True, exist_ok=True)
            for page_num, screenshot in screenshots.items():
                data = getattr(screenshot, "image_bytes", None)
                if not data:
                    continue
                target = render_dir / f"page-{page_num:04d}.png"
                target.write_bytes(data)
                page_image_paths[page_num] = str(target.resolve())

        document_dir = render_dir
        assets_dir = self.image_output_dir
        if assets_dir is None and document_dir is not None:
            assets_dir = document_dir / "assets"

        images_by_page: dict[int, list[ParsedImage]] = {}
        ref_replacements: list[tuple[str, str]] = []
        for image in getattr(result, "images", ()) or ():
            resolved = self._materialize_image(image, document_dir=document_dir, assets_dir=assets_dir)
            page = int(getattr(image, "page", 0))
            name = str(getattr(image, "name", ""))
            if resolved is None:
                continue
            if document_dir is not None:
                relative = os.path.relpath(resolved, document_dir).replace(os.sep, "/")
            else:
                relative = Path(resolved).name
            parsed = ParsedImage(
                name=name,
                path=relative,
                page=page,
                bbox=_bbox(getattr(image, "bbox", None)),
                width=_optional_int(getattr(image, "width", None)),
                height=_optional_int(getattr(image, "height", None)),
                image_format=getattr(image, "format", None),
                duplicate_of=getattr(image, "duplicate_of", None),
            )
            images_by_page.setdefault(page, []).append(parsed)
            raw_path = getattr(image, "path", None)
            if name:
                ref_replacements.append((name, relative))
            if raw_path and str(raw_path) != name:
                ref_replacements.append((str(raw_path), relative))

        pages: list[ParsedPage] = []
        for page in getattr(result, "pages", ()) or ():
            page_num = int(getattr(page, "page_num", len(pages) + 1))
            markdown = str(getattr(page, "markdown", "") or getattr(page, "text", "") or "")
            markdown = _rewrite_image_refs(markdown, ref_replacements)
            text_items = tuple(
                OCRTextItem(
                    text=str(getattr(item, "text", "")),
                    bbox=_bbox(item),
                    confidence=getattr(item, "confidence", None),
                )
                for item in (getattr(page, "text_items", ()) or ())
            )
            blocks = tuple(
                _block_to_dict(block) for block in (getattr(page, "blocks", ()) or ())
            )
            pages.append(
                ParsedPage(
                    page=page_num,
                    text=str(getattr(page, "text", "") or ""),
                    markdown=markdown,
                    text_items=text_items,
                    blocks=blocks,
                    images=tuple(images_by_page.get(page_num, ())),
                    image_path=page_image_paths.get(page_num, ""),
                    width=float(getattr(page, "width", 0.0) or 0.0),
                    height=float(getattr(page, "height", 0.0) or 0.0),
                    metadata={
                        "page_label": getattr(page, "page_label", None),
                        "ocr_backend": self.backend,
                        "dpi": self.dpi,
                    },
                )
            )
        return pages

    def _materialize_image(
        self,
        image: Any,
        *,
        document_dir: Path | None,
        assets_dir: Path | None,
    ) -> Path | None:
        """Return the on-disk path for an extracted image, writing bytes if needed."""
        raw_path = getattr(image, "path", None)
        candidates: list[Path] = []
        if raw_path:
            candidate = Path(str(raw_path))
            candidates.append(candidate)
            if not candidate.is_absolute():
                if assets_dir is not None:
                    candidates.append(assets_dir / candidate)
                if document_dir is not None:
                    candidates.append(document_dir / candidate)
        for candidate in candidates:
            try:
                if candidate.exists() and candidate.is_file():
                    return candidate.resolve()
            except OSError:
                continue

        data = getattr(image, "bytes", None)
        if not data:
            return None
        name = Path(str(getattr(image, "name", "") or "image.bin")).name
        target_dir = assets_dir or document_dir
        if target_dir is None:
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / name
        target.write_bytes(data)
        return target.resolve()

    # -- Lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close cached LiteParse parsers, including worker pools."""
        for parser in self._parsers.values():
            close = getattr(parser, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._parsers.clear()

    def __enter__(self) -> "LiteParseOCR":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _installed_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("name") or item.get("model") or "")
    return str(getattr(item, "name", "") or getattr(item, "model", "") or "")


def pull_models(
    backend: str = "ocria-nano",
    *,
    accept_license: bool = False,
    from_dir: str | Path | None = None,
    quiet: bool = True,
) -> Path | None:
    """Download a model package after explicit license acceptance."""
    if backend not in OCR_BACKENDS:
        options = ", ".join(OCR_BACKENDS)
        raise InputValidationError(f"OCR backend must be one of: {options}.")
    if backend == "tesseract":
        return None
    if not accept_license:
        raise InputValidationError(_LICENSE_HINT)
    try:
        from liteparse import models  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise OptionalDependencyError(_INSTALL_HINT) from exc
    try:
        installed = models.pull(
            "ocria-nano",
            from_dir=str(from_dir) if from_dir is not None else None,
            quiet=quiet,
        )
    except Exception as exc:
        raise ModelLoadError(f"Could not download OCRia-nano models: {exc}") from exc
    return Path(installed) if installed else None


def list_models() -> list[str]:
    """Return the names of installed LiteParse model packages."""
    try:
        from liteparse import models  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise OptionalDependencyError(_INSTALL_HINT) from exc
    try:
        return [_installed_name(item) for item in models.list()]
    except Exception as exc:
        raise OCRError(f"Could not list OCR models: {exc}") from exc


def remove_models(backend: str = "ocria-nano") -> str | None:
    """Remove an installed LiteParse model package."""
    if backend not in OCR_BACKENDS:
        options = ", ".join(OCR_BACKENDS)
        raise InputValidationError(f"OCR backend must be one of: {options}.")
    if backend == "tesseract":
        return None
    try:
        from liteparse import models  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise OptionalDependencyError(_INSTALL_HINT) from exc
    try:
        return models.rm("ocria-nano")
    except Exception as exc:
        raise OCRError(f"Could not remove OCRia-nano models: {exc}") from exc


__all__ = [
    "DEFAULT_DPI",
    "IMAGE_MODES",
    "LiteParseOCR",
    "OCR_BACKENDS",
    "OUTPUT_FORMATS",
    "list_models",
    "pull_models",
    "remove_models",
]
