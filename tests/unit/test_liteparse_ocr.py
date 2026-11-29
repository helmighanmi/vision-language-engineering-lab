# Path: tests/unit/test_liteparse_ocr.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Unit tests for the LiteParse OCR adapter using a fake liteparse module."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from vlm_engineering.exceptions import (
    InputValidationError,
    ModelLoadError,
    OCRError,
    OCRTimeoutError,
    OptionalDependencyError,
)
from vlm_engineering.ingestion.liteparse_backend import (
    DEFAULT_DPI,
    LiteParseOCR,
    _bbox,
    _json_safe,
    _optional_int,
    _rewrite_image_refs,
    list_models,
    pull_models,
    remove_models,
)
from vlm_engineering.ingestion.ocr import ParsedImage, ParsedPage

# -- Fake liteparse module ---------------------------------------------------

@dataclass
class FakeRect:
    x: float
    y: float
    width: float
    height: float


@dataclass
class FakeTextItem:
    text: str
    x: float = 0.0
    y: float = 0.0
    width: float = 10.0
    height: float = 5.0
    confidence: float = 0.95


@dataclass
class FakeBlock:
    kind: str
    text: str
    level: int = 1


@dataclass
class FakePage:
    page_num: int
    text: str = "hello"
    markdown: str = "# hello"
    width: float = 612.0
    height: float = 792.0
    text_items: tuple = ()
    blocks: tuple = ()
    page_label: str | None = None


@dataclass
class FakeScreenshot:
    page_num: int
    image_bytes: bytes = b"fake-png"


@dataclass
class FakeImage:
    name: str
    path: str
    page: int
    bbox: Any = None
    width: int = 100
    height: int = 50
    format: str = "png"
    duplicate_of: str | None = None
    bytes: bytes | None = None


@dataclass
class FakeParseResult:
    pages: list = None  # type: ignore[assignment]
    text: str = ""
    total_pages: int = 0
    images: list = None  # type: ignore[assignment]
    screenshots: list = None  # type: ignore[assignment]
    page_errors: list = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.pages = self.pages or []
        self.images = self.images or []
        self.screenshots = self.screenshots or []
        self.page_errors = self.page_errors or []


class FakeLiteParse:
    """Fake LiteParse parser."""

    result: FakeParseResult | None = None
    raise_error: Exception | None = None
    close_called = False
    last_kwargs: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        FakeLiteParse.last_kwargs = kwargs
        self._kwargs = kwargs

    def parse(self, path: str) -> FakeParseResult:
        if FakeLiteParse.raise_error is not None:
            raise FakeLiteParse.raise_error
        if FakeLiteParse.result is not None:
            return FakeLiteParse.result
        return FakeParseResult(
            pages=[FakePage(page_num=1)],
            text="hello",
            total_pages=1,
        )

    def close(self) -> None:
        FakeLiteParse.close_called = True


class FakeModels:
    installed: list[Any] = []
    pull_path: str | None = "/models/ocria-nano"
    pull_error: Exception | None = None
    list_error: Exception | None = None
    rm_error: Exception | None = None

    @classmethod
    def list(cls) -> list[Any]:
        if cls.list_error is not None:
            raise cls.list_error
        return cls.installed

    @classmethod
    def pull(cls, spec: str, from_dir: str | None = None, quiet: bool = True) -> str | None:
        if cls.pull_error is not None:
            raise cls.pull_error
        return cls.pull_path

    @classmethod
    def rm(cls, name: str) -> str | None:
        if cls.rm_error is not None:
            raise cls.rm_error
        return f"removed {name}"


@pytest.fixture(autouse=True)
def fake_liteparse(monkeypatch: pytest.MonkeyPatch):
    """Install a fake liteparse module for every test in this file."""
    module = types.ModuleType("liteparse")
    module.__dict__["LiteParse"] = FakeLiteParse
    module.__dict__["models"] = FakeModels
    monkeypatch.setitem(sys.modules, "liteparse", module)
    # Reset state
    FakeLiteParse.result = None
    FakeLiteParse.raise_error = None
    FakeLiteParse.close_called = False
    FakeLiteParse.last_kwargs = {}
    FakeModels.installed = []
    FakeModels.pull_path = "/models/ocria-nano"
    FakeModels.pull_error = None
    FakeModels.list_error = None
    FakeModels.rm_error = None
    yield module


def _touch(tmp_path: Path, name: str = "doc.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(b"%PDF fake")
    return path


# -- Helper tests ------------------------------------------------------------

def test_bbox_variants() -> None:
    assert _bbox((1, 2, 3, 4)) == (1.0, 2.0, 3.0, 4.0)
    assert _bbox([1, 2, 3, 4]) == (1.0, 2.0, 3.0, 4.0)
    assert _bbox((1, "x", 3, 4)) is None
    assert _bbox(None) is None
    assert _bbox(FakeRect(1, 2, 3, 4)) == (1.0, 2.0, 4.0, 6.0)
    assert _bbox("garbage") is None

    @dataclass
    class XYXY:
        x1: int
        y1: int
        x2: int
        y2: int

    assert _bbox(XYXY(1, 2, 3, 4)) == (1.0, 2.0, 3.0, 4.0)

    @dataclass
    class LTRB:
        left: int
        top: int
        right: int
        bottom: int

    assert _bbox(LTRB(1, 2, 3, 4)) == (1.0, 2.0, 3.0, 4.0)


def test_json_safe_variants() -> None:
    assert _json_safe(None) is None
    assert _json_safe(42) == 42
    assert _json_safe("x") == "x"
    assert _json_safe(FakeBlock("text", "hello")) == {"kind": "text", "text": "hello", "level": 1}
    assert _json_safe({"a": [1, 2]}) == {"a": [1, 2]}
    assert _json_safe((1, 2)) == [1, 2]
    assert _json_safe(object()) == "" or isinstance(_json_safe(object()), str)


def test_rewrite_image_refs() -> None:
    md = "![x](image-001.png) and <img src=\"image-001.png\"/> and ![y](/path/image-002.png)"
    result = _rewrite_image_refs(
        md, [("image-001.png", "assets/image-001.png"), ("image-002.png", "assets/image-002.png")]
    )
    assert "assets/image-001.png" in result
    assert "assets/image-002.png" in result
    # No-op replacements are skipped
    assert _rewrite_image_refs("![x](a.png)", [("a.png", "a.png")]) == "![x](a.png)"
    assert _rewrite_image_refs("![x](a.png)", [("", "b.png")]) == "![x](a.png)"


def test_optional_int() -> None:
    assert _optional_int(None) is None
    assert _optional_int(42) == 42
    assert _optional_int("12") == 12
    assert _optional_int("bad") is None


# -- Constructor validation --------------------------------------------------

def test_constructor_defaults() -> None:
    parser = LiteParseOCR()
    assert parser.backend == "ocria-nano"
    assert parser.output_format == "markdown"
    assert parser.dpi == DEFAULT_DPI["ocria-nano"]
    assert parser.extract_images is False
    assert parser.max_pages == 1000
    assert parser.pool_size == 0
    assert parser.parse_timeout is None
    assert parser._parsers == {}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "bad"},
        {"output_format": "bad"},
        {"image_mode": "bad"},
        {"max_pages": 0},
        {"max_pages": -1},
        {"max_pages": True},
        {"pool_size": -1},
        {"pool_size": True},
        {"parse_timeout": 0},
        {"parse_timeout": -1},
    ],
)
def test_constructor_rejects_invalid_options(kwargs: dict[str, Any]) -> None:
    with pytest.raises(InputValidationError):
        LiteParseOCR(**kwargs)


def test_constructor_tesseract_default_dpi() -> None:
    parser = LiteParseOCR(backend="tesseract")
    assert parser.dpi == DEFAULT_DPI["tesseract"]


def test_constructor_custom_dpi() -> None:
    assert LiteParseOCR(dpi=300).dpi == 300.0


# -- Availability / models ---------------------------------------------------

def test_is_available(fake_liteparse) -> None:
    assert LiteParseOCR.is_available() is True


def test_is_available_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "liteparse", None)
    assert LiteParseOCR.is_available() is False


def test_models_installed_tesseract() -> None:
    assert LiteParseOCR(backend="tesseract").models_installed() is True


def test_models_installed_with_models(fake_liteparse) -> None:
    FakeModels.installed = [{"name": "ocria-nano-1"}]
    assert LiteParseOCR().models_installed() is True
    FakeModels.installed = ["other-model"]
    assert LiteParseOCR().models_installed() is False
    FakeModels.installed = [types.SimpleNamespace(name="ocria-nano-1")]
    assert LiteParseOCR().models_installed() is True


def test_models_installed_when_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "liteparse", None)
    assert LiteParseOCR().models_installed() is False


def test_models_installed_when_list_raises(fake_liteparse) -> None:
    FakeModels.list_error = RuntimeError("boom")
    assert LiteParseOCR().models_installed() is False


def test_ensure_models_requires_license(fake_liteparse, tmp_path: Path) -> None:
    parser = LiteParseOCR()
    with pytest.raises(InputValidationError, match="accept_license"):
        parser.ensure_models()
    # Tesseract needs no download.
    assert LiteParseOCR(backend="tesseract").ensure_models() is None


def test_ensure_models_when_already_installed(fake_liteparse) -> None:
    FakeModels.installed = [{"name": "ocria-nano-1"}]
    assert LiteParseOCR().ensure_models(accept_license=True) is None


def test_ensure_models_downloads(fake_liteparse, tmp_path: Path) -> None:
    result = LiteParseOCR().ensure_models(accept_license=True, from_dir=tmp_path)
    assert result == Path("/models/ocria-nano")


# -- Parser building ---------------------------------------------------------

def test_build_parser_kwargs(fake_liteparse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITEPARSE_MODEL_DIR", raising=False)
    parser = LiteParseOCR(
        model_dir=tmp_path,
        target_pages="1-3",
        image_output_dir=tmp_path / "images",
        ocr_language="eng",
        num_workers=2,
        pool_size=4,
        parse_timeout=30.0,
        parser_options={"custom_option": True},
    )
    parser._build_parser(extract_screenshots=True)
    kwargs = FakeLiteParse.last_kwargs
    assert kwargs["extract_screenshots"] is True
    assert kwargs["target_pages"] == "1-3"
    assert kwargs["image_output_dir"] == str(tmp_path / "images")
    assert kwargs["ocr_language"] == "eng"
    assert kwargs["num_workers"] == 2
    assert kwargs["pool_size"] == 4
    assert kwargs["parse_timeout"] == 30.0
    assert kwargs["custom_option"] is True
    assert __import__("os").environ["LITEPARSE_MODEL_DIR"] == str(tmp_path)


def test_build_parser_type_error(fake_liteparse, monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_init(**kwargs: Any) -> None:
        raise TypeError("unexpected option")

    monkeypatch.setattr(FakeLiteParse, "__init__", bad_init)
    with pytest.raises(OptionalDependencyError, match="liteparse version"):
        LiteParseOCR()._build_parser(extract_screenshots=False)


def test_parser_cached(fake_liteparse) -> None:
    parser = LiteParseOCR()
    p1 = parser._get_parser(extract_screenshots=False)
    p2 = parser._get_parser(extract_screenshots=False)
    p3 = parser._get_parser(extract_screenshots=True)
    assert p1 is p2
    assert p1 is not p3


# -- parse_document ----------------------------------------------------------

def test_parse_document_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputValidationError, match="does not exist"):
        LiteParseOCR().parse_document(tmp_path / "missing.pdf")


def test_parse_document_basic(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    pages = LiteParseOCR().parse_document(doc)
    assert len(pages) == 1
    page = pages[0]
    assert isinstance(page, ParsedPage)
    assert page.page == 1
    assert page.text == "hello"
    assert page.markdown == "# hello"
    assert page.width == 612.0
    assert page.metadata["ocr_backend"] == "ocria-nano"


def test_parse_document_timeout_error(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)

    class ParseTimeoutError(Exception):
        pass

    FakeLiteParse.raise_error = ParseTimeoutError("deadline")
    with pytest.raises(OCRTimeoutError, match="timed out"):
        LiteParseOCR().parse_document(doc)


def test_parse_document_generic_error(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    FakeLiteParse.raise_error = RuntimeError("bad pdf")
    with pytest.raises(OCRError, match="parse failed"):
        LiteParseOCR().parse_document(doc)


def test_parse_document_with_screenshots(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    FakeLiteParse.result = FakeParseResult(
        pages=[FakePage(page_num=1)],
        screenshots=[FakeScreenshot(page_num=1, image_bytes=b"png-data")],
    )
    render_dir = tmp_path / "pages"
    parser = LiteParseOCR()
    pages = parser.parse_document(doc, page_image_dir=render_dir)
    assert pages[0].image_path == str((render_dir / "page-0001.png").resolve())
    assert (render_dir / "page-0001.png").read_bytes() == b"png-data"


def test_parse_document_with_extracted_images(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    image_bytes = b"image-content"
    FakeLiteParse.result = FakeParseResult(
        pages=[FakePage(page_num=1, markdown="![chart](image-001.png)")],
        images=[
            FakeImage(
                name="image-001.png",
                path="image-001.png",
                page=1,
                bytes=image_bytes,
                bbox=FakeRect(10, 20, 100, 50),
            )
        ],
    )
    render_dir = tmp_path / "pages"
    parser = LiteParseOCR(extract_images=True)
    pages = parser.parse_document(doc, page_image_dir=render_dir)
    assert len(pages[0].images) == 1
    img = pages[0].images[0]
    assert isinstance(img, ParsedImage)
    assert img.name == "image-001.png"
    assert img.path == "assets/image-001.png"
    assert img.bbox == (10.0, 20.0, 110.0, 70.0)
    assert "assets/image-001.png" in pages[0].markdown
    assert (render_dir / "assets" / "image-001.png").read_bytes() == image_bytes


def test_parse_document_existing_image_path(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    image_file = assets / "existing.png"
    image_file.write_bytes(b"existing")
    FakeLiteParse.result = FakeParseResult(
        pages=[FakePage(page_num=1)],
        images=[FakeImage(name="existing.png", path="existing.png", page=1)],
    )
    parser = LiteParseOCR(extract_images=True, image_output_dir=assets)
    pages = parser.parse_document(doc)
    assert pages[0].images[0].path == "existing.png"


def test_parse_document_image_without_location(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    FakeLiteParse.result = FakeParseResult(
        pages=[FakePage(page_num=1)],
        images=[FakeImage(name="x.png", path="/absolute/missing.png", page=1)],
    )
    pages = LiteParseOCR().parse_document(doc)
    assert pages[0].images == ()


def test_parse_document_text_items_and_blocks(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    FakeLiteParse.result = FakeParseResult(
        pages=[
            FakePage(
                page_num=1,
                text_items=(FakeTextItem("hello world"),),
                blocks=(FakeBlock("text", "a block"), "raw block"),
                page_label="1",
            )
        ]
    )
    pages = LiteParseOCR().parse_document(doc)
    page = pages[0]
    assert len(page.text_items) == 1
    assert page.text_items[0].text == "hello world"
    assert page.text_items[0].bbox == (0.0, 0.0, 10.0, 5.0)
    assert page.blocks[0]["kind"] == "text"
    assert page.blocks[1]["kind"] == "unknown"
    assert page.metadata["page_label"] == "1"


def test_recognize(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path, "image.png")
    assert LiteParseOCR().recognize(doc) == "# hello"
    FakeLiteParse.result = FakeParseResult(pages=[])
    assert LiteParseOCR().recognize(doc) == ""
    FakeLiteParse.result = FakeParseResult(pages=[FakePage(page_num=1, markdown="", text="plain")])
    assert LiteParseOCR().recognize(doc) == "plain"


# -- Lifecycle ---------------------------------------------------------------

def test_close_calls_parser_close(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    parser = LiteParseOCR()
    parser.parse_document(doc)
    parser.close()
    assert FakeLiteParse.close_called is True
    assert parser._parsers == {}


def test_close_ignores_errors(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    parser = LiteParseOCR()
    p = parser._get_parser(extract_screenshots=False)
    p.close = lambda: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    parser.parse_document(doc)
    parser.close()  # Should not raise


def test_context_manager(fake_liteparse, tmp_path: Path) -> None:
    doc = _touch(tmp_path)
    with LiteParseOCR() as parser:
        parser.parse_document(doc)
    assert FakeLiteParse.close_called is True


# -- Model management functions ----------------------------------------------

def test_pull_models_validation() -> None:
    with pytest.raises(InputValidationError, match="backend"):
        pull_models("bad")
    assert pull_models("tesseract") is None
    with pytest.raises(InputValidationError, match="accept_license"):
        pull_models("ocria-nano")


def test_pull_models_success(fake_liteparse) -> None:
    assert pull_models("ocria-nano", accept_license=True) == Path("/models/ocria-nano")
    assert pull_models("ocria-nano", accept_license=True, from_dir="/local") == Path("/models/ocria-nano")


def test_pull_models_error(fake_liteparse) -> None:
    FakeModels.pull_error = RuntimeError("network down")
    with pytest.raises(ModelLoadError, match="Could not download"):
        pull_models("ocria-nano", accept_license=True)
    FakeModels.pull_error = None
    FakeModels.pull_path = None
    assert pull_models("ocria-nano", accept_license=True) is None


def test_list_models(fake_liteparse) -> None:
    FakeModels.installed = [
        {"name": "ocria-nano-1"},
        {"name": "other"},
        types.SimpleNamespace(model="third"),
    ]
    assert list_models() == ["ocria-nano-1", "other", "third"]
    FakeModels.list_error = RuntimeError("boom")
    with pytest.raises(OCRError, match="Could not list"):
        list_models()


def test_remove_models(fake_liteparse) -> None:
    with pytest.raises(InputValidationError, match="backend"):
        remove_models("bad")
    assert remove_models("tesseract") is None
    assert remove_models("ocria-nano") == "removed ocria-nano"
    FakeModels.rm_error = RuntimeError("boom")
    with pytest.raises(OCRError, match="Could not remove"):
        remove_models("ocria-nano")


def test_installed_name_variants() -> None:
    from vlm_engineering.ingestion.liteparse_backend import _installed_name

    assert _installed_name({"name": "a"}) == "a"
    assert _installed_name({"model": "b"}) == "b"
    assert _installed_name(types.SimpleNamespace(name="c")) == "c"
    assert _installed_name(types.SimpleNamespace(model="d")) == "d"
    assert _installed_name("e") == ""


def test_liteparse_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "liteparse", None)
    from vlm_engineering.ingestion.liteparse_backend import _liteparse

    with pytest.raises(OptionalDependencyError, match="\\[ocr\\]"):
        _liteparse()
