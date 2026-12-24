# Path: tests/unit/test_cli_ocr.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""CLI parser tests for the OCRia-nano-only OCR options."""

from __future__ import annotations

import pytest

from vlm_engineering import cli


def test_parse_defaults_to_ocria_nano_and_accepts_it() -> None:
    args = cli.build_parser().parse_args(["parse", "page.pdf"])
    assert args.ocr_backend == "ocria-nano"
    args = cli.build_parser().parse_args(["parse", "page.pdf", "--ocr-backend", "ocria-nano"])
    assert args.ocr_backend == "ocria-nano"


@pytest.mark.parametrize(
    "argv",
    [
        ["parse", "page.pdf", "--ocr-backend", "tesseract"],
        ["ingest", "page.pdf", "--ocr-backend", "tesseract"],
        ["ocr", "status", "--backend", "tesseract"],
        ["ocr", "pull", "--backend", "tesseract", "--accept-license"],
        ["ocr", "rm", "--backend", "tesseract"],
    ],
)
def test_cli_rejects_removed_tesseract_backend(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


def test_ingest_ocr_backend_choices() -> None:
    args = cli.build_parser().parse_args(["ingest", "page.png"])
    assert args.ocr_backend == "none"
    args = cli.build_parser().parse_args(["ingest", "page.pdf", "--ocr-backend", "ocria-nano"])
    assert args.ocr_backend == "ocria-nano"
