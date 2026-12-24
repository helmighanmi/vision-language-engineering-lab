# Path: Makefile
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

.PHONY: bootstrap install install-all test test-ocr lint typecheck security quality

bootstrap:
	python -m venv .venv
	.venv/bin/python -m pip install --upgrade pip setuptools wheel
	.venv/bin/python -m pip install -e ".[dev,config]"

install:
	python -m pip install -e ".[dev]"

install-all:
	python -m pip install -e ".[all,dev,notebooks]"

test:
	python -m pytest --cov=vlm_engineering --cov-report=term-missing

test-ocr:
	VLM_RUN_REAL_OCR_TESTS=1 python -m pytest -m real_ocr tests/e2e/test_ocr_real_models.py

lint:
	python -m ruff check src tests examples

typecheck:
	python -m mypy src/vlm_engineering

# CVE-2026-137940 affects pillow <= 13.0.0 and is fixed in Pillow 13.1.0,
# which is not yet on PyPI. Remove this ignore once pillow>=13.1.0 is available.
security:
	python -m pip_audit . --ignore-vuln CVE-2026-137940

quality: lint typecheck test
