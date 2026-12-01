"""Tests for the OpenAI-compatible providers using a fake HTTP client.

The provider talks to a remote server, so ``httpx.Client`` is replaced with a
stand-in that records every POST body and returns a canned JSON response. This
covers the MEDIUM findings: ``prompt`` is forwarded, ``encode`` sends one
batched request instead of one per input, and malformed response shapes are
mapped to domain errors instead of leaking ``KeyError``/``AttributeError`` as
500s.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from vlm_engineering.exceptions import InputValidationError
from vlm_engineering.providers.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleVLMProvider,
)


class _FakeResponse:
    def __init__(self, data: Any) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._data


class _FakeClient:
    def __init__(self, response: Any, captured: list[Any]) -> None:
        self.response = response
        self.captured = captured

    def post(self, path: str, json: Any = None) -> _FakeResponse:
        self.captured.append(json)
        return _FakeResponse(self.response)


def _make_provider(response: Any) -> tuple[Any, list[Any]]:
    captured: list[Any] = []

    def factory(**kwargs: Any) -> _FakeClient:
        return _FakeClient(response, captured)

    with patch.object(httpx, "Client", factory):
        provider = OpenAICompatibleVLMProvider("http://example.com/v1", "test-model")
    return provider, captured


def test_generate_forwards_prompt_and_images() -> None:
    provider, captured = _make_provider(
        {"choices": [{"message": {"content": "the answer"}}]}
    )
    text = provider.generate(
        ["https://example.com/img.png"], "Describe this.", max_new_tokens=64
    )
    assert text == "the answer"
    assert len(captured) == 1
    payload = captured[0]
    assert payload["model"] == "test-model"
    assert payload["max_tokens"] == 64
    assert payload["messages"][0]["content"][1]["text"] == "Describe this."
    assert payload["messages"][0]["content"][0]["image_url"]["url"] == (
        "https://example.com/img.png"
    )


def test_generate_rejects_local_image() -> None:
    provider, _ = _make_provider(
        {"choices": [{"message": {"content": "the answer"}}]}
    )
    with pytest.raises(InputValidationError, match="local paths"):
        provider.generate(["/tmp/local.png"], "Describe this.")


def test_generate_rejects_malformed_response() -> None:
    provider, _ = _make_provider({"choices": []})
    with pytest.raises(InputValidationError, match="response shape"):
        provider.generate(["https://example.com/img.png"], "q")


def test_generate_rejects_null_content() -> None:
    provider, _ = _make_provider({"choices": [{"message": {"content": None}}]})
    with pytest.raises(InputValidationError, match="empty response"):
        provider.generate(["https://example.com/img.png"], "q")


def test_generate_text_forwards_prompt() -> None:
    provider, captured = _make_provider(
        {"choices": [{"message": {"content": "ok"}}]}
    )
    assert provider.generate_text("hello", system_prompt="system") == "ok"
    payload = captured[0]
    assert payload["messages"][0]["content"] == "system"
    assert payload["messages"][1]["content"] == "hello"


def test_encode_batches_inputs_and_forwards_prompt() -> None:
    captured: list[Any] = []

    def factory(**kwargs: Any) -> _FakeClient:
        return _FakeClient(
            {"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]},
            captured,
        )

    with patch.object(httpx, "Client", factory):
        provider = OpenAICompatibleEmbeddingProvider(
            "http://example.com/v1", "embed-model"
        )
        vectors = provider.encode(
            [{"text": "one"}, {"text": "two"}], prompt="embed-this"
        )

    assert len(captured) == 1, "encode must send one batched request"
    payload = captured[0]
    assert payload["model"] == "embed-model"
    assert payload["prompt"] == "embed-this"
    assert payload["input"] == ["one", "two"]
    assert vectors.shape == (2, 2)


def test_encode_rejects_malformed_response() -> None:
    captured: list[Any] = []

    def factory(**kwargs: Any) -> _FakeClient:
        return _FakeClient({"data": []}, captured)

    with patch.object(httpx, "Client", factory):
        provider = OpenAICompatibleEmbeddingProvider(
            "http://example.com/v1", "embed-model"
        )
        with pytest.raises(InputValidationError, match="wrong number of embeddings"):
            provider.encode([{"text": "one"}])


def test_embed_text_delegates_to_encode() -> None:
    captured: list[Any] = []

    def factory(**kwargs: Any) -> _FakeClient:
        return _FakeClient({"data": [{"embedding": [0.5, 0.5]}]}, captured)

    with patch.object(httpx, "Client", factory):
        provider = OpenAICompatibleEmbeddingProvider(
            "http://example.com/v1", "embed-model"
        )
        vector = provider.embed_text("hello")

    assert captured[0]["input"] == ["hello"]
    assert captured[0].get("prompt") is None
    assert np.allclose(vector, [0.5, 0.5])
