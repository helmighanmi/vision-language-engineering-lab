"""Tests for QdrantVectorStore using an in-memory fake qdrant-client.

The real ``qdrant-client`` package is not installed in this environment, so a
fake client implementing the subset of the API the adapter touches is injected
through ``sys.modules``. This covers the HIGH findings: lazy collection
creation with a real dimension, dimension mismatch rejection, payload
preservation, duplicate-id detection, working stats, and a working
``_id_to_position`` derived from scroll.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from vlm_engineering.documents.schemas import VisualChunk
from vlm_engineering.vectorstore.qdrant import QdrantVectorStore

# -- fake qdrant-client -----------------------------------------------------

@dataclass
class _Distance:
    name: str

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Distance) and self.name == other.name


COSINE = _Distance("cosine")


@dataclass
class _VectorParams:
    size: int
    distance: Any


@dataclass
class _PointStruct:
    id: Any
    vector: Any
    payload: dict[str, Any]


@dataclass
class _Point:
    id: Any
    payload: dict[str, Any] | None
    score: float = 0.0


@dataclass
class _Vectors:
    size: int
    distance: Any


@dataclass
class _Params:
    vectors: _Vectors | None


@dataclass
class _Config:
    params: _Params


@dataclass
class _CollectionInfo:
    config: _Config
    points_count: int = 0


class _NotFoundError(Exception):
    status_code = 404


class FakeQdrantClient:
    """In-memory stand-in for qdrant_client.QdrantClient."""

    def __init__(self, **kwargs: Any) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.closed = False

    def get_collection(self, collection_name: str) -> _CollectionInfo:
        if collection_name not in self.collections:
            raise _NotFoundError(f"collection {collection_name!r} not found")
        stored = self.collections[collection_name]
        return _CollectionInfo(
            config=_Config(params=_Params(vectors=stored["vectors"])),
            points_count=len(stored["points"]),
        )

    def create_collection(
        self,
        collection_name: str,
        vectors_config: _VectorParams,
    ) -> None:
        if collection_name in self.collections:
            raise _NotFoundError(f"collection {collection_name!r} already exists")
        self.collections[collection_name] = {
            "vectors": vectors_config,
            "points": {},
        }

    def delete_collection(self, collection_name: str) -> None:
        self.collections.pop(collection_name, None)

    def upsert(
        self,
        collection_name: str,
        points: list[_PointStruct],
    ) -> None:
        stored = self.collections[collection_name]["points"]
        for point in points:
            stored[point.id] = {"vector": list(point.vector), "payload": dict(point.payload)}

    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int,
        with_payload: bool,
        query_filter: Any = None,
    ) -> list[_Point]:
        stored = self.collections[collection_name]["points"]
        query = np.array(query_vector, dtype=np.float64)
        scored = []
        for point_id, data in stored.items():
            vector = np.array(data["vector"], dtype=np.float64)
            qn = float(np.linalg.norm(query))
            vn = float(np.linalg.norm(vector))
            similarity = float(np.dot(query, vector) / (qn * vn)) if qn and vn else 0.0
            scored.append((similarity, point_id, data["payload"]))
        scored.sort(key=lambda entry: entry[0], reverse=True)
        results = []
        for _rank, (similarity, point_id, payload) in enumerate(scored[:limit], start=1):
            results.append(
                _Point(id=point_id, payload=dict(payload) if payload else None, score=similarity)
            )
        return results

    def scroll(
        self,
        collection_name: str,
        limit: int,
        with_payload: bool,
        with_vectors: bool,
    ) -> tuple[list[_Point], None]:
        stored = self.collections[collection_name]["points"]
        points = [
            _Point(id=point_id, payload=dict(data["payload"]))
            for point_id, data in list(stored.items())[:limit]
        ]
        return points, None

    def delete(
        self,
        collection_name: str,
        points_selector: Any,
    ) -> None:
        stored = self.collections[collection_name]["points"]
        for point_id in getattr(points_selector, "ids", []):
            stored.pop(point_id, None)

    def close(self) -> None:
        self.closed = True


def _install_fake_qdrant() -> FakeQdrantClient:
    """Install a fake qdrant-client package into sys.modules."""
    client = FakeQdrantClient()

    models = types.ModuleType("qdrant_client.http.models")
    models_any: Any = models
    models_any.Distance = type("Distance", (), {"COSINE": COSINE})()
    # Make `.name` work on the enum-like value and comparisons simple.
    models_any.COSINE = COSINE
    models_any.PointStruct = _PointStruct
    models_any.VectorParams = _VectorParams

    package = types.ModuleType("qdrant_client")
    http_module = types.ModuleType("qdrant_client.http")
    package_any: Any = package
    http_any: Any = http_module
    package_any.QdrantClient = lambda **kwargs: client
    package_any.http = http_module
    http_any.models = models

    sys.modules["qdrant_client"] = package
    sys.modules["qdrant_client.http"] = http_module
    sys.modules["qdrant_client.http.models"] = models
    return client


# -- tests -----------------------------------------------------------------


def _store(client: FakeQdrantClient) -> QdrantVectorStore:
    return QdrantVectorStore(collection="test")


def test_add_creates_collection_with_real_dimension(client: FakeQdrantClient) -> None:
    store = _store(client)
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.add(embeddings, ["a", "b"], ids=["id-1", "id-2"])
    # The collection must have been created with the real dimension (2), not 0.
    info = client.get_collection("test")
    vectors = info.config.params.vectors
    assert vectors is not None
    assert vectors.size == 2
    assert store._embedding_dimension == 2


def test_add_rejects_dimension_mismatch(client: FakeQdrantClient) -> None:
    store = _store(client)
    store.add(np.array([[1.0, 0.0]], dtype=np.float32), ["a"], ids=["id-1"])
    with pytest.raises(ValueError) as exc_info:  # InputValidationError or ValueError
        store.add(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), ["b"], ids=["id-2"])
    assert "dimension" in str(exc_info.value).lower()


def test_add_preserves_item_payload(client: FakeQdrantClient) -> None:
    store = _store(client)
    store.add(
        np.array([[1.0, 0.0]], dtype=np.float32),
        [{"chunk_id": "c1", "text": "evidence", "page": 3}],
        ids=["id-1"],
    )
    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=5)
    assert len(results) == 1
    item = results[0].item
    assert item["chunk_id"] == "c1"
    assert item["page"] == 3


def test_add_preserves_visualchunk_payload(client: FakeQdrantClient) -> None:
    store = _store(client)
    chunk = VisualChunk(
        "c1", "doc1", "f1.pdf", 1, "diagram", "Title", "text", "",
        metadata={"department": "eng"},
    )
    store.add(np.array([[1.0, 0.0]], dtype=np.float32), [chunk], ids=["id-1"])
    results = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=5)
    assert len(results) == 1
    item = results[0].item
    assert isinstance(item, VisualChunk)
    assert item.chunk_id == "c1"
    assert item.page == 1
    assert item.metadata == {"department": "eng"}


def test_add_rejects_duplicate_id(client: FakeQdrantClient) -> None:
    store = _store(client)
    store.add(np.array([[1.0, 0.0]], dtype=np.float32), ["a"], ids=["id-1"])
    with pytest.raises(ValueError):
        store.add(np.array([[0.0, 1.0]], dtype=np.float32), ["b"], ids=["id-1"])


def test_id_to_position_derived_from_scroll(client: FakeQdrantClient) -> None:
    store = _store(client)
    store.add(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
        ids=["id-1", "id-2"],
    )
    # Logical ids are stored as payload ``chunk_id``; the position map keys on
    # them so duplicate detection works.
    assert store._id_to_position() == {"id-1": 0, "id-2": 1}


def test_get_stats_reports_dimension_and_distance(client: FakeQdrantClient) -> None:
    store = _store(client)
    store.add(np.array([[1.0, 0.0]], dtype=np.float32), ["a"], ids=["id-1"])
    stats = store.get_stats()
    assert stats["vector_size"] == 2
    assert stats["embedding_dimension"] == 2
    assert stats["distance_metric"] == "cosine"
    assert stats["points_count"] == 1


def test_clear_resets_dimension(client: FakeQdrantClient) -> None:
    store = _store(client)
    store.add(np.array([[1.0, 0.0]], dtype=np.float32), ["a"], ids=["id-1"])
    assert store._embedding_dimension == 2
    store.clear()
    assert store._embedding_dimension is None
    # Next add recreates the collection with a real dimension again.
    store.add(np.array([[1.0, 0.0]], dtype=np.float32), ["b"], ids=["id-2"])
    assert store._embedding_dimension == 2
    assert store.get_stats()["points_count"] == 1


def test_upsert_requires_embeddings_and_items(client: FakeQdrantClient) -> None:
    store = _store(client)
    with pytest.raises(ValueError):
        store.upsert(["id-1"], embeddings=np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        store.upsert(["id-1"], items=["a"])


@pytest.fixture
def client() -> FakeQdrantClient:
    return _install_fake_qdrant()
