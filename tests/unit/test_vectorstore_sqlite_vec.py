"""Tests for SqliteVecVectorStore using the stdlib sqlite3 backend.

The optional ``sqlite-vec`` extension is not installed in this environment, so
a fake ``sqlite_vec`` module is injected through ``sys.modules`` to satisfy the
adapter's import check; the store itself runs on stdlib ``sqlite3``. This
covers the HIGH/MEDIUM findings: the load() deadlock (commit 2) and VisualChunk
payload round-trips via the ``__type__`` tag (commit 7).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

from vlm_engineering.documents.schemas import VisualChunk
from vlm_engineering.vectorstore.sqlite_vec import SqliteVecVectorStore


def _install_fake_sqlite_vec() -> None:
    sys.modules["sqlite_vec"] = types.ModuleType("sqlite_vec")


def _store(tmp_path: Path) -> SqliteVecVectorStore:
    _install_fake_sqlite_vec()
    return SqliteVecVectorStore(tmp_path / "store.db")


def test_load_does_not_deadlock(tmp_path: Path) -> None:
    import threading

    store = _store(tmp_path)
    store.add(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        ["a", "b"],
        ids=["id-0", "id-1"],
    )
    # load() closes and recreates the connection under the lock, then calls
    # _init_schema(), which acquires the same lock. With a plain Lock this
    # deadlocked forever.
    deadlocked = {"value": True}

    def do_load() -> None:
        store.load(str(tmp_path / "store.db"))
        deadlocked["value"] = False

    t = threading.Thread(target=do_load)
    t.start()
    t.join(10)
    assert not t.is_alive(), "load() deadlocked"
    assert not deadlocked["value"]
    assert store.count() == 2


def test_add_preserves_dict_item_payload(tmp_path: Path) -> None:
    store = _store(tmp_path)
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


def test_add_preserves_visualchunk_payload(tmp_path: Path) -> None:
    store = _store(tmp_path)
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


def test_search_empty_store_returns_empty(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=5) == []
