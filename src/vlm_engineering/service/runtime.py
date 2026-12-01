# Path: src/vlm_engineering/service/runtime.py
# Author: GHANMI Helmi
# Current Role: AI Engineer
# Past Role: Researcher in Applied Mathematics
# Research Profile: https://www.researchgate.net/profile/Ghanmi-Helmi

"""Lazy runtime wiring for the HTTP service.

Constructing :class:`ServiceRuntime` never imports torch, transformers, FastAPI
or a vector-store adapter. Providers and stores are built on first use so that
``import vlm_engineering.service`` and ``create_app()`` stay cheap, and so a
base installation without model extras can still serve ``/health``.

Provider instances are cached behind a lock because Phase 2 handlers are plain
``def`` functions executed on Starlette's threadpool.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exceptions import InputValidationError, OptionalDependencyError
from .concurrency import ConcurrencyLimiter
from .config import ServiceConfig
from .policy import resolve_output_path

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..runtime_config import RuntimeConfig
    from ..vectorstore.protocol import VectorStore

_SERVICE_CONFIG_HINT = (
    'Runtime YAML profiles need the [config] extra: '
    'pip install "vision-language-engineering-lab[service,config]"'
)
_STORES_HINT = (
    'Persistent vector stores need the [stores] extra: '
    'pip install "vision-language-engineering-lab[service,stores]"'
)


def build_store(
    kind: str,
    *,
    path: str | Path | None = None,
    load_path: str | Path | None = None,
    **options: Any,
) -> "VectorStore":
    """Instantiate a vector store by name without importing adapters eagerly.

    When ``load_path`` is provided for a memory store, the store is restored
    from a previously persisted snapshot before being returned.
    """
    if kind == "memory":
        from ..vectorstore.memory import MemoryVectorStore

        store = MemoryVectorStore()
        if load_path is not None:
            store.load(load_path)
        return store
    if kind == "sqlite-vec":
        if path is None:
            raise InputValidationError("sqlite-vec stores require a path.")
        try:
            from ..vectorstore.sqlite_vec import SqliteVecVectorStore
        except OptionalDependencyError as exc:
            raise OptionalDependencyError(_STORES_HINT) from exc
        return SqliteVecVectorStore(path, **options)
    if kind == "qdrant":
        try:
            from ..vectorstore.qdrant import QdrantVectorStore
        except OptionalDependencyError as exc:
            raise OptionalDependencyError(_STORES_HINT) from exc
        return QdrantVectorStore(**options)
    raise InputValidationError(
        f"Unknown vector store {kind!r}; expected memory, sqlite-vec, or qdrant."
    )


class ServiceRuntime:
    """Own and lazily construct the service's model providers and stores.

    Args:
        config:
            Validated :class:`ServiceConfig`.
        generator:
            Optional pre-built VLM provider (tests, offline deployments).
        embedder:
            Optional pre-built embedding provider.
        reranker:
            Optional pre-built reranking provider.
        stores:
            Optional pre-built stores keyed by name; these bypass construction
            and are returned as-is.
        runtime_profile:
            Optional pre-loaded :class:`RuntimeConfig` YAML profile.
    """

    def __init__(
        self,
        config: ServiceConfig,
        *,
        generator: Any | None = None,
        embedder: Any | None = None,
        reranker: Any | None = None,
        stores: Mapping[str, Any] | None = None,
        runtime_profile: "RuntimeConfig | None" = None,
    ) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._generator = generator
        self._embedder = embedder
        self._reranker = reranker
        self._ocr: Any | None = None
        self._provided_stores = dict(stores or {})
        self._built_stores: dict[tuple[str, str | None, str | None], Any] = {}
        self._runtime_profile = runtime_profile
        self.limiter = ConcurrencyLimiter(config.max_concurrency)

    # -- Providers ---------------------------------------------------------

    @property
    def generator(self) -> Any:
        """Return the VLM provider, building it on first access."""
        return self._get_or_build("_generator", self._build_generator)

    @property
    def embedder(self) -> Any:
        """Return the embedding provider, building it on first access."""
        return self._get_or_build("_embedder", self._build_embedder)

    @property
    def reranker(self) -> Any:
        """Return the reranking provider, building it on first access."""
        return self._get_or_build("_reranker", self._build_reranker)

    @property
    def ocr(self) -> Any:
        """Return the configured OCR/document parser, building it on first use."""
        return self._get_or_build("_ocr", self._build_ocr)

    def _get_or_build(self, attribute: str, builder: Any) -> Any:
        with self._lock:
            value = getattr(self, attribute)
            if value is None:
                value = builder()
                setattr(self, attribute, value)
            return value

    def _build_generator(self) -> Any:
        config = self.config
        if config.vlm_provider == "openai-compatible":
            # Config validation guarantees these are set.
            from ..providers.openai_compatible import OpenAICompatibleVLMProvider

            return OpenAICompatibleVLMProvider(
                base_url=str(config.vlm_base_url),
                model=str(config.vlm_model),
                api_key=config.vlm_api_key,
                timeout=config.request_timeout,
            )
        from ..providers.qwen import QwenVLMProvider

        if config.model_path is not None:
            return QwenVLMProvider(model_source=config.model_path, local_files_only=True)
        if config.model_id is not None:
            return QwenVLMProvider(model_source=config.model_id)
        if config.model_size is not None:
            return QwenVLMProvider(model_size=config.model_size)
        return QwenVLMProvider()

    def _build_embedder(self) -> Any:
        config = self.config
        if config.vlm_provider == "openai-compatible":
            from ..providers.openai_compatible import OpenAICompatibleEmbeddingProvider

            # Use dedicated embedding remote settings when configured, falling
            # back to the shared generation settings.
            base_url = config.embedding_base_url or config.vlm_base_url
            model = config.embedding_model or config.vlm_model
            api_key = config.embedding_api_key or config.vlm_api_key
            return OpenAICompatibleEmbeddingProvider(
                base_url=str(base_url),
                model=str(model),
                api_key=api_key,
                timeout=config.request_timeout,
            )
        from ..providers.qwen import QwenEmbeddingProvider

        kwargs = self._retrieval_model_kwargs()
        profile = self.runtime_profile
        if profile is not None:
            # Honor the profile's dedicated embedding model source when set,
            # instead of reusing the generation model selection.
            profile_model = profile.embedding.model
            if any(
                getattr(profile_model, name) is not None
                for name in ("model_size", "model_id", "model_path")
            ):
                if profile_model.model_path is not None:
                    kwargs = {"model_path": str(profile_model.model_path), "local_files_only": True}
                elif profile_model.model_id is not None:
                    kwargs = {"model_id": profile_model.model_id}
                elif profile_model.model_size is not None:
                    kwargs = {"model_size": profile_model.model_size}
            kwargs.setdefault("batch_size", profile.embedding.batch_size)
            if profile.embedding.dimensions is not None:
                kwargs.setdefault("dimensions", profile.embedding.dimensions)
            kwargs.setdefault("normalize_embeddings", profile.embedding.normalize_embeddings)
        return QwenEmbeddingProvider(**kwargs)

    def _build_reranker(self) -> Any:
        config = self.config
        if config.vlm_provider == "openai-compatible":
            from ..providers.openai_compatible import OpenAICompatibleRerankerProvider

            # Use dedicated reranking remote settings when configured, falling
            # back to the shared generation settings.
            base_url = config.reranking_base_url or config.vlm_base_url
            model = config.reranking_model or config.vlm_model
            api_key = config.reranking_api_key or config.vlm_api_key
            return OpenAICompatibleRerankerProvider(
                base_url=str(base_url),
                model=str(model),
                api_key=api_key,
                timeout=config.request_timeout,
                fallback_to_local=False,
            )
        from ..providers.qwen import QwenRerankerProvider

        kwargs = self._retrieval_model_kwargs()
        profile = self.runtime_profile
        if profile is not None:
            # Honor the profile's dedicated reranker model source when set,
            # instead of reusing the generation model selection.
            profile_model = profile.reranker.model
            if any(
                getattr(profile_model, name) is not None
                for name in ("model_size", "model_id", "model_path")
            ):
                if profile_model.model_path is not None:
                    kwargs = {"model_path": str(profile_model.model_path), "local_files_only": True}
                elif profile_model.model_id is not None:
                    kwargs = {"model_id": profile_model.model_id}
                elif profile_model.model_size is not None:
                    kwargs = {"model_size": profile_model.model_size}
            kwargs.setdefault("batch_size", profile.reranker.batch_size)
            # The route is the single owner of score normalization: the backend
            # always returns raw scores, and the route applies the requested
            # transform exactly once. Honoring the profile here would normalize
            # twice whenever a profile (for example the README example) enables
            # it.
            kwargs["normalize_scores"] = False
        return QwenRerankerProvider(**kwargs)

    def _build_ocr(self) -> Any:
        config = self.config
        if config.ocr_backend == "none":
            raise InputValidationError(
                "OCR is disabled; configure VLM_SERVICE_OCR_BACKEND=ocria-nano or tesseract."
            )
        from ..ingestion.liteparse_backend import LiteParseOCR

        adapter = LiteParseOCR(
            backend=config.ocr_backend,
            dpi=config.ocr_dpi,
            pool_size=config.ocr_pool_size,
            parse_timeout=config.ocr_timeout,
            max_pages=config.ocr_max_pages,
            model_dir=config.ocr_model_dir,
            quiet=True,
        )
        if config.ocr_auto_pull and not adapter.models_installed():
            adapter.ensure_models(accept_license=True)
        return adapter

    def build_ocr(self, **overrides: Any) -> Any:
        """Build an OCR adapter, optionally with request-specific options.

        The cached :attr:`ocr` adapter is returned when no overrides are given;
        otherwise a short-lived adapter is constructed and the caller closes it.
        """
        if not overrides:
            return self.ocr
        config = self.config
        if config.ocr_backend == "none" and "backend" not in overrides:
            raise InputValidationError(
                "OCR is disabled; configure VLM_SERVICE_OCR_BACKEND=ocria-nano or tesseract."
            )
        from ..ingestion.liteparse_backend import LiteParseOCR

        options: dict[str, Any] = {
            "backend": config.ocr_backend,
            "dpi": config.ocr_dpi,
            "pool_size": config.ocr_pool_size,
            "parse_timeout": config.ocr_timeout,
            "max_pages": config.ocr_max_pages,
            "model_dir": config.ocr_model_dir,
            "quiet": True,
        }
        options.update(overrides)
        return LiteParseOCR(**options)

    def _retrieval_model_kwargs(self) -> dict[str, Any]:
        """Map the shared model selection onto embedder/reranker keyword names."""
        config = self.config
        if config.model_path is not None:
            return {"model_path": config.model_path, "local_files_only": True}
        if config.model_id is not None:
            return {"model_id": config.model_id}
        if config.model_size is not None:
            return {"model_size": config.model_size}
        return {}

    # -- Runtime profile ---------------------------------------------------

    @property
    def runtime_profile(self) -> "RuntimeConfig | None":
        """Load the optional YAML profile once, on first use."""
        with self._lock:
            if self._runtime_profile is not None:
                return self._runtime_profile
            path = self.config.runtime_config_path
            if path is None:
                return None
            from ..runtime_config import load_runtime_config

            try:
                self._runtime_profile = load_runtime_config(path)
            except OptionalDependencyError as exc:
                raise OptionalDependencyError(_SERVICE_CONFIG_HINT) from exc
            return self._runtime_profile

    # -- Vector stores -----------------------------------------------------

    def store(
        self,
        kind: str = "memory",
        *,
        path: str | Path | None = None,
        load_path: str | Path | None = None,
        **options: Any,
    ) -> "VectorStore":
        """Return a store by kind, constructing and caching it on first use.

        Pre-built stores supplied through ``stores=`` win over construction.
        Persistent stores are cached per ``(kind, path)`` pair.
        """
        provided = self._provided_stores.get(kind)
        if provided is not None:
            return provided
        key = (
            kind,
            str(path) if path is not None else None,
            str(load_path) if load_path is not None else None,
        )
        with self._lock:
            if key not in self._built_stores:
                build_kwargs: dict[str, Any] = {"kind": kind}
                if path is not None:
                    build_kwargs["path"] = path
                if load_path is not None:
                    build_kwargs["load_path"] = load_path
                build_kwargs.update(options)
                self._built_stores[key] = build_store(**build_kwargs)
            return self._built_stores[key]

    def configured_store(self) -> "VectorStore":
        """Return the service's default store, resolving sqlite-vec paths safely."""
        kind = self.config.store
        if kind == "sqlite-vec":
            path = resolve_output_path(self.config.store_path, self.config)
            return self.store(kind, path=path)
        if kind == "qdrant":
            return self.store(
                kind,
                host=self.config.qdrant_host,
                port=self.config.qdrant_port,
                collection=self.config.qdrant_collection,
                api_key=self.config.qdrant_api_key,
                https=self.config.qdrant_https,
            )
        if kind == "memory":
            return self.store(kind, load_path=self.config.store_load_path)
        return self.store(kind)

    # -- Lifecycle ---------------------------------------------------------

    def loaded_backends(self) -> dict[str, bool]:
        """Report which lazy backends have been constructed (for readiness)."""
        with self._lock:
            return {
                "generator": self._generator is not None,
                "embedder": self._embedder is not None,
                "reranker": self._reranker is not None,
            }

    def unload(self) -> None:
        """Release providers and stores; safe to call more than once."""
        with self._lock:
            for attribute in ("_generator", "_embedder", "_reranker", "_ocr"):
                provider = getattr(self, attribute)
                if provider is None:
                    continue
                unload = getattr(provider, "unload", None)
                if callable(unload):
                    unload()
                close = getattr(provider, "close", None)
                if callable(close):
                    close()
                setattr(self, attribute, None)
            # Close persistent store connections (SQLite, Qdrant client) to
            # avoid leaking file handles and network connections on shutdown.
            for store in self._built_stores.values():
                close = getattr(store, "close", None)
                if callable(close):
                    close()
            self._built_stores.clear()

    def close(self) -> None:
        """Alias for :meth:`unload`, used by the ASGI lifespan."""
        self.unload()
