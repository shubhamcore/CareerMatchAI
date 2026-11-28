"""Normalized 384-d embeddings with explicit backend state and batched inference.

The hashing implementation is a local test/development fallback only. `backend_status`
never labels it a semantic model, and evaluation refuses it unless opted in.
"""

from __future__ import annotations
import hashlib
import logging
import re
from functools import lru_cache
from threading import RLock
from typing import Iterable

from .config import EMBEDDING_BACKEND, EMBEDDING_DIM, EMBEDDING_MODEL, EMBEDDING_REVISION

log = logging.getLogger(__name__)
_lock = RLock()
_model_instance = None
_state = {
    "backend": "not_initialized",
    "model": EMBEDDING_MODEL,
    "revision": EMBEDDING_REVISION,
    "dimension": EMBEDDING_DIM,
    "ready": False,
    "error": None,
}


class EmbeddingUnavailable(RuntimeError):
    pass


def _normalise(vector):
    import numpy as np

    arr = np.asarray(vector, dtype=np.float32)
    if arr.shape != (EMBEDDING_DIM,):
        raise ValueError(f"Expected {EMBEDDING_DIM}-D vector, got {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if not norm:
        raise ValueError("Embedding model returned a zero vector")
    return (arr / norm).astype(np.float32)


def _load_model():
    global _model_instance, _state
    with _lock:
        if _state["ready"] or _state["error"]:
            return _model_instance
        if EMBEDDING_BACKEND in {"hash-fallback", "fallback"}:
            _state.update(backend="feature-hashing-fallback", ready=True, error=None)
            log.warning(
                "Using explicitly selected feature-hashing fallback; this is not semantic embedding inference"
            )
            return None
        try:
            from sentence_transformers import SentenceTransformer

            _model_instance = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)
            dim = _model_instance.get_sentence_embedding_dimension()
            if dim != EMBEDDING_DIM:
                raise ValueError(f"Configured model dimension {dim} != required {EMBEDDING_DIM}")
            _state.update(backend="sentence-transformers", ready=True, error=None)
            log.info(
                "Loaded embedding model model=%s revision=%s dimension=%s",
                EMBEDDING_MODEL,
                EMBEDDING_REVISION,
                dim,
            )
            return _model_instance
        except Exception as exc:
            _state.update(backend="unavailable", ready=False, error=f"{type(exc).__name__}: {exc}")
            if EMBEDDING_BACKEND == "auto":
                _state["backend"] = "feature-hashing-fallback"
                _state["ready"] = True
                log.warning(
                    "Sentence Transformers unavailable; using explicit, health-reported feature hashing fallback: %s",
                    exc,
                )
                return None
            log.exception("Configured Sentence Transformers backend failed to load")
            return None


def warmup() -> dict:
    model = _load_model()
    if model is None and EMBEDDING_BACKEND not in {"auto", "hash-fallback", "fallback"}:
        return backend_status()
    if model is not None:
        try:
            model.encode(
                ["CareerMatch embedding warmup"], normalize_embeddings=True, convert_to_numpy=True
            )
        except Exception as exc:
            with _lock:
                _state.update(
                    backend="unavailable", ready=False, error=f"warmup: {type(exc).__name__}: {exc}"
                )
    return backend_status()


def backend_status() -> dict:
    return dict(_state)


def backend_name() -> str:
    status = backend_status()
    if status["backend"] == "sentence-transformers":
        return EMBEDDING_MODEL
    return status["backend"]


def _hash_fallback(text: str):
    import numpy as np

    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9+#.]+", text.lower())
    for feature in tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
        vec[idx] += 1.0 if digest[4] % 2 else -1.0
    return _normalise(vec if vec.any() else np.ones(EMBEDDING_DIM, dtype=np.float32))


def embed_many(texts: Iterable[str]) -> list[list[float]]:
    texts = list(texts)
    if not texts:
        return []
    model = _load_model()
    status = backend_status()
    if model is None:
        if status["backend"] == "feature-hashing-fallback":
            return [_hash_fallback(text) for text in texts]
        raise EmbeddingUnavailable(status.get("error") or "Embedding model is unavailable")
    try:
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return [_normalise(row).tolist() for row in vectors]
    except Exception as exc:
        with _lock:
            _state.update(
                backend="unavailable", ready=False, error=f"inference: {type(exc).__name__}: {exc}"
            )
        raise EmbeddingUnavailable("Embedding inference failed") from exc


@lru_cache(maxsize=2048)
def embed(text: str) -> list[float]:
    return embed_many([text])[0]


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
