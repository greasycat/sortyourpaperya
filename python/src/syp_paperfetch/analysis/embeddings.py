from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .models import AnalysisDocument, EmbeddingArtifacts, EmbeddingClientConfig


def embed_documents(
    documents: list[AnalysisDocument],
    *,
    config: EmbeddingClientConfig,
    cache_dir: Path,
) -> EmbeddingArtifacts:
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = cache_dir / "embeddings.npy"
    metadata_path = cache_dir / "embeddings.metadata.json"

    cached_metadata = _load_cached_metadata(metadata_path)
    if cached_metadata is not None and matrix_path.exists() and _is_cache_compatible(
        cached_metadata,
        config=config,
        documents=documents,
    ):
        return EmbeddingArtifacts(
            matrix=np.load(matrix_path),
            metadata=cached_metadata,
            loaded_from_cache=True,
        )

    vectors: list[list[float]] = []
    with httpx.Client(timeout=config.timeout_seconds) as client:
        for start in range(0, len(documents), config.batch_size):
            batch = documents[start : start + config.batch_size]
            vectors.extend(
                _request_embeddings(
                    client,
                    config=config,
                    texts=[document.embedding_text for document in batch],
                )
            )

    matrix = np.asarray(vectors, dtype=np.float32)
    metadata = {
        "provider": "openai-compatible",
        "base_url": config.base_url,
        "model": config.model,
        "document_count": len(documents),
        "dimensions": int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else 0,
        "documents": [
            {
                "paper_id": document.paper_id,
                "text_sha256": document.text_sha256,
                "embedding_char_count": document.embedding_char_count,
            }
            for document in documents
        ],
    }

    np.save(matrix_path, matrix)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return EmbeddingArtifacts(matrix=matrix, metadata=metadata, loaded_from_cache=False)


def _request_embeddings(
    client: httpx.Client,
    *,
    config: EmbeddingClientConfig,
    texts: list[str],
) -> list[list[float]]:
    url = f"{config.base_url.rstrip('/')}/embeddings"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": config.model, "input": texts}

    for attempt in range(config.max_retries + 1):
        try:
            response = client.post(url, headers=headers, json=payload)
            if response.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"retryable status {response.status_code}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            raw = response.json()
            embeddings = _parse_embeddings_response(raw)
            if len(embeddings) != len(texts):
                raise ValueError(
                    "embedding response count "
                    f"{len(embeddings)} did not match request count {len(texts)}"
                )
            return embeddings
        except (httpx.HTTPError, ValueError) as exc:
            if not _should_retry(exc) or attempt >= config.max_retries:
                raise
            time.sleep(2**attempt)

    raise RuntimeError("unreachable: embedding request retry loop did not return")


def _parse_embeddings_response(payload: dict[str, Any]) -> list[list[float]]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError("embedding response missing data list")

    embeddings: list[list[float]] = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
            raise ValueError("embedding item missing vector")
        vector = [float(value) for value in item["embedding"]]
        embeddings.append(vector)
    return embeddings


def _should_retry(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError))


def _load_cached_metadata(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def _is_cache_compatible(
    metadata: dict[str, Any],
    *,
    config: EmbeddingClientConfig,
    documents: list[AnalysisDocument],
) -> bool:
    if metadata.get("base_url") != config.base_url or metadata.get("model") != config.model:
        return False

    cached_documents = metadata.get("documents")
    if not isinstance(cached_documents, list) or len(cached_documents) != len(documents):
        return False

    for cached, document in zip(cached_documents, documents, strict=True):
        if not isinstance(cached, dict):
            return False
        if cached.get("paper_id") != document.paper_id:
            return False
        if cached.get("text_sha256") != document.text_sha256:
            return False

    return True
