from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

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

    client = _build_client(config)
    vectors: list[list[float]] = []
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
    client: OpenAI,
    *,
    config: EmbeddingClientConfig,
    texts: list[str],
) -> list[list[float]]:
    response = client.embeddings.create(model=config.model, input=texts)
    embeddings = _parse_embeddings_response(response.model_dump())
    if len(embeddings) != len(texts):
        raise ValueError(
            "embedding response count "
            f"{len(embeddings)} did not match request count {len(texts)}"
        )
    return embeddings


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


def _build_client(config: EmbeddingClientConfig) -> OpenAI:
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )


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
