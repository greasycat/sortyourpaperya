from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from .dataset import build_embedding_text, split_prose_into_segments
from .models import AnalysisDocument, EmbeddingArtifacts, EmbeddingClientConfig

EMBEDDING_STRATEGY = "chunked-mean-pool-v1"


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

    chunk_plan = [_chunk_document(document, config=config) for document in documents]
    chunk_texts = [chunk for chunks in chunk_plan for chunk in chunks]
    client = _build_client(config)
    chunk_vectors: list[list[float]] = []

    for start in range(0, len(chunk_texts), config.batch_size):
        batch = chunk_texts[start : start + config.batch_size]
        chunk_vectors.extend(_request_embeddings(client, config=config, texts=batch))

    matrix = _pool_chunk_vectors(chunk_plan, chunk_vectors)
    metadata = {
        "provider": "openai-compatible",
        "base_url": config.base_url,
        "model": config.model,
        "embedding_strategy": EMBEDDING_STRATEGY,
        "max_chunk_chars": config.max_chunk_chars,
        "document_count": len(documents),
        "chunk_count": len(chunk_texts),
        "dimensions": int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else 0,
        "documents": [
            {
                "paper_id": document.paper_id,
                "text_sha256": document.text_sha256,
                "embedding_char_count": document.embedding_char_count,
                "chunk_count": len(chunks),
                "chunk_char_counts": [len(chunk) for chunk in chunks],
            }
            for document, chunks in zip(documents, chunk_plan, strict=True)
        ],
    }

    np.save(matrix_path, matrix)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return EmbeddingArtifacts(matrix=matrix, metadata=metadata, loaded_from_cache=False)


def _chunk_document(
    document: AnalysisDocument,
    *,
    config: EmbeddingClientConfig,
) -> list[str]:
    title_prefix = f"Title: {document.title}\n\nContent:\n"
    body_limit = max(64, config.max_chunk_chars - len(title_prefix))
    segments = split_prose_into_segments(document.embedding_body, max_chars=body_limit)
    if not segments:
        return [
            build_embedding_text(
                title=document.title,
                body=document.embedding_body or document.abstract_excerpt,
                max_chars=config.max_chunk_chars,
            )
        ]
    return [
        build_embedding_text(title=document.title, body=segment, max_chars=config.max_chunk_chars)
        for segment in segments
    ]


def _pool_chunk_vectors(
    chunk_plan: list[list[str]],
    chunk_vectors: list[list[float]],
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    offset = 0
    for chunks in chunk_plan:
        document_vectors = np.asarray(
            chunk_vectors[offset : offset + len(chunks)],
            dtype=np.float32,
        )
        if document_vectors.size == 0:
            raise ValueError("document chunk plan produced no vectors")
        vectors.append(document_vectors.mean(axis=0))
        offset += len(chunks)

    if offset != len(chunk_vectors):
        raise ValueError("unused chunk vectors remained after pooling")
    return np.asarray(vectors, dtype=np.float32)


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
    if metadata.get("embedding_strategy") != EMBEDDING_STRATEGY:
        return False
    if metadata.get("max_chunk_chars") != config.max_chunk_chars:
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
