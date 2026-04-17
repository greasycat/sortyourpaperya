from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np

from syp_paperfetch.analysis.embeddings import _request_embeddings, embed_documents
from syp_paperfetch.analysis.models import AnalysisDocument, EmbeddingClientConfig


def test_request_embeddings_uses_openai_compatible_payload(monkeypatch) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, request=request, json={"error": "busy"})
        return httpx.Response(
            200,
            request=request,
            json={"data": [{"embedding": [1.0, 2.0]}, {"embedding": [3.0, 4.0]}]},
        )

    monkeypatch.setattr("syp_paperfetch.analysis.embeddings.time.sleep", lambda *_: None)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    config = EmbeddingClientConfig(
        base_url="https://example.test/v1",
        model="text-embedding-3-small",
        api_key="secret",
        max_retries=2,
    )

    vectors = _request_embeddings(client, config=config, texts=["doc one", "doc two"])

    assert vectors == [[1.0, 2.0], [3.0, 4.0]]
    assert len(requests) == 2
    assert requests[-1].url == httpx.URL("https://example.test/v1/embeddings")
    assert requests[-1].headers["Authorization"] == "Bearer secret"
    assert json.loads(requests[-1].content) == {
        "model": "text-embedding-3-small",
        "input": ["doc one", "doc two"],
    }


def test_embed_documents_uses_cache(monkeypatch, tmp_path: Path) -> None:
    documents = [
        AnalysisDocument.from_embedding_text(
            paper_id="paper-1",
            arxiv_id="1",
            title="Doc 1",
            category="A",
            subcategory="A.1",
            selection_bucket="top",
            source_splits=["test"],
            pdf_path=tmp_path / "paper-1.pdf",
            extraction_source="pdf",
            extracted_text="doc 1 text",
            embedding_text="Title: Doc 1\n\nFull text:\ndoc 1 text",
            abstract_excerpt="doc 1 text",
        ),
        AnalysisDocument.from_embedding_text(
            paper_id="paper-2",
            arxiv_id="2",
            title="Doc 2",
            category="B",
            subcategory="B.1",
            selection_bucket="bottom",
            source_splits=["test"],
            pdf_path=tmp_path / "paper-2.pdf",
            extraction_source="pdf",
            extracted_text="doc 2 text",
            embedding_text="Title: Doc 2\n\nFull text:\ndoc 2 text",
            abstract_excerpt="doc 2 text",
        ),
    ]
    cache_dir = tmp_path / "embeddings"
    config = EmbeddingClientConfig(
        base_url="https://example.test/v1",
        model="text-embedding-3-small",
        api_key="secret",
    )
    calls = {"count": 0}

    def fake_request(*args: object, texts: list[str], **_: object) -> list[list[float]]:
        calls["count"] += 1
        return [[float(index), float(index) + 0.5] for index, _ in enumerate(texts, start=1)]

    monkeypatch.setattr("syp_paperfetch.analysis.embeddings._request_embeddings", fake_request)

    first = embed_documents(documents, config=config, cache_dir=cache_dir)
    second = embed_documents(documents, config=config, cache_dir=cache_dir)

    assert calls["count"] == 1
    assert first.loaded_from_cache is False
    assert second.loaded_from_cache is True
    assert np.array_equal(first.matrix, second.matrix)
