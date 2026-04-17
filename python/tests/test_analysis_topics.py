from __future__ import annotations

from pathlib import Path

import numpy as np

from syp_paperfetch.analysis.models import AnalysisDocument, ClusteringRunResult
from syp_paperfetch.analysis.topics import _cluster_topic_purity, annotate_clusters_with_topics, fit_lda_topics


def _document(*, paper_id: str, category: str, text: str) -> AnalysisDocument:
    return AnalysisDocument.from_embedding_text(
        paper_id=paper_id,
        arxiv_id=paper_id,
        title=paper_id,
        category=category,
        subcategory=category,
        selection_bucket="top",
        source_splits=["test"],
        pdf_path=Path(f"/tmp/{paper_id}.pdf"),
        extraction_source="pdf",
        extracted_text=text,
        embedding_text=f"Title: {paper_id}\n\nContent:\n{text}",
        embedding_body=text,
        topic_model_text=text,
        abstract_excerpt=text,
    )


def test_fit_lda_topics_extracts_terms() -> None:
    documents = [
        _document(paper_id="doc-1", category="A", text="graph neural network embeddings graph"),
        _document(paper_id="doc-2", category="A", text="graph transformer embeddings graph"),
        _document(paper_id="doc-3", category="B", text="quantum particle field dynamics quantum"),
        _document(paper_id="doc-4", category="B", text="quantum field energy particle quantum"),
    ]

    result = fit_lda_topics(documents, n_topics=2)

    assert result.topic_count == 2
    assert any("graph" in topic.top_terms for topic in result.topics)
    assert any("quantum" in topic.top_terms for topic in result.topics)


def test_cluster_topic_purity_and_annotation() -> None:
    documents = [
        _document(paper_id="doc-1", category="A", text="graph graph network"),
        _document(paper_id="doc-2", category="A", text="graph network transformer"),
        _document(paper_id="doc-3", category="B", text="quantum particle field"),
        _document(paper_id="doc-4", category="B", text="quantum energy field"),
    ]
    lda_result = fit_lda_topics(documents, n_topics=2)
    run = ClusteringRunResult.from_labels(
        method="dbscan",
        method_family="density",
        transform_name="pca_20",
        params={"eps": 0.5},
        labels=[0, 0, 1, 1],
        ari=1.0,
        nmi=1.0,
        v_measure=1.0,
        homogeneity=1.0,
        completeness=1.0,
        silhouette_score=0.9,
    )

    annotate_clusters_with_topics([run], documents=documents, lda_result=lda_result)
    purity, breakdown = _cluster_topic_purity(
        documents=documents,
        dominant_topics=lda_result.dominant_topics,
        labels=[0, 0, 1, 1],
    )

    assert run.topic_ari is not None
    assert run.topic_nmi is not None
    assert run.topic_purity is not None
    assert purity is not None
    assert breakdown
