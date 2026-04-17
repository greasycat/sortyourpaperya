from __future__ import annotations

from pathlib import Path

from syp_paperfetch.analysis.models import AnalysisDocument, ClusteringRunResult
from syp_paperfetch.analysis.topics import fit_lda_topics
from syp_paperfetch.analysis.visualization import (
    build_best_cluster_assignments,
    build_markmap_html,
    render_markmap_markdown,
)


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


def test_build_best_cluster_assignments_groups_papers() -> None:
    documents = [
        _document(paper_id="doc-1", category="Computer Science", text="graph networks learning"),
        _document(paper_id="doc-2", category="Computer Science", text="graph transformers learning"),
        _document(paper_id="doc-3", category="Physics", text="quantum field theory"),
        _document(paper_id="doc-4", category="Physics", text="quantum particles energy"),
    ]
    lda_result = fit_lda_topics(documents, n_topics=2)
    run = ClusteringRunResult.from_labels(
        method="hdbscan",
        params={"min_cluster_size": 2, "min_samples": 1},
        labels=[0, 0, 1, -1],
        ari=0.1,
        nmi=0.2,
        v_measure=0.2,
        homogeneity=0.2,
        completeness=0.2,
        silhouette_score=0.3,
    )
    run.topic_purity = 0.5

    assignments = build_best_cluster_assignments(
        best_run=run,
        documents=documents,
        lda_result=lda_result,
    )

    assert assignments["best_run"]["method"] == "hdbscan"
    assert [cluster["label"] for cluster in assignments["clusters"]] == [0, 1, -1]
    assert assignments["clusters"][0]["papers"][0]["paper_id"] == "doc-1"


def test_markmap_rendering_includes_cluster_titles_and_papers() -> None:
    assignments = {
        "best_run": {
            "method": "hdbscan",
            "params": {"min_cluster_size": 2},
            "ari": 0.1,
            "nmi": 0.2,
            "noise_fraction": 0.25,
            "topic_purity": 0.5,
        },
        "lda_topics": [{"topic_id": 0, "top_terms": ["graph", "learning"]}],
        "clusters": [
            {
                "label": 0,
                "paper_count": 2,
                "category_breakdown": {"Computer Science": 2},
                "topic_breakdown": {"0": 2},
                "papers": [
                    {
                        "paper_id": "doc-1",
                        "title": "Graph Models",
                        "category": "Computer Science",
                        "subcategory": "cs.LG",
                        "arxiv_id": "1234.5678",
                    }
                ],
            }
        ],
    }

    markdown = render_markmap_markdown(assignments, title="Cluster Map")
    html = build_markmap_html(markdown, page_title="Cluster Map")

    assert "## Cluster 0 | 2 papers" in markdown
    assert "- Graph Models | Computer Science | 1234.5678" in markdown
    assert "markmap-autoloader" in html
    assert "Cluster Map" in html
